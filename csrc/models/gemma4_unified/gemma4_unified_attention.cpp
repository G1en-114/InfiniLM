#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_device_ops.hpp"

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

using runtime::Runtime;
using runtime::Tensor;

constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;
constexpr size_t query_tile_size = 256;
constexpr size_t full_attention_prefill_limit = 512;
constexpr double negative_infinity = -std::numeric_limits<double>::infinity();

void fill_mask(Runtime &runtime, const Tensor &mask) {
    execution::submit<infini::ops::Fill>(
        runtime, device_only, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        mask, negative_infinity, mask);
}

void apply_mask(Runtime &runtime, const Tensor &scores, size_t first_query,
                size_t first_key, size_t rows, size_t columns, size_t window,
                const std::vector<std::pair<size_t, size_t>> &vision_ranges) {
    const auto device = runtime.device().type();
    const auto diagonal = static_cast<int64_t>(first_query - first_key);
    auto upper = Tensor::empty(runtime, {rows, columns}, scores->dtype());
    fill_mask(runtime, upper);
    execution::submit<infini::ops::Triu>(
        runtime, device_only, infini::ops::Triu::DefaultConfig(device),
        upper, diagonal + 1, upper);
    if (window) {
        auto lower = Tensor::empty(runtime, {rows, columns}, scores->dtype());
        fill_mask(runtime, lower);
        execution::submit<infini::ops::Tril>(
            runtime, device_only, infini::ops::Tril::DefaultConfig(device),
            lower, diagonal - static_cast<int64_t>(window), lower);
        execution::submit<infini::ops::Add>(
            runtime, device_only, infini::ops::Add::DefaultConfig(device), upper, lower, upper);
    }
    for (const auto &[begin, end] : vision_ranges) {
        const auto query_begin = std::max(begin, first_query);
        const auto query_end = std::min(end, first_query + rows);
        const auto key_begin = std::max(begin, first_key);
        const auto key_end = std::min(end, first_key + columns);
        if (query_begin >= query_end || key_begin >= key_end) {
            continue;
        }
        auto region = Tensor::empty(
            runtime, {query_end - query_begin, key_end - key_begin}, scores->dtype());
        execution::submit<infini::ops::Fill>(
            runtime, device_only, infini::ops::Fill::DefaultConfig(device),
            region, 0.0, region);
        upper->narrow({{0, query_begin - first_query, query_end - query_begin},
                       {1, key_begin - first_key, key_end - key_begin}})
            ->copy_from(runtime, region);
    }
    execution::submit<infini::ops::Add>(
        runtime, device_only, infini::ops::Add::DefaultConfig(device), scores, upper, scores);
}

bool can_gemm(const infini::ops::Config &config, const Tensor &left, const Tensor &right,
              const Tensor &output) {
    return infini::ops::Gemm::CanMake(
        config, execution::detail::view(left), execution::detail::view(right), std::optional<infini::ops::Tensor>{},
        std::optional<float>{1.0F}, std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{},
        execution::detail::view(output));
}

void gemm(Runtime &runtime, const Tensor &left, Tensor right, const Tensor &output, bool transpose_right = false) {
    const auto selected = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    infini::ops::GemmConfig full_precision{infini::ops::GemmConfig::Fp32Precision::FullFp32};
    full_precision.set_implementation_index(selected.implementation_index());
    // Some providers route a single batch through their rank-two GEMM.
    const bool single_batch = left->size(0) == 1;
    const auto a = single_batch ? left->squeeze(0) : left;
    const auto y = single_batch ? output->squeeze(0) : output;
    const auto right_view = [transpose_right, single_batch](const Tensor &tensor) {
        auto view = transpose_right ? tensor->permute({0, 2, 1}) : tensor;
        return single_batch ? view->squeeze(0) : view;
    };
    auto operand = right_view(right);
    const bool fp32 = left->dtype() == runtime::DataType::kFloat32;
    bool use_full = fp32 && can_gemm(full_precision, a, operand, y);
    if (!use_full && !can_gemm(selected, a, operand, y)) {
        right = right->contiguous(runtime);
        operand = right_view(right);
        use_full = fp32 && can_gemm(full_precision, a, operand, y);
    }
    execution::submit<infini::ops::Gemm>(
        runtime, device_only, use_full ? static_cast<const infini::ops::Config &>(full_precision) : selected,
        a, operand, std::optional<Tensor>{}, std::optional<float>{1.0F}, std::optional<float>{0.0F},
        std::optional<int>{}, std::optional<int>{}, y);
    INFINILM_TRACE_OP(Gemm, output);
}

void validate_operands(Runtime &runtime, const Tensor &query, const Tensor &key, const Tensor &value) {
    runtime.assertOwnerThread();
    if (!query || !key || !value || query->ndim() != 3 || key->ndim() != 3
        || key->shape() != value->shape() || query->dtype() != key->dtype()
        || key->dtype() != value->dtype() || query->device() != runtime.device()
        || key->device() != runtime.device() || value->device() != runtime.device()) {
        throw std::invalid_argument("invalid Gemma 4 Unified attention operands");
    }
}

Tensor repeat_heads(Runtime &runtime, const Tensor &input, size_t groups) {
    auto result = Tensor::empty(runtime, {input->size(0) * groups, input->size(1), input->size(2)}, input->dtype());
    for (size_t head = 0; head < result->size(0); ++head) {
        result->narrow({{0, head, 1}})->copy_from(runtime, input->narrow({{0, head / groups, 1}}));
    }
    return result;
}

Tensor attend_cache(Runtime &runtime, const Tensor &query, const Tensor &key, const Tensor &value,
                    size_t past, size_t window, const std::vector<std::pair<size_t, size_t>> &vision_ranges) {
    const auto rows = query->size(0);
    const auto capacity = key->size(1);
    const auto query_heads = query->size(1);
    const auto kv_heads = key->size(0);
    const auto head_dim = query->size(2);
    constexpr auto max_index = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (!rows || past > capacity || rows > capacity - past || past + rows > max_index || window > max_index
        || !query_heads || !kv_heads || query_heads % kv_heads
        || !head_dim || head_dim != key->size(2)) {
        throw std::invalid_argument("invalid Gemma 4 Unified grouped attention geometry");
    }
    const auto columns = past + rows;
    size_t previous_end = 0;
    for (const auto &[begin, end] : vision_ranges) {
        if (begin >= end || begin < previous_end || end > columns) {
            throw std::invalid_argument("invalid Gemma 4 Unified vision token ranges");
        }
        previous_end = end;
    }
    const auto groups = query_heads / kv_heads;
    // Match eager attention's per-head GEMM shapes for short prefills.
    // Tiling bounds score and KV workspace for larger sequences.
    const bool full_vision_prefill = runtime.device().type() == runtime::Device::Type::kMetax
                                  && query->dtype() == runtime::DataType::kBFloat16
                                  && !vision_ranges.empty() && past == 0 && rows <= full_attention_prefill_limit;
    const bool full_prefill = full_vision_prefill || use_metax_short_prefill(runtime, query, past);
    const auto tile_size = full_prefill ? rows : query_tile_size;
    const auto gemm_heads = full_prefill ? query_heads : kv_heads;
    auto output = rows == 1 ? Tensor{} : Tensor::empty(runtime, {rows, query_heads * head_dim}, query->dtype());
    for (size_t offset = 0; offset < rows; offset += tile_size) {
        const auto count = std::min(tile_size, rows - offset);
        const auto first_query = past + offset;
        const auto past_end = first_query + count;
        auto first_key = window && first_query >= window ? first_query - window + 1 : 0;
        auto visible_end = past_end;
        for (const auto &[begin, end] : vision_ranges) {
            if (begin < past_end && end > first_query) {
                first_key = std::min(first_key, begin);
                visible_end = std::max(visible_end, end);
            }
        }
        const auto visible_columns = visible_end - first_key;

        auto q = rows == 1 ? query->squeeze(0)->contiguous(runtime) : Tensor{};
        if (!q) {
            q = Tensor::empty(runtime, {query_heads, count, head_dim}, query->dtype());
            copy_attention_heads(runtime, query->narrow({{0, offset, count}}), q, true);
        }
        q = q->view({gemm_heads, query_heads / gemm_heads * count, head_dim});
        auto k = key->narrow({{1, first_key, visible_columns}});
        auto v = value->narrow({{1, first_key, visible_columns}});
        if (full_prefill && groups > 1) {
            k = repeat_heads(runtime, k, groups);
            v = repeat_heads(runtime, v, groups);
        }
        auto scores = Tensor::empty(runtime, {gemm_heads, q->size(1), visible_columns}, query->dtype());
        gemm(runtime, q, k, scores, true);
        auto scores_by_head = scores->view({query_heads, count, visible_columns});
        auto probabilities = scores_by_head;
        if (full_vision_prefill || !masked_softmax_on_device(runtime, scores_by_head, first_query, first_key, window, vision_ranges)) {
            if (count > 1 || visible_end > past_end) {
                apply_mask(runtime, scores_by_head, first_query, first_key, count, visible_columns, window, vision_ranges);
            }
            // Normalize in FP32 before rounding the probabilities.
            probabilities = cast_on_device(runtime, scores_by_head, runtime::DataType::kFloat32);
            execution::submit<infini::ops::Softmax>(
                runtime, device_only, infini::ops::Softmax::DefaultConfig(runtime.device().type()),
                probabilities, int64_t{-1}, std::optional<infini::ops::DataType>{}, probabilities);
            probabilities = cast_on_device(runtime, probabilities, query->dtype());
        }
        INFINILM_TRACE_OP(CausalSoftmax, probabilities);
        auto tile = Tensor::empty(runtime, {gemm_heads, q->size(1), head_dim}, query->dtype());
        gemm(runtime, probabilities->view(scores->shape()), v, tile);
        if (rows == 1) {
            return tile->view({1, query_heads * head_dim});
        }
        auto dst = output->narrow({{0, offset, count}})->view({count, query_heads, head_dim});
        copy_attention_heads(runtime, tile->view({query_heads, count, head_dim}), dst, false);
    }
    return output;
}

} // namespace

Tensor attend(Runtime &runtime, const Tensor &query, const Tensor &key, const Tensor &value,
              size_t window, const std::vector<std::pair<size_t, size_t>> &vision_ranges) {
    validate_operands(runtime, query, key, value);
    if (query->size(0) > key->size(0)) {
        throw std::invalid_argument("Gemma 4 Unified queries must fit in the key sequence");
    }
    return attend_cache(runtime, query, key->permute({1, 0, 2}), value->permute({1, 0, 2}),
                        key->size(0) - query->size(0), window, vision_ranges);
}

Tensor attend_head_major(Runtime &runtime, const Tensor &query, const Tensor &key_cache, const Tensor &value_cache,
                         size_t past, size_t window, const std::vector<std::pair<size_t, size_t>> &vision_ranges) {
    validate_operands(runtime, query, key_cache, value_cache);
    return attend_cache(runtime, query, key_cache, value_cache, past, window, vision_ranges);
}

} // namespace infinilm::models::gemma4_unified
