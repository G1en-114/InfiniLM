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
constexpr size_t query_tile_size = 64;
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
        auto lower = Tensor::empty(runtime, {rows, columns}, scores->dtype());
        fill_mask(runtime, lower);
        execution::submit<infini::ops::Tril>(
            runtime, device_only, infini::ops::Tril::DefaultConfig(device),
            lower, diagonal - static_cast<int64_t>(window), lower);
        execution::submit<infini::ops::Add>(
            runtime, device_only, infini::ops::Add::DefaultConfig(device), upper, lower, upper);
    }
    execution::submit<infini::ops::Add>(
        runtime, device_only, infini::ops::Add::DefaultConfig(device), scores, upper, scores);
}

void gemm(Runtime &runtime, const Tensor &left, const Tensor &right, const Tensor &output) {
    const auto selected = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    infini::ops::GemmConfig full_precision{infini::ops::GemmConfig::Fp32Precision::FullFp32};
    full_precision.set_implementation_index(selected.implementation_index());
    const auto &config = left->dtype() == runtime::DataType::kFloat32
                              && infini::ops::Gemm::CanMake(full_precision, execution::detail::view(left),
                                                            execution::detail::view(right), execution::detail::view(output))
                           ? static_cast<const infini::ops::Config &>(full_precision)
                           : selected;
    execution::submit<infini::ops::Gemm>(
        runtime, device_only, config, left, right, std::optional<Tensor>{},
        std::optional<float>{1.0F}, std::optional<float>{0.0F},
        std::optional<int>{}, std::optional<int>{}, output);
    INFINILM_TRACE_OP(Gemm, output);
}

} // namespace

Tensor attend(Runtime &runtime, const Tensor &query, const Tensor &key, const Tensor &value,
              size_t window, const std::vector<std::pair<size_t, size_t>> &vision_ranges) {
    runtime.assertOwnerThread();
    if (!query || !key || !value || query->ndim() != 3 || key->ndim() != 3
        || key->shape() != value->shape() || query->dtype() != key->dtype()
        || key->dtype() != value->dtype() || query->device() != runtime.device()
        || key->device() != runtime.device() || value->device() != runtime.device()) {
        throw std::invalid_argument("invalid Gemma 4 Unified attention operands");
    }
    const auto rows = query->size(0);
    const auto columns = key->size(0);
    const auto query_heads = query->size(1);
    const auto kv_heads = key->size(1);
    const auto head_dim = query->size(2);
    constexpr auto max_index = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (!rows || rows > columns || columns > max_index || window > max_index
        || !query_heads || !kv_heads || query_heads % kv_heads
        || !head_dim || head_dim != key->size(2)) {
        throw std::invalid_argument("invalid Gemma 4 Unified grouped attention geometry");
    }
    size_t previous_end = 0;
    for (const auto &[begin, end] : vision_ranges) {
        if (begin >= end || begin < previous_end || end > columns) {
            throw std::invalid_argument("invalid Gemma 4 Unified vision token ranges");
        }
        previous_end = end;
    }
    const auto groups = query_heads / kv_heads;
    auto output = Tensor::empty(runtime, {rows, query_heads * head_dim}, query->dtype());
    for (size_t offset = 0; offset < rows; offset += query_tile_size) {
        const auto count = std::min(query_tile_size, rows - offset);
        const auto first_query = columns - rows + offset;
        const auto past_end = first_query + count;
        const auto first_key = window && first_query >= window ? first_query - window + 1 : 0;
        auto visible_end = past_end;
        if (window) {
            for (const auto &[begin, end] : vision_ranges) {
                if (begin < past_end && end > first_query) {
                    visible_end = std::max(visible_end, end);
                }
            }
        }
        const auto visible_columns = visible_end - first_key;

        auto q = query->narrow({{0, offset, count}})->permute({1, 0, 2})->contiguous(runtime)->view({kv_heads, groups * count, head_dim});
        auto k = key->narrow({{0, first_key, visible_columns}})->permute({1, 0, 2})->contiguous(runtime)->permute({0, 2, 1});
        auto v = value->narrow({{0, first_key, visible_columns}})->permute({1, 0, 2})->contiguous(runtime);
        auto scores = Tensor::empty(runtime, {kv_heads, groups * count, visible_columns}, query->dtype());
        gemm(runtime, q, k, scores);
        auto scores_by_head = scores->view({query_heads, count, visible_columns});
        if (count > 1 || visible_end > past_end) {
            apply_mask(runtime, scores_by_head, first_query, first_key, count, visible_columns, window, vision_ranges);
        }
        // The reference normalizes scores in FP32 before rounding the probabilities.
        auto probabilities = cast_on_device(runtime, scores_by_head, runtime::DataType::kFloat32);
        execution::submit<infini::ops::Softmax>(
            runtime, device_only, infini::ops::Softmax::DefaultConfig(runtime.device().type()),
            probabilities, int64_t{-1}, std::optional<infini::ops::DataType>{}, probabilities);
        probabilities = cast_on_device(runtime, probabilities, query->dtype());
        INFINILM_TRACE_OP(CausalSoftmax, probabilities);
        auto tile = Tensor::empty(runtime, {kv_heads, groups * count, head_dim}, query->dtype());
        gemm(runtime, probabilities->view({kv_heads, groups * count, visible_columns}), v, tile);
        output->narrow({{0, offset, count}})->copy_from(runtime, tile->view({query_heads, count, head_dim})->permute({1, 0, 2})->contiguous(runtime)->view({count, query_heads * head_dim}));
    }
    return output;
}

} // namespace infinilm::models::gemma4_unified
