#include "gemma4_unified_text_attention.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_device_ops.hpp"
#include "runtime/runtime.hpp"

#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

using runtime::Runtime;
using runtime::Tensor;
constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;

class ProportionalScale final : public layers::RopeScalingConfig {
public:
    explicit ProportionalScale(const AttentionConfig &config)
        : rotary_pairs_(static_cast<size_t>(config.rotary_fraction * (config.head_dim / 2))),
          gain_(1.0f / static_cast<float>(config.rope_factor)) {}

    float get_freq_scale(size_t, size_t pair, float) const override {
        return pair < rotary_pairs_ ? gain_ : 0.0f;
    }

private:
    size_t rotary_pairs_;
    float gain_;
};

} // namespace

class QKParallelLinear final : public nn::ColumnParallelLinear {
public:
    QKParallelLinear(Runtime &runtime, size_t hidden, size_t query_width, size_t kv_width,
                     bool bias, runtime::DataType dtype, layers::linear::RegisterParamFn register_fn)
        : ColumnParallelLinear(runtime, hidden, query_width + kv_width, bias, dtype, 0, 1),
          register_fn_(std::move(register_fn)),
          splits_{{"q_proj", 0, query_width}, {"k_proj", query_width, kv_width}} {
        try {
            bind_splits();
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }

    void process_weights_after_loading(Runtime &runtime, bool pre_transpose) override {
        // Keep the old parameter owners alive until rebinding completes or the stream is drained.
        const auto old_parameters = local_weights_;
        try {
            BaseLinear::process_weights_after_loading(runtime, pre_transpose);
            if (pre_transpose) {
                bind_splits();
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }

private:
    void bind_splits() {
        for (auto &split : split_params(splits_, tp_rank_, tp_size_, -1)) {
            register_fn_(split.full_name, std::move(split.param));
        }
    }

    layers::linear::RegisterParamFn register_fn_;
    std::vector<quantization::SplitInfo> splits_;
};

class TextRotary final : public layers::RoPE {
public:
    TextRotary(Runtime &runtime, const AttentionConfig &config, size_t positions, runtime::DataType dtype)
        // Keep the full width for NeoX pairing. The unrotated frequencies are zero.
        : RoPE(runtime, config.head_dim, config.head_dim, positions, config.rope_theta,
               Algo::GPT_NEOX, dtype, runtime.device(), std::make_shared<ProportionalScale>(config)) {
        if (runtime.device().type() != runtime::Device::Type::kAscend) {
            return;
        }
        // The generic Ascend RotaryEmbedding provider expands the packed
        // table through host memory when it sees a new shape. Expand once on
        // the initialization stream and share the device tables across layers.
        auto cos = Tensor::empty_parameter(runtime, {positions, config.head_dim}, dtype);
        auto sin = Tensor::empty_parameter(runtime, cos->shape(), dtype);
        try {
            const auto expand = [&](Tensor &table, const Tensor &half) {
                const auto width = half->size(1);
                table->narrow({{1, 0, width}})->copy_from(runtime, half);
                table->narrow({{1, width, width}})->copy_from(runtime, half);
            };
            expand(cos, cos_cache_);
            expand(sin, sin_cache_);
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
        cos_cache_ = std::move(cos);
        sin_cache_ = std::move(sin);
        cos_sin_cache_.reset();
    }

    std::pair<Tensor, Tensor> apply(Runtime &runtime, const Tensor &q, const Tensor &k, const Tensor &positions) const {
        if (runtime.device().type() != runtime::Device::Type::kAscend) {
            if (cos_cache_ && sin_cache_
                && rotate_qk_on_metax(runtime, q, k, positions, cos_cache_, sin_cache_)) {
                return {q, k};
            }
            return forward(runtime, q, k, q, k, positions);
        }
        const auto gather = [&](const Tensor &table) {
            auto selected = Tensor::empty(runtime, {positions->numel(), head_dim()}, table->dtype());
            execution::submit<infini::ops::Embedding>(
                runtime, device_only, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                positions, table, selected);
            return selected->unsqueeze(1);
        };
        const auto cos = gather(cos_cache_);
        const auto sin = gather(sin_cache_);
        return {rotate_on_ascend(runtime, q, cos, sin), rotate_on_ascend(runtime, k, cos, sin)};
    }
};

std::shared_ptr<TextRotary> make_rope(Runtime &runtime, const AttentionConfig &config, size_t positions,
                                      runtime::DataType dtype) {
    return std::make_shared<TextRotary>(runtime, config, positions, dtype);
}

TextAttention::TextAttention(Runtime &runtime, const TextConfig &text, const AttentionConfig &config,
                             runtime::DataType dtype, std::shared_ptr<TextRotary> rope)
    : config_(config), query_heads_(text.query_heads), epsilon_(static_cast<float>(text.rms_norm_eps)),
      rope_(std::move(rope)) {
    if (!rope_ || rope_->head_dim() != config_.head_dim) {
        throw std::invalid_argument("Gemma 4 Unified attention requires matching rotary tables");
    }
    const auto dim = config_.head_dim;
    const auto query_width = query_heads_ * dim;
    const auto kv_width = config_.kv_heads * dim;
    try {
        const auto register_fn = [this](const std::string &name, weights::Weight weight) {
            bind_weight(name, std::move(weight));
        };
        if (config_.share_key_value_projection) {
            qk_ = std::make_shared<QKParallelLinear>(runtime, text.hidden_size, query_width, kv_width,
                                                     text.attention_bias, dtype, register_fn);
        } else {
            qkv_ = std::make_shared<layers::linear::QKVParallelLinear>(
                runtime, text.hidden_size, dim, query_heads_, config_.kv_heads,
                "q_proj", "k_proj", "v_proj", register_fn, nullptr, text.attention_bias, dtype,
                engine::distributed::RankInfo{runtime.device()});
        }
        output_ = bind_child("o_proj", std::make_shared<nn::Linear>(runtime, query_width, text.hidden_size, text.attention_bias, dtype));
        query_norm_ = bind_child("q_norm", std::make_shared<layers::RMSNorm>(runtime, dim, epsilon_, dtype));
        key_norm_ = bind_child("k_norm", std::make_shared<layers::RMSNorm>(runtime, dim, epsilon_, dtype));
        value_norm_scale_ = Tensor::empty_parameter(runtime, {dim}, dtype);
        execution::submit<infini::ops::Fill>(
            runtime, device_only, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            value_norm_scale_, 1.0, value_norm_scale_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

std::vector<std::shared_ptr<weights::ModelWeights>> TextAttention::loading_children() const {
    auto children = ModelWeights::loading_children();
    if (qkv_) {
        children.push_back(qkv_);
    } else {
        children.push_back(qk_);
    }
    return children;
}

Tensor TextAttention::project_short_prefill(Runtime &runtime, const Tensor &hidden) const {
    const auto query_width = query_heads_ * config_.head_dim;
    const auto kv_width = config_.kv_heads * config_.head_dim;
    auto packed = Tensor::empty(runtime, {hidden->size(0), query_width + (qkv_ ? 2 : 1) * kv_width}, hidden->dtype());
    // Separate GEMMs retain the reference output widths. The weights are views
    // of the packed parameter, including strided slices after pre-transpose.
    const auto project = [&](const std::string &name, size_t start, size_t width) {
        const auto &weight = local_weights_.at(name + ".weight").tensor();
        std::optional<Tensor> bias;
        if (const auto it = local_weights_.find(name + ".bias"); it != local_weights_.end()) {
            bias = it->second.tensor();
        }
        auto part = layers::linear::dense_projection(runtime, hidden, weight, bias,
                                                     1.0f, std::nullopt, !weight->is_contiguous());
        packed->narrow({{1, start, width}})->copy_from(runtime, part);
    };
    project("q_proj", 0, query_width);
    project("k_proj", query_width, kv_width);
    if (qkv_) {
        project("v_proj", query_width + kv_width, kv_width);
    }
    return packed;
}

std::tuple<Tensor, Tensor, Tensor> TextAttention::normalize_and_rotate(
    Runtime &runtime, const Tensor &packed, const Tensor &positions) const {
    const auto rows = packed->size(0);
    const auto dim = config_.head_dim;
    const auto kv_heads = config_.kv_heads;
    const auto query_width = query_heads_ * dim;
    const auto kv_width = kv_heads * dim;
    const auto split = [&](size_t start, size_t heads) {
        auto view = packed->narrow({{1, start, heads * dim}});
        if (rows == 1) {
            // Drop the packed row stride before reconstructing the head view.
            return view->squeeze(0)->view({1, heads, dim});
        }
        return view->view({rows, heads, dim});
    };
    auto q_proj = split(0, query_heads_);
    auto k_proj = split(query_width, kv_heads);
    const auto v_proj = qkv_ ? split(query_width + kv_width, kv_heads) : k_proj;
    auto v = rms_norm_on_device(runtime, v_proj, value_norm_scale_, epsilon_);
    auto q = rms_norm_on_device(runtime, q_proj, query_norm_->weight(), epsilon_);
    auto k = rms_norm_on_device(runtime, k_proj, key_norm_->weight(), epsilon_);
    auto [rotated_q, rotated_k] = rope_->apply(runtime, q, k, positions->view({rows}));
    return {std::move(rotated_q), std::move(rotated_k), std::move(v)};
}

std::pair<Tensor, Tensor> TextAttention::cache_views(const Tensor &cache) const {
    if (!cache || cache->ndim() != 5 || cache->size(0) != 2 || cache->size(1) != 1
        || cache->size(2) != config_.kv_heads || cache->size(4) != config_.head_dim) {
        throw std::invalid_argument("invalid Gemma 4 Unified static attention cache");
    }
    return {cache->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0),
            cache->narrow({{0, 1, 1}})->squeeze(0)->squeeze(0)};
}

Tensor TextAttention::forward(Runtime &runtime, Tensor hidden, const Tensor &positions,
                              const Tensor &cache, size_t past,
                              const std::vector<std::pair<size_t, size_t>> &vision_ranges) const {
    const auto [key_cache, value_cache] = cache_views(cache);
    const size_t rows = hidden->size(0);
    if (past > key_cache->size(1) || rows > key_cache->size(1) - past || past + rows > rope_->max_seq_len()) {
        throw std::invalid_argument("invalid Gemma 4 Unified static attention lengths");
    }
    const bool short_prefill = vision_ranges.empty() && use_metax_short_prefill(runtime, hidden, past);
    const auto packed = short_prefill ? project_short_prefill(runtime, hidden)
                                      : (qkv_ ? qkv_->forward(runtime, hidden) : qk_->forward(runtime, hidden));
    const auto [q, k, v] = normalize_and_rotate(runtime, packed, positions);
    copy_attention_heads(runtime, k, key_cache->narrow({{1, past, rows}}), true);
    copy_attention_heads(runtime, v, value_cache->narrow({{1, past, rows}}), true);
    auto attended = attend_head_major(runtime, q, key_cache, value_cache, past, config_.window, vision_ranges);
    return output_->forward(runtime, attended);
}

Tensor TextAttention::forward_decode(Runtime &runtime, Tensor hidden, const Tensor &positions,
                                     const Tensor &cache, const Tensor &past, const Tensor &total) const {
    const auto [key_cache, value_cache] = cache_views(cache);
    const auto packed = qkv_ ? qkv_->forward(runtime, hidden) : qk_->forward(runtime, hidden);
    auto q = decode_qkv_norm_rope_write_kv(
        runtime, packed, query_norm_->weight(), key_norm_->weight(), positions,
        rope_->cos_cache(), rope_->sin_cache(), key_cache, value_cache, past,
        query_heads_, config_.share_key_value_projection, epsilon_);
    if (!q) {
        auto [rotated_q, k, v] = normalize_and_rotate(runtime, packed, positions);
        decode_write_kv(runtime, k, v, key_cache, value_cache, past);
        q = std::move(rotated_q);
    }
    auto attended = decode_attention(runtime, q, key_cache, value_cache, total, config_.window);
    return output_->forward(runtime, attended);
}

} // namespace infinilm::models::gemma4_unified
