#include "gemma4_unified_text_attention.hpp"

#include "../../execution/submit.hpp"
#include "gemma4_unified_attention.hpp"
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

std::shared_ptr<layers::RoPE> make_rope(Runtime &runtime, const AttentionConfig &config, size_t positions,
                                        runtime::DataType dtype) {
    // Keep the full rotary width for GPT-NeoX pairing. The unrotated frequencies are zero.
    return std::make_shared<layers::RoPE>(
        runtime, config.head_dim, config.head_dim, positions, config.rope_theta,
        layers::RoPE::Algo::GPT_NEOX, dtype, runtime.device(),
        std::make_shared<ProportionalScale>(config));
}

TextAttention::TextAttention(Runtime &runtime, const TextConfig &text, const AttentionConfig &config,
                             runtime::DataType dtype, std::shared_ptr<layers::RoPE> rope)
    : config_(config), query_heads_(text.query_heads), epsilon_(static_cast<float>(text.rms_norm_eps)),
      rope_(std::move(rope)) {
    if (!rope_ || rope_->head_dim() != config_.head_dim) {
        throw std::invalid_argument("Gemma 4 Unified attention requires matching rotary tables");
    }
    const auto dim = config_.head_dim;
    const auto query_width = query_heads_ * dim;
    const auto kv_width = config_.kv_heads * dim;
    try {
        query_ = bind_child("q_proj", std::make_shared<nn::Linear>(runtime, text.hidden_size, query_width, text.attention_bias, dtype));
        key_ = bind_child("k_proj", std::make_shared<nn::Linear>(runtime, text.hidden_size, kv_width, text.attention_bias, dtype));
        if (!config_.share_key_value_projection) {
            value_ = bind_child("v_proj", std::make_shared<nn::Linear>(runtime, text.hidden_size, kv_width, text.attention_bias, dtype));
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

Tensor TextAttention::forward(Runtime &runtime, Tensor hidden, const Tensor &positions,
                              const Tensor &cache, size_t past,
                              const std::vector<std::pair<size_t, size_t>> &vision_ranges) const {
    if (!hidden || hidden->ndim() != 2 || !positions || !cache || cache->ndim() != 5) {
        throw std::invalid_argument("invalid Gemma 4 Unified static attention input or cache");
    }
    const size_t rows = hidden->size(0);
    const size_t dim = config_.head_dim;
    const size_t kv_heads = config_.kv_heads;
    if (!rows || positions->numel() != rows
        || cache->size(0) != 2 || cache->size(1) != 1 || cache->size(2) != kv_heads
        || cache->size(4) != dim || past > cache->size(3) || rows > cache->size(3) - past
        || past + rows > rope_->max_seq_len()) {
        throw std::invalid_argument("invalid Gemma 4 Unified static attention input or cache");
    }
    auto q = query_->forward(runtime, hidden)->view({rows, query_heads_, dim});
    auto k = key_->forward(runtime, hidden)->view({rows, kv_heads, dim});
    const auto value_projection = value_
                                    ? value_->forward(runtime, hidden)->view({rows, kv_heads, dim})
                                    : k;
    auto v = Tensor::empty(runtime, value_projection->shape(), value_projection->dtype());
    execution::submit<infini::ops::RmsNorm>(
        runtime, device_only, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        value_projection, value_norm_scale_, epsilon_, v);
    q = query_norm_->forward(runtime, q);
    k = key_norm_->forward(runtime, k);
    q = rope_->forward(runtime, q, positions->view({rows}), true);
    k = rope_->forward(runtime, k, positions->view({rows}), true);

    auto key_cache = cache->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0);
    auto value_cache = cache->narrow({{0, 1, 1}})->squeeze(0)->squeeze(0);
    key_cache->narrow({{1, past, rows}})->copy_from(runtime, k->permute({1, 0, 2}));
    value_cache->narrow({{1, past, rows}})->copy_from(runtime, v->permute({1, 0, 2}));
    auto attended = attend(runtime, q,
                           key_cache->narrow({{1, 0, past + rows}})->permute({1, 0, 2}),
                           value_cache->narrow({{1, 0, past + rows}})->permute({1, 0, 2}),
                           config_.window, vision_ranges);
    return output_->forward(runtime, attended);
}

} // namespace infinilm::models::gemma4_unified
