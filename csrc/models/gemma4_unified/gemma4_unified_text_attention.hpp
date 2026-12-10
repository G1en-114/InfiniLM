#pragma once

#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "gemma4_unified_config.hpp"

#include <utility>

namespace infinilm::models::gemma4_unified {

class TextRotary;

std::shared_ptr<TextRotary> make_rope(runtime::Runtime &runtime, const AttentionConfig &config,
                                      size_t positions, runtime::DataType dtype);

class QKParallelLinear;

class TextAttention final : public weights::ModelWeights {
public:
    TextAttention(runtime::Runtime &runtime, const TextConfig &text, const AttentionConfig &config,
                  runtime::DataType dtype, std::shared_ptr<TextRotary> rope);

    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor hidden,
                            const runtime::Tensor &positions, const runtime::Tensor &cache,
                            size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges) const;

    runtime::Tensor forward_decode(runtime::Runtime &runtime, runtime::Tensor hidden,
                                   const runtime::Tensor &positions, const runtime::Tensor &cache,
                                   const runtime::Tensor &past, const runtime::Tensor &total) const;
    std::vector<std::shared_ptr<ModelWeights>> loading_children() const override;

private:
    runtime::Tensor project_short_prefill(runtime::Runtime &runtime, const runtime::Tensor &hidden) const;
    std::tuple<runtime::Tensor, runtime::Tensor, runtime::Tensor> normalize_and_rotate(
        runtime::Runtime &runtime, const runtime::Tensor &packed, const runtime::Tensor &positions) const;
    std::pair<runtime::Tensor, runtime::Tensor> cache_views(const runtime::Tensor &cache) const;

    AttentionConfig config_;
    size_t query_heads_;
    float epsilon_;
    std::shared_ptr<TextRotary> rope_;
    std::shared_ptr<layers::linear::QKVParallelLinear> qkv_;
    std::shared_ptr<QKParallelLinear> qk_;
    std::shared_ptr<nn::Linear> output_;
    std::shared_ptr<layers::RMSNorm> query_norm_;
    std::shared_ptr<layers::RMSNorm> key_norm_;
    runtime::Tensor value_norm_scale_;
};

} // namespace infinilm::models::gemma4_unified
