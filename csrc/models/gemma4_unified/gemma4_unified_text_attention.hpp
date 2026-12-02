#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "gemma4_unified_config.hpp"

#include <utility>

namespace infinilm::models::gemma4_unified {

std::shared_ptr<layers::RoPE> make_rope(runtime::Runtime &runtime, const AttentionConfig &config,
                                        size_t positions, runtime::DataType dtype);

class TextAttention final : public weights::ModelWeights {
public:
    TextAttention(runtime::Runtime &runtime, const TextConfig &text, const AttentionConfig &config,
                  runtime::DataType dtype, std::shared_ptr<layers::RoPE> rope);

    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor hidden,
                            const runtime::Tensor &positions, const runtime::Tensor &cache,
                            size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges) const;

private:
    AttentionConfig config_;
    size_t query_heads_;
    float epsilon_;
    std::shared_ptr<layers::RoPE> rope_;
    std::shared_ptr<nn::Linear> query_;
    std::shared_ptr<nn::Linear> key_;
    std::shared_ptr<nn::Linear> value_;
    std::shared_ptr<nn::Linear> output_;
    std::shared_ptr<layers::RMSNorm> query_norm_;
    std::shared_ptr<layers::RMSNorm> key_norm_;
    runtime::Tensor value_norm_scale_;
};

} // namespace infinilm::models::gemma4_unified
