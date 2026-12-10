#pragma once

#include "../../layers/linear/linear.hpp"

#include <nlohmann/json_fwd.hpp>

namespace infinilm::models::gemma4_unified {

class MultimodalEmbedder final : public weights::ModelWeights {
public:
    MultimodalEmbedder(runtime::Runtime &runtime, size_t width, size_t hidden_size, float epsilon,
                       runtime::DataType dtype);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &input) const;

private:
    size_t width_;
    float epsilon_;
    runtime::DataType dtype_;
    runtime::Tensor norm_scale_;
    std::shared_ptr<nn::Linear> projection_;
};

class PatchLayerNorm;

class VisionEmbedder final : public weights::ModelWeights {
public:
    VisionEmbedder(runtime::Runtime &runtime, const nlohmann::json &config,
                   size_t hidden_size, runtime::DataType dtype);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &patches,
                            const runtime::Tensor &position_indices) const;

private:
    size_t patch_dim_;
    size_t width_;
    size_t position_count_;
    runtime::DataType dtype_;
    runtime::Tensor pos_embedding_;
    runtime::Tensor dense_weight_, dense_bias_;
    std::shared_ptr<PatchLayerNorm> patch_norm_, dense_norm_, position_norm_;
    std::shared_ptr<MultimodalEmbedder> output_;
};

} // namespace infinilm::models::gemma4_unified
