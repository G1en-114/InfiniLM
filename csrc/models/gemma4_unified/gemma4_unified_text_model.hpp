#pragma once

#include "../../layers/embedding/embedding.hpp"
#include "gemma4_unified_text_attention.hpp"

namespace infinilm::models::gemma4_unified {

class DecoderLayer;

class TextModel final : public weights::ModelWeights {
public:
    TextModel(runtime::Runtime &runtime, const TextConfig &config, runtime::DataType dtype);

    runtime::Tensor embed(runtime::Runtime &runtime, const runtime::Tensor &tokens) const;
    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor hidden,
                            const runtime::Tensor &positions, const std::vector<runtime::Tensor> &cache,
                            size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges) const;
    runtime::Tensor project_tied_logits(runtime::Runtime &runtime, const runtime::Tensor &hidden) const;

private:
    runtime::Tensor embed_scale_;
    std::shared_ptr<layers::Embedding> embedding_;
    std::vector<std::shared_ptr<DecoderLayer>> layers_;
    std::shared_ptr<layers::RMSNorm> norm_;
};

runtime::Tensor softcap_logits(runtime::Runtime &runtime, const runtime::Tensor &logits, double cap);

} // namespace infinilm::models::gemma4_unified
