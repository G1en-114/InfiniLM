#pragma once

#include "../../layers/embedding/embedding.hpp"
#include "gemma4_unified_text_attention.hpp"

namespace infinilm::models::gemma4_unified {

class DecoderLayer;

class DebugDump {
public:
    explicit DebugDump(const std::string &directory);
    void write(runtime::Runtime &runtime, const char *name, const runtime::Tensor &tensor) const;

private:
    std::string prefix_;
};

class TextModel final : public weights::ModelWeights {
public:
    TextModel(runtime::Runtime &runtime, const TextConfig &config, runtime::DataType dtype);

    runtime::Tensor embed(runtime::Runtime &runtime, const runtime::Tensor &tokens) const;
    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor hidden,
                            const runtime::Tensor &positions, const std::vector<runtime::Tensor> &cache,
                            size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges,
                            const DebugDump *dump) const;
    runtime::Tensor forward_decode(runtime::Runtime &runtime, runtime::Tensor hidden,
                                   const runtime::Tensor &positions, const std::vector<runtime::Tensor> &cache,
                                   const runtime::Tensor &past, const runtime::Tensor &total, const DebugDump *dump) const;
    runtime::Tensor project_tied_logits(runtime::Runtime &runtime, const runtime::Tensor &hidden) const;

private:
    runtime::Tensor forward_layers(
        runtime::Runtime &runtime, runtime::Tensor hidden, const runtime::Tensor &positions,
        const std::vector<runtime::Tensor> &cache, size_t past,
        const std::vector<std::pair<size_t, size_t>> &vision_ranges,
        const runtime::Tensor &device_past, const runtime::Tensor &device_total, const DebugDump *dump) const;

    runtime::Tensor embed_scale_;
    std::shared_ptr<layers::Embedding> embedding_;
    std::vector<std::shared_ptr<DecoderLayer>> layers_;
    std::shared_ptr<layers::RMSNorm> norm_;
};

} // namespace infinilm::models::gemma4_unified
