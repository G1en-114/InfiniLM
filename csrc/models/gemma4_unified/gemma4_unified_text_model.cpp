#include "gemma4_unified_text_model.hpp"

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <tuple>

namespace infinilm::models::gemma4_unified {
namespace {

using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

template <class Op, class... Args>
void submit(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(runtime.device().type()), args...);
}

Tensor add(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto result = Tensor::empty(runtime, a->shape(), a->dtype());
    submit<infini::ops::Add>(runtime, a, b, result);
    return result;
}

auto rotary_key(const AttentionConfig &config) {
    return std::tie(config.head_dim, config.rope_theta, config.rotary_fraction, config.rope_factor);
}

} // namespace

class DecoderLayer final : public weights::ModelWeights {
public:
    DecoderLayer(Runtime &runtime, const TextConfig &text, const AttentionConfig &attention,
                 DataType dtype, const std::shared_ptr<layers::RoPE> &rope) {
        attention_ = bind_child("self_attn", std::make_shared<TextAttention>(runtime, text, attention, dtype, rope));
        const auto norm = [&] {
            return std::make_shared<layers::RMSNorm>(runtime, text.hidden_size, static_cast<float>(text.rms_norm_eps), dtype);
        };
        input_norm_ = bind_child("input_layernorm", norm());
        post_attention_norm_ = bind_child("post_attention_layernorm", norm());
        pre_mlp_norm_ = bind_child("pre_feedforward_layernorm", norm());
        post_mlp_norm_ = bind_child("post_feedforward_layernorm", norm());
        gate_ = bind_child("mlp.gate_proj", std::make_shared<nn::Linear>(runtime, text.hidden_size, text.intermediate_size, false, dtype));
        up_ = bind_child("mlp.up_proj", std::make_shared<nn::Linear>(runtime, text.hidden_size, text.intermediate_size, false, dtype));
        down_ = bind_child("mlp.down_proj", std::make_shared<nn::Linear>(runtime, text.intermediate_size, text.hidden_size, false, dtype));
        scale_ = bind_weight("layer_scalar", weights::Weight(runtime, {1}, dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &hidden, const Tensor &positions, const Tensor &cache,
                   size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges) const {
        auto normed = input_norm_->forward(runtime, hidden);
        auto attended = attention_->forward(runtime, normed, positions, cache, past, vision_ranges);
        auto residual = add(runtime, hidden, post_attention_norm_->forward(runtime, attended));

        normed = pre_mlp_norm_->forward(runtime, residual);
        auto gate = gate_->forward(runtime, normed);
        auto up = up_->forward(runtime, normed);
        auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
        submit<infini::ops::Gelu>(runtime, gate, std::string{"tanh"}, activated);
        auto gated = Tensor::empty(runtime, gate->shape(), gate->dtype());
        submit<infini::ops::Mul>(runtime, activated, up, gated);
        auto projected = down_->forward(runtime, gated);
        auto result = add(runtime, residual, post_mlp_norm_->forward(runtime, projected));
        auto scaled = Tensor::empty(runtime, result->shape(), result->dtype());
        submit<infini::ops::Mul>(runtime, result, scale_, scaled);
        return scaled;
    }

private:
    std::shared_ptr<TextAttention> attention_;
    std::shared_ptr<layers::RMSNorm> input_norm_, post_attention_norm_, pre_mlp_norm_, post_mlp_norm_;
    std::shared_ptr<nn::Linear> gate_, up_, down_;
    Tensor scale_;
};

TextModel::TextModel(Runtime &runtime, const TextConfig &config, DataType dtype) {
    try {
        embedding_ = bind_child("embed_tokens", std::make_shared<layers::Embedding>(runtime, config.vocab_size, config.hidden_size, std::nullopt, dtype));
        norm_ = bind_child("norm", std::make_shared<layers::RMSNorm>(runtime, config.hidden_size, static_cast<float>(config.rms_norm_eps), dtype));
        embed_scale_ = Tensor::empty_parameter(runtime, {1}, dtype);
        submit<infini::ops::Fill>(runtime, embed_scale_, std::sqrt(static_cast<double>(config.hidden_size)), embed_scale_);

        std::vector<std::pair<AttentionConfig, std::shared_ptr<layers::RoPE>>> rotary_tables;
        layers_.reserve(config.layers.size());
        for (const auto &layer : config.layers) {
            auto table = std::find_if(rotary_tables.begin(), rotary_tables.end(), [&](const auto &entry) {
                return rotary_key(entry.first) == rotary_key(layer);
            });
            if (table == rotary_tables.end()) {
                rotary_tables.emplace_back(layer, make_rope(runtime, layer, config.max_position_embeddings, dtype));
                table = std::prev(rotary_tables.end());
            }
            layers_.push_back(bind_child("layers." + std::to_string(layers_.size()),
                                         std::make_shared<DecoderLayer>(runtime, config, layer, dtype, table->second)));
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor TextModel::embed(Runtime &runtime, const Tensor &tokens) const {
    auto input = embedding_->forward(runtime, tokens);
    auto result = Tensor::empty(runtime, input->shape(), input->dtype());
    submit<infini::ops::Mul>(runtime, input, embed_scale_, result);
    return result;
}

Tensor TextModel::forward(Runtime &runtime, Tensor hidden, const Tensor &positions, const std::vector<Tensor> &cache,
                          size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges) const {
    if (cache.size() != layers_.size()) {
        throw std::invalid_argument("Gemma 4 Unified requires one KV cache per decoder layer");
    }
    for (size_t index = 0; index < layers_.size(); ++index) {
        hidden = layers_[index]->forward(runtime, hidden, positions, cache[index], past, vision_ranges);
    }
    return norm_->forward(runtime, hidden);
}

Tensor TextModel::project_tied_logits(Runtime &runtime, const Tensor &hidden) const {
    auto logits = Tensor::empty(runtime, {hidden->size(0), embedding_->num_embeddings()}, hidden->dtype());
    submit<infini::ops::Gemm>(runtime, hidden, embedding_->weight(), std::optional<Tensor>{},
                              std::optional<float>{}, std::optional<float>{},
                              std::optional<int>{0}, std::optional<int>{1}, logits);
    return logits;
}

} // namespace infinilm::models::gemma4_unified
