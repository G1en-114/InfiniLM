#include "gemma4_unified_text_model.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "gemma4_unified_device_ops.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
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

auto rotary_key(const AttentionConfig &config) {
    return std::tie(config.head_dim, config.rope_theta, config.rotary_fraction, config.rope_factor);
}

} // namespace

class DecoderLayer final : public weights::ModelWeights {
public:
    DecoderLayer(Runtime &runtime, const TextConfig &text, const AttentionConfig &attention,
                 DataType dtype, const std::shared_ptr<TextRotary> &rope) {
        attention_ = bind_child("self_attn", std::make_shared<TextAttention>(runtime, text, attention, dtype, rope));
        const auto norm = [&] {
            return std::make_shared<layers::RMSNorm>(runtime, text.hidden_size, static_cast<float>(text.rms_norm_eps), dtype);
        };
        input_norm_ = bind_child("input_layernorm", norm());
        post_attention_norm_ = bind_child("post_attention_layernorm", norm());
        pre_mlp_norm_ = bind_child("pre_feedforward_layernorm", norm());
        post_mlp_norm_ = bind_child("post_feedforward_layernorm", norm());
        gate_up_ = std::make_shared<layers::linear::GateUpParallelLinear>(
            runtime, text.hidden_size, text.intermediate_size, "mlp.gate_proj", "mlp.up_proj",
            [this](const std::string &name, weights::Weight weight) { bind_weight(name, std::move(weight)); },
            nullptr, false, dtype, engine::distributed::RankInfo{runtime.device()});
        down_ = bind_child("mlp.down_proj", std::make_shared<nn::Linear>(runtime, text.intermediate_size, text.hidden_size, false, dtype));
        scale_ = bind_weight("layer_scalar", weights::Weight(runtime, {1}, dtype));
    }

    std::vector<std::shared_ptr<ModelWeights>> loading_children() const override {
        auto children = ModelWeights::loading_children();
        children.push_back(gate_up_);
        return children;
    }

    const layers::RMSNorm &input_norm() const { return *input_norm_; }

    std::pair<Tensor, Tensor> forward(Runtime &runtime, Tensor residual, Tensor normed, const Tensor &positions,
                                      const Tensor &cache, size_t past,
                                      const std::vector<std::pair<size_t, size_t>> &vision_ranges,
                                      const Tensor &device_past, const Tensor &device_total,
                                      const layers::RMSNorm *next_norm) const {
        const float eps = static_cast<float>(input_norm_->eps());
        if (!normed) {
            normed = rms_norm_on_device(runtime, residual, input_norm_->weight(), eps);
        }
        auto attended = device_past
                          ? attention_->forward_decode(runtime, std::move(normed), positions, cache, device_past, device_total)
                          : attention_->forward(runtime, std::move(normed), positions, cache, past, vision_ranges);
        // The embedding or preceding layer hands off its private output as the writable residual.
        auto pre_mlp = next_norm ? fused_post_norm_on_metax(runtime, attended, residual, post_attention_norm_->weight(),
                                                            pre_mlp_norm_->weight(), {}, eps, eps)
                                 : Tensor{};
        if (!pre_mlp) {
            pre_mlp = rms_norm_on_device(runtime, attended, post_attention_norm_->weight(), eps);
            if (!fused_add_rms_norm_on_metax(runtime, pre_mlp, residual, pre_mlp_norm_->weight(), eps)) {
                pre_mlp_norm_->forward_inplace(runtime, pre_mlp, residual);
            }
        }
        const bool short_prefill = !device_past && vision_ranges.empty()
                                && use_metax_short_prefill(runtime, pre_mlp, past);
        auto gate_up = short_prefill ? project_short_prefill(runtime, pre_mlp)
                                     : gate_up_->forward(runtime, pre_mlp);
        auto gated = geglu_tanh_packed(runtime, gate_up);
        auto projected = down_->forward(runtime, gated);
        normed = next_norm ? fused_post_norm_on_metax(runtime, projected, residual, post_mlp_norm_->weight(),
                                                      next_norm->weight(), scale_, eps, static_cast<float>(next_norm->eps()))
                           : Tensor{};
        if (normed) {
            return {std::move(residual), std::move(normed)};
        }
        auto next_residual = add_and_scale(runtime, residual,
                                           rms_norm_on_device(runtime, projected, post_mlp_norm_->weight(), eps), scale_);
        return {std::move(next_residual), {}};
    }

private:
    Tensor project_short_prefill(Runtime &runtime, const Tensor &input) const {
        const auto &gate_weight = local_weights_.at("mlp.gate_proj.weight").tensor();
        const auto &up_weight = local_weights_.at("mlp.up_proj.weight").tensor();
        const bool pre_transposed = !gate_weight->is_contiguous();
        const auto width = gate_weight->size(pre_transposed ? 1 : 0);
        auto packed = Tensor::empty(runtime, {input->size(0), 2 * width}, input->dtype());
        // Pack the independently rounded projections for the fused GEGLU.
        auto gate = layers::linear::dense_projection(runtime, input, gate_weight, {}, 1.0f, std::nullopt, pre_transposed);
        auto up = layers::linear::dense_projection(runtime, input, up_weight, {}, 1.0f, std::nullopt, pre_transposed);
        packed->narrow({{1, 0, width}})->copy_from(runtime, gate);
        packed->narrow({{1, width, width}})->copy_from(runtime, up);
        return packed;
    }

    std::shared_ptr<TextAttention> attention_;
    std::shared_ptr<layers::RMSNorm> input_norm_, post_attention_norm_, pre_mlp_norm_, post_mlp_norm_;
    std::shared_ptr<layers::linear::GateUpParallelLinear> gate_up_;
    std::shared_ptr<nn::Linear> down_;
    Tensor scale_;
};

TextModel::TextModel(Runtime &runtime, const TextConfig &config, DataType dtype) {
    try {
        embedding_ = bind_child("embed_tokens", std::make_shared<layers::Embedding>(runtime, config.vocab_size, config.hidden_size, std::nullopt, dtype));
        norm_ = bind_child("norm", std::make_shared<layers::RMSNorm>(runtime, config.hidden_size, static_cast<float>(config.rms_norm_eps), dtype));
        embed_scale_ = Tensor::empty_parameter(runtime, {1}, dtype);
        submit<infini::ops::Fill>(runtime, embed_scale_, std::sqrt(static_cast<double>(config.hidden_size)), embed_scale_);

        std::vector<std::pair<AttentionConfig, std::shared_ptr<TextRotary>>> rotary_tables;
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

DebugDump::DebugDump(const std::string &directory) {
    static std::atomic<size_t> next_step{0};
    std::filesystem::create_directories(directory);
    const auto step = next_step.fetch_add(1, std::memory_order_relaxed);
    prefix_ = (std::filesystem::path(directory) / ("step_" + std::to_string(step) + "_")).string();
}

void DebugDump::write(Runtime &runtime, const char *name, const Tensor &tensor) const {
    auto last = tensor->narrow({{0, tensor->size(0) - 1, 1}})->contiguous(runtime);
    auto fp32 = cast_on_device(runtime, last, DataType::kFloat32);
    std::vector<float> host(fp32->numel());
    runtime.memcpyD2H(host.data(), fp32->data(), fp32->nbytes());
    const auto path = prefix_ + name + ".bin";
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(host.data()), fp32->nbytes());
    output.close();
    if (!output) {
        throw std::runtime_error("could not write Gemma 4 Unified debug tensor " + path);
    }
}

Tensor TextModel::forward(Runtime &runtime, Tensor hidden, const Tensor &positions, const std::vector<Tensor> &cache,
                          size_t past, const std::vector<std::pair<size_t, size_t>> &vision_ranges,
                          const DebugDump *dump) const {
    return forward_layers(runtime, std::move(hidden), positions, cache, past, vision_ranges, {}, {}, dump);
}

Tensor TextModel::forward_decode(Runtime &runtime, Tensor hidden, const Tensor &positions,
                                 const std::vector<Tensor> &cache, const Tensor &past, const Tensor &total,
                                 const DebugDump *dump) const {
    return forward_layers(runtime, std::move(hidden), positions, cache, 0, {}, past, total, dump);
}

Tensor TextModel::forward_layers(Runtime &runtime, Tensor hidden, const Tensor &positions,
                                 const std::vector<Tensor> &cache, size_t past,
                                 const std::vector<std::pair<size_t, size_t>> &vision_ranges,
                                 const Tensor &device_past, const Tensor &device_total, const DebugDump *dump) const {
    if (cache.size() != layers_.size()) {
        throw std::invalid_argument("Gemma 4 Unified requires one KV cache per decoder layer");
    }
    Tensor normed;
    for (size_t index = 0; index < layers_.size(); ++index) {
        const auto *next_norm = dump ? nullptr : (index + 1 < layers_.size() ? &layers_[index + 1]->input_norm() : norm_.get());
        std::tie(hidden, normed) = layers_[index]->forward(runtime, std::move(hidden), std::move(normed), positions,
                                                           cache[index], past, vision_ranges, device_past, device_total,
                                                           next_norm);
        if (dump) {
            const auto name = (index < 10 ? "layer_0" : "layer_") + std::to_string(index);
            dump->write(runtime, name.c_str(), hidden);
        }
    }
    auto output = normed ? std::move(normed) : rms_norm_on_device(runtime, hidden, norm_->weight(), static_cast<float>(norm_->eps()));
    if (dump) {
        dump->write(runtime, "final_norm", output);
    }
    return output;
}

Tensor TextModel::project_tied_logits(Runtime &runtime, const Tensor &hidden) const {
    auto logits = Tensor::empty(runtime, {hidden->size(0), embedding_->num_embeddings()}, hidden->dtype());
    submit<infini::ops::Gemm>(runtime, hidden, embedding_->weight(), std::optional<Tensor>{},
                              std::optional<float>{}, std::optional<float>{},
                              std::optional<int>{0}, std::optional<int>{1}, logits);
    return logits;
}

} // namespace infinilm::models::gemma4_unified
