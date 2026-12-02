#include "gemma4_unified_config.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace infinilm::models::gemma4_unified {
namespace {

size_t positive_size(const nlohmann::json &value, const char *key) {
    const auto &field = value.at(key);
    if (!field.is_number_integer() || field.get<int64_t>() <= 0) {
        throw std::invalid_argument(std::string("Gemma 4 Unified requires a positive integer for `") + key + "`");
    }
    return field.get<size_t>();
}

AttentionConfig parse_attention(const nlohmann::json &text, const std::string &layer_type, size_t query_heads) {
    const bool sliding = layer_type == "sliding_attention";
    if (!sliding && layer_type != "full_attention") {
        throw std::invalid_argument("unsupported Gemma 4 Unified attention layer type: " + layer_type);
    }

    const bool share_projection = !sliding && text.value("attention_k_eq_v", false);
    const size_t head_dim = positive_size(text, sliding ? "head_dim" : "global_head_dim");
    const size_t kv_heads = positive_size(
        text,
        share_projection && text.contains("num_global_key_value_heads") && !text.at("num_global_key_value_heads").is_null()
            ? "num_global_key_value_heads"
            : "num_key_value_heads");
    if (head_dim % 2 != 0 || query_heads % kv_heads != 0) {
        throw std::invalid_argument("invalid Gemma 4 Unified attention geometry");
    }

    const auto &rope = text.at("rope_parameters").at(layer_type);
    const auto rope_type = rope.at("rope_type").get<std::string>();
    if (rope_type != "default" && rope_type != "proportional") {
        throw std::invalid_argument("unsupported Gemma 4 Unified RoPE type: " + rope_type);
    }
    const double theta = rope.at("rope_theta").get<double>();
    const double fraction = rope_type == "proportional" ? rope.value("partial_rotary_factor", 1.0) : 1.0;
    const double factor = rope_type == "proportional" ? rope.value("factor", 1.0) : 1.0;
    if (!std::isfinite(theta) || theta <= 0 || !std::isfinite(fraction) || fraction < 0 || fraction > 1
        || !std::isfinite(factor) || factor <= 0) {
        throw std::invalid_argument("invalid Gemma 4 Unified RoPE parameters");
    }

    return {head_dim, kv_heads, sliding ? positive_size(text, "sliding_window") : 0, share_projection, theta, fraction, factor};
}

} // namespace

std::vector<float> AttentionConfig::inverse_frequencies() const {
    const size_t half_dim = head_dim / 2;
    const size_t rotary_pairs = static_cast<size_t>(rotary_fraction * half_dim);
    std::vector<float> frequencies(half_dim, 0.0f);
    // Transformers uses the full head dimension as the denominator for proportional RoPE.
    const auto theta = static_cast<float>(rope_theta);
    const auto factor = static_cast<float>(rope_factor);
    for (size_t pair = 0; pair < rotary_pairs; ++pair) {
        const auto exponent = static_cast<float>(pair) / static_cast<float>(half_dim);
        frequencies[pair] = (1.0f / std::pow(theta, exponent)) / factor;
    }
    return frequencies;
}

TextConfig::TextConfig(const nlohmann::json &config) {
    if (config.at("model_type") != "gemma4_unified") {
        throw std::invalid_argument("expected the `gemma4_unified` model type");
    }
    const auto &text = config.at("text_config");
    max_position_embeddings = positive_size(text, "max_position_embeddings");
    query_heads = positive_size(text, "num_attention_heads");
    hidden_size = positive_size(text, "hidden_size");
    intermediate_size = positive_size(text, "intermediate_size");
    vocab_size = positive_size(text, "vocab_size");
    rms_norm_eps = text.value("rms_norm_eps", 1e-6);
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0) {
        throw std::invalid_argument("invalid Gemma 4 Unified RMSNorm epsilon");
    }
    if (const auto cap = text.find("final_logit_softcapping"); cap != text.end() && !cap->is_null()) {
        const double value = cap->get<double>();
        if (!std::isfinite(value) || value <= 0) {
            throw std::invalid_argument("invalid Gemma 4 Unified final logit softcap");
        }
        final_logit_softcapping = value;
    }
    attention_bias = text.value("attention_bias", false);
    tie_word_embeddings = config.value("tie_word_embeddings", text.value("tie_word_embeddings", true));
    const auto attention_mode = text.value("use_bidirectional_attention", nlohmann::json("vision"));
    if (!attention_mode.is_null() && attention_mode != "vision") {
        throw std::invalid_argument("unsupported Gemma 4 Unified bidirectional attention mode");
    }
    bidirectional_vision = attention_mode == "vision";
    if (text.value("hidden_activation", std::string("gelu_pytorch_tanh")) != "gelu_pytorch_tanh"
        || text.value("hidden_size_per_layer_input", 0) != 0 || text.value("enable_moe_block", false)
        || text.value("num_kv_shared_layers", 0) != 0 || text.value("use_double_wide_mlp", false)) {
        throw std::invalid_argument("unsupported Gemma 4 Unified decoder configuration");
    }
    const auto num_layers = positive_size(text, "num_hidden_layers");
    const auto layer_types = text.at("layer_types").get<std::vector<std::string>>();
    if (layer_types.size() != num_layers) {
        throw std::invalid_argument("Gemma 4 Unified `layer_types` must match `num_hidden_layers`");
    }
    layers.reserve(num_layers);
    for (const auto &layer_type : layer_types) {
        layers.push_back(parse_attention(text, layer_type, query_heads));
    }
}

} // namespace infinilm::models::gemma4_unified
