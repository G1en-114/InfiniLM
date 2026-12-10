#include "models/gemma4_unified/gemma4_unified_config.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace {

using infinilm::models::gemma4_unified::TextConfig;

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_geometry(const TextConfig &config) {
    require(config.max_position_embeddings == 262144, "incorrect context length");
    require(config.query_heads == 16, "incorrect query head count");
    require(config.hidden_size == 3840 && config.intermediate_size == 15360 && config.vocab_size == 262144,
            "incorrect decoder dimensions");
    require(config.rms_norm_eps == 1e-6 && config.final_logit_softcapping == 30.0,
            "incorrect normalization or softcap configuration");
    require(config.bidirectional_vision && config.tie_word_embeddings && !config.attention_bias,
            "incorrect attention or embedding flags");

    const auto &sliding = config.layers.at(0);
    require(sliding.head_dim == 256 && sliding.kv_heads == 8 && sliding.window == 1024
                && !sliding.share_key_value_projection,
            "incorrect sliding attention geometry");
    const auto sliding_freq = sliding.inverse_frequencies();
    require(sliding_freq.size() == 128 && std::abs(sliding_freq.back() - 0.00010746078f) < 1e-8f,
            "incorrect sliding RoPE frequencies");

    const auto &full = config.layers.back();
    require(full.head_dim == 512 && full.kv_heads == 1 && full.window == 0
                && full.share_key_value_projection,
            "incorrect full attention geometry");
    const auto full_freq = full.inverse_frequencies();
    require(full_freq.size() == 256 && full_freq.front() == 1.0f, "incorrect full RoPE frequency count");
    require(std::abs(full_freq.at(63) - 0.03337624f) < 1e-6f && full_freq.at(64) == 0.0f
                && full_freq.back() == 0.0f,
            "incorrect proportional RoPE frequency boundary");
}

void require_invalid(const nlohmann::json &config) {
    try {
        (void)TextConfig(config);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid Gemma 4 Unified configuration was accepted");
}

} // namespace

int main(int argc, char **argv) {
    auto config = nlohmann::json::parse(R"({
        "model_type": "gemma4_unified",
        "text_config": {
            "max_position_embeddings": 262144,
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "vocab_size": 262144,
            "final_logit_softcapping": 30.0,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "sliding_window": 1024,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
                "full_attention": {
                    "rope_type": "proportional", "rope_theta": 1000000, "partial_rotary_factor": 0.25
                }
            }
        }
    })");
    check_geometry(TextConfig(config));

    auto &text = config.at("text_config");
    auto invalid_decoder = config;
    invalid_decoder["text_config"]["num_kv_shared_layers"] = 1;
    require_invalid(invalid_decoder);
    invalid_decoder = config;
    invalid_decoder["text_config"]["final_logit_softcapping"] = 0;
    require_invalid(invalid_decoder);
    text["use_bidirectional_attention"] = nullptr;
    text["final_logit_softcapping"] = nullptr;
    text["tie_word_embeddings"] = false;
    const TextConfig optional_flags(config);
    require(!optional_flags.bidirectional_vision && !optional_flags.final_logit_softcapping
                && !optional_flags.tie_word_embeddings,
            "incorrect explicit disabled decoder features");

    text["attention_k_eq_v"] = false;
    const auto independent = TextConfig(config);
    require(independent.layers.back().kv_heads == 8 && !independent.layers.back().share_key_value_projection,
            "global KV head override must follow `attention_k_eq_v`");
    text["rope_parameters"]["full_attention"]["factor"] = 2.0;
    require(TextConfig(config).layers.back().inverse_frequencies().front() == 0.5f,
            "incorrect proportional RoPE scaling factor");
    text["num_key_value_heads"] = 3;
    require_invalid(config);
    text["num_key_value_heads"] = 8;
    text["num_hidden_layers"] = 3;
    require_invalid(config);
    text["num_hidden_layers"] = 2;
    text["layer_types"][0] = "linear_attention";
    require_invalid(config);

    if (argc > 1) {
        std::ifstream file(argv[1]);
        const TextConfig published(nlohmann::json::parse(file));
        require(published.layers.size() == 48, "incorrect published layer count");
        check_geometry(published);
    }
}
