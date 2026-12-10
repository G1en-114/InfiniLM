#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace infinilm::models::gemma4_unified {

struct AttentionConfig {
    size_t head_dim;
    size_t kv_heads;
    size_t window;
    bool share_key_value_projection;
    double rope_theta;
    double rotary_fraction;
    double rope_factor;

    std::vector<float> inverse_frequencies() const;
};

struct TextConfig {
    size_t max_position_embeddings;
    size_t query_heads;
    size_t hidden_size;
    size_t intermediate_size;
    size_t vocab_size;
    double rms_norm_eps;
    std::optional<double> final_logit_softcapping;
    bool attention_bias;
    bool tie_word_embeddings;
    bool bidirectional_vision;
    std::vector<AttentionConfig> layers;

    explicit TextConfig(const nlohmann::json &config);
};

} // namespace infinilm::models::gemma4_unified
