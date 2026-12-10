#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../infinilm_model.hpp"
#include "../models_registry.hpp"
#include "gemma4_unified_device_ops.hpp"
#include "gemma4_unified_modalities.hpp"
#include "gemma4_unified_text_model.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
using Range = std::pair<size_t, size_t>;

std::vector<Range> media_ranges(const std::optional<std::vector<size_t>> &offsets,
                                const std::optional<std::vector<Tensor>> &values, size_t rows,
                                bool allow_padding = false) {
    if (!offsets && !values) {
        return {};
    }
    if (!offsets || !values || offsets->size() % 2 || offsets->size() / 2 != values->size()) {
        throw std::invalid_argument("Gemma 4 Unified requires one token range per media tensor");
    }
    std::vector<Range> result;
    result.reserve(values->size());
    size_t previous_end = 0;
    for (size_t index = 0; index < values->size(); ++index) {
        const size_t start = offsets->at(2 * index), end = offsets->at(2 * index + 1);
        const auto &value = values->at(index);
        if (!value || value->ndim() != 2 || start < previous_end || end <= start || end > rows
            || value->size(0) < end - start || (!allow_padding && value->size(0) != end - start)) {
            throw std::invalid_argument("Gemma 4 Unified media ranges must be ordered and match the feature rows");
        }
        result.emplace_back(start, end);
        previous_end = end;
    }
    return result;
}

std::vector<Range> vision_blocks(const std::vector<Range> &ranges) {
    std::vector<Range> blocks;
    for (const auto &range : ranges) {
        if (!blocks.empty() && blocks.back().second == range.first) {
            blocks.back().second = range.second;
        } else {
            blocks.push_back(range);
        }
    }
    return blocks;
}

void validate_modalities(const std::vector<Range> &vision, const std::vector<Range> &audio) {
    size_t image_index = 0, audio_index = 0;
    while (image_index < vision.size() && audio_index < audio.size()) {
        const auto &image = vision[image_index];
        const auto &sound = audio[audio_index];
        if (image.second <= sound.first) {
            ++image_index;
        } else if (sound.second <= image.first) {
            ++audio_index;
        } else {
            throw std::invalid_argument("Gemma 4 Unified vision and audio token ranges overlap");
        }
    }
}

bool metax_capture_provider(const std::type_info &op, const infini::ops::Config &config) {
    // The pinned native providers submit to the worker stream. GEMM's
    // thread-local BLAS handle is initialized during static decode warmup.
    return config.implementation_index() == 0
        && (op == typeid(infini::ops::Embedding) || op == typeid(infini::ops::Gemm)
            || op == typeid(infini::ops::RmsNorm) || op == typeid(infini::ops::RotaryEmbedding)
            || op == typeid(infini::ops::FusedAddRmsNorm) || op == typeid(infini::ops::Copy)
            || op == typeid(infini::ops::Add) || op == typeid(infini::ops::Mul));
}

class Gemma4UnifiedForConditionalGeneration final : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                                          const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                                          const layers::moe::EPConfig &ep, bool use_mla)
        : text_config_(config->get_config_json()), dtype_(config->get_dtype()) {
        validate_runtime_construction(config, runtime, rank);
        if (rank.world_size != 1 || ep.ep_size != 1 || use_mla || backend != backends::AttentionBackend::STATIC_ATTN) {
            throw std::invalid_argument("Gemma 4 Unified requires one device and static attention");
        }
        if ((dtype_ != DataType::kFloat32 && dtype_ != DataType::kFloat16 && dtype_ != DataType::kBFloat16)
            || config->get_kv_quant_scheme() != quantization::KVQuantAlgo::NONE) {
            throw std::invalid_argument("Gemma 4 Unified requires floating-point weights and an unquantized KV cache");
        }
        if (const char *dir = std::getenv("INFINILM_GEMMA4_DEBUG_DUMP_DIR")) {
            debug_dump_dir_ = dir;
        }
        metax_decode_geometry_ = std::all_of(text_config_.layers.begin(), text_config_.layers.end(),
                                             [](const auto &layer) { return layer.head_dim <= metax_decode_max_head_dim; });
        model_config_ = std::move(config);
        const auto &root = model_config_->get_config_json();
        language_ = bind_child("model.language_model", std::make_shared<TextModel>(runtime, text_config_, dtype_));
        if (const auto vision = root.find("vision_config"); vision != root.end() && !vision->is_null()) {
            vision_ = bind_child("model.embed_vision", std::make_shared<VisionEmbedder>(runtime, *vision, text_config_.hidden_size, dtype_));
        }
        if (const auto audio = root.find("audio_config"); audio != root.end() && !audio->is_null()) {
            const auto width = audio->at("output_proj_dims").get<int64_t>();
            if (width <= 0 || audio->at("audio_samples_per_token").get<int64_t>() != width) {
                throw std::invalid_argument("Gemma 4 Unified audio projection must match the raw waveform frame width");
            }
            audio_ = bind_child("model.embed_audio", std::make_shared<MultimodalEmbedder>(
                                                         runtime, static_cast<size_t>(width), text_config_.hidden_size,
                                                         audio->value("rms_norm_eps", 1e-6f), dtype_));
        }
        if (!text_config_.tie_word_embeddings) {
            head_ = bind_child("lm_head", std::make_shared<nn::Linear>(
                                              runtime, text_config_.hidden_size, text_config_.vocab_size, false, dtype_));
        }
    }

    bool supports_kv_only_prepare() const override { return true; }

    Output forward(const Input &input, global_state::ForwardContext &context) const override {
        auto &runtime = context.require_runtime();
        if (!input.input_ids || !*input.input_ids
            || input.input_ids.value()->ndim() != 2 || input.input_ids.value()->size(0) != 1
            || !input.position_ids || !*input.position_ids) {
            throw std::invalid_argument("Gemma 4 Unified requires single-request input and position IDs");
        }
        const size_t rows = input.input_ids.value()->size(1);
        const auto &meta = context.attn_metadata;
        if (!rows || input.position_ids.value()->numel() != rows) {
            throw std::invalid_argument("Gemma 4 Unified received inconsistent input and position IDs");
        }
        const bool has_media = input.pixel_values || input.audio_values || input.visual_token_ranges
                            || input.audio_token_ranges || input.vision_position_indices;
        const auto device_length = [&](const auto &length) {
            return length && *length && (*length)->device() == runtime.device()
                && (*length)->dtype() == DataType::kInt32 && (*length)->numel() == 1;
        };
        const bool can_device_decode = rows == 1 && !has_media && metax_decode_geometry_
                                    && metax_decode_cache_eligible_ && is_metax_decode_supported(runtime)
                                    && device_length(meta.past_sequence_lengths)
                                    && device_length(meta.total_sequence_lengths);
        if (meta.static_decode_recordable) {
            *meta.static_decode_recordable = can_device_decode && debug_dump_dir_.empty();
        }
        std::optional<execution::ScopedCaptureQualification> capture;
        if (runtime.isGraphRecording()) {
            if (!can_device_decode || !debug_dump_dir_.empty()) {
                throw std::invalid_argument("Gemma 4 Unified graph recording requires device-driven MetaX text decode with tensor dumping disabled");
            }
            capture.emplace(runtime, metax_capture_provider);
        }

        size_t past = 0;
        if (!can_device_decode) {
            if (!meta.first_past_sequence_length || !meta.first_total_sequence_length
                || *meta.first_past_sequence_length > *meta.first_total_sequence_length
                || *meta.first_total_sequence_length - *meta.first_past_sequence_length != rows) {
                throw std::invalid_argument("Gemma 4 Unified received inconsistent static sequence lengths");
            }
            past = *meta.first_past_sequence_length;
        }
        auto images = media_ranges(input.visual_token_ranges, input.pixel_values, rows, true);
        auto sounds = media_ranges(input.audio_token_ranges, input.audio_values, rows);
        validate_modalities(images, sounds);
        if ((!images.empty() && !vision_) || (!sounds.empty() && !audio_)
            || (input.vision_position_indices ? input.vision_position_indices->size() : 0) != images.size()
            || ((!images.empty() || !sounds.empty()) && past != 0)) {
            throw std::invalid_argument("Gemma 4 Unified expects complete media inputs and position indices in the initial prefill");
        }

        auto hidden = language_->embed(runtime, input.input_ids.value()->view({rows}));
        for (size_t index = 0; index < images.size(); ++index) {
            const auto &[start, end] = images[index];
            const auto &positions = input.vision_position_indices->at(index);
            if (!positions || positions->ndim() != 2 || positions->size(0) != end - start) {
                throw std::invalid_argument("Gemma 4 Unified image positions must match the prompt placeholders");
            }
            auto projected = vision_->forward(runtime, input.pixel_values->at(index), positions);
            hidden->narrow({{0, start, end - start}})->copy_from(runtime, projected);
        }
        for (size_t index = 0; index < sounds.size(); ++index) {
            const auto &[start, end] = sounds[index];
            auto projected = audio_->forward(runtime, input.audio_values->at(index));
            hidden->narrow({{0, start, end - start}})->copy_from(runtime, projected);
        }

        std::optional<DebugDump> dump;
        if (!debug_dump_dir_.empty() && !meta.static_decode_recordable) {
            dump.emplace(debug_dump_dir_);
            dump->write(runtime, "embed", hidden);
        }
        const auto *debug = dump ? &*dump : nullptr;
        if (can_device_decode) {
            hidden = language_->forward_decode(runtime, std::move(hidden), *input.position_ids, context.kv_cache_vec,
                                               *meta.past_sequence_lengths, *meta.total_sequence_lengths, debug);
        } else {
            const auto blocks = text_config_.bidirectional_vision ? vision_blocks(images) : std::vector<Range>{};
            hidden = language_->forward(runtime, std::move(hidden), *input.position_ids, context.kv_cache_vec, past, blocks, debug);
        }
        if (!input.sample_all_positions && rows > 1) {
            hidden = hidden->narrow({{0, rows - 1, 1}});
        }
        auto logits = head_ ? head_->forward(runtime, hidden) : language_->project_tied_logits(runtime, hidden);
        if (debug) {
            debug->write(runtime, "logits_pre_softcap", logits);
        }
        if (text_config_.final_logit_softcapping) {
            logits = softcap_logits(runtime, logits, *text_config_.final_logit_softcapping);
        }
        if (debug) {
            debug->write(runtime, "logits_post_softcap", logits);
        }
        return {logits->unsqueeze(0), {}};
    }

    void reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &context,
                     backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) override {
        if (!config) {
            metax_decode_cache_eligible_ = false;
            InfinilmModel::reset_cache(nullptr, context, backend, rank);
            return;
        }
        cache::validate_backend_cache_config(config, backend);
        const auto *layout = dynamic_cast<const cache::StaticKVCacheConfig *>(config);
        if (!layout || layout->max_batch_size() != 1 || rank.world_size != 1) {
            throw std::invalid_argument("Gemma 4 Unified requires a single-request static cache on one device");
        }
        auto &runtime = context.require_runtime();
        cache::validate_cache_runtime(runtime, rank);
        auto next_config = config->unique_copy();
        const auto &next_layout = static_cast<const cache::StaticKVCacheConfig &>(*next_config);
        cache_config_.reset();
        context.kv_cache_vec.clear();
        std::vector<Tensor> next;
        next.reserve(text_config_.layers.size());
        for (const auto &layer : text_config_.layers) {
            next.push_back(cache::StaticKVCache::create_layer_kv_cache(
                runtime, rank, layer.head_dim, layer.head_dim, layer.kv_heads, layer.kv_heads,
                text_config_.max_position_embeddings, dtype_, next_layout));
        }
        metax_decode_cache_eligible_ = next.front()->size(3) <= text_config_.max_position_embeddings;
        context.kv_cache_vec = std::move(next);
        cache_config_ = std::move(next_config);
    }

private:
    TextConfig text_config_;
    DataType dtype_;
    std::string debug_dump_dir_;
    bool metax_decode_geometry_;
    bool metax_decode_cache_eligible_ = false;
    std::shared_ptr<TextModel> language_;
    std::shared_ptr<nn::Linear> head_;
    std::shared_ptr<VisionEmbedder> vision_;
    std::shared_ptr<MultimodalEmbedder> audio_;
};

std::shared_ptr<config::ModelConfig> create_model_config(std::shared_ptr<config::ModelConfig> config) {
    auto &root = config->get_config_json();
    (void)TextConfig(root);
    auto &text = root.at("text_config");
    if (!text.contains("dtype") || text.at("dtype").is_null()) {
        text["dtype"] = root.contains("dtype") ? root.at("dtype") : root.at("torch_dtype");
    }
    return config;
}

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_unified, Gemma4UnifiedForConditionalGeneration, create_model_config);

} // namespace
} // namespace infinilm::models::gemma4_unified
