#include "gemma4_unified_modalities.hpp"
#include "gemma4_unified_device_ops.hpp"

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>

#include <nlohmann/json.hpp>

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
    auto output = Tensor::empty(runtime, a->shape(), a->dtype());
    submit<infini::ops::Add>(runtime, a, b, output);
    return output;
}

size_t positive_size(const nlohmann::json &config, const char *key) {
    const auto value = config.at(key).get<int64_t>();
    if (value <= 0) {
        throw std::invalid_argument(std::string("Gemma 4 Unified requires positive vision ") + key);
    }
    return static_cast<size_t>(value);
}

size_t patch_width(const nlohmann::json &config) {
    const auto size = positive_size(config, "model_patch_size");
    if (size > std::numeric_limits<size_t>::max() / size / 3) {
        throw std::length_error("Gemma 4 Unified vision patch dimensions overflow");
    }
    return size * size * 3;
}

} // namespace

class PatchLayerNorm final : public weights::ModelWeights {
public:
    PatchLayerNorm(Runtime &runtime, size_t width, DataType dtype) {
        weight_ = bind_weight("weight", weights::Weight(runtime, {width}, dtype));
        bias_ = bind_weight("bias", weights::Weight(runtime, {width}, dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        return patch_layer_norm(runtime, input, weight_, bias_);
    }

private:
    Tensor weight_, bias_;
};

MultimodalEmbedder::MultimodalEmbedder(Runtime &runtime, size_t width, size_t hidden_size, float epsilon, DataType dtype)
    : width_(width), epsilon_(epsilon), dtype_(dtype) {
    if (!width_ || !std::isfinite(epsilon_) || epsilon_ <= 0) {
        throw std::invalid_argument("invalid Gemma 4 Unified multimodal projection configuration");
    }
    try {
        projection_ = bind_child("embedding_projection", std::make_shared<nn::Linear>(runtime, width, hidden_size, false, dtype));
        norm_scale_ = Tensor::empty_parameter(runtime, {width}, dtype);
        submit<infini::ops::Fill>(runtime, norm_scale_, 1.0, norm_scale_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

Tensor MultimodalEmbedder::forward(Runtime &runtime, const Tensor &input) const {
    if (!input || input->ndim() != 2 || input->size(0) == 0 || input->size(1) != width_) {
        throw std::invalid_argument("Gemma 4 Unified multimodal projection requires [rows, feature width]");
    }
    auto converted = cast_on_device(runtime, input, dtype_);
    auto normed = rms_norm_on_device(runtime, converted, norm_scale_, epsilon_);
    return projection_->forward(runtime, normed);
}

VisionEmbedder::VisionEmbedder(Runtime &runtime, const nlohmann::json &config, size_t hidden_size, DataType dtype)
    : patch_dim_(patch_width(config)), width_(positive_size(config, "mm_embed_dim")),
      position_count_(positive_size(config, "mm_posemb_size")), dtype_(dtype) {
    if (positive_size(config, "output_proj_dims") != width_) {
        throw std::invalid_argument("Gemma 4 Unified vision output projection width must match patch embedding width");
    }
    patch_norm_ = bind_child("patch_ln1", std::make_shared<PatchLayerNorm>(runtime, patch_dim_, dtype));
    dense_weight_ = bind_weight("patch_dense.weight", weights::Weight(runtime, {width_, patch_dim_}, dtype));
    dense_bias_ = bind_weight("patch_dense.bias", weights::Weight(runtime, {width_}, dtype));
    dense_norm_ = bind_child("patch_ln2", std::make_shared<PatchLayerNorm>(runtime, width_, dtype));
    position_norm_ = bind_child("pos_norm", std::make_shared<PatchLayerNorm>(runtime, width_, dtype));
    pos_embedding_ = bind_weight("pos_embedding", weights::Weight(runtime, {position_count_, 2, width_}, dtype));
    output_ = bind_child("multimodal_embedder",
                         std::make_shared<MultimodalEmbedder>(runtime, width_, hidden_size, config.value("rms_norm_eps", 1e-6f), dtype));
}

Tensor VisionEmbedder::forward(Runtime &runtime, const Tensor &patches, const Tensor &position_indices) const {
    if (!patches || patches->ndim() != 2 || patches->size(0) == 0 || patches->size(1) != patch_dim_
        || !position_indices || position_indices->ndim() != 2 || !position_indices->size(0)
        || position_indices->size(0) > patches->size(0)
        || position_indices->size(1) != 2 || position_indices->dtype() != DataType::kInt64) {
        throw std::invalid_argument("Gemma 4 Unified vision requires raw patches and matching flattened position indices");
    }

    const auto rows = position_indices->size(0);
    auto normed = patch_norm_->forward(runtime, cast_on_device(runtime, patches, dtype_));
    auto dense = project_patches_linear(runtime, normed, dense_weight_, dense_bias_);
    if (runtime.device().type() != runtime::Device::Type::kMetax) {
        dense = dense->narrow({{0, 0, rows}});
    }
    auto hidden = dense_norm_->forward(runtime, dense);
    auto table = pos_embedding_->view({position_count_ * 2, width_});
    auto positions = Tensor::empty(runtime, {rows, 2, width_}, dtype_);
    submit<infini::ops::Embedding>(runtime, position_indices, table, std::optional<int64_t>{},
                                   std::optional<double>{}, 2.0, false, false, positions);
    auto x = positions->narrow({{1, 0, 1}})->squeeze(1);
    auto y = positions->narrow({{1, 1, 1}})->squeeze(1);
    auto position_sum = add(runtime, x, y);
    if (hidden->size(0) != rows) {
        // The reference projects padded patches too. Preserve the matrix extent
        // so MetaX selects the same BF16 GEMM for the valid rows.
        auto padded = Tensor::empty(runtime, hidden->shape(), dtype_);
        submit<infini::ops::Fill>(runtime, padded, 0.0, padded);
        padded->narrow({{0, 0, rows}})->copy_from(runtime, position_sum);
        position_sum = std::move(padded);
    }
    auto projected = output_->forward(runtime, position_norm_->forward(runtime, add(runtime, hidden, position_sum)));
    return projected->narrow({{0, 0, rows}});
}

} // namespace infinilm::models::gemma4_unified
