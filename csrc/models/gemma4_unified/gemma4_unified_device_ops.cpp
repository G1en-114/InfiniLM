#include "gemma4_unified_device_ops.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "runtime/runtime.hpp"

#ifdef INFINILM_GEMMA4_METAX_KERNELS
#include "gemma4_unified_metax.hpp"
#endif

#ifdef INFINILM_GEMMA4_ASCEND_OPS
#include "gemma4_unified_ascend.hpp"
#endif

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
int metax_cast_fp32_to_fp16(void *stream, const void *input, void *output, size_t count);
int metax_cast_fp32_to_bf16(void *stream, const void *input, void *output, size_t count);
int metax_cast_fp16_to_fp32(void *stream, const void *input, void *output, size_t count);
int metax_cast_bf16_to_fp32(void *stream, const void *input, void *output, size_t count);
int metax_softcap_fp32(void *stream, const void *input, void *output, size_t count, float cap);
int metax_softcap_fp16(void *stream, const void *input, void *output, size_t count, float cap);
int metax_softcap_bf16(void *stream, const void *input, void *output, size_t count, float cap);
bool metax_patch_linear_bf16(void *stream, const void *input, const void *weight, const void *bias,
                             void *output, size_t rows, size_t input_width, size_t output_width);
#endif

namespace {

using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

template <class Op, class... Args>
void submit(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(runtime.device().type()), args...);
}

#ifdef INFINILM_GEMMA4_METAX_KERNELS
MetaxFloat metax_dtype(DataType dtype) {
    switch (dtype) {
    case DataType::kFloat32:
        return MetaxFloat::FP32;
    case DataType::kFloat16:
        return MetaxFloat::FP16;
    case DataType::kBFloat16:
        return MetaxFloat::BF16;
    default:
        throw std::invalid_argument("unsupported Gemma 4 Unified MetaX floating dtype");
    }
}

// InfiniLM records operations before performing SDK stream capture. Keep
// tensor owners in the recorded call and resolve addresses during submission.
template <bool RequireContiguous, class Launch, class... Args>
void launch_metax_impl(Runtime &runtime, const char *name, Launch launch, const Args &...args) {
    runtime.assertOwnerThread();
    const auto check = [&](const Tensor &tensor) {
        if (!tensor || tensor->device() != runtime.device() || (RequireContiguous && !tensor->is_contiguous())) {
            throw std::invalid_argument(std::string("Gemma 4 Unified MetaX ") + name + " requires valid device tensors");
        }
    };
    (check(args), ...);
    const auto invoke = [name, launch](Runtime &owner, const auto &...tensors) {
        owner.assertOwnerThread();
        infini::rt::DeviceGuard guard{owner.device().type(), owner.device().index(), true};
        const auto error = launch(owner.stream(), tensors...);
        if (error != 0) {
            throw std::runtime_error(std::string("Gemma 4 Unified MetaX ") + name + " failed with code " + std::to_string(error));
        }
    };
    if (runtime.isGraphRecording()) {
        auto recorded = std::make_tuple(execution::detail::snapshot(runtime, args)...);
        runtime.addGraphOperator(std::make_shared<execution::graph::RecordedCall>(
            [invoke, recorded = std::move(recorded), owner = runtime.shared_from_this()] {
                std::apply([&](const auto &...tensors) { invoke(*owner, tensors...); }, recorded);
            },
            true, false));
    } else {
        invoke(runtime, args...);
    }
}

template <class Launch, class... Args>
void launch_metax(Runtime &runtime, const char *name, Launch launch, const Args &...args) {
    launch_metax_impl<true>(runtime, name, std::move(launch), args...);
}

template <class Launch, class... Args>
void launch_metax_strided(Runtime &runtime, const char *name, Launch launch, const Args &...args) {
    launch_metax_impl<false>(runtime, name, std::move(launch), args...);
}

void validate_decode(Runtime &runtime, const Tensor &token, const Tensor &key_cache, const Tensor &value_cache,
                     const Tensor &length) {
    if (!is_metax_decode_supported(runtime) || !token || !key_cache || !value_cache || !length
        || token->ndim() != 3 || token->size(0) != 1 || key_cache->ndim() != 3
        || key_cache->shape() != value_cache->shape() || key_cache->dtype() != value_cache->dtype()
        || token->dtype() != key_cache->dtype() || token->size(2) != key_cache->size(2)
        || !key_cache->size(0) || !key_cache->size(1) || !key_cache->size(2) || !token->size(1)
        || token->size(1) % key_cache->size(0) || key_cache->size(1) > std::numeric_limits<int32_t>::max()
        || length->dtype() != DataType::kInt32 || length->numel() != 1) {
        throw std::invalid_argument("invalid Gemma 4 Unified MetaX decode operands");
    }
}

bool valid_metax_rope_tables(const Tensor &cos, const Tensor &sin, size_t pairs) {
    return cos && sin && cos->dtype() == DataType::kBFloat16 && sin->dtype() == DataType::kBFloat16
        && cos->ndim() == 2 && cos->shape() == sin->shape() && pairs <= cos->size(1)
        && cos->strides().back() == 1 && sin->strides().back() == 1
        && cos->strides().front() == sin->strides().front();
}
#endif

Tensor multiply(Runtime &runtime, const Tensor &input, double value) {
    auto scalar = Tensor::empty(runtime, {1}, input->dtype());
    submit<infini::ops::Fill>(runtime, scalar, value, scalar);
    auto result = Tensor::empty(runtime, input->shape(), input->dtype());
    submit<infini::ops::Mul>(runtime, input, scalar, result);
    return result;
}

} // namespace

Tensor cast_on_device(Runtime &runtime, const Tensor &input, DataType dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto output = Tensor::empty(runtime, input->shape(), dtype);
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    decltype(&metax_cast_fp32_to_fp16) launch = nullptr;
    if (runtime.device().type() == runtime::Device::Type::kMetax) {
        if (input->dtype() == DataType::kFloat32) {
            if (dtype == DataType::kBFloat16) {
                launch = metax_cast_fp32_to_bf16;
            } else if (dtype == DataType::kFloat16) {
                launch = metax_cast_fp32_to_fp16;
            }
        } else if (dtype == DataType::kFloat32) {
            if (input->dtype() == DataType::kBFloat16) {
                launch = metax_cast_bf16_to_fp32;
            } else if (input->dtype() == DataType::kFloat16) {
                launch = metax_cast_fp16_to_fp32;
            }
        }
    }
    if (launch) {
        launch_metax(runtime, "cast", [launch](void *stream, const Tensor &src, Tensor dst) { return launch(stream, src->data(), dst->data(), src->numel()); }, input, output);
        return output;
    }
#endif
    submit<infini::ops::Cast>(runtime, input, output);
    return output;
}

Tensor softcap_logits(Runtime &runtime, const Tensor &logits, double cap) {
    if (runtime.device().type() == runtime::Device::Type::kMetax) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
        auto output = Tensor::empty(runtime, logits->shape(), logits->dtype());
        auto launch = logits->dtype() == DataType::kBFloat16 ? metax_softcap_bf16
                    : logits->dtype() == DataType::kFloat16  ? metax_softcap_fp16
                                                             : metax_softcap_fp32;
        launch_metax(runtime, "softcap", [launch, cap](void *stream, const Tensor &src, Tensor dst) { return launch(stream, src->data(), dst->data(), src->numel(), static_cast<float>(cap)); }, logits, output);
        return output;
#else
        throw std::runtime_error("Gemma 4 Unified on MetaX requires building InfiniLM with MACA_PATH set");
#endif
    }

    auto scaled = multiply(runtime, cast_on_device(runtime, logits, DataType::kFloat32), 1.0 / cap);
    scaled = cast_on_device(runtime, cast_on_device(runtime, scaled, logits->dtype()), DataType::kFloat32);

    // Evaluate tanh in FP32 and round its result before the final rescaling.
#ifdef INFINILM_GEMMA4_ASCEND_OPS
    if (runtime.device().type() == runtime::Device::Type::kAscend) {
        auto squashed = Tensor::empty(runtime, scaled->shape(), DataType::kFloat32);
        ascend_tanh(runtime, scaled, squashed);
        auto rounded = cast_on_device(runtime, cast_on_device(runtime, squashed, logits->dtype()), DataType::kFloat32);
        return cast_on_device(runtime, multiply(runtime, rounded, cap), logits->dtype());
    }
#endif
    auto doubled = multiply(runtime, scaled, 2.0);
    auto sigmoid = Tensor::empty(runtime, logits->shape(), DataType::kFloat32);
    submit<infini::ops::Sigmoid>(runtime, doubled, sigmoid);
    auto twice_sigmoid = multiply(runtime, sigmoid, 2.0);
    auto minus_one = Tensor::empty(runtime, {1}, DataType::kFloat32);
    submit<infini::ops::Fill>(runtime, minus_one, -1.0, minus_one);
    auto tanh = Tensor::empty(runtime, logits->shape(), DataType::kFloat32);
    submit<infini::ops::Add>(runtime, twice_sigmoid, minus_one, tanh);
    tanh = cast_on_device(runtime, cast_on_device(runtime, tanh, logits->dtype()), DataType::kFloat32);
    return cast_on_device(runtime, multiply(runtime, tanh, cap), logits->dtype());
}

Tensor rotate_on_ascend(Runtime &runtime, const Tensor &input, const Tensor &cos, const Tensor &sin) {
#ifdef INFINILM_GEMMA4_ASCEND_OPS
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    const auto heads = input->size(1);
    const auto dim = input->size(2);
    // Older CANN builds need smaller head groups for FP16 single-token RoPE
    // at these widths. The published checkpoint uses 256 and 512.
    if (input->size(0) == 1 && input->dtype() == DataType::kFloat16 && (dim == 64 || dim == 128) && heads > 8) {
        for (size_t first = 0; first < heads; first += 8) {
            const auto count = std::min(size_t{8}, heads - first);
            auto src = input->squeeze(0)->narrow({{0, first, count}})->unsqueeze(0);
            auto dst = output->squeeze(0)->narrow({{0, first, count}})->unsqueeze(0);
            ascend_rotary(runtime, src, cos, sin, dst);
        }
    } else {
        ascend_rotary(runtime, input, cos, sin, output);
    }
    return output;
#else
    throw std::logic_error("Gemma 4 Unified Ascend RoPE requires building with the CANN SDK");
#endif
}

bool rotate_qk_on_metax(Runtime &runtime, const Tensor &q, const Tensor &k,
                        const Tensor &positions, const Tensor &cos, const Tensor &sin) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    const auto valid_operand = [&](const Tensor &input) {
        return input && input->dtype() == DataType::kBFloat16 && input->is_contiguous()
            && input->ndim() == 3 && input->size(0) == positions->numel()
            && input->size(2) % 2 == 0;
    };
    if (runtime.device().type() != runtime::Device::Type::kMetax || !positions
        || positions->dtype() != DataType::kInt64 || !positions->is_contiguous()
        || !valid_operand(q) || !valid_operand(k)
        || q->size(2) != k->size(2) || !valid_metax_rope_tables(cos, sin, q->size(2) / 2)) {
        return false;
    }
    const size_t table_stride = static_cast<size_t>(cos->strides().front());
    const auto run_one = [&](const Tensor &input) {
        const size_t rows = input->size(0);
        const size_t heads = input->size(1);
        const size_t width = input->size(2);
        launch_metax_strided(
            runtime, "rotate",
            [rows, heads, width, table_stride](void *stream, Tensor data, const Tensor &pos,
                                               const Tensor &c, const Tensor &s) {
                return metax_rotate_bf16(stream, data->data(), pos->data(), c->data(), s->data(),
                                         rows, heads, width, table_stride);
            },
            input, positions, cos, sin);
    };
    run_one(q);
    run_one(k);
    return true;
#else
    (void)runtime;
    (void)q;
    (void)k;
    (void)positions;
    (void)cos;
    (void)sin;
    return false;
#endif
}

Tensor rms_norm_on_device(Runtime &runtime, const Tensor &input, const Tensor &weight, float epsilon) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    const auto width = input->shape().back();
    const bool valid_layout = (input->ndim() == 2 && input->strides()[1] == 1)
                           || (input->ndim() == 3 && input->strides()[2] == 1);
    const bool valid_weight = !weight
                           || (weight->is_contiguous() && weight->dtype() == input->dtype()
                               && weight->ndim() == 1 && weight->size(0) == width);
    if (runtime.device().type() == runtime::Device::Type::kMetax && input->dtype() == DataType::kBFloat16
        && valid_layout && valid_weight && width > 0 && input->numel() > 0) {
        const size_t tokens = input->size(0);
        const size_t heads = input->ndim() == 3 ? input->size(1) : 1;
        const size_t token_stride = static_cast<size_t>(input->strides()[0]);
        const size_t head_stride = input->ndim() == 3 ? static_cast<size_t>(input->strides()[1]) : width;
        if (weight) {
            launch_metax_strided(
                runtime, "RMSNorm",
                [tokens, heads, token_stride, head_stride, width, epsilon](
                    void *stream, const Tensor &src, const Tensor &w, Tensor dst) {
                    return metax_rms_norm_bf16(stream, src->data(), tokens, heads, token_stride,
                                               head_stride, w->data(), dst->data(), width, epsilon);
                },
                input, weight, output);
        } else {
            launch_metax_strided(
                runtime, "RMSNorm",
                [tokens, heads, token_stride, head_stride, width, epsilon](
                    void *stream, const Tensor &src, Tensor dst) {
                    return metax_rms_norm_bf16(stream, src->data(), tokens, heads, token_stride,
                                               head_stride, nullptr, dst->data(), width, epsilon);
                },
                input, output);
        }
        return output;
    }
#endif
    submit<infini::ops::RmsNorm>(runtime, input, weight, epsilon, output);
    return output;
}

bool fused_add_rms_norm_on_metax(Runtime &runtime, const Tensor &input, const Tensor &residual,
                                 const Tensor &weight, float epsilon) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    const auto width = input->shape().back();
    if (runtime.device().type() == runtime::Device::Type::kMetax && input->dtype() == DataType::kBFloat16
        && input->ndim() == 2 && residual && residual->dtype() == input->dtype()
        && residual->shape() == input->shape()
        && (!input->data() || input->data() != residual->data())
        && input->is_contiguous() && residual->is_contiguous() && weight && weight->is_contiguous()
        && weight->dtype() == input->dtype() && weight->ndim() == 1 && weight->size(0) == width
        && width > 0 && input->numel() > 0) {
        const size_t rows = input->size(0);
        launch_metax(
            runtime, "FusedAddRMSNorm",
            [rows, width, epsilon](void *stream, Tensor x, Tensor r, const Tensor &w) {
                return metax_fused_add_rms_norm_bf16(stream, x->data(), r->data(), w->data(),
                                                     rows, width, epsilon);
            },
            input, residual, weight);
        return true;
    }
#else
    (void)runtime;
    (void)input;
    (void)residual;
    (void)weight;
    (void)epsilon;
#endif
    return false;
}

Tensor fused_post_norm_on_metax(Runtime &runtime, const Tensor &input, const Tensor &residual,
                                const Tensor &post_weight, const Tensor &next_weight, const Tensor &scale,
                                float epsilon, float next_epsilon) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    if (runtime.device().type() == runtime::Device::Type::kMetax && input->dtype() == DataType::kBFloat16
        && input->ndim() == 2 && input->size(0) > 0
        && metax_fused_post_norm_supported(input->size(1))
        && input->shape() == residual->shape() && residual->dtype() == input->dtype()
        && (!input->data() || input->data() != residual->data())) {
        const size_t width = input->size(1);
        const auto aligned = [&](const Tensor &tensor) {
            return tensor && tensor->dtype() == input->dtype() && tensor->is_contiguous()
                && reinterpret_cast<uintptr_t>(tensor->data()) % 8 == 0;
        };
        const auto weight = [&](const Tensor &tensor) {
            return aligned(tensor) && tensor->ndim() == 1 && tensor->size(0) == width;
        };
        if (aligned(input) && aligned(residual) && weight(post_weight) && weight(next_weight)
            && (!scale || (aligned(scale) && scale->numel() == 1))) {
            auto output = Tensor::empty(runtime, input->shape(), input->dtype());
            const auto kernel = [epsilon, next_epsilon](void *stream, const Tensor &src, Tensor res,
                                                        const Tensor &post, const Tensor &next, Tensor dst,
                                                        const auto &...factor) {
                const void *scaling = nullptr;
                ((scaling = factor->data()), ...);
                return metax_fused_post_norm_bf16(stream, src->data(), res->data(), post->data(), next->data(),
                                                  scaling, dst->data(), src->size(0), src->size(1), epsilon, next_epsilon);
            };
            if (scale) {
                launch_metax(runtime, "FusedPostNormResidualNextNorm", kernel,
                             input, residual, post_weight, next_weight, output, scale);
            } else {
                launch_metax(runtime, "FusedPostNormResidualNextNorm", kernel,
                             input, residual, post_weight, next_weight, output);
            }
            return output;
        }
    }
#endif
    return {};
}

Tensor patch_layer_norm(Runtime &runtime, const Tensor &input, const Tensor &weight, const Tensor &bias) {
    constexpr float epsilon = 1e-5f;
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
#ifdef INFINILM_GEMMA4_ASCEND_OPS
    if (runtime.device().type() == runtime::Device::Type::kAscend) {
        ascend_layer_norm(runtime, input, weight, bias, epsilon, output);
        return output;
    }
#endif
    submit<infini::ops::LayerNorm>(runtime, input, weight, std::optional<Tensor>{bias}, epsilon, output);
    return output;
}

Tensor project_patches_linear(Runtime &runtime, const Tensor &input, const Tensor &weight, const Tensor &bias) {
    layers::linear::validate_projection(runtime, input, weight, bias, input->dtype(), false);
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    if (runtime.device().type() == runtime::Device::Type::kMetax && input->dtype() == DataType::kBFloat16) {
        if (input->ndim() != 2 || !input->is_contiguous() || !weight->is_contiguous()
            || !bias->is_contiguous() || runtime.isGraphRecording()) {
            throw std::invalid_argument("Gemma 4 Unified MetaX patch linear requires eager contiguous tensors");
        }
        auto output = Tensor::empty(runtime, {input->size(0), weight->size(0)}, input->dtype());
        infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index(), true};
        if (metax_patch_linear_bf16(runtime.stream(), input->data(), weight->data(), bias->data(),
                                    output->data(), input->size(0), input->size(1), weight->size(0))) {
            return output;
        }
    }
#endif
    // Preserve the linear bias epilogue by rounding after the FP32 sum.
    auto accumulator = layers::linear::dense_projection(
        runtime, cast_on_device(runtime, input, DataType::kFloat32),
        cast_on_device(runtime, weight, DataType::kFloat32), std::nullopt);
    auto result = Tensor::empty(runtime, accumulator->shape(), DataType::kFloat32);
    submit<infini::ops::Add>(runtime, accumulator, cast_on_device(runtime, bias, DataType::kFloat32), result);
    return cast_on_device(runtime, result, input->dtype());
}

Tensor geglu_tanh_packed(Runtime &runtime, const Tensor &gate_up) {
    const auto rows = gate_up->size(0);
    const auto width = gate_up->size(1) / 2;
    auto output = Tensor::empty(runtime, {rows, width}, gate_up->dtype());
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    if (runtime.device().type() == runtime::Device::Type::kMetax) {
        launch_metax(runtime, "GEGLU", [width](void *stream, const Tensor &packed, Tensor dst) { return metax_geglu_tanh_packed(stream, metax_dtype(packed->dtype()), packed->data(), dst->data(), dst->numel(), width); }, gate_up, output);
        return output;
    }
#endif
    const auto slice = [&](size_t start) {
        auto part = gate_up->narrow({{1, start, width}});
        return rows == 1 ? part->squeeze(0)->unsqueeze(0) : part->contiguous(runtime);
    };
    auto gate = slice(0);
    auto up = slice(width);
    auto activated = Tensor::empty(runtime, output->shape(), output->dtype());
#ifdef INFINILM_GEMMA4_ASCEND_OPS
    if (runtime.device().type() == runtime::Device::Type::kAscend) {
        ascend_gelu_tanh(runtime, gate, activated);
    } else
#endif
    {
        submit<infini::ops::Gelu>(runtime, gate, std::string{"tanh"}, activated);
    }
    submit<infini::ops::Mul>(runtime, activated, up, output);
    return output;
}

Tensor add_and_scale(Runtime &runtime, const Tensor &a, const Tensor &b, const Tensor &scale) {
    auto output = Tensor::empty(runtime, a->shape(), a->dtype());
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    if (runtime.device().type() == runtime::Device::Type::kMetax) {
        launch_metax(runtime, "add and scale", [](void *stream, const Tensor &left, const Tensor &right, const Tensor &factor, Tensor dst) { return metax_add_and_scale(stream, metax_dtype(left->dtype()), left->data(), right->data(),
                                                                                                                                                                        factor->data(), dst->data(), dst->numel()); }, a, b, scale, output);
        return output;
    }
#endif
    auto sum = Tensor::empty(runtime, a->shape(), a->dtype());
    submit<infini::ops::Add>(runtime, a, b, sum);
    submit<infini::ops::Mul>(runtime, sum, scale, output);
    return output;
}

void copy_attention_heads(Runtime &runtime, const Tensor &input, Tensor output, bool to_head_major) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    const auto &head_major = to_head_major ? output : input;
    const auto &token_major = to_head_major ? input : output;
    const auto rows = token_major->size(0);
    const auto heads = token_major->size(1);
    const auto dim = token_major->size(2);
    if (runtime.device().type() == runtime::Device::Type::kMetax && input->dtype() == DataType::kBFloat16
        && output->dtype() == input->dtype() && token_major->is_contiguous() && rows && heads && dim && dim % 8 == 0
        && head_major->strides()[2] == 1 && head_major->strides()[1] == static_cast<int64_t>(dim)
        && head_major->strides()[0] % dim == 0
        && reinterpret_cast<uintptr_t>(input->data()) % 16 == 0
        && reinterpret_cast<uintptr_t>(output->data()) % 16 == 0) {
        const auto head_major_rows = head_major->strides()[0] / dim;
        launch_metax_strided(
            runtime, "attention head transpose",
            [=](void *stream, const Tensor &src, Tensor dst) {
                return metax_transpose_heads_bf16(stream, src->data(), dst->data(), rows, heads, dim,
                                                  head_major_rows, to_head_major);
            },
            input, output);
        return;
    }
#endif
    output->copy_from(runtime, input->permute({1, 0, 2}));
}

bool masked_softmax_on_device(Runtime &runtime, const Tensor &scores, size_t first_query,
                              size_t first_key, size_t window,
                              const std::vector<std::pair<size_t, size_t>> &vision_ranges) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    if (runtime.device().type() != runtime::Device::Type::kMetax || vision_ranges.size() > MetaxVisionRanges::capacity) {
        return false;
    }
    MetaxVisionRanges ranges{};
    for (const auto &[begin, end] : vision_ranges) {
        ranges.ranges[ranges.count++] = {static_cast<uint32_t>(begin), static_cast<uint32_t>(end)};
    }
    launch_metax(runtime, "masked softmax", [=](void *stream, Tensor data) { return metax_masked_softmax(stream, metax_dtype(data->dtype()), data->data(),
                                                                                                         data->size(0), data->size(1), data->size(2), first_query, first_key, window, ranges); }, scores);
    return true;
#else
    return false;
#endif
}

bool is_metax_decode_supported(const Runtime &runtime) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    return runtime.device().type() == runtime::Device::Type::kMetax;
#else
    return false;
#endif
}

bool use_metax_short_prefill(const Runtime &runtime, const Tensor &input, size_t past) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    return is_metax_decode_supported(runtime) && input->dtype() == DataType::kBFloat16
        && !past && input->size(0) > 1 && input->size(0) <= metax_short_context_limit;
#else
    return false;
#endif
}

Tensor decode_qkv_norm_rope_write_kv(
    Runtime &runtime, const Tensor &packed, const Tensor &q_weight, const Tensor &k_weight,
    const Tensor &positions, const Tensor &cos, const Tensor &sin, const Tensor &key_cache,
    const Tensor &value_cache, const Tensor &past, size_t query_heads, bool share_kv, float epsilon) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    constexpr auto dtype = DataType::kBFloat16;
    if (!is_metax_decode_supported(runtime) || !packed || packed->dtype() != dtype
        || packed->ndim() != 2 || packed->size(0) != 1 || !packed->is_contiguous()
        || !positions || positions->dtype() != DataType::kInt64 || positions->numel() != 1
        || !positions->is_contiguous() || !past || past->dtype() != DataType::kInt32
        || past->numel() != 1 || !past->is_contiguous()
        || !key_cache || !value_cache || key_cache->ndim() != 3 || key_cache->shape() != value_cache->shape()
        || key_cache->dtype() != dtype || value_cache->dtype() != dtype
        || !key_cache->is_contiguous() || !value_cache->is_contiguous()) {
        return {};
    }

    const auto kv_heads = key_cache->size(0);
    const auto max_seq = key_cache->size(1);
    const auto dim = key_cache->size(2);
    const auto valid_weight = [dim](const Tensor &weight) {
        return weight && weight->ndim() == 1 && weight->size(0) == dim
            && weight->dtype() == dtype && weight->is_contiguous();
    };
    if (!kv_heads || !query_heads || query_heads % kv_heads || !max_seq
        || max_seq > std::numeric_limits<int32_t>::max()
        || !dim || dim > metax_decode_max_head_dim || dim % 4 != 0
        || packed->size(1) != (query_heads + (share_kv ? 1 : 2) * kv_heads) * dim
        || !valid_weight(q_weight) || !valid_weight(k_weight)
        || !valid_metax_rope_tables(cos, sin, dim / 2)) {
        return {};
    }
    auto q = Tensor::empty(runtime, {1, query_heads, dim}, dtype);
    // The cos/sin views can share a packed RoPE table with a common row stride.
    launch_metax_strided(
        runtime, "decode QKV RMSNorm, RoPE and KV write",
        [query_heads, kv_heads, max_seq, dim, share_kv, epsilon](
            void *stream, const Tensor &src, const Tensor &qw, const Tensor &kw,
            const Tensor &pos, const Tensor &c, const Tensor &s, Tensor kc, Tensor vc,
            const Tensor &p, Tensor dst) {
            return metax_decode_qkv_norm_rope_write_kv_bf16(
                stream, src->data(), qw->data(), kw->data(), c->data(), s->data(),
                reinterpret_cast<const int64_t *>(pos->data()), reinterpret_cast<const int32_t *>(p->data()),
                dst->data(), kc->data(), vc->data(), query_heads, kv_heads, max_seq, dim,
                static_cast<size_t>(c->strides().front()), share_kv, epsilon);
        },
        packed, q_weight, k_weight, positions, cos, sin, key_cache, value_cache, past, q);
    return q;
#else
    return {};
#endif
}

void decode_write_kv(Runtime &runtime, const Tensor &k, const Tensor &v, const Tensor &key_cache,
                     const Tensor &value_cache, const Tensor &past_len_dev) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    validate_decode(runtime, k, key_cache, value_cache, past_len_dev);
    if (k->size(1) != key_cache->size(0) || !v || v->shape() != k->shape() || v->dtype() != k->dtype()) {
        throw std::invalid_argument("Gemma 4 Unified MetaX cache write geometry mismatch");
    }
    launch_metax(runtime, "decode KV write", [](void *stream, const Tensor &key, const Tensor &value, Tensor kc, Tensor vc, const Tensor &past) { return metax_decode_write_kv(stream, metax_dtype(key->dtype()), key->data(), value->data(),
                                                                                                                                                                               kc->data(), vc->data(), reinterpret_cast<const int32_t *>(past->data()),
                                                                                                                                                                               kc->size(0), kc->size(1), kc->size(2)); }, k, v, key_cache, value_cache, past_len_dev);
#else
    throw std::logic_error("Gemma 4 Unified device-driven KV write requires MACA");
#endif
}

Tensor decode_attention(Runtime &runtime, const Tensor &q, const Tensor &key_cache, const Tensor &value_cache,
                        const Tensor &total_len_dev, size_t window) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
    validate_decode(runtime, q, key_cache, value_cache, total_len_dev);
    if (q->size(2) > metax_decode_max_head_dim) {
        throw std::invalid_argument("Gemma 4 Unified MetaX decode head dimension exceeds the kernel limit");
    }
    auto output = Tensor::empty(runtime, {1, q->size(1) * q->size(2)}, q->dtype());
    const size_t scratch_elems = metax_decode_workspace(metax_dtype(q->dtype()), q->size(1), q->size(1) / key_cache->size(0),
                                                        key_cache->size(1), q->size(2), window);
    // Keep a valid recorded tensor for the short-context launch, which needs no workspace.
    auto scratch = Tensor::empty(runtime, {std::max<size_t>(1, scratch_elems)}, DataType::kFloat32);
    launch_metax(
        runtime, "decode attention",
        [window](void *stream, const Tensor &query, const Tensor &kc, const Tensor &vc,
                 const Tensor &total, Tensor dst, Tensor workspace) {
            return metax_decode_attention(stream, metax_dtype(query->dtype()), query->data(), kc->data(), vc->data(),
                                          reinterpret_cast<const int32_t *>(total->data()), dst->data(),
                                          reinterpret_cast<float *>(workspace->data()), query->size(1),
                                          query->size(1) / kc->size(0), kc->size(1), kc->size(2), window);
        },
        q, key_cache, value_cache, total_len_dev, output, scratch);
    return output;
#else
    throw std::logic_error("Gemma 4 Unified device-driven attention requires MACA");
#endif
}

} // namespace infinilm::models::gemma4_unified
