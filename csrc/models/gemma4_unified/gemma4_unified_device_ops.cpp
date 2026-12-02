#include "gemma4_unified_device_ops.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "runtime/runtime.hpp"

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
        if (input->device() != runtime.device() || !input->is_contiguous() || runtime.isGraphRecording()) {
            throw std::invalid_argument("Gemma 4 Unified MetaX media cast requires eager contiguous device input");
        }
        infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index(), true};
        const auto error = launch(runtime.stream(), input->data(), output->data(), input->numel());
        if (error != 0) {
            throw std::runtime_error("Gemma 4 Unified MetaX media cast launch failed with code " + std::to_string(error));
        }
        return output;
    }
#endif
    submit<infini::ops::Cast>(runtime, input, output);
    return output;
}

Tensor softcap_logits(Runtime &runtime, const Tensor &logits, double cap) {
    if (runtime.device().type() == runtime::Device::Type::kMetax) {
#ifdef INFINILM_GEMMA4_METAX_KERNELS
        if (!logits->is_contiguous() || logits->device() != runtime.device() || runtime.isGraphRecording()) {
            throw std::invalid_argument("Gemma 4 Unified MetaX softcap requires eager contiguous device logits");
        }
        auto output = Tensor::empty(runtime, logits->shape(), logits->dtype());
        auto launch = logits->dtype() == DataType::kBFloat16 ? metax_softcap_bf16
                    : logits->dtype() == DataType::kFloat16  ? metax_softcap_fp16
                                                             : metax_softcap_fp32;
        infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index(), true};
        const int error = launch(runtime.stream(), logits->data(), output->data(), logits->numel(), static_cast<float>(cap));
        if (error != 0) {
            throw std::runtime_error("Gemma 4 Unified MetaX softcap kernel launch failed with code " + std::to_string(error));
        }
        return output;
#else
        throw std::runtime_error("Gemma 4 Unified on MetaX requires building InfiniLM with MACA_PATH set");
#endif
    }

    auto scaled = multiply(runtime, cast_on_device(runtime, logits, DataType::kFloat32), 1.0 / cap);
    scaled = cast_on_device(runtime, cast_on_device(runtime, scaled, logits->dtype()), DataType::kFloat32);

    // Evaluate tanh in FP32 and round its result before the final rescaling.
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

} // namespace infinilm::models::gemma4_unified
