#include "gemma4_unified_ascend.hpp"

#include "runtime/runtime.hpp"

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <aclnnop/aclnn_rotary_position_embedding.h>
#include <aclnnop/aclnn_tanh.h>
#include <infini/rt/device_guard.h>

#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {

using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
using AclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

AclTensor acl_view(const Tensor &tensor) {
    aclDataType dtype;
    switch (tensor->dtype()) {
    case DataType::kFloat32:
        dtype = ACL_FLOAT;
        break;
    case DataType::kBFloat16:
        dtype = ACL_BF16;
        break;
    case DataType::kFloat16:
        dtype = ACL_FLOAT16;
        break;
    default:
        throw std::invalid_argument("Gemma 4 Unified ACLNN requires a floating tensor");
    }
    const std::vector<int64_t> shape(tensor->shape().begin(), tensor->shape().end());
    const std::vector<int64_t> strides(tensor->strides().begin(), tensor->strides().end());
    int64_t elements = 1;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        elements += (shape[axis] - 1) * strides[axis];
    }
    auto *view = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                 &elements, 1, const_cast<std::byte *>(tensor->data()));
    if (!view) {
        throw std::runtime_error("Gemma 4 Unified could not create an ACLNN tensor descriptor");
    }
    return {view, aclDestroyTensor};
}

void check_status(int status, const char *operation) {
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string("Gemma 4 Unified ACLNN ") + operation + " failed with code " + std::to_string(status));
    }
}

template <class Prepare, class Launch>
void submit_ascend(Runtime &runtime, const char *name, Prepare prepare, Launch launch) {
    runtime.assertOwnerThread();
    infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index(), true};
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check_status(prepare(&bytes, &executor), name);
    auto workspace = bytes ? runtime.allocateMemory(bytes) : nullptr;
    check_status(launch(workspace ? workspace->data() : nullptr, bytes, executor,
                        reinterpret_cast<aclrtStream>(runtime.stream())),
                 name);
}

} // namespace

void ascend_gelu_tanh(Runtime &runtime, const Tensor &input, const Tensor &output) {
    auto x = acl_view(input);
    auto y = acl_view(output);
    submit_ascend(runtime, "GELU(tanh)", [&](uint64_t *bytes, aclOpExecutor **executor) { return aclnnGeluV2GetWorkspaceSize(x.get(), 1, y.get(), bytes, executor); }, aclnnGeluV2);
}

void ascend_tanh(Runtime &runtime, const Tensor &input, const Tensor &output) {
    auto x = acl_view(input);
    auto y = acl_view(output);
    submit_ascend(runtime, "tanh", [&](uint64_t *bytes, aclOpExecutor **executor) { return aclnnTanhGetWorkspaceSize(x.get(), y.get(), bytes, executor); }, aclnnTanh);
}

void ascend_rotary(Runtime &runtime, const Tensor &input, const Tensor &cos, const Tensor &sin, const Tensor &output) {
    auto x = acl_view(input);
    auto c = acl_view(cos);
    auto s = acl_view(sin);
    auto y = acl_view(output);
    submit_ascend(runtime, "NeoX RoPE", [&](uint64_t *bytes, aclOpExecutor **executor) {
        constexpr int64_t neox = 0;
        return aclnnRotaryPositionEmbeddingGetWorkspaceSize(x.get(), c.get(), s.get(), neox, y.get(), bytes, executor); }, aclnnRotaryPositionEmbedding);
}

void ascend_layer_norm(Runtime &runtime, const Tensor &input, const Tensor &weight,
                       const Tensor &bias, float epsilon, const Tensor &output) {
    const auto mean = Tensor::empty(runtime, {input->size(0), 1}, DataType::kFloat32);
    const auto rstd = Tensor::empty(runtime, mean->shape(), mean->dtype());
    const int64_t width = input->size(1);
    const std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> normalized_shape{aclCreateIntArray(&width, 1), aclDestroyIntArray};
    if (!normalized_shape) {
        throw std::runtime_error("Gemma 4 Unified could not create an ACLNN LayerNorm shape");
    }
    auto x = acl_view(input);
    auto w = acl_view(weight);
    auto b = acl_view(bias);
    auto y = acl_view(output);
    auto m = acl_view(mean);
    auto r = acl_view(rstd);
    submit_ascend(runtime, "LayerNorm", [&](uint64_t *bytes, aclOpExecutor **executor) { return aclnnLayerNormGetWorkspaceSize(x.get(), normalized_shape.get(), w.get(), b.get(), epsilon,
                                                                                                                               y.get(), m.get(), r.get(), bytes, executor); }, aclnnLayerNorm);
}

} // namespace infinilm::models::gemma4_unified
