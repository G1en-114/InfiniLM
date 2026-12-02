#pragma once

#include "runtime/tensor.hpp"

namespace infinilm::models::gemma4_unified {

runtime::Tensor cast_on_device(runtime::Runtime &runtime, const runtime::Tensor &input, runtime::DataType dtype);
runtime::Tensor softcap_logits(runtime::Runtime &runtime, const runtime::Tensor &logits, double cap);
runtime::Tensor project_patches_linear(runtime::Runtime &runtime, const runtime::Tensor &input,
                                       const runtime::Tensor &weight, const runtime::Tensor &bias);

} // namespace infinilm::models::gemma4_unified
