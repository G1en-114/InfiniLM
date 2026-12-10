#pragma once

#include "runtime/tensor.hpp"

namespace infinilm::models::gemma4_unified {

void ascend_gelu_tanh(runtime::Runtime &runtime, const runtime::Tensor &input, const runtime::Tensor &output);
void ascend_tanh(runtime::Runtime &runtime, const runtime::Tensor &input, const runtime::Tensor &output);
void ascend_rotary(runtime::Runtime &runtime, const runtime::Tensor &input, const runtime::Tensor &cos,
                   const runtime::Tensor &sin, const runtime::Tensor &output);
void ascend_layer_norm(runtime::Runtime &runtime, const runtime::Tensor &input, const runtime::Tensor &weight,
                       const runtime::Tensor &bias, float epsilon, const runtime::Tensor &output);

} // namespace infinilm::models::gemma4_unified
