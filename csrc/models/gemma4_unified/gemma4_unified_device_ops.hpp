#pragma once

#include "runtime/tensor.hpp"

namespace infinilm::models::gemma4_unified {

runtime::Tensor cast_on_device(runtime::Runtime &runtime, const runtime::Tensor &input, runtime::DataType dtype);
runtime::Tensor softcap_logits(runtime::Runtime &runtime, const runtime::Tensor &logits, double cap);

} // namespace infinilm::models::gemma4_unified
