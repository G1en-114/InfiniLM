#pragma once

#include "runtime/tensor.hpp"

#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {

runtime::Tensor cast_on_device(runtime::Runtime &runtime, const runtime::Tensor &input, runtime::DataType dtype);
runtime::Tensor softcap_logits(runtime::Runtime &runtime, const runtime::Tensor &logits, double cap);
runtime::Tensor rotate_on_ascend(runtime::Runtime &runtime, const runtime::Tensor &input,
                                 const runtime::Tensor &cos, const runtime::Tensor &sin);
bool rotate_qk_on_metax(runtime::Runtime &runtime, const runtime::Tensor &q,
                        const runtime::Tensor &k, const runtime::Tensor &positions,
                        const runtime::Tensor &cos, const runtime::Tensor &sin);
runtime::Tensor rms_norm_on_device(runtime::Runtime &runtime, const runtime::Tensor &input,
                                   const runtime::Tensor &weight, float epsilon);
bool fused_add_rms_norm_on_metax(runtime::Runtime &runtime, const runtime::Tensor &input,
                                 const runtime::Tensor &residual, const runtime::Tensor &weight,
                                 float epsilon);
// Updates the private residual and returns its next normalized view on supported MetaX inputs.
runtime::Tensor fused_post_norm_on_metax(
    runtime::Runtime &runtime, const runtime::Tensor &input, const runtime::Tensor &residual,
    const runtime::Tensor &post_weight, const runtime::Tensor &next_weight, const runtime::Tensor &scale,
    float epsilon, float next_epsilon);
runtime::Tensor patch_layer_norm(runtime::Runtime &runtime, const runtime::Tensor &input,
                                 const runtime::Tensor &weight, const runtime::Tensor &bias);
runtime::Tensor project_patches_linear(runtime::Runtime &runtime, const runtime::Tensor &input,
                                       const runtime::Tensor &weight, const runtime::Tensor &bias);

runtime::Tensor geglu_tanh_packed(runtime::Runtime &runtime, const runtime::Tensor &gate_up);
runtime::Tensor add_and_scale(runtime::Runtime &runtime, const runtime::Tensor &a,
                              const runtime::Tensor &b, const runtime::Tensor &scale);
void copy_attention_heads(runtime::Runtime &runtime, const runtime::Tensor &input, runtime::Tensor output,
                          bool to_head_major);
bool masked_softmax_on_device(runtime::Runtime &runtime, const runtime::Tensor &scores,
                              size_t first_query, size_t first_key, size_t window,
                              const std::vector<std::pair<size_t, size_t>> &vision_ranges);
inline constexpr size_t metax_decode_max_head_dim = 512;
bool is_metax_decode_supported(const runtime::Runtime &runtime);
bool use_metax_short_prefill(const runtime::Runtime &runtime, const runtime::Tensor &input, size_t past);
// Returns the normalized and rotated query, or an empty tensor if fusion is unsupported.
runtime::Tensor decode_qkv_norm_rope_write_kv(
    runtime::Runtime &runtime, const runtime::Tensor &packed, const runtime::Tensor &q_weight,
    const runtime::Tensor &k_weight, const runtime::Tensor &positions, const runtime::Tensor &cos,
    const runtime::Tensor &sin, const runtime::Tensor &key_cache, const runtime::Tensor &value_cache,
    const runtime::Tensor &past, size_t query_heads, bool share_kv, float epsilon);
void decode_write_kv(runtime::Runtime &runtime, const runtime::Tensor &k, const runtime::Tensor &v,
                     const runtime::Tensor &key_cache, const runtime::Tensor &value_cache,
                     const runtime::Tensor &past_len_dev);
runtime::Tensor decode_attention(runtime::Runtime &runtime, const runtime::Tensor &q,
                                 const runtime::Tensor &key_cache, const runtime::Tensor &value_cache,
                                 const runtime::Tensor &total_len_dev, size_t window);

} // namespace infinilm::models::gemma4_unified
