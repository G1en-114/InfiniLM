#pragma once

#include "runtime/tensor.hpp"

#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {

// Single-sequence grouped-query attention. Q is [query_tokens, query_heads, head_dim].
// K and V are [total_tokens, kv_heads, head_dim] and already include the current query.
// Vision ranges use absolute sequence positions and are visible bidirectionally only
// within the sliding window. A zero window denotes global causal attention.
infinilm::runtime::Tensor attend(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &key,
    const infinilm::runtime::Tensor &value,
    size_t window,
    const std::vector<std::pair<size_t, size_t>> &vision_ranges);

// K and V are static [kv_heads, max_seq, head_dim] cache views. The current
// query has already been written starting at the absolute position past.
runtime::Tensor attend_head_major(
    runtime::Runtime &runtime, const runtime::Tensor &query,
    const runtime::Tensor &key_cache, const runtime::Tensor &value_cache, size_t past,
    size_t window, const std::vector<std::pair<size_t, size_t>> &vision_ranges);

} // namespace infinilm::models::gemma4_unified
