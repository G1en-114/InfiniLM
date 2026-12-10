#pragma once

#include <cstddef>
#include <cstdint>

namespace infinilm::models::gemma4_unified {

enum class MetaxFloat { FP32,
                        FP16,
                        BF16 };

struct MetaxVisionRanges {
    struct Range {
        uint32_t begin, end;
    };
    static constexpr size_t capacity = 32;
    uint32_t count;
    Range ranges[capacity];
};

inline constexpr size_t metax_decode_splits = 8;
inline constexpr size_t metax_decode_shared_score_capacity = 4096;
inline constexpr size_t metax_short_context_limit = 64;

int metax_transpose_heads_bf16(void *stream, const void *input, void *output, size_t rows, size_t heads,
                               size_t dim, size_t head_major_rows, bool to_head_major);
int metax_rotate_bf16(void *stream, void *data, const void *positions, const void *cosines,
                      const void *sines, size_t rows, size_t heads, size_t width, size_t table_stride);
int metax_rms_norm_bf16(void *stream, const void *input, size_t tokens, size_t heads,
                        size_t token_stride, size_t head_stride, const void *weight,
                        void *output, size_t width, float epsilon);
int metax_fused_add_rms_norm_bf16(void *stream, void *input, void *residual, const void *weight,
                                  size_t rows, size_t width, float epsilon);
int metax_geglu_tanh_packed(void *stream, MetaxFloat dtype, const void *input, void *output,
                            size_t count, size_t width);
int metax_add_and_scale(void *stream, MetaxFloat dtype, const void *a, const void *b,
                        const void *scale, void *output, size_t count);
int metax_masked_softmax(void *stream, MetaxFloat dtype, void *scores, uint32_t heads, uint32_t rows,
                         uint32_t columns, uint32_t first_query, uint32_t first_key, uint32_t window,
                         MetaxVisionRanges ranges);
bool metax_fused_post_norm_supported(size_t width);
int metax_fused_post_norm_bf16(void *stream, const void *input, void *residual, const void *post_weight,
                               const void *next_weight, const void *scale, void *output,
                               size_t rows, size_t width, float epsilon, float next_epsilon);
int metax_decode_qkv_norm_rope_write_kv_bf16(
    void *stream, const void *packed, const void *q_weight, const void *k_weight,
    const void *cosines, const void *sines, const int64_t *positions, const int32_t *past,
    void *q_out, void *key_cache, void *value_cache, size_t query_heads, size_t kv_heads,
    size_t max_seq, size_t dim, size_t table_stride, bool share_kv, float epsilon);
int metax_decode_write_kv(void *stream, MetaxFloat dtype, const void *k, const void *v, void *key_cache,
                          void *value_cache, const int32_t *past, size_t heads, size_t max_seq, size_t dim);
size_t metax_decode_workspace(MetaxFloat dtype, size_t heads, size_t groups, size_t max_seq,
                              size_t dim, size_t window);
int metax_decode_attention(void *stream, MetaxFloat dtype, const void *query, const void *key_cache,
                           const void *value_cache, const int32_t *total, void *output, float *scratch,
                           size_t heads, size_t groups, size_t max_seq, size_t dim, size_t window);

} // namespace infinilm::models::gemma4_unified
