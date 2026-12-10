# Gemma 4 Unified — 接口对齐说明（对应赛题 13.6）

参照：`transformers.models.gemma4_unified.modeling_gemma4_unified`
（本文写作时安装的 Transformers 版本，与 `reference_text.py`/`compare_modalities.py` 用的参考实现一致）。

本文件逐个新增接口说明和官方实现的对应关系；因为 encoder-free 结构本身要求去掉独立 tower，
有拆解/简化的地方都如实写明，不号称 1:1 complete parity。

## 1. Vision projection

`csrc/models/gemma4_unified/gemma4_unified_modalities.cpp` 的 `VisionEmbedder`
对应 `Gemma4UnifiedVisionEmbedder`（`modeling_gemma4_unified.py:820-879`）。

| 官方 (`Gemma4UnifiedVisionEmbedder`) | 本实现 (`VisionEmbedder`) | 说明 |
|---|---|---|
| `patch_ln1`（`nn.LayerNorm(patch_dim)`） | `patch_norm_`（`PatchLayerNorm`，同名 `patch_ln1`） | 1:1 |
| `patch_dense`（`nn.Linear(patch_dim, mm_embed_dim)`） | `project_patches_linear` 和 `patch_dense.weight/bias` | MetaX BF16 通过 BLASLt 在 FP32 中加 bias 再舍入。通用路径用 FP32 GEMM 和逐元素相加实现同一语义。 |
| `patch_ln2` | `dense_norm_`（同名 `patch_ln2`） | 1:1 |
| `pos_embedding`（shape `(mm_posemb_size, 2, mm_embed_dim)`） + 按 `image_position_ids` gather 后沿轴求和 | `pos_embedding_`（同 shape）+ `Embedding` 算子 gather 后 `x+y` | 1:1，坐标语义相同（`-1,-1` 表示 padding patch） |
| `pos_norm` | `position_norm_`（同名 `pos_norm`） | 1:1 |
| `self.multimodal_embedder = Gemma4UnifiedMultimodalEmbedder(...)` | `output_`（`multimodal_embedder`，类型 `MultimodalEmbedder`） | 1:1，见第 2 节 |

Pipeline 顺序完全一致：`patch_ln1 → patch_dense → patch_ln2 → +pos_embedding → pos_norm → multimodal_embedder`。

输入保留 Transformers processor 输出的 patch 总行数，含 padding。第一层
线性投影沿用该矩阵形状，之后仅对有效行计算位置编码并替换文本序列中的占位符。

## 2. 统一 multimodal 投影（vision 和 audio 共用）

`MultimodalEmbedder` 对应 `Gemma4UnifiedMultimodalEmbedder`（`modeling_gemma4_unified.py:885-919`）：

```
官方: embedding_pre_projection_norm (RMSNorm, with_scale=False) → embedding_projection (Linear, no bias)
本实现: norm_scale_ (常量 1.0，等价于 with_scale=False) + RmsNorm 算子 → projection_ (embedding_projection, Linear 无 bias)
```

1:1。官方这个类在 `Gemma4UnifiedModel.__init__` 里被**直接**用作 `self.embed_audio`
（没有单独的 audio tower/embedder 类），本实现的 `audio_`
（`csrc/models/gemma4_unified/gemma4_unified_for_conditional_generation.cpp:108-116`）同样直接构造一个
`MultimodalEmbedder` 作为 audio 路径——和官方的拆解方式完全对应，不是本实现自己简化出来的。

Audio 侧没有 vision 侧的 patch LN/Dense/位置编码步骤——这是官方架构本身的设计（raw waveform
frame 直接过 RMSNorm→Linear），不是本实现漏做。

## 3. Text attention

`csrc/models/gemma4_unified/gemma4_unified_text_attention.cpp` 的 `TextAttention`
对应 `Gemma4UnifiedTextAttention`（`modeling_gemma4_unified.py:330-442`）：

| 官方字段/行为 | 本实现 | 说明 |
|---|---|---|
| `q_proj`/`k_proj`/`v_proj` | 同名 `q_proj`/`k_proj`/`v_proj` | 1:1 |
| `q_norm`（RMSNorm, with_scale=True） | `query_norm_`（`q_norm`） | 1:1 |
| `k_norm`（RMSNorm, with_scale=True） | `key_norm_`（`k_norm`） | 1:1 |
| `v_norm`（RMSNorm, **with_scale=False**） | `value_norm_scale_` 填常量 1.0 + `RmsNorm` 算子 | 1:1（"无可学习 scale"用常量 1.0 实现，数值等价） |
| `use_alternative_attention`/`attention_k_eq_v`：非 sliding 层可选不建 `v_proj`，`value_states = key_states` | `config_.share_key_value_projection`：`qkv_` 为空时使用 `qk_` 且 `v_proj = k_proj`（见 `gemma4_unified_text_attention.cpp:229`） | 1:1，`gemma4_unified_config.cpp:26` 里 `share_projection = !sliding && attention_k_eq_v` 的解析条件也和官方一致（仅非 sliding 层生效） |
| p-RoPE（`rope_type="proportional"`，`partial_rotary_factor`，GPT-NeoX pairing） | `make_rope()` 用 `layers::RoPE::Algo::GPT_NEOX` + `ProportionalScale`（按 `rotary_fraction` 截断频率） | 1:1，`gemma4_unified_config.cpp:38-48` 解析 `rope_parameters.{layer_type}` 里的 `rope_type`/`partial_rotary_factor`/`factor` |
| sliding/full 两种 `layer_types`，各自独立 `sliding_window`/`rope_parameters` | `parse_attention()` 按 `layer_type` 分别解析，`sliding_window` 只在 sliding 层生效 | 1:1 |

### 明确没有实现、且主动拒绝而不是静默错算的部分

官方 `Gemma4UnifiedTextAttention` 还支持**跨层 KV 共享**（`kv_sharing_modes[layer_idx]`
为 `"reuse"`/`"store"` 时，某些层直接复用上一个非共享层的 K/V，不重新计算 `k_proj`/`v_proj`）。
本实现**没有实现这部分**，但不是漏做后静默按普通层处理——`gemma4_unified_config.cpp` 在解析
`text_config` 时显式检查：

```cpp
if (... || text.value("num_kv_shared_layers", 0) != 0 || ...) {
    throw std::invalid_argument("unsupported Gemma 4 Unified decoder configuration");
}
```

即：如果加载的 checkpoint 配置了跨层 KV 共享，模型会在加载阶段直接报错拒绝，而不是悄悄按不共享
处理产生错误结果。**本题目标 checkpoint `google/gemma-4-12B-it`（`43c9d014b...`）的
`num_kv_shared_layers` 为 0**，不触发这个限制，所以这个边界条件目前不影响已验收的 677 个张量
的严格加载和三模态正确性结果；但如果后续要支持配置了跨层 KV 共享的变体，这部分需要补实现。

同一个检查也拒绝了 `enable_moe_block`、`use_double_wide_mlp`、非默认 `hidden_activation`——这些都是
官方 `Gemma4UnifiedTextConfig` 支持但本题目标 checkpoint 不使用的可选特性，处理方式一致：加载时
显式拒绝，不是静默忽略。

## 4. Image/audio token 与 text token 的统一序列建模

官方 `Gemma4UnifiedModel.get_image_features`/`get_audio_features`
（`modeling_gemma4_unified.py:973-991, 1210-1228`）把 vision/audio 的 pooled 输出按
placeholder token 位置 scatter 回文本序列，之后整段序列统一过同一个 `language_model`
decoder（即 `Gemma4UnifiedTextModel`），没有模态专属的 decoder 分支。

本实现在 `gemma4_unified_for_conditional_generation.cpp` 里的做法一致：`vision_`/`audio_` 只负责把
原始 patch/waveform 投影成和 text embedding 同维度的向量，写入输入序列里 placeholder token 对应的位置
之后交给同一个 `TextModel`（48 层 decoder）统一处理，没有为任何模态单独分支过 decoder。

## 5. 赛题 13.6 节算子与接口完整对照表

以下 shape 中，`N` 为媒体有效行数，`P` 为含 padding 的图像 patch 总行数，`T` 为序列 token 数，`H=16` 为 query heads 数，`Hkv=8` 为 KV heads 数，`D` 为 head 维度（sliding 层 256，full 层 512），`V=262144` 为词表大小。默认运行 dtype 为 BF16（通用路径同时支持 FP16/FP32）。

| 模块 / 新增接口 | 参考框架与文件路径 | 参考类 / 函数名 | 输入参数与输出 shape / dtype | 语义对齐与差异说明 |
|---|---|---|---|---|
| `VisionEmbedder::forward` (`gemma4_unified_modalities.cpp`) | HuggingFace `transformers/models/gemma4_unified/modeling_gemma4_unified.py:820-879` | `Gemma4UnifiedVisionEmbedder.forward` | 输入：`patches [P, patch_dim]`（FP32/BF16）、`positions [N, 2]`（int64）；输出：`[N, 3840]`（模型 dtype） | 1:1 复现 `patch_ln1 → patch_dense → patch_ln2 → +pos_embedding → pos_norm → multimodal_embedder`；MetaX BF16 `patch_dense` 用 BLASLt FP32 bias epilogue 与参考舍入对齐；先以含 padding 的 `[P, patch_dim]` 做首层投影以保持 GEMM 形状，再截断前 `N` 个有效行。 |
| `MultimodalEmbedder::forward` (`gemma4_unified_modalities.cpp`) | 同上 `:885-919` | `Gemma4UnifiedMultimodalEmbedder.forward`（亦直接用作 `embed_audio`） | 输入：`[N, width]`（视觉 `mm_embed_dim` 或音频 `640`）；输出：`[N, 3840]`（模型 dtype） | 1:1 复现无可学习 scale 的 RMSNorm（常量 1.0）+ 无 bias Linear；音频直接走该轻量线性投影，无独立 audio encoder tower。 |
| `TextRotary::apply` (`gemma4_unified_text_attention.cpp`) | 同上 `Gemma4UnifiedTextRotaryEmbedding` | `apply_rotary_pos_emb`（`rope_type="proportional"`） | 输入：`q [T, H, D]`、`k [T, Hkv, D]`、`positions [T]`（int64）；输出：同 shape/dtype 的旋转后 `(q, k)` | 1:1 复现 GPT-NeoX 配对的 p-RoPE，按各层 `partial_rotary_factor` 和 `factor` 构造 cos/sin 表（未旋转维度频率为 0）。 |
| `TextAttention::forward` / `forward_decode` (`gemma4_unified_text_attention.cpp`, `gemma4_unified_attention.cpp`) | 同上 `:330-442` | `Gemma4UnifiedTextAttention.forward` | 输入：`hidden [T, 3840]`、`positions [T]`、静态 KV cache `[2, 1, Hkv, max_seq, D]`、`vision_ranges`；输出：`[T, 3840]`（模型 dtype） | 1:1 对齐 40 层 sliding（window=1024）/ 8 层 full hybrid attention、`q_norm`/`k_norm`/`v_norm`（无 scale）、full 层 `attention_k_eq_v` 共享投影及窗口内视觉双向 mask；跨层 KV 共享（`num_kv_shared_layers != 0`）加载时显式拒绝。 |
| `decode_qkv_norm_rope_write_kv` & `decode_attention` (`gemma4_unified_device_ops.cpp`, `gemma4_unified_metax.maca`) | 同上注意力与静态 KV 更新语义 | `Gemma4UnifiedTextAttention.forward`（单步 decode 等价融合） | 输入：`packed [1, (H+Hkv/2Hkv)*D]`、norm 权重、cos/sin、设备侧 `past`/`total`（int32）、KV cache；输出：`[1, H*D]`（BF16） | 设备侧融合实现（无新外部语义），保持与参考实现的 FP32 规约顺序和 BF16 舍入一致，支持 MetaX Graph 捕获与回放，非 MetaX/不支持形状自动走通用设备路径（零 CPU fallback）。 |
| `softcap_logits` (`gemma4_unified_device_ops.cpp`, `gemma4_unified_metax.maca`) | 同上 `Gemma4UnifiedForConditionalGeneration.forward` | `final_logit_softcapping` | 输入：`logits [T, V]`、`cap=30.0`（float）；输出：`[T, V]`（模型 dtype） | 1:1 对齐 `cap * tanh(logits / cap)`，全程设备侧执行。 |
| `Gemma4UnifiedProcessor` & `pack_gemma4_unified_inputs` (`python/infinilm/processors/gemma4_unified_processor.py`) | HuggingFace `AutoProcessor` (`Gemma4UnifiedProcessor`) + OpenAI Chat API | `apply_chat_template` / `__call__` / `build_model_inputs` | 输入：OpenAI messages（text/`image_url`/`audio_url`/`input_audio`）、原始图片与音频波形（按需 host 侧重采样至 16 kHz）；输出：prefill 含媒体打包张量，decode 为纯静态 cache 输入 | 遵循赛题 13.5 边界：媒体解码、重采样与 processor 预处理在 host 侧完成，所有 learned projection 与 decoder 计算全程驻留加速卡；decode 阶段不携带媒体字段以命中设备图回放。 |

## 6. 小结

| 组件 | 对齐程度 |
|---|---|
| Vision patch 投影 pipeline | 1:1（含位置编码、LN 顺序、FP32 bias epilogue 数值行为） |
| Audio/Vision 共用的 multimodal 投影 | 1:1 |
| Text attention 的 q/k/v 投影、q/k/v norm、k_eq_v 共享、p-RoPE | 1:1 |
| Text attention 的跨层 KV 共享（`kv_sharing_modes`） | **未实现**，加载阶段显式拒绝触发配置，不影响当前目标 checkpoint |
| 统一序列建模（无模态专属 decoder 分支） | 1:1 |
| Host 侧 OpenAI 多模态 processor 与音频重采样 | 1:1 对齐官方 `AutoProcessor` 与 `gemma4_eval_package` 接口 |
