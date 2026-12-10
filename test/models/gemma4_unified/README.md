# Gemma 4 Unified validation

Use the local BF16 checkpoint `google/gemma-4-12B-it` at revision
`43c9d014b231474fa7212dbb48a762566c2b255d`. The SHA-256 of
`model.safetensors` is
`5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`.
The Python validation scripts accept a local checkpoint directory. Preflight
validates the remapped names and tensor shapes before loading any weight.

## MetaX build

Build the pinned InfiniRT, InfiniOps and InfiniCCL revisions into one prefix as
described in `third_party/InfiniCore/README.md`. The C500 validation used MACA
3.3.0.15, PyTorch 2.8.0+metax3.3.0.2 and the following InfiniOps options.

```text
-DWITH_CPU=ON -DWITH_METAX=ON -DWITH_TORCH=ON -DWITH_LINKED=ON
-DINFINI_OPS_OPS=<repository>/test/models/gemma4_unified/infiniops_metax.json
```

Set `MACA_PATH` to the SDK directory when building InfiniLM. Xmake uses
`$MACA_PATH/mxgpu_llvm/bin/mxcc` for the model's GEGLU, residual scaling,
masked softmax, decode attention, softcap, and casts. The BF16 patch linear
uses the MACA BLASLt bias epilogue.
Use the same C++ ABI as the installed PyTorch and provider stack.

```sh
export MACA_PATH=/opt/maca
export INFINI_ROOT=/path/to/installed/infini-stack
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$MACA_PATH/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$PWD/python:$PYTHONPATH"
xmake f -m release --cxx11-abi=1
xmake build _infinilm
xmake install _infinilm
xmake install infinilm_runtime
xmake build test_gemma4_unified_attention
xmake run test_gemma4_unified_attention metax
```

## Ascend build

Build the pinned InfiniRT and InfiniOps with `-DWITH_ASCEND=ON`, using the same
installation prefix and a BF16-capable Ascend device. Build InfiniCCL into that
prefix with `-DWITH_ASCEND=ON -DWITH_HCCL=ON` (or CPU backend for single-rank).
Use `-DINFINI_OPS_OPS=<repository>/test/models/gemma4_unified/infiniops_ascend.json`
and `-DBUILD_ASCEND_CUSTOM=OFF -DWITH_TORCH=OFF -DWITH_LINKED=OFF` for a pure
native CANN + ATB + ACLNN stack that includes `TransMatmulWeightNz`,
`MatmulWeightNz`, `FusedAddRmsNorm`, and the static attention operators. Point
`ASCEND_HOME_PATH` at the same CANN toolkit used for InfiniOps so Xmake picks
up device providers for GELU, tanh, RoPE, and vision LayerNorm.
[GELU](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnGeluV2.md),
[tanh](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-math/aclnnTanh%26aclnnInplaceTanh.md),
[vision LayerNorm](https://raw.githubusercontent.com/Ascend/op-plugin/master/op_plugin/ops/opapi/LayerNormKernelNpuOpApi.cpp).

```sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source "$ASCEND_HOME_PATH/../set_env.sh"
export INFINI_ROOT=/path/to/installed/infini-stack
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH"
export PYTHONPATH="$PWD/python:$PYTHONPATH"
xmake f -m release --cxx11-abi=1
xmake build _infinilm
xmake install _infinilm
xmake install infinilm_runtime
xmake build test_gemma4_unified_attention
xmake run test_gemma4_unified_attention ascend
python test/models/gemma4_unified/benchmark.py "$CKPT" ascend.json \
  --device ascend --pre-transpose
```

`--pre-transpose` packs eligible projection weights into Fractal NZ through
`TransMatmulWeightNz`. Forward uses `MatmulWeightNz`, `FusedAddRmsNorm`, and
static attention that passes strided KV views directly to GEMM when supported.
RoPE gathers from device tables expanded once at model construction.
Ascend uses the host sequence lengths to select the views while all tensor
computation stays on device. The device-length decode graph is available on MetaX.

## Reference comparison

The examples use Transformers 5.15.0 with eager attention on the same MetaX
device. The vendor PyTorch build exposes the device as `cuda`. Run the
reference and native commands in separate processes when using a 32 GB card.

```sh
export CKPT=/path/to/43c9d014b231474fa7212dbb48a762566c2b255d
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TEST=test/models/gemma4_unified
python "$TEST/reference_text.py" "$CKPT" reference-text.json --batch-size 1
python "$TEST/compare_text.py" "$CKPT" reference-text.json comparison-text.json
python "$TEST/compare_modalities.py" "$CKPT" reference-modalities.json --device cuda
python "$TEST/compare_modalities.py" "$CKPT" comparison-modalities.json \
  --reference reference-modalities.json --device metax
```

The native comparison reports the exact token IDs for each prompt and exits
nonzero on a divergence. The two media fixtures use a deterministic diagram and
waveform processed by the checkpoint's Transformers processor. Host preparation
locates prompt placeholders and identifies valid rows. The vision path keeps
the processor's padded row count through the first projection to preserve its
GEMM shape. The worker casts and projects media on the device.

## Divergence debugger

Pass a comparison result to select the first failing prompt and its first
differing token. Both engines consume the same prefix at every measured step.

```sh
python "$TEST/debug_divergence.py" "$CKPT" divergence \
  --comparison comparison-text.json --ref-device cuda --native-device metax
```

The default runs the two engines in successive subprocesses so weights fit on a
single 32 GB card. Use `--mode ref`, `--mode native`, and `--mode compare` with
the same arguments to run the stages yourself. Use a fresh output directory
for each pair of runs. Without a comparison file, `--prompt-index` selects a
zero-based prompt from the fixed suite and `--new-tokens` sets the search
length. `--step` selects a specific token, with zero denoting the prefill
prediction. `--pre-transpose` applies to InfiniLM.

The debugger sets `INFINILM_GEMMA4_DEBUG_DUMP_DIR` before creating the native
engine. Each `step_<n>_<tensor>.bin` holds the last token row as raw float32, and
`run.json` records the shared history and greedy predictions. The report
includes embedding, decoder layer, and final norm differences, plus the top
five token IDs and values before and after softcap. The first tensor exceeding
`--atol` is highlighted. A tensor dump requires eager execution and adds
device synchronization.

## Performance and device trace

```sh
python "$TEST/benchmark.py" "$CKPT" benchmark.json
INFINILM_REQUIRE_DEVICE_GRAPH=1 python "$TEST/benchmark.py" "$CKPT" c550-graph.json \
  --pre-transpose --enable-graph
INFINI_OPS_TRACE_CALLS_DETAILED=1 mcTracer --odname gemma4-device-trace \
  python "$TEST/benchmark.py" "$CKPT" trace-benchmark.json \
  --new-tokens 2 --warmup 0 --repeats 1 > device-operators.log 2>&1
```

The benchmark uses a single request, one warmup and three timed runs per
modality. It reports median end-to-end output tokens/s, with separate prefill
and decode times in the console output. It uses development fixtures and 32
new tokens. The following command checks the contest's 2048-input, 128-output
text shape with local prompts.

```sh
python "$TEST/benchmark.py" "$CKPT" text-shape.json \
  --text-input-tokens 2048 --new-tokens 128
```

Official scoring requires the organizer's fixed inputs and a C550.

The detailed operator trace shows device ownership for each operand.
The MACA trace includes the model's device casts, BF16 logit softcap and
patch linear.
Both flags are opt-in and recorded in the output JSON. The default runs
eager execution. The benchmark uses a single-request static KV cache.

## OpenAI server and official evaluation package

The organizer's `gemma4_eval_package` drives the model only through the
OpenAI-compatible server. `Gemma4UnifiedProcessor` turns `image_url` and
`audio_url` content parts (local absolute paths or `data:` URLs) into the
checkpoint processor's inputs on the host. It decodes WAV natively and other
formats such as MP3 through `soundfile`, `torchaudio`, `av`, `librosa` or the
`ffmpeg` executable, in that order. Stereo is averaged to mono, and every clip
is resampled from its native rate (24 kHz WAV, 44.1 kHz MP3) to the feature
extractor's 16 kHz. Only the prefill forward receives media tensors. Decode
inputs contain no media fields, so the MetaX device decode graph stays
eligible.

Use the static KV cache: do not pass `--enable-paged-attn`, which the
processor rejects. Disable prefix caching so repeated benchmark prompts each
run a full prefill. Media prompts never reuse a cached prefix either way.

```sh
export CKPT=/path/to/43c9d014b231474fa7212dbb48a762566c2b255d
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export INFINILM_REQUIRE_DEVICE_GRAPH=1
python -m infinilm.server.inference_server \
  --model "$CKPT" --device metax --dtype bfloat16 \
  --enable-graph --disable-prefix-caching --max-cache-len 4096 \
  --max-batch-size 1 --top-k 1 --host 127.0.0.1 --port 8000
```

Wait for `GET http://127.0.0.1:8000/health` to return `{"status": "healthy"}`. Then run the
package from its own directory. It needs `openai` and `transformers`. The
server ignores the `--model` name, which only labels the results. The
benchmark loads the tokenizer from `--tokenizer`.

```sh
cd /path/to/gemma4_eval_package
API=http://127.0.0.1:8000/v1
MODEL=google/gemma-4-12B-it
python scripts/verify_assets.py --manifest assets/media_manifest.json
python scripts/run_text_correctness.py --api-url "$API" --model "$MODEL" \
  --prompts assets/text_prompts.json --output results/text_correctness.json
python scripts/run_image_inference.py --api-url "$API" --model "$MODEL" \
  --manifest assets/media_manifest.json --output results/image_inference.json
python scripts/run_audio_inference.py --api-url "$API" --model "$MODEL" \
  --manifest assets/media_manifest.json --output results/audio_inference.json
for modality in text image audio; do
  python scripts/run_benchmark.py --api-url "$API" --model "$MODEL" \
    --tokenizer "$CKPT" --manifest assets/media_manifest.json \
    --config assets/benchmark_config.json \
    --output-dir "results/benchmark-$modality" --modality "$modality"
done
```

The offline unit tests cover the processor, chat-template normalization,
placeholder indexing, prefill packing, media-free decode inputs and audio
resampling. Set `GEMMA4_EVAL_PACKAGE` to the package zip to also decode its two
audio clips in place.

```sh
GEMMA4_EVAL_PACKAGE=/path/to/gemma4_eval_package.zip PYTHONPATH=python \
  python -m unittest discover -s test/models/gemma4_unified -p 'test_*.py' -v
```

## Validation status

### MetaX C550 (50% sGPU, 32,000 MiB quota, MACA 3.10.2.6, `INFINILM_REQUIRE_DEVICE_GRAPH=1 --enable-graph`)

- Environment: kernel mode driver 3.100.1, PyTorch 2.10.0+metax3.10.2.6, Transformers 5.24.1, Python 3.12.11, `--cxx11-abi=1`; loaded server used 24,738 / 32,000 MiB.
- Official `gemma4_eval_package` through the OpenAI server with strict device graph replay: asset SHA-256 **5/5 OK**; text correctness **20/20 PASS**; image inference **3/3 PASS**; audio inference **2/2 PASS**.
- Reference parity (Transformers 5.24.1 BF16 eager on C550): image + text **16/16** and audio + text **16/16** exact tokens. The fixed text greedy suite is **19/20** exact; prompt 11 has a tied post-softcap BF16 logit (13.9375 vs 13.9375) after a 1-ULP MACA GEMM rounding difference. Official text correctness is **20/20 PASS**.
- Unit and legacy regression: `test_gemma4_unified_attention metax` PASS (including BF16 rounding, 33 vision ranges, fused `fused_post_norm_3840`, fused decode QKV+RoPE+KV-write, 16-split decode attention, and device-length graph replay across 17/2049/4095/4096/4097 keys); Qwen3-8B **8/8** exact tokens.
- Zero operator-level CPU fallback: `INFINI_OPS_TRACE_CALLS_DETAILED=1` recorded **6,985 MetaX device calls, 0 CPU calls**.
- Official end-to-end throughput (128 output tokens; median of 3 runs after 1 warmup): text 2048→128 **46.54 tok/s** (2.750 s), `pikachu.jpg` image **45.90 tok/s** (2.788 s), `bajie.wav` audio **49.25 tok/s** (2.599 s).
- Local 2048→128 text shape: eager **41.36 tok/s** (3,094.8 ms); graph + v7 `fused_post_norm_3840` **46.53 tok/s** (2,751.1 ms; prefill TTFT 339.23 ms / 6,040 tok/s; decode average ITL 18.99 ms / 52.67 tok/s). This local prompt is padded to the target length and is separate from the official package input.
- Measured pure BF16 GEMV roofline on this sGPU: **15.53 ms** (22.40 GB at 1,442 GB/s); profiler decode GEMV **15.51 ms/step**, with decode at **81.8%** of the pure GEMV roofline.

### MetaX C500 (32 GB, MACA 3.3.0.15, `INFINILM_REQUIRE_DEVICE_GRAPH=1 --enable-graph`)

- Checkpoint loading: strict safetensors load and remap (677 tensors, zero missing/unexpected keys).
- Unit and legacy regression tests: `test_gemma4_unified_attention metax` PASS (including BF16 rounding, 33 vision ranges, fused decode QKV+RoPE+KV-write, 16-split decode attention, and graph replay across 17/2049/4095/4096/4097 keys); `test_config.py`, `test_checkpoint.py`, `test_text_infer.py`, `test_image_infer.py`, `test_audio_infer.py`, `test_multimodal.py` PASS; legacy Qwen3 regression PASS (6/6 tokens).
- Reference parity (Transformers 5.15.0 BF16 eager on the same device):
  - Fixed 20-prompt text greedy suite: **20/20 PASS**.
  - Image + text greedy fixture: **PASS (16/16)**.
  - Audio + text greedy fixture: **PASS (16/16)**.
- Zero operator-level CPU fallback: `INFINI_OPS_TRACE_CALLS_DETAILED=1` recorded 4,816 device operator calls with **0 CPU calls**.
- End-to-end throughput (median of 3 runs after 1 warmup):
  - Official 2048-input / 128-output text shape: **38.26 tok/s** (2.88x vs 13.27 tok/s eager baseline; prefill TTFT 435.28 ms, decode avg ITL 22.91 ms / 43.65 tok/s).
  - Three-modality dev fixtures (32 new tokens): text **42.92 tok/s**, image **39.46 tok/s**, audio **42.23 tok/s**.

### Ascend 910B2 (64 GB, CANN 9.0.0, PyTorch 2.10.0 + `torch_npu`)

- Unit tests: `test_gemma4_unified_attention ascend` PASS; Python checkpoint & multimodal test suite 9/9 PASS.
- Reference parity (Transformers BF16 eager on `--device npu`):
  - Fixed 20-prompt text greedy suite: **20/20 PASS**.
  - Image + text greedy fixture: **PASS (16/16)**.
  - Audio + text greedy fixture: **PASS (16/16)**.
- Zero operator-level CPU fallback: `INFINI_OPS_TRACE_CALLS_DETAILED=1` recorded 37,732 device operator calls (including `TransMatmulWeightNz` / `MatmulWeightNz` Fractal NZ and ACLNN providers) with **0 CPU calls**.
- End-to-end throughput (`--device ascend --pre-transpose`, Fractal NZ):
  - Official 2048-input / 128-output text shape: **16.90 tok/s** (TTFT 502 ms).
  - Three-modality dev fixtures (32 new tokens): text **18.17 tok/s**, image **17.59 tok/s**, audio **17.92 tok/s**.

### NVIDIA GeForce RTX 5090 (32 GB, CUDA 12.8 / `sm_120`, `--device nvidia`)

- Environment: NVIDIA driver 610.43.02, CUDA 12.8.61, PyTorch 2.6.0a0+nv25.01, Transformers 5.15.0, Python 3.12.3, `--cxx11-abi=1`; loaded server used 25,168 / 32,607 MiB.
- Official `gemma4_eval_package` through the OpenAI server (`--device nvidia --dtype bfloat16 --disable-prefix-caching --max-cache-len 4096`): text correctness **20/20 PASS**; image inference **3/3 PASS**; audio inference **2/2 PASS**.
- Reference parity (Transformers 5.15.0 BF16 eager on RTX 5090): image + text **16/16** and audio + text **16/16** exact tokens; fixed 20-prompt text greedy suite **19/20** exact (the same prompt 11 BF16 tie as on C550; official text correctness is **20/20 PASS**).
- Unit tests: `test_gemma4_unified_attention nvidia` PASS; Python test suite 40/41 PASS with `GEMMA4_UNIFIED_TEXT_REFERENCE` (41/41 PASS in standard checkpoint mode, including real MP3 44.1 kHz stereo and official audio assets).
- Zero operator-level CPU fallback: `INFINI_OPS_TRACE_CALLS_DETAILED=1` recorded **8,987 NVIDIA device calls, 0 CPU calls**.
