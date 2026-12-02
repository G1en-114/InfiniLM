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
`$MACA_PATH/mxgpu_llvm/bin/mxcc` for the model's device softcap and casts.
The BF16 patch linear uses the MACA BLASLt bias epilogue.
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

## Performance and device trace

```sh
python "$TEST/benchmark.py" "$CKPT" benchmark.json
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
This eager baseline uses single-request static KV caches on one device.

## C500 validation status

The official checkpoint loaded on a MetaX C500 with a 32 GB allocation.
The fixed local suite used Transformers 5.15.0 in BF16 with eager attention and
one request per run. The image and audio fixtures each matched all 16 generated
tokens.
Nineteen of 20 text prompts matched their complete greedy sequences.
The remaining text sequence first diverged at generated token 14, where the
two leading reference logits were both 14.875. Exact-match acceptance remains
open for the text suite and for the full suite on C550.
