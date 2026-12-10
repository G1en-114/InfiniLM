"""Measure single-request Gemma 4 Unified generation on three input modalities."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from compare_modalities import make_inputs
from infinilm import _core
from infinilm.cache import StaticKVCacheConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors.gemma4_unified_processor import pack_gemma4_unified_inputs
from reference_text import PROMPTS
from transformers import AutoTokenizer


def _text_only_case(checkpoint, config, tokenizer, input_tokens=None):
    """Build the text-only case. With ``input_tokens`` set, pad the templated
    prompt out to exactly that many input tokens by tiling the fixed prompt
    set from ``reference_text``, for official-shape (e.g. 2048-token) timing.
    This is a stand-in for the organizer-published fixed input: the content is
    real text (not filler/pad tokens), but it is not the literal official
    input, which has not been published for development use.
    """
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPTS[0]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if input_tokens is None:
        return tokenizer(prompt, add_special_tokens=False, return_tensors="pt")

    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    filler = tokenizer(" ".join(PROMPTS), add_special_tokens=False)["input_ids"]
    while len(ids) < input_tokens:
        ids = ids + filler
    ids = ids[:input_tokens]
    import torch as _torch

    return {
        "input_ids": _torch.tensor([ids], dtype=_torch.long),
        "attention_mask": _torch.ones((1, len(ids)), dtype=_torch.long),
    }


def cases(checkpoint, text_input_tokens=None, modalities=True):
    config = json.loads((checkpoint / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    yield (
        "text",
        pack_gemma4_unified_inputs(
            _text_only_case(checkpoint, config, tokenizer, text_input_tokens), config
        ),
    )
    if modalities:
        for name, processed in make_inputs(checkpoint):
            yield name, pack_gemma4_unified_inputs(processed, config)


def device_memory(device):
    if device.type == "ascend":
        try:
            import torch_npu
        except ImportError:
            return None
        if not torch_npu.npu.is_available():
            return None
        free, total = torch_npu.npu.mem_get_info(device.index)
        return {"free_bytes": free, "total_bytes": total}
    if device.type not in {"metax", "cuda"} or not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(device.index)
    return {"free_bytes": free, "total_bytes": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="metax")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--pre-transpose", action="store_true")
    parser.add_argument("--enable-graph", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--text-input-tokens",
        type=int,
        default=None,
        help="Pad the text-only case to exactly this many input tokens "
        "(e.g. 2048, to approximate the official fixed-shape text workload). "
        "Also skips the image/audio dev fixtures when set, since the "
        "official fixed media inputs for those scenarios are not available "
        "for development use.",
    )
    args = parser.parse_args()
    if args.new_tokens <= 0 or args.warmup < 0 or args.repeats <= 0:
        parser.error("token and repeat counts must be positive and warmup nonnegative")
    if args.text_input_tokens is not None and args.text_input_tokens <= 0:
        parser.error("--text-input-tokens must be positive")

    examples = list(
        cases(
            args.checkpoint,
            text_input_tokens=args.text_input_tokens,
            modalities=args.text_input_tokens is None,
        )
    )
    max_prompt = max(data["input_ids"].shape[1] for _, data in examples)
    device = _core.device(args.device)
    before_load = device_memory(device)
    engine = InferEngine(
        str(args.checkpoint),
        device=device,
        attention_backend="static-attn",
        pre_transpose=args.pre_transpose,
        enable_graph_compiling=args.enable_graph,
        cache_config=StaticKVCacheConfig(max_cache_len=max_prompt + args.new_tokens),
    )
    load_model_state_dict_by_file(engine, str(args.checkpoint), engine.dtype)
    after_load = device_memory(device)
    generation = GenerationConfig(
        max_new_tokens=args.new_tokens, stop_on_eos=False, top_k=1, top_p=1.0
    )

    results = {}
    for name, data in examples:
        print(f"Benchmarking {name}", flush=True)
        for _ in range(args.warmup):
            engine.generate(generation_config=generation, **data)
        elapsed = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            tokens = engine.generate(
                generation_config=generation, _measure_and_log_time=True, **data
            )
            elapsed.append(time.perf_counter() - start)
            if len(tokens) != args.new_tokens:
                raise RuntimeError(
                    "generation did not produce the requested token count"
                )
        results[name] = {
            "prompt_tokens": data["input_ids"].shape[1],
            "latency_seconds": elapsed,
            "median_output_tokens_per_second": args.new_tokens
            / statistics.median(elapsed),
            "device_memory": device_memory(device),
        }

    args.output.write_text(
        json.dumps(
            {
                "checkpoint": args.checkpoint.name,
                "device": args.device,
                "batch_size": 1,
                "pre_transpose": args.pre_transpose,
                "enable_graph": args.enable_graph,
                "new_tokens": args.new_tokens,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "device_memory_before_load": before_load,
                "device_memory_after_load": after_load,
                "text_input_tokens_requested": args.text_input_tokens,
                "note": (
                    "text_input_tokens_requested pads the text case to that "
                    "exact input length by tiling real prompt text, to "
                    "approximate the official fixed-shape workload; it is "
                    "NOT the literal organizer-published fixed input, which "
                    "has not been released for development use."
                    if args.text_input_tokens is not None
                    else "development fixture, not the official fixed workload"
                ),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
