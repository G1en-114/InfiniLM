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


def cases(checkpoint):
    config = json.loads((checkpoint / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPTS[0]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    yield (
        "text",
        pack_gemma4_unified_inputs(
            tokenizer(prompt, add_special_tokens=False, return_tensors="pt"), config
        ),
    )
    for name, processed in make_inputs(checkpoint):
        yield name, pack_gemma4_unified_inputs(processed, config)


def device_memory(device):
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
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.new_tokens <= 0 or args.warmup < 0 or args.repeats <= 0:
        parser.error("token and repeat counts must be positive and warmup nonnegative")

    examples = list(cases(args.checkpoint))
    max_prompt = max(data["input_ids"].shape[1] for _, data in examples)
    device = _core.device(args.device)
    before_load = device_memory(device)
    engine = InferEngine(
        str(args.checkpoint),
        device=device,
        attention_backend="static-attn",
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
                "new_tokens": args.new_tokens,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "device_memory_before_load": before_load,
                "device_memory_after_load": after_load,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
