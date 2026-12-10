"""Compare InfiniLM greedy token IDs against recorded Transformers output."""

import argparse
import json
from pathlib import Path

from infinilm import _core
from infinilm.cache import StaticKVCacheConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="metax")
    parser.add_argument("--pre-transpose", action="store_true")
    parser.add_argument("--enable-graph", action="store_true")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text())
    if reference["checkpoint"] != args.checkpoint.name or len(reference["cases"]) < 20:
        parser.error("the reference must contain at least 20 cases for this checkpoint")
    max_new_tokens = reference["max_new_tokens"]
    max_cache_len = (
        max(len(case["input_ids"]) for case in reference["cases"]) + max_new_tokens
    )
    engine = InferEngine(
        str(args.checkpoint),
        device=_core.device(args.device),
        attention_backend="static-attn",
        pre_transpose=args.pre_transpose,
        enable_graph_compiling=args.enable_graph,
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=max_cache_len),
    )
    load_model_state_dict_by_file(engine, str(args.checkpoint), engine.dtype)
    generation = GenerationConfig(max_new_tokens=max_new_tokens, top_k=1, top_p=1.0)

    cases = []
    for case in reference["cases"]:
        input_ids = _core.from_list([case["input_ids"]], dtype=_core.int64)
        output = engine.generate(input_ids, generation)
        actual = [int(token.to_numpy().item()) for token in output]
        expected = case["generated_ids"]
        match = actual == expected
        cases.append({**case, "infinilm_ids": actual, "match": match})
        print(f"{'PASS' if match else 'FAIL'} {case['prompt']}", flush=True)

    matches = sum(case["match"] for case in cases)
    result = {
        "checkpoint": reference["checkpoint"],
        "transformers": reference["transformers"],
        "reference_batch_size": reference.get("batch_size"),
        "device": args.device,
        "pre_transpose": args.pre_transpose,
        "enable_graph": args.enable_graph,
        "exact_matches": matches,
        "total": len(cases),
        "cases": cases,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{matches}/{len(cases)} exact greedy sequences", flush=True)
    return 0 if matches == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
