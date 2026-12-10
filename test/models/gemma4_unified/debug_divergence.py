"""Compare last-token Gemma 4 Unified activations with an identical decode history."""

import argparse
import json
import os
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path


def first_difference(ref, native):
    return next(
        (i for i, (a, b) in enumerate(zip_longest(ref, native)) if a != b), None
    )


def select_case(args):
    index = args.prompt_index
    step = args.step
    recorded_prefix = []
    if args.comparison:
        comparison = json.loads(args.comparison.read_text())
        if comparison["checkpoint"] != args.checkpoint.name:
            raise ValueError("comparison uses a different checkpoint")
        cases = comparison["cases"]
        if index is None:
            index = next((i for i, case in enumerate(cases) if not case["match"]), None)
            if index is None:
                raise ValueError("comparison has no failing prompt")
        if not 0 <= index < len(cases):
            raise ValueError("prompt index is outside the comparison file")
        case = cases[index]
        prompt_ids = case["input_ids"]
        recorded_prefix = case["generated_ids"]
        if step is None:
            step = first_difference(recorded_prefix, case["infinilm_ids"])
    else:
        from reference_text import PROMPTS
        from transformers import AutoTokenizer

        index = 0 if index is None else index
        if not 0 <= index < len(PROMPTS):
            raise ValueError("prompt index is outside the fixed text suite")
        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint, local_files_only=True
        )
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPTS[index]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer(formatted, add_special_tokens=False)["input_ids"]
    return index, prompt_ids, recorded_prefix, step


def step_file(directory, step, name):
    return directory / f"step_{step}_{name}.bin"


def prepare_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    if (path / "run.json").exists() or any(path.glob("step_*.bin")):
        raise ValueError(f"{path} already has a dump. Use a new output directory.")
    return path


def reference_steps(args, directory, prompt, prefix, count):
    import torch
    from reference_text import load_reference_model

    model = load_reference_model(args.checkpoint, args.ref_device)
    language = model.model.language_model
    step = 0

    def save(name, activation):
        if isinstance(activation, (list, tuple)):
            activation = activation[0]
        activation[0, -1].detach().float().cpu().numpy().tofile(
            step_file(directory, step, name)
        )

    def hook(module, name):
        return module.register_forward_hook(lambda _m, _i, output: save(name, output))

    handles = [
        hook(language.embed_tokens, "embed"),
        *(hook(layer, f"layer_{i:02}") for i, layer in enumerate(language.layers)),
        hook(language.norm, "final_norm"),
        hook(model.lm_head, "logits_pre_softcap"),
    ]
    fed, predicted = [], []
    cache = None
    try:
        with torch.inference_mode():
            for step in range(count):
                tokens = prompt if step == 0 else [fed[-1]]
                length = len(prompt) + step
                output = model(
                    input_ids=torch.tensor([tokens], device=args.ref_device),
                    attention_mask=torch.ones(
                        (1, length), dtype=torch.long, device=args.ref_device
                    ),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = output.past_key_values
                save("logits_post_softcap", output.logits)
                token = output.logits[0, -1].argmax().item()
                predicted.append(token)
                fed.append(prefix[step] if step < len(prefix) else token)
    finally:
        for handle in handles:
            handle.remove()
    return fed, predicted


def native_steps(args, directory, prompt, prefix, count):
    from infinilm import _core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    os.environ["INFINILM_GEMMA4_DEBUG_DUMP_DIR"] = str(directory.resolve())
    engine = InferEngine(
        str(args.checkpoint),
        device=_core.device(args.native_device),
        attention_backend="static-attn",
        pre_transpose=args.pre_transpose,
        cache_config=StaticKVCacheConfig(max_cache_len=len(prompt) + count),
    )
    load_model_state_dict_by_file(engine, str(args.checkpoint), engine.dtype)

    def ids(data):
        return _core.from_list(data, dtype=_core.int64)

    def lengths(data):
        return _core.from_list(data, dtype=_core.int32)

    fed, predicted = [], []
    for step in range(count):
        tokens = prompt if step == 0 else [fed[-1]]
        total = len(prompt) + step
        past = total - len(tokens)
        output = engine(
            ids([tokens]),
            position_ids=ids([list(range(past, total))]),
            past_kv_lengths=lengths([past]),
            total_kv_lengths=lengths([total]),
            input_offsets=lengths([0, len(tokens)]),
            cu_seqlens=lengths([0, total]),
            top_k=1,
            top_p=1.0,
            temperature=1.0,
        )
        token = int(output.to_numpy().item())
        predicted.append(token)
        fed.append(prefix[step] if step < len(prefix) else token)
    return fed, predicted


def dump(args):
    index, prompt, prefix, step = select_case(args)
    count = step + 1 if step is not None else args.new_tokens
    directory = prepare_directory(args.output / args.mode)
    reference = args.output / "ref" / "run.json"
    if args.mode == "native" and reference.is_file():
        run = json.loads(reference.read_text())
        if run["prompt_ids"] != prompt or run["checkpoint"] != str(
            args.checkpoint.resolve()
        ):
            raise ValueError(
                "existing reference dump uses a different checkpoint or prompt"
            )
        prefix = run["fed_ids"]

    run_steps = reference_steps if args.mode == "ref" else native_steps
    fed, predicted = run_steps(args, directory, prompt, prefix, count)
    config = json.loads((args.checkpoint / "config.json").read_text())
    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "prompt_index": index,
        "prompt_ids": prompt,
        "fed_ids": fed,
        "predicted_ids": predicted,
        "target_step": step,
        "num_layers": config["text_config"]["num_hidden_layers"],
        "device": args.ref_device if args.mode == "ref" else args.native_device,
        "pre_transpose": args.pre_transpose if args.mode == "native" else False,
    }
    (directory / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


def compare(args):
    import numpy as np

    ref_dir, native_dir = args.output / "ref", args.output / "native"
    ref = json.loads((ref_dir / "run.json").read_text())
    native = json.loads((native_dir / "run.json").read_text())
    for field in ("checkpoint", "prompt_ids", "num_layers"):
        if ref[field] != native[field]:
            raise ValueError(f"reference and native dumps differ in {field}")
    if ref["checkpoint"] != str(args.checkpoint.resolve()):
        raise ValueError("dumps use a different checkpoint")
    count = min(len(ref["predicted_ids"]), len(native["predicted_ids"]))
    first = first_difference(
        ref["predicted_ids"][:count], native["predicted_ids"][:count]
    )
    step = args.step
    if step is None:
        step = ref["target_step"] if ref["target_step"] is not None else first
    if step is None:
        step = count - 1
    if not 0 <= step < count or ref["fed_ids"][:step] != native["fed_ids"][:step]:
        raise ValueError(
            "requested step requires two dumps with identical input histories"
        )

    print(f"Prompt {ref['prompt_index']}, step {step} (0 = prefill)")
    print(f"First differing greedy step in these runs: {first}")
    print(f"{'tensor':<22} {'max_abs_diff':>14} {'mean_abs_diff':>14} {'cos_sim':>13}")
    names = [
        "embed",
        *(f"layer_{i:02}" for i in range(ref["num_layers"])),
        "final_norm",
        "logits_pre_softcap",
        "logits_post_softcap",
    ]
    metrics, top5 = {}, {}
    for name in names:
        a = np.fromfile(step_file(ref_dir, step, name), dtype=np.float32).astype(
            np.float64
        )
        b = np.fromfile(step_file(native_dir, step, name), dtype=np.float32).astype(
            np.float64
        )
        if (
            not a.size
            or a.shape != b.shape
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError(f"{name} has invalid data or mismatched tensor widths")
        delta = np.abs(a - b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        cosine = float(np.dot(a, b) / norm) if norm else float(np.array_equal(a, b))
        metrics[name] = {
            "max_abs_diff": float(delta.max()),
            "mean_abs_diff": float(delta.mean()),
            "cos_sim": cosine,
        }
        print(f"{name:<22} {delta.max():14.7g} {delta.mean():14.7g} {cosine:13.9f}")
        if name.startswith("logits_"):
            top5[name] = {
                label: [
                    [int(i), float(logits[i])]
                    for i in np.argsort(-logits, kind="stable")[:5]
                ]
                for label, logits in (("ref", a), ("native", b))
            }
    first_drift = next(
        (
            name
            for name, metric in metrics.items()
            if metric["max_abs_diff"] > args.atol
        ),
        None,
    )
    print(f"First tensor with max_abs_diff > {args.atol}: {first_drift}")
    for name, tokens in top5.items():
        for label, pairs in tokens.items():
            print(f"{name} {label} top-5 [token ID, logit]: {pairs}")
    greedy = {
        "ref": ref["predicted_ids"][step],
        "native": native["predicted_ids"][step],
    }
    print(f"Greedy token IDs at step {step}: {greedy}")
    (args.output / "comparison.json").write_text(
        json.dumps(
            {
                "step": step,
                "first_greedy_difference": first,
                "first_tensor_exceeding_atol": first_drift,
                "atol": args.atol,
                "metrics": metrics,
                "top5": top5,
                "greedy_token_ids": greedy,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "output", type=Path, help="directory for ref/, native/ and comparison.json"
    )
    parser.add_argument(
        "--mode", choices=("all", "ref", "native", "compare"), default="all"
    )
    parser.add_argument(
        "--comparison", type=Path, help="comparison-text.json from compare_text.py"
    )
    parser.add_argument("--prompt-index", type=int, help="zero-based prompt index")
    parser.add_argument(
        "--step", type=int, help="zero-based generation step, with 0 for prefill"
    )
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--ref-device", default="cuda")
    parser.add_argument("--native-device", default="metax")
    parser.add_argument("--pre-transpose", action="store_true")
    parser.add_argument("--atol", type=float, default=0.0)
    args = parser.parse_args()
    if (
        args.new_tokens <= 0
        or (args.step is not None and args.step < 0)
        or args.atol < 0
    ):
        parser.error(
            "new-tokens must be positive, and step and atol must be nonnegative"
        )
    if args.mode == "all":
        for mode in ("ref", "native"):
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--mode", mode], check=True
            )
        compare(args)
    elif args.mode == "compare":
        compare(args)
    else:
        dump(args)


if __name__ == "__main__":
    main()
