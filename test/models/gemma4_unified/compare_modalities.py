"""Compare image/text and audio/text greedy output on local synthetic media."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from reference_text import load_reference_model
from transformers import AutoProcessor
from transformers import __version__ as transformers_version


def make_inputs(checkpoint):
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[:, :48, 0] = 255
    image[:, 48:, 2] = 255
    audio = 0.25 * np.sin(
        np.arange(16000, dtype=np.float32) * (2 * np.pi * 440 / 16000)
    )
    cases = [
        (
            "image",
            "What colors appear on the left and right?",
            {"images": Image.fromarray(image)},
        ),
        (
            "audio",
            "Describe the sound briefly.",
            {"audio": audio, "sampling_rate": 16000},
        ),
    ]
    for modality, prompt, media in cases:
        text = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": modality}, {"type": "text", "text": prompt}],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        yield modality, processor(text=text, return_tensors="pt", **media)


def record_reference(args):
    import torch

    model = load_reference_model(args.checkpoint, args.device)
    cases = {}
    for modality, inputs in make_inputs(args.checkpoint):
        inputs = inputs.to(args.device)
        with torch.inference_mode():
            prediction = model.generate(
                **inputs, do_sample=False, max_new_tokens=args.new_tokens
            )
        cases[modality] = {
            "input_ids": inputs.input_ids[0].tolist(),
            "generated_ids": prediction[0, inputs.input_ids.shape[-1] :].tolist(),
        }
        print(modality, cases[modality]["generated_ids"], flush=True)
    return {
        "checkpoint": args.checkpoint.name,
        "transformers": transformers_version,
        "torch": torch.__version__,
        "reference_device": args.device,
        "max_new_tokens": args.new_tokens,
        "cases": cases,
    }


def compare_native(args):
    from infinilm import _core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors.gemma4_unified_processor import pack_gemma4_unified_inputs

    reference = json.loads(args.reference.read_text())
    revision = reference.get("checkpoint")
    if revision is not None and revision != args.checkpoint.name:
        raise ValueError("the media reference was recorded for a different checkpoint")
    reference["infinilm_device"] = args.device
    max_new_tokens = reference["max_new_tokens"]
    config = json.loads((args.checkpoint / "config.json").read_text())
    max_cache_len = max(len(case["input_ids"]) for case in reference["cases"].values())
    engine = InferEngine(
        str(args.checkpoint),
        device=_core.device(args.device),
        attention_backend="static-attn",
        cache_config=StaticKVCacheConfig(
            max_batch_size=1, max_cache_len=max_cache_len + max_new_tokens
        ),
    )
    load_model_state_dict_by_file(engine, str(args.checkpoint), engine.dtype)
    generation = GenerationConfig(max_new_tokens=max_new_tokens, top_k=1, top_p=1.0)

    for modality, inputs in make_inputs(args.checkpoint):
        case = reference["cases"][modality]
        if inputs.input_ids[0].tolist() != case["input_ids"]:
            raise RuntimeError(f"{modality} processor gave different prompt tokens")
        native = pack_gemma4_unified_inputs(inputs, config)
        output = engine.generate(generation_config=generation, **native)
        case["infinilm_ids"] = [int(token.to_numpy().item()) for token in output]
        case["match"] = case["infinilm_ids"] == case["generated_ids"]
        print(
            modality,
            "PASS" if case["match"] else "FAIL",
            case["infinilm_ids"],
            flush=True,
        )
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--new-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.new_tokens <= 0:
        parser.error("--new-tokens must be positive")
    result = compare_native(args) if args.reference else record_reference(args)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.reference and not all(case["match"] for case in result["cases"].values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
