"""Record greedy token IDs with the Hugging Face reference on a local checkpoint."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer

PROMPTS = [
    "What is the capital of France?",
    "Translate to English: 我们明天见。",
    "How many minutes are in two hours?",
    "Name the largest planet in the Solar System.",
    "补全古诗：床前明月光，",
    "Write one sentence explaining why leaves are often green.",
    "What is the result of 17 multiplied by 6?",
    "Give a synonym for the word 'quick'.",
    "将‘天气很好’翻译成西班牙语。",
    "List the first three prime numbers.",
    "In which direction does the sun usually rise?",
    "写一句话解释水的沸点。",
    "Sort these words alphabetically: orange, apple, pear.",
    "What language is spoken in Brazil?",
    "Finish the sequence: 2, 4, 8, 16,",
    "What is the past tense of 'go'?",
    "用一个例子解释什么是偶数。",
    "Name the chemical element whose symbol is Fe.",
    "What sound does a cat commonly make?",
    "Explain photosynthesis to a child in one sentence.",
]


def load_reference_model(checkpoint, device):
    if str(device).startswith("npu"):
        import torch_npu  # noqa: F401

    model, loading = AutoModelForImageTextToText.from_pretrained(
        checkpoint,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if any(
        loading.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
    ):
        raise RuntimeError(f"Reference checkpoint did not load strictly: {loading}")
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.new_tokens <= 0 or args.batch_size <= 0:
        parser.error("--new-tokens and --batch-size must be positive")

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, padding_side="left"
    )
    model = load_reference_model(args.checkpoint, args.device)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    cases = []

    for start in range(0, len(PROMPTS), args.batch_size):
        prompts = PROMPTS[start : start + args.batch_size]
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        batch = tokenizer(
            formatted, add_special_tokens=False, padding=True, return_tensors="pt"
        ).to(args.device)
        prefix_width = batch.input_ids.shape[-1]
        with torch.inference_mode():
            generated = model.generate(
                **batch, do_sample=False, max_new_tokens=args.new_tokens
            )
        for prompt, input_ids, mask, output in zip(
            prompts, batch.input_ids, batch.attention_mask, generated
        ):
            continuation = output[prefix_width:].tolist()
            eos_index = next(
                (index for index, token in enumerate(continuation) if token in eos_ids),
                len(continuation),
            )
            cases.append(
                {
                    "prompt": prompt,
                    "input_ids": input_ids[mask.bool()].tolist(),
                    "generated_ids": continuation[: eos_index + 1],
                }
            )

    result = {
        "checkpoint": args.checkpoint.name,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "attention": "eager",
        "device": args.device,
        "batch_size": args.batch_size,
        "max_new_tokens": args.new_tokens,
        "cases": cases,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
