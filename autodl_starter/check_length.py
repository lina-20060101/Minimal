"""Fail before training or generation if a rendered Qwen prompt exceeds the budget."""

import argparse
import json
from pathlib import Path

from prepare import read_jsonl


def lengths(tokenizer, path):
    if path.suffix == ".jsonl":
        for packet in read_jsonl(path):
            body = packet["body"]
            yield len(tokenizer.apply_chat_template(body["messages"], tokenize=True,
                                                    add_generation_prompt=True)) + body["max_tokens"]
    else:
        for sample in json.loads(path.read_text(encoding="utf-8")):
            text = sample["instruction"] + "\n" + sample["input"]
            messages = [{"role": "user", "content": text}]
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            answer = tokenizer.encode(sample["output"] + "<|im_end|>\n", add_special_tokens=False)
            yield len(tokens) + len(answer)


def main():
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", required=True)
    cli.add_argument("--limit", type=int, required=True)
    cli.add_argument("files", type=Path, nargs="+")
    args = cli.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    for path in args.files:
        sizes = sorted(lengths(tokenizer, path))
        if not sizes:
            raise ValueError("Empty file")
        over = sum(n > args.limit for n in sizes)
        print(path.name, "n", len(sizes), "p95", sizes[int(0.95 * (len(sizes) - 1))],
              "max", sizes[-1], "over", over)
        if over:
            raise SystemExit("Stop. Review context budget and module coverage before continuing.")


if __name__ == "__main__":
    main()
