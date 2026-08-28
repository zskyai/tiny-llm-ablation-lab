#!/usr/bin/env python
"""Prepare TinyStories or a deterministic offline smoke corpus as uint16 tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tiny_lm.data import ByteTokenizer


SMOKE_STORIES = (
    "Mia found a red kite beside the old oak tree. She repaired its tail and shared it with Ben.",
    "A small robot wanted to grow a garden. It learned that seeds need water, light, and patience.",
    "Noah heard a noise in the attic. The noise was only rain tapping a loose window, so he fixed it.",
    "Lina baked three rolls for her neighbors. One burned, but she explained the mistake and tried again.",
    "The blue boat drifted from the dock. Ava used a long rope and asked an adult to help pull it back.",
    "Sam promised to feed the class fish. He forgot once, wrote a reminder, and kept his promise afterward.",
    "A fox-shaped cloud crossed the moon. Eli drew it quickly before the wind changed its shape.",
    "June planted beans in two pots. The pot near the window grew faster, so she compared their sunlight.",
)


def smoke_documents(split: str) -> Iterator[str]:
    repeats = 16 if split == "train" else 4
    for repetition in range(repeats):
        for index, story in enumerate(SMOKE_STORIES):
            yield f"Story {repetition * len(SMOKE_STORIES) + index + 1}. {story}\n"


def huggingface_documents(
    split: str, max_examples: int | None, streaming: bool
) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Hugging Face preparation requires the optional 'datasets' package. "
            "Install requirements.txt or use --mode smoke."
        ) from error

    dataset = load_dataset("roneneldan/TinyStories", split=split, streaming=streaming)
    for index, record in enumerate(dataset):
        if max_examples is not None and index >= max_examples:
            break
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        yield text.strip() + "\n"


def write_split(documents: Iterable[str], output_path: Path) -> dict[str, int | str]:
    tokenizer = ByteTokenizer()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    document_count = 0
    token_count = 0
    with output_path.open("wb") as handle:
        for document in documents:
            token_ids = tokenizer.encode(document, add_eos=True)
            encoded = np.asarray(token_ids, dtype="<u2")
            raw = encoded.tobytes()
            handle.write(raw)
            digest.update(raw)
            document_count += 1
            token_count += len(token_ids)
    if document_count == 0:
        raise RuntimeError(f"no documents were written to {output_path}")
    return {
        "documents": document_count,
        "tokens": token_count,
        "sha256": digest.hexdigest(),
        "path": str(output_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "huggingface"), default="smoke")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "smoke")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Download the Hugging Face dataset instead of iterating it in streaming mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "smoke":
        train_documents = smoke_documents("train")
        val_documents = smoke_documents("validation")
        source = "built-in deterministic smoke corpus"
    else:
        train_documents = huggingface_documents(
            "train", args.max_train_examples, not args.no_streaming
        )
        val_documents = huggingface_documents(
            "validation", args.max_val_examples, not args.no_streaming
        )
        source = "roneneldan/TinyStories"

    train_stats = write_split(train_documents, args.output_dir / "train.bin")
    val_stats = write_split(val_documents, args.output_dir / "validation.bin")
    metadata = {
        "source": source,
        "tokenizer": "UTF-8 bytes plus EOS=256",
        "vocab_size": ByteTokenizer.vocab_size,
        "train": train_stats,
        "validation": val_stats,
    }
    with (args.output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=True, indent=2)
        handle.write("\n")
    print(json.dumps(metadata, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
