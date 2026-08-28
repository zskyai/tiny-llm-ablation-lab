#!/usr/bin/env python
"""Train and validate a configured Transformer language model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tiny_lm.config import load_config
from tiny_lm.training import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device is not None:
        config.train.device = args.device
    if args.max_steps is not None:
        config.train.max_steps = args.max_steps
        config.train.warmup_steps = min(config.train.warmup_steps, args.max_steps)
    if args.output_dir is not None:
        config.train.output_dir = str(args.output_dir)
    if args.seed is not None:
        config.train.seed = args.seed
    config.validate()
    summary = train(config)
    print("Final summary:")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
