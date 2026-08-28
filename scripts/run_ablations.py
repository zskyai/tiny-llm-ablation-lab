#!/usr/bin/env python
"""Generate or execute token-budget-matched architecture ablations."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tiny_lm.config import ExperimentConfig, load_config, save_config
from tiny_lm.model import TransformerLM


def grouped_query_head_count(n_heads: int) -> int:
    candidate = max(1, n_heads // 2)
    while n_heads % candidate != 0:
        candidate -= 1
    return candidate


def variant_configs(base: ExperimentConfig) -> dict[str, ExperimentConfig]:
    variants: dict[str, ExperimentConfig] = {}

    baseline = copy.deepcopy(base)
    baseline.model.norm_type = "layernorm"
    baseline.model.positional_encoding = "learned"
    baseline.model.activation = "gelu"
    baseline.model.n_kv_heads = baseline.model.n_heads
    variants["baseline_gpt"] = baseline

    changes = {
        "rmsnorm_only": {"norm_type": "rmsnorm"},
        "rope_only": {"positional_encoding": "rope"},
        "swiglu_only": {"activation": "swiglu"},
        "gqa_only": {"n_kv_heads": grouped_query_head_count(baseline.model.n_heads)},
    }
    for name, overrides in changes.items():
        candidate = copy.deepcopy(baseline)
        for field_name, value in overrides.items():
            setattr(candidate.model, field_name, value)
        variants[name] = candidate

    modern = copy.deepcopy(baseline)
    modern.model.norm_type = "rmsnorm"
    modern.model.positional_encoding = "rope"
    modern.model.activation = "swiglu"
    modern.model.n_kv_heads = grouped_query_head_count(modern.model.n_heads)
    variants["modern_all"] = modern

    for candidate in variants.values():
        candidate.validate()
    return variants


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "ablations"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run each experiment after writing configs; otherwise only create the manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = load_config(args.config)
    variants = variant_configs(base)
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "budget_definition": "same optimizer steps, batch size, sequence length, and gradient accumulation",
        "training_token_budget": base.training_token_budget,
        "variants": {},
    }

    for name, config in variants.items():
        run_dir = args.output_root / name
        config.train.output_dir = str(run_dir)
        config_path = args.output_root / "configs" / f"{name}.json"
        save_config(config, config_path)
        parameters = TransformerLM(config.model).parameter_count()
        manifest["variants"][name] = {
            "config": str(config_path),
            "output_dir": str(run_dir),
            "parameters": parameters,
            "training_token_budget": config.training_token_budget,
        }
        print(
            f"{name}: params={parameters:,}, tokens={config.training_token_budget:,}, "
            f"config={config_path}"
        )
        if args.execute:
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "train.py"),
                    "--config",
                    str(config_path),
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )

    manifest_path = args.output_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=True, indent=2)
        handle.write("\n")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
