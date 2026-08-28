"""Training helpers shared by the CLI and tests."""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig, save_config
from .data import TokenBlockDataset
from .model import TransformerLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def autocast_context(device: torch.device, dtype_name: str):
    if dtype_name == "float32":
        return nullcontext()
    dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("float16 autocast is not supported for this CPU training path")
    return torch.autocast(device_type=device.type, dtype=dtype)


def learning_rate_at_step(config: ExperimentConfig, step: int) -> float:
    train = config.train
    if train.warmup_steps > 0 and step < train.warmup_steps:
        return train.learning_rate * float(step + 1) / train.warmup_steps
    if train.max_steps == train.warmup_steps:
        return train.min_learning_rate
    decay_ratio = (step - train.warmup_steps) / max(
        1, train.max_steps - train.warmup_steps
    )
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return train.min_learning_rate + cosine * (
        train.learning_rate - train.min_learning_rate
    )


def infinite_batches(loader: DataLoader) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    while True:
        yield from loader


@torch.no_grad()
def evaluate(
    model: TransformerLM,
    loader: DataLoader,
    device: torch.device,
    dtype_name: str,
    max_batches: int,
) -> float:
    model.eval()
    total_loss = 0.0
    seen_batches = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        with autocast_context(device, dtype_name):
            _, loss = model(inputs, targets)
        if loss is None:
            raise RuntimeError("model did not return a validation loss")
        total_loss += float(loss.item())
        seen_batches += 1
        if seen_batches >= max_batches:
            break
    if seen_batches == 0:
        raise RuntimeError("validation loader produced no batches")
    model.train()
    return total_loss / seen_batches


def build_loaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader]:
    train_dataset = TokenBlockDataset(config.data.train_path, config.data.block_size)
    val_dataset = TokenBlockDataset(config.data.val_path, config.data.block_size)
    generator = torch.Generator().manual_seed(config.train.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        drop_last=False,
    )
    return train_loader, val_loader


def train(config: ExperimentConfig) -> Dict[str, float | int | str]:
    config.validate()
    set_seed(config.train.seed)
    device = resolve_device(config.train.device)
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.json")

    train_loader, val_loader = build_loaders(config)
    batch_iterator = infinite_batches(train_loader)
    model = TransformerLM(config.model).to(device)
    if config.train.compile_model:
        if not hasattr(torch, "compile"):
            raise RuntimeError("compile_model requires torch.compile")
        model = torch.compile(model)  # type: ignore[assignment]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
        betas=(0.9, 0.95),
    )
    metrics_path = output_dir / "metrics.jsonl"
    start_time = time.perf_counter()
    final_train_loss = float("nan")
    final_val_loss = float("nan")

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for step in range(config.train.max_steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            step_start = time.perf_counter()

            for _ in range(config.train.gradient_accumulation_steps):
                inputs, targets = next(batch_iterator)
                inputs = inputs.to(device)
                targets = targets.to(device)
                with autocast_context(device, config.train.dtype):
                    _, loss = model(inputs, targets)
                if loss is None:
                    raise RuntimeError("model did not return a training loss")
                scaled_loss = loss / config.train.gradient_accumulation_steps
                scaled_loss.backward()
                accumulated_loss += float(loss.item())

            if config.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            current_lr = learning_rate_at_step(config, step)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_lr
            optimizer.step()

            final_train_loss = accumulated_loss / config.train.gradient_accumulation_steps
            elapsed = max(time.perf_counter() - step_start, 1e-9)
            tokens_per_second = config.tokens_per_step / elapsed
            should_eval = (step + 1) % config.train.eval_interval == 0
            should_eval = should_eval or step + 1 == config.train.max_steps
            if should_eval:
                final_val_loss = evaluate(
                    model,
                    val_loader,
                    device,
                    config.train.dtype,
                    config.train.eval_batches,
                )

            if (
                (step + 1) % config.train.log_interval == 0
                or should_eval
                or step == 0
            ):
                record = {
                    "step": step + 1,
                    "tokens_seen": (step + 1) * config.tokens_per_step,
                    "train_loss": final_train_loss,
                    "val_loss": final_val_loss if should_eval else None,
                    "learning_rate": current_lr,
                    "tokens_per_second": tokens_per_second,
                }
                line = json.dumps(record, ensure_ascii=True)
                print(line, flush=True)
                metrics_file.write(line + "\n")
                metrics_file.flush()

    unwrapped_model = getattr(model, "_orig_mod", model)
    checkpoint = {
        "model": unwrapped_model.state_dict(),
        "model_config": asdict(config.model),
        "step": config.train.max_steps,
    }
    torch.save(checkpoint, output_dir / "checkpoint.pt")
    wall_time = time.perf_counter() - start_time
    summary: Dict[str, float | int | str] = {
        "device": str(device),
        "parameters": unwrapped_model.parameter_count(),
        "training_token_budget": config.training_token_budget,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "wall_time_seconds": wall_time,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=True, indent=2)
        handle.write("\n")
    return summary
