"""Single-device training loop for the first MiniMind Pretrain/SFT pass."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from .manifest import git_state
from .model import MiniMindForCausalLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _supervised_tokens(labels: Tensor) -> Tensor:
    return labels[..., 1:].ne(-100).sum()


def _autocast_context(device: torch.device, dtype: str):
    if device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    if dtype not in {"bfloat16", "float16"}:
        raise ValueError("dtype must be bfloat16 or float16")
    amp_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def split_dataset(
    dataset: Dataset[Any],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[Subset[Any], Subset[Any]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    validation_size = max(1, math.floor(len(dataset) * validation_fraction))
    training_size = len(dataset) - validation_size
    if training_size < 1:
        raise ValueError("dataset must contain at least two records")
    generator = torch.Generator().manual_seed(seed)
    train_subset, validation_subset = random_split(
        dataset,
        [training_size, validation_size],
        generator=generator,
    )
    return train_subset, validation_subset


def _batch_loss(
    model: MiniMindForCausalLM,
    batch: tuple[Tensor, Tensor, Tensor],
    *,
    device: torch.device,
    dtype: str,
) -> tuple[Tensor, Tensor]:
    input_ids, labels, attention_mask = (item.to(device) for item in batch)
    with _autocast_context(device, dtype):
        output = model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )
    if output.loss is None:
        raise RuntimeError("model did not return a loss")
    return output.loss, _supervised_tokens(labels)


def _windows(loader: DataLoader[Any], accumulation_steps: int) -> Iterable[list[Any]]:
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    window: list[Any] = []
    for batch in loader:
        window.append(batch)
        if len(window) == accumulation_steps:
            yield window
            window = []
    if window:
        yield window


def train_epoch(
    model: MiniMindForCausalLM,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader[Any],
    *,
    device: torch.device,
    dtype: str,
    accumulation_steps: int,
    max_grad_norm: float,
    scaler: torch.cuda.amp.GradScaler,
    global_step: int,
) -> tuple[int, float]:
    model.train()
    weighted_loss_total = 0.0
    token_total = 0

    for window in _windows(loader, accumulation_steps):
        counts = [_supervised_tokens(batch[1]) for batch in window]
        total_tokens = torch.stack(counts).sum()
        if total_tokens.item() == 0:
            raise ValueError("training window contains no supervised tokens")

        optimizer.zero_grad(set_to_none=True)
        for batch, count in zip(window, counts, strict=True):
            raw_loss, _ = _batch_loss(model, batch, device=device, dtype=dtype)
            weighted_loss = raw_loss * count.to(raw_loss.dtype) / total_tokens
            scaler.scale(weighted_loss).backward()
            weighted_loss_total += raw_loss.detach().item() * count.item()
            token_total += count.item()

        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        global_step += 1
        optimizer.zero_grad(set_to_none=True)

    mean_loss = weighted_loss_total / max(token_total, 1)
    return global_step, mean_loss


@torch.no_grad()
def evaluate(
    model: MiniMindForCausalLM,
    loader: DataLoader[Any],
    *,
    device: torch.device,
    dtype: str,
) -> float:
    model.eval()
    weighted_loss_total = 0.0
    token_total = 0
    for batch in loader:
        raw_loss, count = _batch_loss(model, batch, device=device, dtype=dtype)
        weighted_loss_total += raw_loss.item() * count.item()
        token_total += count.item()
    return weighted_loss_total / max(token_total, 1)


def save_checkpoint(
    path: Path,
    *,
    model: MiniMindForCausalLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    global_step: int,
    config: dict[str, Any],
) -> None:
    _atomic_torch_save(
        path,
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "config": config,
        },
    )


def write_run_manifest(
    path: Path,
    *,
    repo_root: Path,
    data_path: Path,
    stage: str,
    config: dict[str, Any],
) -> None:
    _write_json(
        path,
        {
            "manifest_version": 1,
            "run_id": f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}",
            "stage": stage,
            "source": git_state(repo_root),
            "data": {
                "path": str(data_path),
                "bytes": data_path.stat().st_size,
            },
            "config": config,
        },
    )
