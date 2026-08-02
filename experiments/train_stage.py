"""Prepare a real-data Pretrain or SFT run and execute it on one device."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from minimind_repro.config import MiniMindConfig
from minimind_repro.data import PretrainDataset, SFTDataset
from minimind_repro.runner import (
    evaluate,
    save_checkpoint,
    set_seed,
    split_dataset,
    train_epoch,
    write_run_manifest,
)
from minimind_repro.model import MiniMindForCausalLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("minimind_repro/tokenizer"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from-checkpoint", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    if args.dtype == "float16" and not args.device.startswith("cuda"):
        raise SystemExit("float16 training requires CUDA in this runner")

    defaults = {
        "pretrain": {"learning_rate": 5e-4, "max_length": 340},
        "sft": {"learning_rate": 1e-5, "max_length": 768},
    }[args.stage]
    learning_rate = args.learning_rate or defaults["learning_rate"]
    max_length = args.max_length or defaults["max_length"]

    set_seed(args.seed)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    dataset_class = PretrainDataset if args.stage == "pretrain" else SFTDataset
    dataset = dataset_class(args.data_path, tokenizer, max_length=max_length)
    train_dataset, validation_dataset = split_dataset(
        dataset,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model_config = MiniMindConfig()
    model = MiniMindForCausalLM(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.cuda.amp.GradScaler(
        enabled=args.device.startswith("cuda") and args.dtype == "float16"
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "stage": args.stage,
        "data_path": str(args.data_path.resolve()),
        "tokenizer": str(args.tokenizer.resolve()),
        "device": str(device),
        "dtype": args.dtype,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "validation_fraction": args.validation_fraction,
        "max_grad_norm": args.max_grad_norm,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "model": model_config.__dict__,
    }
    write_run_manifest(
        output_dir / "run_manifest.json",
        repo_root=Path(__file__).resolve().parents[1],
        data_path=args.data_path.resolve(),
        stage=args.stage,
        config=run_config,
    )

    global_step = 0
    for epoch in range(args.epochs):
        global_step, train_loss = train_epoch(
            model,
            optimizer,
            train_loader,
            device=device,
            dtype=args.dtype,
            accumulation_steps=args.accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            scaler=scaler,
            global_step=global_step,
        )
        validation_loss = evaluate(
            model,
            validation_loader,
            device=device,
            dtype=args.dtype,
        )
        metrics = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")
        save_checkpoint(
            output_dir / f"{args.stage}_epoch_{epoch + 1}.pt",
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch + 1,
            global_step=global_step,
            config=run_config,
        )
        print(json.dumps(metrics))


if __name__ == "__main__":
    main()
