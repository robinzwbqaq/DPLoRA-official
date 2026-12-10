"""Training utilities shared by both entry points."""

import argparse
import json
import math
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from .checkpoint import save_adapters


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--branches", type=int, default=8)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size per process")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--steps", type=int, help="Number of optimizer updates")
    parser.add_argument("--epochs", type=int, default=1, help="Used when --steps is omitted")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser


def setup(parser, args):
    if min(args.rank, args.branches, args.batch_size, args.grad_accum, args.epochs, args.log_every) < 1:
        parser.error("Rank, branches, batch size, accumulation, epochs, and log interval must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    nonnegative = [args.weight_decay, args.max_grad_norm, args.save_every, args.workers]
    if min(nonnegative) < 0 or not all(math.isfinite(x) for x in nonnegative):
        parser.error("Weight decay, gradient norm, save interval, and workers must be nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 <= args.warmup_ratio < 1:
        parser.error("Expected positive learning rate and 0 <= warmup ratio < 1")
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA-capable NVIDIA GPU")
    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="no" if args.precision == "fp32" else args.precision,
    )
    if accelerator.device.type != "cuda":
        parser.error("Launch training with a CUDA device")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("This GPU requires --precision fp16 or --precision fp32")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir must be empty")
    set_seed(args.seed)
    return accelerator


def weight_dtype(precision):
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def json_records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain a nonempty sequence of records")
    return rows


def dataloader(dataset, args, collate):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                      collate_fn=collate, num_workers=args.workers,
                      generator=torch.Generator().manual_seed(args.seed))


def train(accelerator, args, model, loader, optimizer, loss_for_batch, components, task):
    model, loader, optimizer = accelerator.prepare(model, loader, optimizer)
    updates_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total = args.steps or args.epochs * updates_per_epoch
    warmup = int(total * args.warmup_ratio)

    def lr_multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        if args.schedule == "cosine":
            progress = (step - warmup) / (total - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    trainable = [param for param in model.parameters() if param.requires_grad]
    count = sum(param.numel() for param in trainable)
    accelerator.print(f"Trainable parameters: {count:,}. Optimizer updates: {total:,}.")

    def save(directory, compact=False):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            save_adapters(components(accelerator.unwrap_model(model)), directory, compact=compact)
            config = {**vars(args), "task": task}
            (directory / "training.json").write_text(
                json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
            )
        accelerator.wait_for_everyone()

    model.train()
    set_seed(args.seed, device_specific=True)
    step = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(math.ceil(total / updates_per_epoch)):
        loader.set_epoch(epoch)
        for index, batch in enumerate(loader):
            with accelerator.accumulate(model):
                loss = loss_for_batch(model, batch)
                finite = accelerator.reduce(torch.isfinite(loss.detach()).int(), reduction="sum")
                if finite.item() != accelerator.num_processes:
                    raise FloatingPointError("Nonfinite training loss")
                window = min(args.grad_accum, len(loader) - index // args.grad_accum * args.grad_accum)
                accelerator.backward(loss * (args.grad_accum / window))
                if not accelerator.sync_gradients:
                    continue
                if args.max_grad_norm:
                    accelerator.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if accelerator.optimizer_step_was_skipped:
                    raise FloatingPointError("An optimizer update overflowed. Use bf16 or fp32 precision.")
                scheduler.step()
                step += 1
                if step == 1 or step % args.log_every == 0 or step == total:
                    average = accelerator.reduce(loss.detach().float(), reduction="mean").item()
                    accelerator.print(f"step={step}/{total} loss={average:.6f}")
                if args.save_every and step % args.save_every == 0 and step < total:
                    save(args.output_dir / f"step-{step}")
                if step == total:
                    break
        if step == total:
            break

    save(args.output_dir / "branches")
    save(args.output_dir / "adapter", compact=True)
    accelerator.end_training()
