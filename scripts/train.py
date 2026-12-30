"""Unified training entry point for ANJ-1 models (local & Colab auto-tuned)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist

from anj.models import ModelConfig
from anj.training import TrainConfig, Trainer
from anj.training.trainer import init_distributed_from_env, recommend_batch_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ANJ-1 / ANJ-1.1 model.")
    parser.add_argument("--config", required=True, help="Path to YAML model+train config.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--shards-dir", type=str, default=None)
    parser.add_argument("--val-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--runs-jsonl", type=str, default=None)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--effective-batch", type=int, default=64, help="Global effective sequences per step for --auto-batch.")
    parser.add_argument("--auto-batch", action="store_true", help="Auto-select batch_size/grad_accum from GPU VRAM and world_size.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed from YAML.")
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default=None, help="Override optimizer from YAML.")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-wall-seconds", type=float, default=None, help="Gracefully checkpoint and stop before session timeout.")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    model_cfg = ModelConfig.from_yaml(args.config)
    train_cfg = TrainConfig.from_yaml(args.config)

    if args.run_name is not None:
        train_cfg.run_name = args.run_name
    if args.shards_dir is not None:
        train_cfg.shards_dir = args.shards_dir
    if args.val_path is not None:
        train_cfg.val_path = args.val_path
    if args.output_dir is not None:
        train_cfg.output_dir = args.output_dir
    if args.runs_jsonl is not None:
        train_cfg.runs_jsonl = args.runs_jsonl
    if args.total_tokens is not None:
        train_cfg.total_tokens = args.total_tokens
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.optimizer is not None:
        train_cfg.optimizer = args.optimizer
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len
    if args.eval_every is not None:
        train_cfg.eval_every = args.eval_every
    if args.eval_batches is not None:
        train_cfg.eval_batches = args.eval_batches
    if args.log_every is not None:
        train_cfg.log_every = args.log_every
    if args.save_every is not None:
        train_cfg.save_every = args.save_every
    if args.num_workers is not None:
        train_cfg.num_workers = args.num_workers
    if args.max_wall_seconds is not None:
        train_cfg.max_wall_seconds = args.max_wall_seconds
    if args.compile:
        train_cfg.compile_model = True

    rank, local_rank, world_size, is_ddp = init_distributed_from_env()

    if args.auto_batch and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(local_rank if is_ddp else 0)
        vram_gb = props.total_memory / (1024**3)
        bs, ga = recommend_batch_config(
            model_cfg,
            vram_gb=vram_gb,
            seq_len=train_cfg.seq_len,
            effective_batch_seqs=args.effective_batch,
            world_size=world_size,
        )
        train_cfg.batch_size = bs
        train_cfg.grad_accum = ga
        if rank == 0:
            print(
                f"[AUTO-BATCH] gpu={props.name} ({vram_gb:.1f}GB) world_size={world_size} -> "
                f"batch_size={bs} grad_accum={ga} (global_effective={bs * ga * world_size} seqs)",
                flush=True,
            )
    else:
        if args.batch_size is not None:
            train_cfg.batch_size = args.batch_size
        if args.grad_accum is not None:
            train_cfg.grad_accum = args.grad_accum

    resume_path = Path(args.resume) if args.resume else None
    try:
        trainer = Trainer(model_cfg, train_cfg)
        trainer.train(resume_path=resume_path)
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
