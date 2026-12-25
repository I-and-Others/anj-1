"""Unified training entry point for ANJ-1 models."""

from __future__ import annotations

import argparse
from pathlib import Path

from anj.models import ModelConfig
from anj.training import TrainConfig, Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ANJ-1 model.")
    parser.add_argument("--config", required=True, help="Path to YAML model+train config.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--total-tokens", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    model_cfg = ModelConfig.from_yaml(args.config)
    train_cfg = TrainConfig.from_yaml(args.config)

    if args.run_name is not None:
        train_cfg.run_name = args.run_name
    if args.output_dir is not None:
        train_cfg.output_dir = args.output_dir
    if args.total_tokens is not None:
        train_cfg.total_tokens = args.total_tokens
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.grad_accum is not None:
        train_cfg.grad_accum = args.grad_accum
    if args.seq_len is not None:
        train_cfg.seq_len = args.seq_len
    if args.eval_every is not None:
        train_cfg.eval_every = args.eval_every
    if args.log_every is not None:
        train_cfg.log_every = args.log_every
    if args.save_every is not None:
        train_cfg.save_every = args.save_every

    resume_path = Path(args.resume) if args.resume else None
    trainer = Trainer(model_cfg, train_cfg)
    trainer.train(resume_path=resume_path)


if __name__ == "__main__":
    main()
