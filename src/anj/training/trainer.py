"""Shared BF16 AdamW trainer for ClassicARModel and BlockMDLMModel."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from anj.data.dataset import MemmapTokenDataset
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig


@dataclass
class TrainConfig:
    run_name: str = "anj-1-poc"
    shards_dir: str = "data/shards"
    val_path: str = "data/shards/val.bin"
    output_dir: str = "checkpoints/poc"
    runs_jsonl: str = "experiments/runs.jsonl"
    seq_len: int = 512
    batch_size: int = 16
    grad_accum: int = 4
    total_tokens: int = 200_000_000
    max_steps: int | None = None
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05
    lr_schedule: str = "cosine"  # "cosine" | "wsd"
    wsd_decay_ratio: float = 0.15
    log_every: int = 20
    eval_every: int = 200
    eval_batches: int = 40
    save_every: int = 1000
    seed: int = 42
    num_workers: int = 0
    bf16: bool = True
    device: str = "cuda"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        section = raw.get("train", {})
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in section.items() if k in valid}
        return cls(**filtered)


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.arch == "classic_ar":
        return ClassicARModel(cfg)
    if cfg.arch == "block_mdlm":
        return BlockMDLMModel(cfg)
    raise ValueError(f"Unknown model arch: {cfg.arch}")


def get_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.05,
    schedule: str = "cosine",
    wsd_decay_ratio: float = 0.15,
) -> float:
    min_lr = max_lr * min_lr_ratio
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr

    if schedule == "wsd":
        decay_steps = max(1, int(total_steps * wsd_decay_ratio))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return max_lr
        progress = float(step - decay_start) / float(max(total_steps - decay_start, 1))
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    # Default: cosine decay
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


class Trainer:
    """Shared training engine for classic AR and block diffusion models."""

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        torch.manual_seed(train_cfg.seed)
        if train_cfg.device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch.cuda.manual_seed_all(train_cfg.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = torch.device("cpu")

        self.use_bf16 = bool(
            train_cfg.bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        self.model = build_model(model_cfg).to(self.device)
        self.param_count = self.model.count_parameters(trainable_only=True)  # type: ignore[operator]

        # Separate weight decay: apply only to 2D+ weights (matrices / embeddings).
        decay_params = [p for n, p in self.model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_params = [p for n, p in self.model.named_parameters() if p.requires_grad and p.ndim < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        use_fused = self.device.type == "cuda"
        self.optimizer = torch.optim.AdamW(
            optim_groups,
            lr=train_cfg.lr,
            betas=(train_cfg.beta1, train_cfg.beta2),
            fused=use_fused,
        )

        self.tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum * train_cfg.seq_len
        if train_cfg.max_steps is not None:
            self.total_steps = int(train_cfg.max_steps)
        else:
            self.total_steps = max(1, math.ceil(train_cfg.total_tokens / self.tokens_per_step))

        self.out_dir = Path(train_cfg.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.step = 0
        self.best_val_loss = float("inf")

    def _build_loaders(self) -> tuple[DataLoader, DataLoader]:
        shards = sorted(Path(self.train_cfg.shards_dir).glob("train_*.bin"))
        if not shards:
            raise FileNotFoundError(f"No train_*.bin shards in {self.train_cfg.shards_dir}")
        train_ds = MemmapTokenDataset(shards, seq_len=self.train_cfg.seq_len)
        val_ds = MemmapTokenDataset([self.train_cfg.val_path], seq_len=self.train_cfg.seq_len)

        g = torch.Generator()
        g.manual_seed(self.train_cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.train_cfg.num_workers,
            pin_memory=(self.device.type == "cuda"),
            generator=g,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        return train_loader, val_loader

    def _compute_batch_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        eval_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model_cfg.arch == "classic_ar":
            out = self.model(x, labels=y)
            return out["loss"], out["ce_unweighted"]
        out = self.model(x, compute_loss=True, generator=eval_generator)
        return out["loss"], out["ce_unweighted"]

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        eval_gen = torch.Generator(device=self.device)
        eval_gen.manual_seed(12345)

        total_loss = 0.0
        total_ce = 0.0
        n_batches = 0
        for x, y in val_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                loss, ce = self._compute_batch_loss(x, y, eval_generator=eval_gen)
            total_loss += float(loss.item())
            total_ce += float(ce.item())
            n_batches += 1
            if n_batches >= self.train_cfg.eval_batches:
                break

        self.model.train()
        denom = max(n_batches, 1)
        avg_loss = total_loss / denom
        avg_ce = total_ce / denom
        return {
            "val_loss": avg_loss,
            "val_ce": avg_ce,
            "val_ppl": math.exp(min(avg_ce, 20.0)),
        }

    def save_checkpoint(self, filename: str, val_loss: float | None = None) -> Path:
        ckpt_path = self.out_dir / filename
        tmp = ckpt_path.with_suffix(".pt.tmp")
        payload = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "model_cfg": self.model_cfg.to_dict(),
            "train_cfg": self.train_cfg.to_dict(),
            "step": self.step,
            "tokens_seen": self.step * self.tokens_per_step,
            "best_val_loss": self.best_val_loss,
            "val_loss": val_loss,
        }
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.step = int(ckpt["step"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    def train(self, resume_path: str | Path | None = None) -> dict[str, Any]:
        if resume_path is not None and Path(resume_path).exists():
            self.load_checkpoint(resume_path)
            print(f"[RESUME] Loaded {resume_path} at step={self.step}", flush=True)

        train_loader, val_loader = self._build_loaders()
        train_iter = iter(train_loader)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        print(
            f"[INIT] run={self.train_cfg.run_name} arch={self.model_cfg.arch} "
            f"params={self.param_count:,} bf16={self.use_bf16} "
            f"device={self.device} tok/step={self.tokens_per_step:,} "
            f"total_steps={self.total_steps:,}",
            flush=True,
        )

        self.model.train()
        t_start = time.perf_counter()
        t_window = t_start
        running_loss = 0.0
        running_ce = 0.0
        running_steps = 0
        last_val: dict[str, float] = {}

        while self.step < self.total_steps:
            lr = get_lr(
                step=self.step,
                total_steps=self.total_steps,
                max_lr=self.train_cfg.lr,
                min_lr_ratio=self.train_cfg.min_lr_ratio,
                warmup_ratio=self.train_cfg.warmup_ratio,
                schedule=self.train_cfg.lr_schedule,
                wsd_decay_ratio=self.train_cfg.wsd_decay_ratio,
            )
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_ce = 0.0

            for _ in range(self.train_cfg.grad_accum):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_bf16):
                    loss, ce = self._compute_batch_loss(x, y)
                    scaled_loss = loss / float(self.train_cfg.grad_accum)

                scaled_loss.backward()
                step_loss += float(loss.item()) / float(self.train_cfg.grad_accum)
                step_ce += float(ce.item()) / float(self.train_cfg.grad_accum)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip).item())
            self.optimizer.step()

            self.step += 1
            running_loss += step_loss
            running_ce += step_ce
            running_steps += 1

            if self.step % self.train_cfg.log_every == 0 or self.step == 1 or self.step == self.total_steps:
                now = time.perf_counter()
                dt = max(now - t_window, 1e-6)
                tok_s = (running_steps * self.tokens_per_step) / dt
                avg_loss = running_loss / running_steps
                avg_ce = running_ce / running_steps
                tokens_seen = self.step * self.tokens_per_step
                pct = 100.0 * self.step / self.total_steps
                vram_gb = (
                    torch.cuda.max_memory_allocated(self.device) / (1024**3)
                    if self.device.type == "cuda"
                    else 0.0
                )
                print(
                    f"[STEP {self.step:>5d}/{self.total_steps}] ({pct:5.1f}%) | "
                    f"tok={tokens_seen:,} | loss={avg_loss:.4f} ce={avg_ce:.4f} | "
                    f"lr={lr:.2e} gnorm={grad_norm:.2f} | "
                    f"tok/s={tok_s:,.0f} | vram={vram_gb:.2f}GB",
                    flush=True,
                )
                t_window = now
                running_loss = 0.0
                running_ce = 0.0
                running_steps = 0

            if self.step % self.train_cfg.eval_every == 0 or self.step == self.total_steps:
                last_val = self.evaluate(val_loader)
                is_best = last_val["val_loss"] < self.best_val_loss
                if is_best:
                    self.best_val_loss = last_val["val_loss"]
                    self.save_checkpoint("best.pt", val_loss=last_val["val_loss"])
                print(
                    f"[VAL  {self.step:>5d}] val_loss={last_val['val_loss']:.4f} "
                    f"val_ce={last_val['val_ce']:.4f} val_ppl={last_val['val_ppl']:.2f}"
                    f"{' *BEST*' if is_best else ''}",
                    flush=True,
                )

            if self.step % self.train_cfg.save_every == 0 or self.step == self.total_steps:
                self.save_checkpoint("last.pt", val_loss=last_val.get("val_loss"))

        elapsed = time.perf_counter() - t_start
        tokens_seen = self.step * self.tokens_per_step
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        summary = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": self.train_cfg.run_name,
            "arch": self.model_cfg.arch,
            "params": self.param_count,
            "steps": self.step,
            "tokens_seen": tokens_seen,
            "seq_len": self.train_cfg.seq_len,
            "block_size": self.model_cfg.block_size if self.model_cfg.arch == "block_mdlm" else None,
            "loss_weighting": self.model_cfg.loss_weighting if self.model_cfg.arch == "block_mdlm" else "ce",
            "elapsed_seconds": round(elapsed, 2),
            "avg_tok_per_sec": round(tokens_seen / max(elapsed, 1e-6), 1),
            "peak_vram_gb": peak_vram,
            "best_val_loss": round(self.best_val_loss, 4) if self.best_val_loss < float("inf") else None,
            "final_val": {k: round(v, 4) for k, v in last_val.items()},
            "output_dir": str(self.out_dir),
        }
        _append_jsonl(self.train_cfg.runs_jsonl, summary)
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        return summary
