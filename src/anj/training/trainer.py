"""Shared BF16/FP16 AdamW trainer with auto VRAM batch sizing for ANJ-1."""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import yaml

from anj.data.dataset import MemmapTokenDataset
from anj.models import BlockMDLMModel, ClassicARModel, ModelConfig

from .muon import Muon


def has_native_bf16(device_index: int = 0) -> bool:
    """Return True only when the CUDA device has hardware BF16 Tensor Cores (SM 8.0+).

    Avoids PyTorch's emulated BF16 fallback on Turing GPUs such as Tesla T4 (SM 7.5),
    which reports True under ``is_bf16_supported(including_emulation=True)``.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device_index)
    return major >= 8 and bool(torch.cuda.is_bf16_supported())


def recommend_batch_config(
    model_cfg: ModelConfig,
    vram_gb: float,
    seq_len: int = 512,
    effective_batch_seqs: int = 64,
    world_size: int = 1,
) -> tuple[int, int]:
    """Select (micro_batch_size, grad_accum) per rank while preserving global effective batch.

    Always keeps ``micro_batch_size * grad_accum * world_size == effective_batch_seqs``
    (when divisible) so runs across A100-80GB, A100-40GB, L4-24GB, T4x2 DDP, and 16GB GPUs
    stay strictly comparable.
    """
    is_diffusion = model_cfg.arch == "block_mdlm"
    is_complex = is_diffusion and model_cfg.use_complex_phase
    is_tucker = is_diffusion and model_cfg.use_tucker_3d
    per_rank_effective = max(1, effective_batch_seqs // max(1, world_size))

    if vram_gb >= 70.0:
        # A100 80 GB: fill VRAM cleanly with minimal grad_accum.
        if not is_diffusion:
            micro = min(128, per_rank_effective)
        elif is_complex:
            micro = min(32, per_rank_effective)  # ~10.5GB @ bs=8 -> ~38GB @ bs=32
        else:
            micro = min(64, per_rank_effective)
    elif vram_gb >= 35.0:
        # A100 40 GB: safe high-utilization micro batch.
        if not is_diffusion:
            micro = min(64, per_rank_effective)
        elif is_complex:
            micro = min(16, per_rank_effective)  # ~10.5GB @ bs=8 -> ~20GB @ bs=16
        elif is_tucker:
            micro = min(32, per_rank_effective)  # ~5.5GB @ bs=8 -> ~20GB @ bs=32
        else:
            micro = min(32, per_rank_effective)
    elif vram_gb >= 20.0:
        # L4 24 GB
        if not is_diffusion:
            micro = min(32, per_rank_effective)
        elif is_complex:
            micro = min(16, per_rank_effective)
        else:
            micro = min(16, per_rank_effective)
    else:
        # 16 GB class (RTX 5060 Ti / Tesla T4 14.6 GiB usable).
        # T4 (SM 7.5) lacks FlashAttention-2 so SDPA materializes larger attention tensors;
        # cap micro-batch at 8 for diffusion models when usable VRAM < 15.5 GB.
        is_tight_16g = vram_gb < 15.5
        if not is_diffusion:
            micro = min(32 if not is_tight_16g else 16, per_rank_effective)
        elif is_complex or is_tucker or is_tight_16g:
            micro = min(8, per_rank_effective)
        else:
            micro = min(16, per_rank_effective)

    # Scale down cleanly for longer sequence lengths.
    if seq_len > 512:
        micro = max(1, micro // max(1, seq_len // 512))

    # Ensure micro divides per_rank_effective cleanly.
    while micro > 1 and per_rank_effective % micro != 0:
        micro //= 2
    micro = max(1, micro)
    grad_accum = max(1, per_rank_effective // micro)
    return micro, grad_accum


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
    log_every: int = 25
    eval_every: int = 250
    eval_batches: int = 40
    save_every: int = 250
    seed: int = 42
    num_workers: int = 0
    bf16: bool = True
    compile_model: bool = False
    device: str = "cuda"
    optimizer: str = "adamw"  # "adamw" | "muon"
    max_wall_seconds: float | None = None
    on_checkpoint_saved: str | None = None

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

    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def model_variant_name(cfg: ModelConfig, optimizer_name: str = "adamw") -> str:
    """Return canonical experiment variant name from ModelConfig and optimizer flags."""
    if cfg.use_complex_phase:
        base = "complex_phase"
    elif cfg.use_complex_attn and cfg.use_lorentz_heads:
        base = "multigeom_mdlm"
    elif cfg.use_complex_attn:
        base = "attn_complex"
    elif cfg.use_lorentz_heads:
        base = "lorentz_mdlm"
    elif cfg.use_liere:
        base = "liere_mdlm"
    elif cfg.use_tucker_3d:
        base = "tucker_3d"
    else:
        base = cfg.arch
    if optimizer_name == "muon" and base == "block_mdlm":
        return "muon_mdlm"
    return f"{base}_muon" if optimizer_name == "muon" else base


def init_distributed_from_env() -> tuple[int, int, int, bool]:
    """Initialize PyTorch DDP from torchrun env vars if WORLD_SIZE > 1."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, local_rank, world_size, is_ddp


class Trainer:
    """Shared training engine for classic AR, block diffusion, complex-phase, attn-complex, and Tucker-3D."""

    def __init__(self, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        self.rank, self.local_rank, self.world_size, self.is_ddp = init_distributed_from_env()
        self.is_main = self.rank == 0

        eff_seed = train_cfg.seed + self.rank
        torch.manual_seed(eff_seed)
        if train_cfg.device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda", self.local_rank if self.is_ddp else 0)
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(eff_seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = torch.device("cpu")

        dev_idx = self.local_rank if (self.is_ddp and self.device.type == "cuda") else 0
        self.use_bf16 = bool(
            train_cfg.bf16 and self.device.type == "cuda" and has_native_bf16(dev_idx)
        )
        self.use_fp16 = bool(
            train_cfg.bf16 and self.device.type == "cuda" and not self.use_bf16
        )
        self.amp_enabled = self.use_bf16 or self.use_fp16
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)

        # Initialize model with base seed across all ranks so weights match identically.
        torch.manual_seed(train_cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(train_cfg.seed)
        self.raw_model = build_model(model_cfg).to(self.device)
        torch.manual_seed(eff_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(eff_seed)

        self.param_count = self.raw_model.count_parameters(trainable_only=True)  # type: ignore[operator]
        model_for_run: nn.Module = self.raw_model
        if train_cfg.compile_model and self.device.type == "cuda":
            model_for_run = torch.compile(model_for_run)  # type: ignore[assignment]
        if self.is_ddp:
            device_ids = [self.local_rank] if self.device.type == "cuda" else None
            model_for_run = DDP(model_for_run, device_ids=device_ids, find_unused_parameters=False)
        self.model = model_for_run

        use_fused = self.device.type == "cuda"
        self.optimizer_name = str(train_cfg.optimizer).lower()
        self.muon_optimizer: Muon | None = None

        if self.optimizer_name == "muon":
            # Apply Muon only to 2D hidden block weight matrices; keep AdamW for embeddings, lm_head, and 1D params.
            muon_params = []
            adam_decay = []
            adam_nodecay = []
            seen_ids: set[int] = set()
            for name, p in self.raw_model.named_parameters():
                if not p.requires_grad or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                is_hidden_2d = p.ndim == 2 and name.startswith("blocks.")
                if is_hidden_2d:
                    muon_params.append(p)
                elif p.ndim >= 2:
                    adam_decay.append(p)
                else:
                    adam_nodecay.append(p)
            self.optimizer = torch.optim.AdamW(
                [
                    {"params": adam_decay, "weight_decay": train_cfg.weight_decay},
                    {"params": adam_nodecay, "weight_decay": 0.0},
                ],
                lr=train_cfg.lr,
                betas=(train_cfg.beta1, train_cfg.beta2),
                fused=use_fused,
            )
            self.muon_optimizer = Muon(
                muon_params,
                lr=train_cfg.lr,
                momentum=0.95,
                weight_decay=train_cfg.weight_decay,
            )
        else:
            decay_params = [p for _, p in self.raw_model.named_parameters() if p.requires_grad and p.ndim >= 2]
            nodecay_params = [p for _, p in self.raw_model.named_parameters() if p.requires_grad and p.ndim < 2]
            optim_groups = [
                {"params": decay_params, "weight_decay": train_cfg.weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ]
            self.optimizer = torch.optim.AdamW(
                optim_groups,
                lr=train_cfg.lr,
                betas=(train_cfg.beta1, train_cfg.beta2),
                fused=use_fused,
            )

        self.tokens_per_step = (
            train_cfg.batch_size * train_cfg.grad_accum * self.world_size * train_cfg.seq_len
        )
        if train_cfg.max_steps is not None:
            self.total_steps = int(train_cfg.max_steps)
        else:
            self.total_steps = max(1, math.ceil(train_cfg.total_tokens / self.tokens_per_step))

        self.out_dir = Path(train_cfg.output_dir)
        if self.is_main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.is_ddp:
            dist.barrier()
        self.step = 0
        self.epoch = 0
        self.elapsed_prior = 0.0
        self.best_val_loss = float("inf")

    def _build_loaders(self) -> tuple[DataLoader, DataLoader, DistributedSampler | None]:
        shards = sorted(Path(self.train_cfg.shards_dir).glob("train_*.bin"))
        if not shards:
            raise FileNotFoundError(f"No train_*.bin shards in {self.train_cfg.shards_dir}")
        train_ds = MemmapTokenDataset(shards, seq_len=self.train_cfg.seq_len)
        val_ds = MemmapTokenDataset([self.train_cfg.val_path], seq_len=self.train_cfg.seq_len)

        train_sampler: DistributedSampler | None = None
        val_sampler: DistributedSampler | None = None
        if self.is_ddp:
            train_sampler = DistributedSampler(
                train_ds,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                seed=self.train_cfg.seed,
                drop_last=True,
            )
            train_sampler.set_epoch(self.epoch)
            val_sampler = DistributedSampler(
                val_ds,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=False,
                drop_last=True,
            )

        g = torch.Generator()
        g.manual_seed(self.train_cfg.seed + self.rank)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            drop_last=True,
            num_workers=self.train_cfg.num_workers,
            pin_memory=(self.device.type == "cuda"),
            generator=g if train_sampler is None else None,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=False,
            sampler=val_sampler,
            drop_last=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        return train_loader, val_loader, train_sampler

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
        eval_gen.manual_seed(12345 + self.rank)

        total_loss = 0.0
        total_ce = 0.0
        n_batches = 0
        per_rank_batches = max(1, math.ceil(self.train_cfg.eval_batches / self.world_size))
        for x, y in val_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
            ):
                loss, ce = self._compute_batch_loss(x, y, eval_generator=eval_gen)
            total_loss += float(loss.item())
            total_ce += float(ce.item())
            n_batches += 1
            if n_batches >= per_rank_batches:
                break

        if self.is_ddp:
            stats = torch.tensor([total_loss, total_ce, float(n_batches)], device=self.device, dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            total_loss, total_ce = float(stats[0].item()), float(stats[1].item())
            denom = max(float(stats[2].item()), 1.0)
        else:
            denom = float(max(n_batches, 1))

        self.model.train()
        avg_loss = total_loss / denom
        avg_ce = total_ce / denom
        return {
            "val_loss": avg_loss,
            "val_ce": avg_ce,
            "val_ppl": math.exp(min(avg_ce, 20.0)),
        }

    def save_checkpoint(self, filename: str, val_loss: float | None = None, elapsed_total: float = 0.0) -> Path:
        ckpt_path = self.out_dir / filename
        if not self.is_main:
            return ckpt_path
        tmp = ckpt_path.with_suffix(".pt.tmp")
        payload = {
            "model_state": self.raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "muon_state": self.muon_optimizer.state_dict() if self.muon_optimizer is not None else None,
            "scaler_state": self.scaler.state_dict() if self.use_fp16 else None,
            "model_cfg": self.model_cfg.to_dict(),
            "train_cfg": self.train_cfg.to_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "tokens_seen": self.step * self.tokens_per_step,
            "elapsed_total_s": elapsed_total,
            "best_val_loss": self.best_val_loss,
            "val_loss": val_loss,
            "rng_cpu": torch.get_rng_state(),
        }
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.muon_optimizer is not None and ckpt.get("muon_state") is not None:
            self.muon_optimizer.load_state_dict(ckpt["muon_state"])
        if self.use_fp16 and ckpt.get("scaler_state") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state"])
        self.step = int(ckpt["step"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.elapsed_prior = float(ckpt.get("elapsed_total_s", 0.0))
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if ckpt.get("rng_cpu") is not None and not self.is_ddp:
            torch.set_rng_state(ckpt["rng_cpu"].cpu())

    def _should_stop_wall_clock(self, t_start: float) -> bool:
        if self.train_cfg.max_wall_seconds is None:
            return False
        hit = (time.perf_counter() - t_start) >= float(self.train_cfg.max_wall_seconds)
        if not self.is_ddp:
            return hit
        flag = torch.tensor([1 if hit else 0], device=self.device, dtype=torch.int32)
        dist.broadcast(flag, src=0)
        return bool(flag.item())

    def train(self, resume_path: str | Path | None = None) -> dict[str, Any]:
        if resume_path is not None and Path(resume_path).exists():
            self.load_checkpoint(resume_path)
            if self.is_main:
                print(
                    f"[RESUME] Loaded {resume_path} at step={self.step} "
                    f"(epoch={self.epoch}, best_val={self.best_val_loss:.4f})",
                    flush=True,
                )

        start_step = self.step
        train_loader, val_loader, train_sampler = self._build_loaders()
        train_iter = iter(train_loader)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        variant = model_variant_name(self.model_cfg, optimizer_name=self.optimizer_name)
        amp_label = "bf16" if self.use_bf16 else ("fp16" if self.use_fp16 else "fp32")
        if self.is_main:
            print(
                f"[INIT] run={self.train_cfg.run_name} variant={variant} opt={self.optimizer_name} seed={self.train_cfg.seed} "
                f"params={self.param_count:,} amp={amp_label} world_size={self.world_size} "
                f"bs={self.train_cfg.batch_size} ga={self.train_cfg.grad_accum} "
                f"tok/step={self.tokens_per_step:,} total_steps={self.total_steps:,}",
                flush=True,
            )

        self.model.train()
        t_start = time.perf_counter()
        t_window = t_start
        running_loss = 0.0
        running_ce = 0.0
        running_steps = 0
        last_val: dict[str, float] = {}
        stopped_early = False

        while self.step < self.total_steps:
            if self._should_stop_wall_clock(t_start):
                stopped_early = True
                elapsed_total = self.elapsed_prior + (time.perf_counter() - t_start)
                if self.is_main:
                    print(
                        f"[WALL-STOP] Reached max_wall_seconds={self.train_cfg.max_wall_seconds}s "
                        f"at step={self.step}/{self.total_steps}; saving last.pt safely.",
                        flush=True,
                    )
                    self.save_checkpoint(
                        "last.pt", val_loss=last_val.get("val_loss"), elapsed_total=elapsed_total
                    )
                if self.is_ddp:
                    dist.barrier()
                break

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
            if self.muon_optimizer is not None:
                for pg in self.muon_optimizer.param_groups:
                    pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            if self.muon_optimizer is not None:
                self.muon_optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_ce = 0.0

            for micro_idx in range(self.train_cfg.grad_accum):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    self.epoch += 1
                    if train_sampler is not None:
                        train_sampler.set_epoch(self.epoch)
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)

                sync_ctx = (
                    self.model.no_sync()
                    if (self.is_ddp and micro_idx < self.train_cfg.grad_accum - 1)
                    else nullcontext()
                )
                with sync_ctx:
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                    ):
                        loss, ce = self._compute_batch_loss(x, y)
                        scaled_loss = loss / float(self.train_cfg.grad_accum)
                    self.scaler.scale(scaled_loss).backward()

                step_loss += float(loss.item()) / float(self.train_cfg.grad_accum)
                step_ce += float(ce.item()) / float(self.train_cfg.grad_accum)

            self.scaler.unscale_(self.optimizer)
            if self.muon_optimizer is not None:
                self.scaler.unscale_(self.muon_optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.train_cfg.grad_clip).item()
            )
            self.scaler.step(self.optimizer)
            if self.muon_optimizer is not None:
                self.scaler.step(self.muon_optimizer)
            self.scaler.update()

            self.step += 1
            running_loss += step_loss
            running_ce += step_ce
            running_steps += 1

            if self.is_main and (
                self.step % self.train_cfg.log_every == 0 or self.step == 1 or self.step == self.total_steps
            ):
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
                elapsed_total = self.elapsed_prior + (time.perf_counter() - t_start)
                if is_best:
                    self.best_val_loss = last_val["val_loss"]
                    if self.is_main:
                        self.save_checkpoint("best.pt", val_loss=last_val["val_loss"], elapsed_total=elapsed_total)
                if self.is_main:
                    print(
                        f"[VAL  {self.step:>5d}] val_loss={last_val['val_loss']:.4f} "
                        f"val_ce={last_val['val_ce']:.4f} val_ppl={last_val['val_ppl']:.2f}"
                        f"{' *BEST*' if is_best else ''}",
                        flush=True,
                    )

            if self.step % self.train_cfg.save_every == 0 or self.step == self.total_steps:
                elapsed_total = self.elapsed_prior + (time.perf_counter() - t_start)
                if self.is_main:
                    self.save_checkpoint("last.pt", val_loss=last_val.get("val_loss"), elapsed_total=elapsed_total)
                if self.is_ddp:
                    dist.barrier()

        segment_elapsed = time.perf_counter() - t_start
        total_elapsed = self.elapsed_prior + segment_elapsed
        segment_tokens = (self.step - start_step) * self.tokens_per_step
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
            "variant": variant,
            "optimizer": self.optimizer_name,
            "seed": self.train_cfg.seed,
            "amp_dtype": amp_label,
            "world_size": self.world_size,
            "params": self.param_count,
            "steps": self.step,
            "total_steps": self.total_steps,
            "tokens_seen": tokens_seen,
            "completed": not stopped_early and self.step >= self.total_steps,
            "stopped_early": stopped_early,
            "seq_len": self.train_cfg.seq_len,
            "batch_size": self.train_cfg.batch_size,
            "grad_accum": self.train_cfg.grad_accum,
            "block_size": self.model_cfg.block_size if self.model_cfg.arch == "block_mdlm" else None,
            "loss_weighting": self.model_cfg.loss_weighting if self.model_cfg.arch == "block_mdlm" else "ce",
            "elapsed_seconds": round(total_elapsed, 2),
            "segment_elapsed_seconds": round(segment_elapsed, 2),
            "segment_tok_per_sec": round(segment_tokens / max(segment_elapsed, 1e-6), 1),
            "avg_tok_per_sec": round(tokens_seen / max(total_elapsed, 1e-6), 1),
            "peak_vram_gb": peak_vram,
            "best_val_loss": round(self.best_val_loss, 4) if self.best_val_loss < float("inf") else None,
            "final_val": {k: round(v, 4) for k, v in last_val.items()},
            "output_dir": str(self.out_dir),
        }
        if self.is_main:
            if summary["completed"]:
                _append_jsonl(self.train_cfg.runs_jsonl, summary)
            (self.out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            tag = "PAUSED" if stopped_early else "DONE"
            print(f"[{tag}] {json.dumps(summary, ensure_ascii=False)}", flush=True)
        return summary
