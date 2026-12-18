"""Training loop: AMP, gradient accumulation, cosine LR schedule, eval, and checkpointing."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cellogpt.config import Config, TrainConfig
from cellogpt.model import CelloGPT
from cellogpt.train.dataset import TokenShardDataset


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup for `warmup_steps`, then cosine decay to `min_lr`."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.min_lr
    decay_steps = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


def build_optimizer(model: CelloGPT, cfg: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    """AdamW with weight decay only on >=2D parameters (excluding RMSNorm weights)."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=cfg.betas, eps=cfg.eps, fused=use_fused)


def _amp_context(device: torch.device, precision: str):
    if precision == "float32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    if device.type == "mps" and precision == "bfloat16":
        return torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    return nullcontext()


class Trainer:
    def __init__(
        self,
        cfg: Config,
        model: CelloGPT,
        train_ds: TokenShardDataset,
        val_ds: TokenShardDataset | None = None,
        on_checkpoint: Callable[[Path, Path], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.model = model.to(self.device)
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.on_checkpoint = on_checkpoint

        self.optimizer = build_optimizer(self.model, cfg.train, self.device)
        use_scaler = self.device.type == "cuda" and cfg.train.precision == "float16"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        self.step = 0
        self.best_val_loss = float("inf")

        self.ckpt_dir = Path(cfg.paths.ckpt_dir)
        self.log_dir = Path(cfg.paths.log_dir)
        self.metrics_path = self.log_dir / "train_metrics.jsonl"

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "step": self.step,
            "best_val_loss": self.best_val_loss,
            "config": self.cfg.to_dict(),
        }
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def resume(self, path: str | Path) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.step = int(ckpt["step"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float]:
        """Evaluate on non-overlapping validation chunks. Returns (val_loss, val_ppl)."""
        if self.val_ds is None:
            return float("nan"), float("nan")
        self.model.eval()
        loader = DataLoader(self.val_ds, batch_size=self.cfg.train.micro_batch_size, shuffle=False)
        total_loss = 0.0
        total_tokens = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            with _amp_context(self.device, self.cfg.train.precision):
                _, loss, _ = self.model(x, targets=y)
            assert loss is not None
            n_tok = y.numel()
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
        self.model.train()
        avg_loss = total_loss / max(1, total_tokens)
        ppl = math.exp(min(avg_loss, 20.0))
        return avg_loss, ppl

    def _log_metric(self, record: dict) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _infinite_batches(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.train.micro_batch_size,
            shuffle=True,
            drop_last=False,
        )

    def train(self, save_checkpoints: bool = True, log_metrics: bool = True) -> dict[str, float]:
        """Run training until `cfg.train.max_steps`. Returns final summary metrics."""
        tcfg = self.cfg.train
        torch.manual_seed(tcfg.seed)
        self.model.train()

        loader = self._infinite_batches()
        batch_iter = iter(loader)

        def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal batch_iter
            try:
                return next(batch_iter)
            except StopIteration:
                batch_iter = iter(loader)
                return next(batch_iter)

        last_train_loss = float("nan")
        last_val_loss = float("nan")
        last_val_ppl = float("nan")
        t0 = time.perf_counter()

        while self.step < tcfg.max_steps:
            lr = get_lr(self.step, tcfg)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(tcfg.grad_accum_steps):
                x, y = next_batch()
                x, y = x.to(self.device), y.to(self.device)
                with _amp_context(self.device, tcfg.precision):
                    _, loss, _ = self.model(x, targets=y)
                    assert loss is not None
                    scaled = loss / tcfg.grad_accum_steps
                self.scaler.scale(scaled).backward()
                accum_loss += float(loss.item()) / tcfg.grad_accum_steps

            self.scaler.unscale_(self.optimizer)
            if tcfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), tcfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.step += 1
            last_train_loss = accum_loss

            is_eval = tcfg.eval_interval > 0 and (self.step % tcfg.eval_interval == 0 or self.step == tcfg.max_steps)
            is_ckpt = (
                save_checkpoints
                and tcfg.ckpt_interval > 0
                and (self.step % tcfg.ckpt_interval == 0 or self.step == tcfg.max_steps)
            )

            if is_eval:
                val_loss, val_ppl = self.evaluate()
                last_val_loss, last_val_ppl = val_loss, val_ppl
                elapsed = time.perf_counter() - t0
                rec = {
                    "step": self.step,
                    "lr": lr,
                    "train_loss": round(accum_loss, 5),
                    "val_loss": round(val_loss, 5) if not math.isnan(val_loss) else None,
                    "val_ppl": round(val_ppl, 4) if not math.isnan(val_ppl) else None,
                    "elapsed_s": round(elapsed, 2),
                }
                if log_metrics:
                    self._log_metric(rec)
                if save_checkpoints and not math.isnan(val_loss) and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(self.ckpt_dir / "best_val.pt")

            if is_ckpt:
                self.save_checkpoint(self.ckpt_dir / "latest.pt")
                if self.on_checkpoint is not None:
                    self.on_checkpoint(self.ckpt_dir, self.metrics_path)

        return {
            "step": float(self.step),
            "train_loss": last_train_loss,
            "val_loss": last_val_loss,
            "val_ppl": last_val_ppl,
            "best_val_loss": self.best_val_loss,
        }
