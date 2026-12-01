"""
Trainer
========
Orchestrates model training, validation, checkpointing, and early stopping
for the DmdtViT period-regression pipeline.

This module is not invoked directly. The entry point is train.py at the
project root, which handles argument parsing and config assembly.

Experiment output layout
------------------------
    runs/{experiment.name}/
    ├── config.yaml            effective config after all CLI overrides applied
    ├── train_log.txt          full structured log (also echoed to stdout)
    ├── history.csv            one row per epoch; val columns empty on skipped epochs
    └── checkpoints/
        ├── best.pt            best model by the monitored metric
        └── epoch_{N:04d}.pt   periodic snapshots every --save-every epochs

Design notes
------------
- Trainer.__init__ accepts a pre-assembled config dict so train.py can apply
  CLI overrides before the Trainer ever sees it.
- Validation is run every eval_every epochs (default 10) and on the final epoch.
  All other epochs only run the train pass — faster iteration for large datasets.
- Early stopping patience counts eval-epoch intervals without improvement.
- Periodic checkpoint snapshots fire independently of eval schedule.
- history.csv columns are fixed at training start; val columns are empty strings
  on non-eval epochs so pandas can load the file cleanly with pd.to_numeric.
"""

from __future__ import annotations

import csv
import logging
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from dmdt_period.data.make_dataloader import LoaderConfig, DmdtConfig, WaveletConfig, LsConfig, build_dataloaders
from dmdt_period.model.dmdtnet import DmdtViT, ViTConfig
from dmdt_period.model.losses import CombinedLoss, LossConfig
from dmdt_period.processor.metrics import compute_period_metrics, prefix_metrics


# ─────────────────────────────────────────────────────────────────────────────
# CSV schema  —  fixed at module level so the header is always consistent
# ─────────────────────────────────────────────────────────────────────────────

_METRIC_KEYS: List[str] = [
    "loss_total", "loss_period", "loss_supcon", "loss_aux", "loss_pdm",
    "mae_log", "rmse_log", "mae_days", "mre",
    "within_10pct", "within_20pct",
]
_CSV_COLUMNS: List[str] = (
    ["epoch", "lr"]
    + [f"train/{k}" for k in _METRIC_KEYS]
    + [f"val/{k}"   for k in _METRIC_KEYS]
)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_cuda_performance(train_cfg: Dict[str, Any]) -> None:
    if not torch.cuda.is_available():
        return

    allow_tf32 = bool(train_cfg.get("allow_tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if allow_tf32 and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    torch.backends.cudnn.benchmark = bool(train_cfg.get("cudnn_benchmark", True))


def _fmt_seconds(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────


def _raw_kw(batch):
    """Raw light curves for input_mode "raw" models; absent (no kwarg) for every other run."""
    if "times_raw" in batch:
        return {"raw": (batch["times_raw"], batch["mag"], batch["obs_mask"])}
    return {}

class Trainer:
    """
    Full training loop for DmdtViT.

    Parameters
    ----------
    cfg : dict
        Fully assembled config dict (train.py applies CLI overrides before
        passing it here). Saved verbatim to runs/{name}/config.yaml.
    eval_every : int
        Run validation every this many epochs (and always on the final epoch).
    """

    def __init__(self, cfg: Dict[str, Any], eval_every: int = 10):
        self.cfg        = cfg
        self.eval_every = eval_every

        exp_cfg         = cfg["experiment"]
        self.exp_name   = exp_cfg["name"]
        self.out_dir    = Path(exp_cfg["output_dir"]) / self.exp_name
        self.device     = _resolve_device(exp_cfg.get("device", "auto"))
        self.log_period: bool = cfg["dataloader"].get("log_period", True)

        _seed_everything(exp_cfg.get("seed", 42))
        _configure_cuda_performance(cfg.get("training", {}))

        self._setup_dirs()
        self._setup_logging()
        self._build_dataloaders()
        self._build_model()
        self._build_loss()
        self._build_optimizer_and_scheduler()

        self.use_amp = (self.device.type == "cuda")
        self.scaler  = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.log.info(f"Device        : {self.device}")
        self.log.info(f"AMP           : {'enabled' if self.use_amp else 'disabled (CPU)'}")
        self.log.info(f"Model params  : {self._model_param_count:,}")
        self.log.info(f"Train batches : {len(self.train_loader)}")
        self.log.info(f"Eval every    : {self.eval_every} epochs")
        self.log.info(
            f"CUDA perf     : tf32={torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else 'n/a'}  "
            f"cudnn_benchmark={torch.backends.cudnn.benchmark}"
        )

        # ── Training state ────────────────────────────────────────────────────
        self.start_epoch  = 0
        self.best_metric  = float("inf") if self._monitor_mode == "min" else -float("inf")
        self.patience_ctr = 0

    # ─── Setup ────────────────────────────────────────────────────────────────

    def _setup_dirs(self) -> None:
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Save the fully-resolved config (with all CLI overrides applied)
        with open(self.out_dir / "config.yaml", "w") as fh:
            yaml.dump(self.cfg, fh, default_flow_style=False, sort_keys=False)

    def _setup_logging(self) -> None:
        log_path = self.out_dir / "train_log.txt"

        # Clear any handlers left from a previous Trainer instance in the same process
        root = logging.getLogger()
        root.handlers.clear()

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_path, mode="a"),
            ],
        )
        self.log = logging.getLogger(__name__)
        self.log.info(f"Experiment    : {self.exp_name}")
        self.log.info(f"Output dir    : {self.out_dir}")
        self.log.info(f"Log file      : {log_path}")

    def _build_dataloaders(self) -> None:
        dl_raw   = self.cfg["dataloader"]
        dmdt_raw = dl_raw.pop("dmdt", {})
        ls_raw   = dl_raw.pop("ls",   {})
        wav_raw  = dl_raw.pop("wavelet", {})
        dmdt_cfg = DmdtConfig(**dmdt_raw) if dmdt_raw else DmdtConfig()
        ls_cfg   = LsConfig(**ls_raw)     if ls_raw   else LsConfig()
        wav_cfg  = WaveletConfig(**wav_raw) if wav_raw else WaveletConfig()
        loader_cfg = LoaderConfig(dmdt=dmdt_cfg, ls=ls_cfg, wavelet=wav_cfg, **dl_raw)
        dl_raw["dmdt"]    = dmdt_raw   # restore (pop mutates in-place)
        dl_raw["ls"]      = ls_raw
        dl_raw["wavelet"] = wav_raw

        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(loader_cfg)
        self.log.info(
            f"Splits        : train={len(self.train_loader.dataset):,}  "
            f"val={len(self.val_loader.dataset):,}  "
            f"test={len(self.test_loader.dataset):,}"
        )

    def _build_model(self) -> None:
        model = DmdtViT(ViTConfig(**self.cfg["model"])).to(self.device)
        mae_path = self.cfg.get("training", {}).get("mae_pretrained_path")
        if mae_path:
            self._load_mae_encoder(model, mae_path)
        self._model_param_count = model.count_parameters()
        self._no_weight_decay = set(model.no_weight_decay_params())
        self.model = model
        if bool(self.cfg.get("training", {}).get("compile_model", False)):
            if not hasattr(torch, "compile"):
                raise RuntimeError("training.compile_model=true requires PyTorch 2.0+.")
            self.log.info("Compiling model with torch.compile(mode='reduce-overhead')...")
            self.model = torch.compile(self.model, mode="reduce-overhead")

    def _load_mae_encoder(self, model: DmdtViT, checkpoint_path: str) -> None:
        path = Path(checkpoint_path).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        if not path.exists():
            raise FileNotFoundError(f"MAE pretrained checkpoint not found: {path}")

        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location=self.device)

        if "encoder_state_dict_for_dmdt_vit" in checkpoint:
            encoder_state = checkpoint["encoder_state_dict_for_dmdt_vit"]
        else:
            encoder_state = {
                key: value
                for key, value in checkpoint.get("model_state_dict", checkpoint).items()
                if key.startswith(("patch_embed.", "pos_embed.", "blocks.", "norm."))
            }
        if not encoder_state:
            raise ValueError(
                f"Checkpoint {path} does not contain transferable MAE encoder weights."
            )

        missing, unexpected = model.load_state_dict(encoder_state, strict=False)
        if unexpected:
            raise RuntimeError(
                f"Unexpected MAE encoder keys while loading {path}: {unexpected[:10]}"
            )

        loaded_keys = [
            key for key in encoder_state
            if key.startswith(("patch_embed.", "pos_embed.", "blocks.", "norm."))
        ]
        self.log.info(f"Loaded MAE encoder weights from: {path}")
        self.log.info(
            f"MAE transfer    : loaded {len(loaded_keys)} dm-dt encoder tensors; "
            f"left {len(missing)} supervised/LS tensors randomly initialised"
        )

    def _build_loss(self) -> None:
        loss_cfg = LossConfig(**self.cfg["loss"])
        # HL-Gauss shares its bin grid with the model's period head so the soft
        # labels and the decode use identical bins. Pull (edges, sigma) from the
        # head (unwrapping torch.compile if present).
        period_grid = None
        if loss_cfg.period_loss == "hlgauss":
            core = getattr(self.model, "_orig_mod", self.model)
            head = core.period_head
            period_grid = (head.edges.detach().clone(), head.sigma)
        self.loss_fn = CombinedLoss(loss_cfg, period_grid=period_grid)

    def _build_optimizer_and_scheduler(self) -> None:
        train_cfg = self.cfg["training"]
        opt_cfg   = train_cfg["optimizer"]
        sched_cfg = train_cfg["scheduler"]

        self.grad_clip    = float(train_cfg.get("grad_clip", 1.0))
        self.total_epochs = int(train_cfg["epochs"])
        warmup_epochs     = int(train_cfg.get("warmup_epochs", 5))

        ckpt_cfg           = self.cfg.get("checkpoint", {})
        self._save_every   = int(ckpt_cfg.get("save_every", 10))
        self._patience     = int(ckpt_cfg.get("patience", 25))
        self._monitor_key  = ckpt_cfg.get("monitor", "val/mae_log")
        self._monitor_mode = ckpt_cfg.get("mode", "min")

        opt_name = str(opt_cfg.get("name", "AdamW")).lower()
        if opt_name == "adamw":
            weight_decay = float(opt_cfg.get("weight_decay", 0.05))
            no_wd = getattr(self, "_no_weight_decay", set())
            decay_params = []
            no_decay_params = []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                clean_name = name.removeprefix("_orig_mod.")
                if clean_name in no_wd:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            self.optimizer = AdamW(
                [
                    {"params": decay_params, "weight_decay": weight_decay},
                    {"params": no_decay_params, "weight_decay": 0.0},
                ],
                lr=float(opt_cfg["lr"]),
                betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
            )
        elif opt_name == "sgd":
            self.optimizer = SGD(
                self.model.parameters(),
                lr=float(opt_cfg["lr"]),
                weight_decay=float(opt_cfg.get("weight_decay", 1e-3)),
                momentum=float(opt_cfg.get("momentum", 0.9)),
                nesterov=bool(opt_cfg.get("nesterov", True)),
            )
        else:
            raise ValueError(f"Unsupported optimizer '{opt_cfg.get('name')}'. Use AdamW or SGD.")
        warmup = LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=max(warmup_epochs, 1),
        )
        sched_name = str(sched_cfg.get("name", "CosineAnnealingWarmRestarts")).lower()
        eta_min = float(sched_cfg.get("eta_min", 1e-6))
        if sched_name == "cosineannealinglr":
            # Single-cycle cosine decay: no warm restarts. T_max
            # defaults to the post-warmup span so LR decays once to eta_min.
            t_max = int(sched_cfg.get("T_max", max(self.total_epochs - warmup_epochs, 1)))
            cosine = CosineAnnealingLR(self.optimizer, T_max=t_max, eta_min=eta_min)
        else:
            cosine = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=int(sched_cfg.get("T_0", 20)),
                T_mult=int(sched_cfg.get("T_mult", 2)),
                eta_min=eta_min,
            )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    # ─── Checkpoint I/O ───────────────────────────────────────────────────────

    def _save_checkpoint(
        self,
        epoch:    int,
        metrics:  Dict[str, float],
        is_best:  bool,
        periodic: bool,
    ) -> None:
        state = {
            "epoch":                epoch,
            "model_state_dict":     self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric":          self.best_metric,
            "metrics":              metrics,
            "config":               self.cfg,
        }
        if is_best:
            torch.save(state, self.ckpt_dir / "best.pt")
            self.log.info(f"  → best.pt saved  ({self._monitor_key}={self.best_metric:.5f})")
        if periodic:
            path = self.ckpt_dir / f"epoch_{epoch + 1:04d}.pt"
            torch.save(state, path)
            self.log.info(f"  → snapshot saved: {path.name}")

    def load_checkpoint(self, path: str) -> None:
        """Restore full training state from a checkpoint. Call before train()."""
        self.log.info(f"Resuming from  : {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch  = ckpt["epoch"] + 1
        self.best_metric  = ckpt["best_metric"]
        self.log.info(
            f"Resumed at epoch {self.start_epoch}  "
            f"best {self._monitor_key}={self.best_metric:.5f}"
        )

    # ─── Per-epoch passes ─────────────────────────────────────────────────────

    def _batch_to_device(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()

        running      = defaultdict(float)
        all_preds:   list = []
        all_targets: list = []
        n_batches    = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1:03d}/{self.total_epochs} [train]",
            leave=False,
            unit="batch",
            dynamic_ncols=True,
        )
        
        for batch in pbar:
            batch = self._batch_to_device(batch)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=self.use_amp):
                outputs      = self.model(batch["histogram"], batch["ls_spectrum"], **_raw_kw(batch))
                total, comps = self.loss_fn(outputs, batch)

            self.scaler.scale(total).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            for k, v in comps.items():
                running[k] += v

            # Avoid 0-d arrays when batch size == 1 (np.concatenate would fail).
            all_preds.append(outputs["period_pred"].reshape(-1).detach().cpu().numpy())
            all_targets.append(batch["period"].cpu().numpy())
            n_batches += 1

            pbar.set_postfix(
                loss=f"{comps['loss_total']:.4f}",
                period=f"{comps['loss_period']:.4f}",
            )

        avg = {k: v / n_batches for k, v in running.items()}
        avg.update(
            compute_period_metrics(
                np.concatenate(all_preds),
                np.concatenate(all_targets),
                log_period=self.log_period,
            )
        )
        return prefix_metrics(avg, "train")

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader, split: str) -> Dict[str, float]:
        self.model.eval()

        running      = defaultdict(float)
        all_preds:   list = []
        all_targets: list = []
        n_batches    = 0

        pbar = tqdm(
            loader,
            desc=f"  [{split}]",
            leave=False,
            unit="batch",
            dynamic_ncols=True,
        )
        for batch in pbar:
            batch = self._batch_to_device(batch)
            outputs  = self.model(batch["histogram"], batch["ls_spectrum"], **_raw_kw(batch))
            _, comps = self.loss_fn(outputs, batch)

            for k, v in comps.items():
                running[k] += v

            # Avoid 0-d arrays when batch size == 1 (np.concatenate would fail).
            all_preds.append(outputs["period_pred"].reshape(-1).cpu().numpy())
            all_targets.append(batch["period"].cpu().numpy())
            n_batches += 1

        avg = {k: v / n_batches for k, v in running.items()}
        avg.update(
            compute_period_metrics(
                np.concatenate(all_preds),
                np.concatenate(all_targets),
                log_period=self.log_period,
            )
        )
        return prefix_metrics(avg, split)

    # ─── Logging & CSV ────────────────────────────────────────────────────────

    def _log_epoch(
        self,
        epoch:   int,
        train_m: Dict[str, float],
        val_m:   Optional[Dict[str, float]],
        is_best: bool,
        elapsed: float,
        eta_sec: Optional[float] = None,
    ) -> None:
        lr      = self.optimizer.param_groups[0]["lr"]
        star    = "  ★ best" if is_best else ""
        eta_str = f"  ETA {_fmt_seconds(eta_sec)}" if eta_sec is not None and eta_sec > 0 else ""

        if val_m is not None:
            val_str = (
                f"| val loss={val_m['val/loss_total']:.4f} "
                f"(P{val_m['val/loss_period']:.3f} S{val_m['val/loss_supcon']:.3f} "
                f"A{val_m['val/loss_aux']:.3f})  "
                f"mae_log={val_m['val/mae_log']:.4f}  "
                f"w20={val_m['val/within_20pct']:.3f} "
            )
        else:
            val_str = "| val=(skipped) "

        self.log.info(
            f"Epoch {epoch+1:03d}/{self.total_epochs}  "
            f"lr={lr:.2e}  "
            f"| train loss={train_m['train/loss_total']:.4f} "
            f"(P{train_m['train/loss_period']:.3f} S{train_m['train/loss_supcon']:.3f} "
            f"A{train_m['train/loss_aux']:.3f})  "
            f"mae_log={train_m['train/mae_log']:.4f}  "
            f"{val_str}"
            f"| {elapsed:.1f}s{eta_str}{star}"
        )

    def _write_history_row(
        self,
        epoch:   int,
        train_m: Dict[str, float],
        val_m:   Optional[Dict[str, float]],
    ) -> None:
        lr  = self.optimizer.param_groups[0]["lr"]
        row: Dict[str, Any] = {"epoch": epoch + 1, "lr": lr}
        row.update(train_m)
        if val_m is not None:
            row.update(val_m)
        # Absent val columns → empty string so pandas reads them as NaN
        for col in _CSV_COLUMNS:
            row.setdefault(col, "")

        csv_path    = self.out_dir / "history.csv"
        write_hdr   = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
            if write_hdr:
                writer.writeheader()
            writer.writerow({k: row[k] for k in _CSV_COLUMNS})

    # ─── Early stopping ───────────────────────────────────────────────────────

    def _is_improvement(self, current: float) -> bool:
        if self._monitor_mode == "min":
            return current < self.best_metric
        return current > self.best_metric

    # ─── Main loop ────────────────────────────────────────────────────────────

    def train(self, resume_from: Optional[str] = None) -> None:
        """
        Run the full training loop.

        Parameters
        ----------
        resume_from : str, optional
            Path to a checkpoint file to resume from.
        """
        if resume_from:
            self.load_checkpoint(resume_from)

        self.log.info(
            f"Training      : {self.total_epochs} epochs  "
            f"(start={self.start_epoch}, "
            f"eval_every={self.eval_every}, "
            f"save_every={self._save_every}, "
            f"patience={self._patience})"
        )

        t_train_start = time.perf_counter()

        for epoch in range(self.start_epoch, self.total_epochs):
            t0 = time.perf_counter()

            train_metrics = self._train_epoch(epoch)

            # ── Decide whether to evaluate this epoch ─────────────────────────
            is_final_epoch = (epoch + 1 == self.total_epochs)
            do_eval        = ((epoch + 1) % self.eval_every == 0) or is_final_epoch

            val_metrics = self._eval_epoch(self.val_loader, "val") if do_eval else None

            self.scheduler.step()

            # ── Checkpointing & early stopping (only on eval epochs) ──────────
            is_best  = False
            periodic = ((epoch + 1) % self._save_every == 0)

            if do_eval:
                monitor_val = val_metrics[self._monitor_key]
                is_best     = self._is_improvement(monitor_val)

                if is_best:
                    self.best_metric  = monitor_val
                    self.patience_ctr = 0
                else:
                    self.patience_ctr += 1

                self._save_checkpoint(epoch, val_metrics, is_best, periodic)

            elif periodic:
                # Save snapshot even on non-eval epochs
                self._save_checkpoint(epoch, {}, is_best=False, periodic=True)

            elapsed      = time.perf_counter() - t0
            epochs_done  = epoch - self.start_epoch + 1
            epochs_left  = self.total_epochs - epoch - 1
            avg_sec      = (time.perf_counter() - t_train_start) / epochs_done
            eta_sec      = avg_sec * epochs_left if epochs_left > 0 else 0.0
            self._log_epoch(epoch, train_metrics, val_metrics, is_best, elapsed, eta_sec)
            self._write_history_row(epoch, train_metrics, val_metrics)

            # Early stopping is disabled when patience <= 0 (always train
            # the full schedule so the long cosine decay reaches eta_min).
            if do_eval and self._patience > 0 and self.patience_ctr >= self._patience:
                self.log.info(
                    f"Early stopping at epoch {epoch+1}  "
                    f"(no improvement for {self._patience} eval cycles = "
                    f"{self._patience * self.eval_every} epochs)."
                )
                break

        total_elapsed = time.perf_counter() - t_train_start
        self.log.info(f"Total training time: {_fmt_seconds(total_elapsed)}")

        # ── Final test evaluation using best checkpoint ────────────────────────
        best_ckpt = self.ckpt_dir / "best.pt"
        if best_ckpt.exists():
            self.log.info("Loading best checkpoint for final test evaluation...")
            ckpt = torch.load(best_ckpt, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
        else:
            self.log.warning("No best.pt found — evaluating with current weights.")

        test_metrics = self._eval_epoch(self.test_loader, "test")
        self.log.info(
            f"Test  "
            f"mae_log={test_metrics['test/mae_log']:.4f}  "
            f"mre={test_metrics['test/mre']:.4f}  "
            f"within_10pct={test_metrics['test/within_10pct']:.3f}  "
            f"within_20pct={test_metrics['test/within_20pct']:.3f}"
        )
        self.log.info("Done.")
