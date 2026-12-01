"""
train.py  —  Entry point for DmdtViT training
=============================================
Loads configs/v7_seed42.yaml, applies any CLI overrides, then hands off to
processor.Trainer.  All heavy lifting lives in processor/trainer.py.

Usage examples
--------------
# Basic run with defaults
python train.py

# Custom experiment name + faster evaluation
python train.py --name my_run --eval-every 5

# Override learning rate and batch size from the command line
python train.py --lr 5e-4 --batch-size 128

# Resume an interrupted run
python train.py --name my_run --resume runs/my_run/checkpoints/best.pt

# Full control
python train.py \\
    --config  configs/v7_seed42.yaml \\
    --name    ablation_no_supcon \\
    --epochs  200 \\
    --lr      3e-4 \\
    --batch-size 32 \\
    --workers 8 \\
    --save-every 20 \\
    --eval-every 10 \\
    --patience   30 \\
    --device  cuda
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

# Make the release root importable so `dmdt_period...` resolves no
# matter where this script is launched from (running `python .../train.py` only
# puts the script's own dir on sys.path, not the release root).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_yaml(path: str) -> Dict[str, Any]:
    from dmdt_period.paths import resolve_roots
    with open(path) as fh:
        return resolve_roots(yaml.safe_load(fh))


def _apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    """
    Mutate cfg in-place to apply CLI overrides.
    Only overrides values that were explicitly passed (not left as None).
    """
    exp   = cfg.setdefault("experiment", {})
    dl    = cfg.setdefault("dataloader", {})
    train = cfg.setdefault("training", {})
    ckpt  = cfg.setdefault("checkpoint", {})
    opt   = train.setdefault("optimizer", {})

    if args.name       is not None:  exp["name"]        = args.name
    if args.output_dir is not None:  exp["output_dir"]  = args.output_dir
    if args.device     is not None:  exp["device"]      = args.device
    if args.epochs     is not None:  train["epochs"]    = args.epochs
    if args.lr         is not None:  opt["lr"]          = args.lr
    if args.batch_size is not None:  dl["batch_size"]   = args.batch_size
    if args.workers    is not None:  dl["num_workers"]  = args.workers
    if args.patience   is not None:  ckpt["patience"]   = args.patience
    if args.save_every is not None:  ckpt["save_every"] = args.save_every
    if args.mae_pretrained is not None:
        train["mae_pretrained_path"] = args.mae_pretrained


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Train DmdtViT on synthetic light curves.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Core ──────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--config", default="configs/v7_seed42.yaml", metavar="YAML",
        help="Path to the consolidated training config file.",
    )
    parser.add_argument(
        "--resume", default=None, metavar="CKPT",
        help="Path to a checkpoint (.pt) to resume training from.",
    )

    # ── Experiment ────────────────────────────────────────────────────────────
    exp = parser.add_argument_group("experiment")
    exp.add_argument(
        "--name", default=None, metavar="STR",
        help="Override experiment name (determines output subdirectory).",
    )
    exp.add_argument(
        "--output-dir", default=None, dest="output_dir", metavar="PATH",
        help="Override base output directory (runs saved to PATH/name/).",
    )
    exp.add_argument(
        "--device", default=None, choices=["auto", "cuda", "cpu"],
        help="Override compute device.",
    )

    # ── Training hyper-parameters ─────────────────────────────────────────────
    hp = parser.add_argument_group("hyper-parameters")
    hp.add_argument(
        "--epochs", type=int, default=None, metavar="N",
        help="Override total number of training epochs.",
    )
    hp.add_argument(
        "--lr", type=float, default=None, metavar="LR",
        help="Override initial learning rate.",
    )
    hp.add_argument(
        "--batch-size", type=int, default=None, dest="batch_size", metavar="N",
        help="Override DataLoader batch size.",
    )
    hp.add_argument(
        "--workers", type=int, default=None, metavar="N",
        help="Override DataLoader num_workers.",
    )
    hp.add_argument(
        "--patience", type=int, default=None, metavar="N",
        help="Override early stopping patience (in eval-epoch units).",
    )
    hp.add_argument(
        "--mae-pretrained", type=str, default=None, metavar="CKPT",
        help="Load dm-dt encoder weights from a MAE pretraining checkpoint before supervised fine-tuning.",
    )

    # ── Loop controls ─────────────────────────────────────────────────────────
    loop = parser.add_argument_group("loop control")
    loop.add_argument(
        "--save-every", type=int, default=None, dest="save_every", metavar="N",
        help="Save a checkpoint snapshot every N epochs.",
    )
    loop.add_argument(
        "--eval-every", type=int, default=10, dest="eval_every", metavar="N",
        help="Run validation every N epochs (and always on the final epoch).",
    )

    return parser


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    if not Path(args.config).exists():
        parser.error(f"Config file not found: {args.config}")

    cfg = _load_yaml(args.config)
    _apply_overrides(cfg, args)

    # Late import keeps --help fast and surfaces import errors cleanly
    from dmdt_period.processor.trainer import Trainer

    trainer = Trainer(cfg=cfg, eval_every=args.eval_every)
    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()
