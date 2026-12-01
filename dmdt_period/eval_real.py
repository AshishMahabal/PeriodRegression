"""
Evaluate dmdt_runs (2-ch v3 + sqrt contrast) on the full tess_combined 69k catalog.

The existing 69k cache is density-only (1-ch). This script stacks ch0 from cache
with ch1 = full-LC count-debiased mean-power wavelet (build_ch1_full_gpu), applies
ch1_power sqrt at load time, and runs inference.

Usage (repo root):
    PYTHONPATH=. python eval_tess_69k_2ch.py
    PYTHONPATH=. python eval_tess_69k_2ch.py --limit 500
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from dmdt_period.data.build_ch1_full_gpu import ch1_gpu_full
from dmdt_period.data.make_dataloader import _robust_normalize, _even_subsample_idx
from dmdt_period.model.dmdtnet import DmdtViT, ViTConfig

CACHE_PATH = __import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data") + "/cache_model3_v2_tesscombined_69k_ls27.h5"  # LS grid 0.007-27 d; matches the model PE. Old 0.01-120 cache = cache_model3_v2_tesscombined_69k.h5
TESS_H5 = str(paths.artifact("real_bank"))
CHECKPOINT = (
    __import__("os").environ.get("DMDT_OUTPUT_ROOT", "reproduction_outputs") + "/"
    "runs/tess_dmdt/checkpoints/best.pt"
)
TRAIN_CONFIG = __import__("os").environ.get("DMDT_OUTPUT_ROOT", "reproduction_outputs") + "/configs/train_search_base.yaml"  # 10-class, ls27 grid (default matches CACHE_PATH). For a tuned final model pass --config <that run's config>.
MAX_PERIOD_D = 27.0
CH1_POWER = 0.5   # fallback only; the run config's dataloader.ch1_power wins (trained value)
INFER_BATCH = 256
CH1_SHARD = 4096


def _apply_ch1_power(ch0: np.ndarray, ch1: np.ndarray, power: float) -> np.ndarray:
    """Return (2, H, W) float32 with sqrt contrast on ch1."""
    c1 = np.power(ch1.astype(np.float32), power)
    s = c1.sum()
    if s > 0:
        c1 /= s
    return np.stack([ch0.astype(np.float32), c1], axis=0)


def _compute_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    rel = np.abs(pred - true) / np.maximum(true, 1e-12)
    pred_log = np.log10(np.maximum(pred, 1e-12))
    true_log = np.log10(np.maximum(true, 1e-12))
    return {
        "mae_log": float(np.mean(np.abs(pred_log - true_log))),
        "rmse_log": float(np.sqrt(np.mean((pred_log - true_log) ** 2))),
        "mae_days": float(np.mean(np.abs(pred - true))),
        "median_rel_err": float(np.median(rel)),
        "within_10pct": float(np.mean(rel <= 0.10)),
        "within_20pct": float(np.mean(rel <= 0.20)),
    }


def _load_ch1_shard(shard_dir: Path, s0: int, s1: int) -> np.ndarray | None:
    p = shard_dir / f"ch1_{s0:07d}_{s1:07d}.npy"
    if p.exists():
        return np.load(p)
    return None


def _save_ch1_shard(shard_dir: Path, s0: int, s1: int, arr: np.ndarray) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.save(shard_dir / f"ch1_{s0:07d}_{s1:07d}.npy", arr.astype(np.float16))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Evaluate first N kept objects only")
    ap.add_argument("--ch1-shard-dir", type=Path,
                    default=Path(__file__).resolve().parent / "results_tesscombined_69k" / "ch1_shards")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--checkpoint", default=CHECKPOINT,
                    help="Model checkpoint (.pt) to evaluate. Defaults to the locked run.")
    ap.add_argument("--config", default=TRAIN_CONFIG,
                    help="Config whose model block matches the checkpoint architecture.")
    ap.add_argument("--result-dir", default=None,
                    help="Where to write metrics.json / predictions (default: results_tesscombined_69k).")
    ap.add_argument("--save-logits", action="store_true",
                    help="Also write logits.npz (period logits float16, class logits) for decoding/calibration studies.")
    ap.add_argument("--cache", default=CACHE_PATH,
                    help="69k cache providing /histograms + /ls_spectra. Use the ls27-regenerated "
                         "cache so the LS grid matches the retuned model (else LS input is mismatched).")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    result_dir = (Path(args.result_dir) if args.result_dir
                  else Path(__file__).resolve().parent / "results_tesscombined_69k")
    result_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model …")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model = DmdtViT(ViTConfig(**cfg["model"]))
    ch1_power = float(cfg.get("dataloader", {}).get("ch1_power", CH1_POWER))
    # channel-ablation models (e.g. density only) were trained on a slice of the 2-ch stack
    chsel = cfg.get("dataloader", {}).get("channel_select")
    # raw-sequence ablation models read the light curve itself (as the training loader did:
    # even subsample to pdm_max_points, then robust normalisation)
    raw_mode = cfg["model"].get("input_mode", "dmdt") == "raw"
    raw_L = int(cfg.get("dataloader", {}).get("pdm_max_points", 512))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Loading cache + ground truth … ({args.cache})")
    with h5py.File(args.cache, "r") as f:
        histograms = f["histograms"][:]
        ls_spectra = f["ls_spectra"][:]
        global_ids = f["global_ids"][:]

    with h5py.File(TESS_H5, "r") as f:
        gt = f["metadata"]["ground_truth"]
        true_periods = gt["period"][global_ids]
        waveforms = gt["waveform"].asstr()[global_ids]
        sample_ids = gt["sample_id"].asstr()[global_ids]

    keep = true_periods < MAX_PERIOD_D
    histograms = histograms[keep]
    ls_spectra = ls_spectra[keep]
    true_periods = true_periods[keep]
    waveforms = waveforms[keep]
    sample_ids = sample_ids[keep]
    global_ids = global_ids[keep]

    n = len(true_periods)
    if args.limit is not None:
        n = min(n, args.limit)
        histograms = histograms[:n]
        ls_spectra = ls_spectra[:n]
        true_periods = true_periods[:n]
        waveforms = waveforms[:n]
        sample_ids = sample_ids[:n]
        global_ids = global_ids[:n]

    print(f"Evaluating N={n} (P<{MAX_PERIOD_D}d), ch1_power={ch1_power}")

    ch1_all = np.zeros((n, 64, 128), dtype=np.float32)
    tess_f = h5py.File(TESS_H5, "r")

    for s0 in range(0, n, CH1_SHARD):
        s1 = min(s0 + CH1_SHARD, n)
        shard = _load_ch1_shard(args.ch1_shard_dir, s0, s1)
        if shard is not None and shard.shape[0] == s1 - s0:
            ch1_all[s0:s1] = shard.astype(np.float32)
            print(f"  ch1 shard {s0}:{s1} loaded from cache")
            continue

        out = np.zeros((s1 - s0, 64, 128), dtype=np.float32)
        for k, idx in enumerate(tqdm(range(s0, s1), desc=f"ch1 {s0}:{s1}", leave=False)):
            grp = tess_f["lightcurves"][sample_ids[idx]]
            t = grp["time"][:].astype(np.float64)
            m = grp["mag"][:].astype(np.float64)
            m = _robust_normalize(m)
            out[k] = ch1_gpu_full(t, m, device)
        _save_ch1_shard(args.ch1_shard_dir, s0, s1, out)
        ch1_all[s0:s1] = out

    tess_f.close()

    pred_periods = np.empty(n, dtype=np.float64)
    period_logits, aux_logits = [], []
    print("Running inference …")
    with torch.no_grad():
        for start in tqdm(range(0, n, INFER_BATCH), desc="Inference"):
            end = min(start + INFER_BATCH, n)
            batch_hist = []
            for i in range(start, end):
                ch0 = histograms[i, 0] if histograms.ndim == 4 else histograms[i]
                batch_hist.append(_apply_ch1_power(ch0, ch1_all[i], ch1_power))
            h = torch.from_numpy(np.stack(batch_hist)).to(device)
            if chsel is not None:
                h = h[:, list(chsel)]
            l = torch.from_numpy(ls_spectra[start:end].astype(np.float32)).to(device)
            kw = {}
            if raw_mode:
                T = np.full((end - start, raw_L), -1e9, np.float32); M = np.zeros_like(T); K = np.zeros(T.shape, bool)
                with h5py.File(TESS_H5, "r") as rf:
                    for j, i in enumerate(range(start, end)):
                        g_ = rf["lightcurves"][sample_ids[i]]
                        t_, m_ = g_["time"][:].astype(np.float32), g_["mag"][:].astype(np.float32)
                        ok_ = np.isfinite(t_) & np.isfinite(m_); t_, m_ = t_[ok_], m_[ok_]
                        ix = _even_subsample_idx(len(t_), raw_L)
                        T[j, :len(ix)] = t_[ix]; M[j, :len(ix)] = _robust_normalize(m_[ix]); K[j, :len(ix)] = True
                kw = {"raw": tuple(torch.from_numpy(a).to(device) for a in (T, M, K))}
            out = model(h, l, **kw)
            if args.save_logits and "period_logits" in out:
                period_logits.append(out["period_logits"].half().cpu().numpy())
                aux_logits.append(out["aux_logits"].float().cpu().numpy())
            pred_periods[start:end] = np.power(
                10.0, out["period_pred"].squeeze(1).cpu().numpy()
            )

    rel_err = np.abs(pred_periods - true_periods) / np.maximum(true_periods, 1e-12)
    metrics = {"all": _compute_metrics(pred_periods, true_periods)}
    for cut in (2.0, 5.0):
        m = true_periods > cut
        if m.any():
            metrics[f"gt{int(cut)}"] = _compute_metrics(pred_periods[m], true_periods[m])

    with open(result_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    df = pd.DataFrame({
        "idx": np.arange(n),
        "global_id": global_ids,
        "waveform": waveforms,
        "sample_id": sample_ids,
        "true_period": true_periods,
        "pred_period": pred_periods,
        "rel_err": rel_err,
    })
    df.to_csv(result_dir / "predictions.csv", index=False)
    if period_logits:
        np.savez_compressed(result_dir / "logits.npz", sample_id=sample_ids, true_period=true_periods,
                            period_logits=np.concatenate(period_logits), aux_logits=np.concatenate(aux_logits))

    m = metrics["all"]
    print("\n" + "=" * 60)
    print(f"dmdt_runs tess_dmdt on 69k real (N={n})")
    print("=" * 60)
    print(f"RAW w10={m['within_10pct']:.3f}  w20={m['within_20pct']:.3f}  "
          f"mae_log={m['mae_log']:.4f}  medRel={m['median_rel_err']:.3f}")
    print(f"Saved: {result_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
