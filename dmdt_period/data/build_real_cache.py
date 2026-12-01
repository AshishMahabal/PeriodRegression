"""
Rebuild the real-69k network inputs from ZERO-BASED timestamps.

Why: the pair kernel works in float32 time. Real light curves were featurised with absolute
BTJD times (~2300 d), where float32 resolves ~20 s, so every short-lag pair's dt was jittered and
pairs landed in dt bins between multiples of the 2-min cadence (12-22 min bins). Synthetic curves
start at t = 0 and never had that jitter: a classifier separates real from synthetic images on the
dt marginal alone with AUC 1.000 (DISCRIMINABILITY.md). Subtracting t[0] first (as the synthetic
path does) removes the artefact; nothing else changes.

Outputs (eval_tess_69k_2ch.py layout):
  data_regen/outputs/cache_model3_v2_tesscombined_69k_ls27_t0.h5   ch0 [N,1,64,128] + LS copied (LS is float64 time, unaffected)
  optuna/final_runs/ch1_shards_69k_t0/                            ch1 in the eval's kept order (P < 27 d)
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from dmdt_period.data.features import (  # noqa: E402
    features_fused, fused_families, load_cfg, prep_fused)

GT = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data"))
OLD = GT / "cache_model3_v2_tesscombined_69k_ls27.h5"
NEW = GT / "cache_model3_v2_tesscombined_69k_ls27_t0.h5"
SH = GT / "dmdt_runs/optuna/final_runs/ch1_shards_69k_t0"
REAL = GT / "data/outputs/tess_combined.h5"
SHARD = 4096

dev = torch.device("cuda:0"); cfg = load_cfg(); fams = fused_families(cfg)
freqs = torch.as_tensor(cfg.ls.frequencies, dtype=torch.float64, device=dev)
with h5py.File(OLD, "r") as f:
    gids = f["global_ids"][:]; ls = f["ls_spectra"][:]; harm = f["harmonic_labels"][:]
with h5py.File(REAL, "r") as f:
    g = f["metadata/ground_truth"]; sid = g["sample_id"].asstr()[:][gids]; P = g["period"][:][gids]
keep = np.where(P < 27.0)[0]
pos_in_keep = -np.ones(len(gids), np.int64); pos_in_keep[keep] = np.arange(len(keep))
SH.mkdir(parents=True, exist_ok=True)
ch0 = np.zeros((len(gids), 1, 64, 128), np.float16)
ch1 = np.zeros((len(keep), 64, 128), np.float16)
t_start = time.time()
# parallel parts: <script> <part> <nparts> featurises a slice; "<script> assemble <nparts>" joins them
PARTS = SH.parent / "ch1_shards_69k_t0_parts"
if len(sys.argv) > 1 and sys.argv[1] == "assemble":
    n = int(sys.argv[2])
    for k in range(n):
        z = np.load(PARTS / f"part{k}.npz")
        ch0[z["idx"]] = z["ch0"]
        kp = pos_in_keep[z["idx"]]; ch1[kp[kp >= 0]] = z["ch1"][kp >= 0]
    sid = []                                   # skip the single-process loop below
elif len(sys.argv) > 2:
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    idx = np.arange(part, len(sid), nparts)
    c0 = np.zeros((len(idx), 1, 64, 128), np.float16); c1 = np.zeros((len(idx), 64, 128), np.float16)
    with h5py.File(REAL, "r") as f:
        for j, i in enumerate(idx):
            grp = f["lightcurves"][sid[i]]
            t, m = grp["time"][:], grp["mag"][:]
            ok = np.isfinite(t) & np.isfinite(m); t, m = t[ok], m[ok]
            h, _, _ = features_fused(prep_fused(t - t[0], m, fams), 1.0, cfg, fams, freqs, dev)
            c0[j, 0] = h[0]; c1[j] = h[1]
            if j % 1000 == 0:
                print(f"part {part}: {j:,}/{len(idx):,}  {time.time() - t_start:.0f}s", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    np.savez(PARTS / f"part{part}.npz", idx=idx, ch0=c0, ch1=c1)
    print(f"part {part} done in {time.time() - t_start:.0f}s", flush=True)
    sys.exit(0)
with h5py.File(REAL, "r") as f:
    for i, s in enumerate(sid):
        grp = f["lightcurves"][s]
        t, m = grp["time"][:], grp["mag"][:]
        ok = np.isfinite(t) & np.isfinite(m); t, m = t[ok], m[ok]
        h, _, _ = features_fused(prep_fused(t - t[0], m, fams), 1.0, cfg, fams, freqs, dev)
        ch0[i, 0] = h[0]
        if pos_in_keep[i] >= 0:
            ch1[pos_in_keep[i]] = h[1]
        if i % 2000 == 0:
            print(f"{i:,}/{len(sid):,}  {time.time() - t_start:.0f}s", flush=True)
with h5py.File(NEW, "w") as f:
    f["global_ids"] = gids; f["histograms"] = ch0; f["ls_spectra"] = ls; f["harmonic_labels"] = harm
    f.attrs["note"] = "ch0 from zero-based timestamps (features_fused); LS and harmonic labels copied from " + OLD.name
for s0 in range(0, len(keep), SHARD):
    s1 = min(s0 + SHARD, len(keep))
    np.save(SH / f"ch1_{s0:07d}_{s1:07d}.npy", ch1[s0:s1])
print(f"done in {time.time() - t_start:.0f}s -> {NEW}, {SH}")
