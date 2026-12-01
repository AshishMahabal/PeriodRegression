"""
Drive the grid-free stage 2 over a set of light curves.

  python run.py --source synth --split val  --stage1 <parquet> --out runs/val_diag.parquet --no-polish
  python run.py --source synth --split test --stage1 <parquet> --out runs/test.parquet --cfg runs/frozen.json
  python run.py --source real               --stage1 <predictions.csv> --out runs/real.parquet --cfg runs/frozen.json

Objects are processed in batches sorted by stage-1 period, so every batch shares
a similar Nyquist-safe harmonic count.  Light curves are read with a thread pool
(one h5 handle per thread).
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import RefineConfig, refine_batch  # noqa: E402

SYNTH_H5 = __import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data") + "/synth_tess_v6.h5"
REAL_H5 = str(paths.artifact("real_bank"))

_local = threading.local()


def _h5(path):
    f = getattr(_local, "f", None)
    if f is None or f.filename != path:
        _local.f = f = h5py.File(path, "r")
    return f


def _read(args):
    path, grp = args
    g = _h5(path)[grp]
    return g["time"][:], g["mag"][:], g["magerr"][:]


def load_index(source, stage1, split, synth_h5):
    if source == "synth":
        s = pd.read_parquet(stage1)
        s = s[s.split == split].copy()
        with h5py.File(synth_h5, "r") as f:
            gt = f["metadata/ground_truth"]
            wav = gt["waveform"].asstr()[:]; sid = gt["sample_id"].asstr()[:]
        s["grp"] = [f"{wav[g]}/{sid[g]}" for g in s.global_id]
        s["cls"] = wav[s.global_id.values]
        s["key"] = s.global_id
        return s.rename(columns={"P_true": "P_ref"})[["key", "grp", "cls", "P1", "P_ref"]], synth_h5
    p = pd.read_csv(stage1)
    with h5py.File(REAL_H5, "r") as f:
        gt = f["metadata/ground_truth"]
        cls = dict(zip(gt["sample_id"].asstr()[:], gt["table5_type"].asstr()[:]))
    p["grp"] = "lightcurves/" + p.sample_id
    p["cls"] = p.sample_id.map(cls)
    p["key"] = p.sample_id
    return p.rename(columns={"pred_period": "P1", "true_period": "P_ref"})[["key", "grp", "cls", "P1", "P_ref"]], REAL_H5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("synth", "real"), required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--synth-h5", default=SYNTH_H5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default=None, help="json of RefineConfig overrides (frozen thresholds)")
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max-points", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    cfg = RefineConfig(**(json.load(open(a.cfg)) if a.cfg else {}))
    if a.no_polish:
        cfg.polish = False
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    idx, h5 = load_index(a.source, a.stage1, a.split, a.synth_h5)
    if a.limit:
        idx = idx.sample(a.limit, random_state=0)
    idx = idx.sort_values("P1").reset_index(drop=True)
    print(f"{len(idx):,} curves from {h5} | {asdict(cfg)}", flush=True)

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(12) as pool:
        batches = [idx.iloc[i:i + a.batch] for i in range(0, len(idx), a.batch)]
        futs =[pool.submit(lambda b=b: [_read((h5, g)) for g in b.grp]) for b in batches[:4]]
        for i, b in enumerate(batches):
            curves = futs[i].result()
            if i + 4 < len(batches):
                futs.append(pool.submit(lambda b=batches[i + 4]: [_read((h5, g)) for g in b.grp]))
            res = refine_batch(curves, b.P1.values, cfg, dev, a.max_points or None)
            out = b[["key", "cls", "P1", "P_ref"]].copy()
            for k, v in res.items():
                if isinstance(v, np.ndarray) and v.shape == (len(b),):
                    out[k] = v
            out["J"] = res["J"]
            rows.append(out)
            if i % 50 == 0:
                print(f"  {min((i + 1) * a.batch, len(idx)):,}/{len(idx):,}  {time.time() - t0:.0f}s", flush=True)
    df = pd.concat(rows, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    print(f"wrote {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
