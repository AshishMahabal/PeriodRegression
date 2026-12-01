"""
Shared input for the published learned baselines (Claytor/Schochet CNN, Blancato 1-D CNN,
LightPred): every light curve binned to a uniform 10-minute grid over one sector.

10 min is the TESS full-frame cadence of the extended mission; its Nyquist period (20 min,
0.0139 d) lies below every synthetic label and all but 0.02% of real catalogue periods, so
binning removes no period the task asks for. 27 d / 10 min = 3,888 bins.

Per bin: mean magnitude minus the curve median, its standard error, and the point count
(0 = gap). Synthetic rows carry the exact split of the reference model (same group-aware
function, same seed); real rows are the 68,990 catalogue stars with P < 27 d.

  python build_binned.py synth   -> data/synth_binned.h5
  python build_binned.py real    -> data/real_binned.h5
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dmdt_period.data.make_dataloader import (  # noqa: E402
    _load_index, _stratified_split)

HERE = Path(__file__).resolve().parent
SYN_H5 = str(paths.artifact("synth_h5"))
REAL_H5 = str(paths.artifact("real_bank"))
HOLD = str(paths.artifact("holdout"))
DT = 10.0 / 1440.0
L = 3888
_f = None


def _open(path):
    global _f
    if _f is None:
        _f = h5py.File(path, "r")
    return _f


def bin_curve(t, m, e):
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
    t, m, e = t[ok].astype(np.float64), m[ok].astype(np.float64), e[ok].astype(np.float64)
    out_m = np.zeros(L, np.float32); out_e = np.zeros(L, np.float32); out_n = np.zeros(L, np.uint8)
    if t.size < 3:
        return out_m, out_e, out_n
    k = np.floor((t - t.min()) / DT).astype(np.int64)
    keep = k < L
    k, m, e = k[keep], m[keep] - np.median(m[keep]), e[keep]
    n = np.bincount(k, minlength=L)
    s = np.bincount(k, weights=m, minlength=L)
    v = np.bincount(k, weights=e * e, minlength=L)
    nz = n > 0
    out_m[nz] = s[nz] / n[nz]
    out_e[nz] = np.sqrt(v[nz]) / n[nz]
    out_n[:] = np.minimum(n, 255)
    return out_m, out_e, out_n


def work(args):
    path, grps = args
    f = _open(path)
    res = []
    for g in grps:
        d = f[g]
        res.append(bin_curve(d["time"][:], d["mag"][:], d["magerr"][:]))
    return res


def run(path, groups, out, meta, procs=24, chunk=200):
    N = len(groups)
    t0 = time.time()
    with h5py.File(out, "w") as o:
        M = o.create_dataset("mag", (N, L), np.float32, chunks=(64, L))
        E = o.create_dataset("err", (N, L), np.float32, chunks=(64, L))
        C = o.create_dataset("count", (N, L), np.uint8, chunks=(64, L))
        for k, v in meta.items():
            o[k] = v
        o.attrs["bin_minutes"] = 10.0
        jobs = [(path, groups[i:i + chunk]) for i in range(0, N, chunk)]
        with Pool(procs) as pool:
            for j, res in enumerate(pool.imap(work, jobs)):
                i0 = j * chunk
                M[i0:i0 + len(res)] = np.stack([r[0] for r in res])
                E[i0:i0 + len(res)] = np.stack([r[1] for r in res])
                C[i0:i0 + len(res)] = np.stack([r[2] for r in res])
                if j % 50 == 0:
                    print(f"{i0 + len(res):,}/{N:,}  {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {out}: {N:,} curves in {time.time() - t0:.0f}s", flush=True)


def main():
    which = sys.argv[1]
    (HERE / "data").mkdir(exist_ok=True)
    if which == "synth":
        recs = [r for r in _load_index(SYN_H5) if r.waveform != "YSO"]
        tr, va, te = _stratified_split(recs, 0.8, 0.1, 42)
        print(f"split: train {len(tr):,} val {len(va):,} test {len(te):,}")
        allr = [(r, "train") for r in tr] + [(r, "val") for r in va] + [(r, "test") for r in te]
        allr.sort(key=lambda x: x[0].global_id)
        groups = [f"{r.waveform}/{r.sample_id}" for r, _ in allr]
        meta = dict(global_id=np.array([r.global_id for r, _ in allr]),
                    period=np.array([r.period for r, _ in allr]),
                    cls=np.array([r.waveform for r, _ in allr], dtype="S16"),
                    template_id=np.array([r.template_id for r, _ in allr]),
                    split=np.array([s for _, s in allr], dtype="S8"))
        run(SYN_H5, groups, HERE / "data/synth_binned.h5", meta)
    else:
        with h5py.File(REAL_H5, "r") as f:
            g = f["metadata/ground_truth"]
            sid = g["sample_id"].asstr()[:]; P = g["period"][:]; cls = g["table5_type"].asstr()[:]
        keep = np.where(P < 27.0)[0]
        hold = set(pd.read_parquet(HOLD).sample_id)
        meta = dict(sample_id=np.array(sid[keep], dtype="S32"), period=P[keep],
                    cls=np.array(cls[keep], dtype="S16"), holdout=np.isin(sid[keep], list(hold)))
        run(REAL_H5, [f"lightcurves/{s}" for s in sid[keep]], HERE / "data/real_binned.h5", meta)


if __name__ == "__main__":
    main()
