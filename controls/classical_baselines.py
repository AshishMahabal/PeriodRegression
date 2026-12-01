"""
Classical periodogram baselines on exactly the sets the network is scored on.

  sets     v7 synthetic test split (template-disjoint, 14,742) and the real hold-out
           (6,753 minus the catalogue periods above 27 d, as for the network)
  methods  Lomb-Scargle, 1 term (astropy, measurement errors) and 2 terms (fastchi2);
           peak = argmax power
  window   frequencies 1/27 .. 1/0.007 c/d, the network's label range, so no label lies
           outside the search window (an earlier configuration searched 0.05-27 d)
  grid     10 samples per peak over each curve's own baseline (df = 1/(10 T))

  python classical_baselines.py [n_workers]      -> classical_preds.parquet, CLASSICAL.md
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

HERE = Path(__file__).resolve().parent
SYN_H5 = str(paths.artifact("synth_h5"))
REAL_H5 = str(paths.artifact("real_bank"))
HOLD = str(paths.artifact("holdout"))
PMIN, PMAX = 0.007, 27.0
HF_HALF = np.array([0.5, 1, 2])
HF_WIDE = np.array([1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4])


def read(src, key):
    with h5py.File(SYN_H5 if src == "synth" else REAL_H5, "r") as f:
        g = f[key]
        t, m = g["time"][:].astype(np.float64), g["mag"][:].astype(np.float64)
        e = g["magerr"][:].astype(np.float64) if "magerr" in g else None
    ok = np.isfinite(t) & np.isfinite(m)
    if e is not None:
        ok &= np.isfinite(e) & (e > 0)
    return t[ok], m[ok], (e[ok] if e is not None else None)


def run(job):
    src, key, P = job
    t, m, e = read(src, key)
    T = t.max() - t.min()
    f = np.arange(1 / PMAX, 1 / PMIN, 1.0 / (10 * T))
    out = {"src": src, "key": key, "P": P}
    for name, nt, meth in (("ls1", 1, "fast"), ("ls2", 2, "fastchi2")):
        t0 = time.perf_counter()
        try:
            p = LombScargle(t, m, e, nterms=nt).power(f, method=meth)
            out[name] = 1.0 / f[int(np.nanargmax(p))]
        except Exception:
            out[name] = np.nan
        out[f"{name}_sec"] = time.perf_counter() - t0
    return out


def score(p, t):
    r = np.abs(p / t - 1)
    h2 = (np.abs(p[:, None] * HF_HALF - t[:, None]) / t[:, None]).min(1)
    hw = (np.abs(p[:, None] * HF_WIDE - t[:, None]) / t[:, None]).min(1)
    return np.mean(r <= .1), np.mean(r <= .2), np.mean(h2 <= .1), np.mean(hw <= .1), np.nanmean(np.abs(np.log10(p / t)))


def main(nw):
    s = np.load(HERE.parent / "v7_seed42/synth_test_logits.npz", allow_pickle=True)
    with h5py.File(SYN_H5, "r") as f:
        sid = f["metadata/ground_truth/sample_id"].asstr()[:]
    cls = s["cls"].astype(str)
    jobs = [("synth", f"{c}/{sid[g]}", P) for g, c, P in zip(s["global_id"], cls, s["true_period"])]
    hold = set(pd.read_parquet(HOLD).sample_id)
    with h5py.File(REAL_H5, "r") as f:
        g = f["metadata/ground_truth"]
        rs = pd.DataFrame({"sid": g["sample_id"].asstr()[:], "P": g["period"][:], "cls": g["table5_type"].asstr()[:]})
    rs = rs[rs.sid.isin(hold) & (rs.P < PMAX)]
    jobs += [("real", f"lightcurves/{k}", P) for k, P in zip(rs.sid, rs.P)]
    with ProcessPoolExecutor(nw) as ex:
        d = pd.DataFrame(list(ex.map(run, jobs, chunksize=8)))
    d["cls"] = list(cls) + list(rs.cls)
    d.to_parquet(HERE / "classical_preds.parquet")
    L = ["# Classical periodogram baselines on the network's evaluation sets (classical_baselines.py)", "",
         f"Search window 1/{PMAX:g}-1/{PMIN:g} c/d covers every label (fraction of labels outside: 0). "
         "harm(1/2,1,2) counts P x {1/2,1,2}; harm(wide) counts P x {1/4,...,4}, the network's diagnostic.", "",
         "| set | method | n | w10 | w20 | harm(1/2,1,2) w10 | harm(wide) w10 | MAE log10 P | median s/curve |", "|---|---|---|---|---|---|---|---|---|"]
    for src, h in d.groupby("src"):
        for m_ in ("ls1", "ls2"):
            ok = np.isfinite(h[m_])
            v = score(h[m_][ok].values, h.P[ok].values)
            L.append(f"| {src} | {'Lomb-Scargle, 1 term' if m_ == 'ls1' else 'Lomb-Scargle, 2 terms'} | {ok.sum():,} | "
                     + " | ".join(f"{x:.3f}" for x in v[:4]) + f" | {v[4]:.3f} | {h[m_ + '_sec'].median():.3f} |")
    L += ["", "## per class, w10 (1 term / 2 terms)", "", "| class | synth | real hold-out |", "|---|---|---|"]
    for c in sorted(set(cls)):
        row = [c]
        for src in ("synth", "real"):
            h = d[(d.src == src) & (d.cls == c)]
            row.append(" / ".join(f"{np.mean(np.abs(h[m_] / h.P - 1) <= .1):.3f}" for m_ in ("ls1", "ls2")) if len(h) else "--")
        L.append("| " + " | ".join(row) + " |")
    (HERE / "CLASSICAL.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
