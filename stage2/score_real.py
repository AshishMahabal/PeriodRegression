"""
Score grid-free stage 2 on real TESS (68,990 objects, catalogue period as reference).

Agreement: w1/w10/w20 and harmonic-tolerant w10 against the catalogue, on all
objects and on the 6,753 hold-out stars (never a template or donor, and no class
statistic of synth_v7 is fitted on them).

Folding: Stellingwerf theta (final_pipeline.pdm: 15 bins, bin origins averaged)
at the catalogue period, the stage-1 period and the stage-2 period, on the
hold-out stars.  theta is only a fair arbiter between two periods on the SAME
harmonic (it is biased low at longer periods), so the head-to-head is restricted
to objects where both periods agree with the catalogue to 10%.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune import decide  # noqa: E402

REAL_H5 = str(paths.artifact("real_bank"))
HOLD = str(paths.artifact("holdout"))
HF = np.array([1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4])


def agree(P, ref):
    r = np.abs(P / ref - 1)
    h = (np.abs(P[:, None] * HF - ref[:, None]) / ref[:, None]).min(1)
    return {"w1": np.mean(r <= .01), "w10": np.mean(r <= .1), "w20": np.mean(r <= .2), "harm_w10": np.mean(h <= .1)}


_F = None


def _theta(args):
    global _F
    from dmdt_period.fold import pdm
    if _F is None:
        _F = h5py.File(REAL_H5, "r")
    sid, Ps = args
    g = _F["lightcurves"][sid]
    t, m = g["time"][:].astype(np.float64), g["mag"][:].astype(np.float64)
    ok = np.isfinite(t) & np.isfinite(m)
    t, m = t[ok] - t[ok].min(), m[ok]
    v = float(m.var())
    return [pdm.theta(t, m, P, var_tot=v, m_centred=m - m.mean()) for P in Ps]


def main():
    a = pd.read_parquet("runs/real_polish_only.parquet").rename(columns={"P2": "P2_polish"}).drop(columns=["factor", "P_rung"])
    b = pd.read_parquet("runs/real_rung_cons.parquet")[["key", "P_rung", "P2", "factor"]]
    d = a.merge(b, on="key")
    hold = set(pd.read_parquet(HOLD).sample_id)
    d["hold"] = d.key.isin(hold)
    # sensitivity only (not selectable on real): the unconstrained rung rule
    c = {"tau_up": 0.3, "tau_down": 0.16, "snr_min": 1.0}
    d["P_rung_unc"] = d.P1 * decide(d, c["tau_up"], c["tau_down"], c["snr_min"])
    arms = {"stage 1": "P1", "stage 2: polish only": "P2_polish",
            "stage 2: conservative rung + polish (PRIMARY)": "P2",
            "[sensitivity] unconstrained rung, no polish": "P_rung_unc"}
    L = ["# Grid-free stage 2 on real TESS", ""]
    for name, m in (("all", np.ones(len(d), bool)), ("hold-out", d.hold.values)):
        L += [f"## {name} (n = {int(m.sum()):,})", "", "| arm | w1 | w10 | w20 | harmonic w10 |", "|---|---|---|---|---|"]
        for an, col in arms.items():
            s = agree(d[col].values[m], d.P_ref.values[m])
            L.append(f"| {an} | {s['w1']:.3f} | {s['w10']:.3f} | {s['w20']:.3f} | {s['harm_w10']:.3f} |")
        L.append("")
    L += ["## per class, w1 / w10 (stage 1 -> primary)", "", "| class | n | w1 | w10 |", "|---|---|---|---|"]
    for c_, g in d.groupby("cls"):
        if len(g) < 100:
            continue
        s1, s2 = agree(g.P1.values, g.P_ref.values), agree(g.P2.values, g.P_ref.values)
        L.append(f"| {c_} | {len(g):,} | {s1['w1']:.3f} -> {s2['w1']:.3f} | {s1['w10']:.3f} -> {s2['w10']:.3f} |")
    L.append(f"\nrung changes (primary): {d.factor.value_counts().to_dict()}")

    # folding on the hold-out
    h = d[d.hold].reset_index(drop=True)
    with ProcessPoolExecutor(48) as ex:
        th = np.array(list(ex.map(_theta, [(s, (pc, p1, p2)) for s, pc, p1, p2 in
                                           zip(h.key, h.P_ref, h.P1, h.P2)], chunksize=16)))
    h[["th_cat", "th_s1", "th_s2"]] = th
    same = (np.abs(h.P1 / h.P_ref - 1) <= .1) & (np.abs(h.P2 / h.P_ref - 1) <= .1) & np.isfinite(th).all(1)
    s = h[same]
    L += ["", f"## folding (PDM theta, lower = tighter), hold-out, same harmonic as catalogue (n = {len(s):,})", "",
          "| period | median theta | beats catalogue |", "|---|---|---|",
          f"| catalogue | {s.th_cat.median():.4f} | - |",
          f"| stage 1 | {s.th_s1.median():.4f} | {np.mean(s.th_s1 < s.th_cat):.3f} |",
          f"| stage 2 (primary) | {s.th_s2.median():.4f} | {np.mean(s.th_s2 < s.th_cat):.3f} |",
          "", f"stage 2 folds tighter than stage 1 on {np.mean(s.th_s2 < s.th_s1):.3f} of these objects."]
    h.to_parquet("runs/real_holdout_theta.parquet")
    Path("runs/REAL_RESULT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
