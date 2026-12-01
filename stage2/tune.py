"""
Choose the rung thresholds on the synthetic VAL split, offline.

The rung decision depends only on four per-object numbers that `run.py
--no-polish` already stored (l_up, l_down2/3/4, snr), so the sweep re-applies the
rule in numpy -- `decide` mirrors refine.rung_select line for line -- and never
re-reads a light curve.  The objective is val within-10% against the synthetic
truth; the chosen point is frozen to runs/frozen.json before any test or real
data is scored.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def decide(d, tau_up, tau_down, snr_min, allow_up=True, allow_down=True, F_up_min=0.0, F_down_max=1e9):
    fac = np.ones(len(d))
    ok = d.snr.values > snr_min
    up = ok & (d.l_up.values > tau_up) & (d.F_up.values >= F_up_min) if allow_up else np.zeros(len(d), bool)
    fac[up] = 2.0
    if allow_down:
        can = ok & ~up
        l2, l3 = d.l_down2.values, d.l_down3.values
        l4 = d.l_down4.values if "l_down4" in d else np.full(len(d), 9.0)
        F2, F3 = d.F_down2.values, d.F_down3.values
        F4 = d.F_down4.values if "F_down4" in d else np.full(len(d), 1e30)
        ok2, ok3 = can & (l2 < tau_down) & (F2 < F_down_max), can & (l3 < tau_down) & (F3 < F_down_max)
        ok4 = ok2 & (l4 < tau_down) & (F4 < F_down_max)
        pick3 = ok3 & (~ok2 | (ok2 & ok3 & (l3 < l2)))
        fac[ok2 & ~pick3] = 0.5
        fac[pick3] = 1.0 / 3.0
        fac[ok4 & ~pick3] = 0.25
    return fac


def score(P, Pref):
    r = np.abs(P / Pref - 1)
    return float(np.mean(r <= 0.01)), float(np.mean(r <= 0.10))


def main(path="runs/val_diag.parquet", out="runs/frozen.json"):
    d = pd.read_parquet(path)
    base = score(d.P1.values, d.P_ref.values)
    print(f"val n={len(d):,}  stage-1 w1 {base[0]:.4f}  w10 {base[1]:.4f}")
    grid_up = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, np.inf]
    grid_dn = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3]
    grid_snr = [1, 3, 5, 10, 20, 50]
    res = []
    for tu, td, sm in itertools.product(grid_up, grid_dn, grid_snr):
        fac = decide(d, tu, td, sm, allow_up=np.isfinite(tu))
        w1, w10 = score(d.P1.values * fac, d.P_ref.values)
        res.append(dict(tau_up=tu, tau_down=td, snr_min=sm, w10=w10, w1=w1,
                        frac_up=float(np.mean(fac > 1)), frac_down=float(np.mean(fac < 1))))
    r = pd.DataFrame(res).sort_values(["w10", "w1"], ascending=False)
    print(r.head(12).round(4).to_string(index=False))
    best = r.iloc[0]
    # the w10 surface is flat near the top; prefer the most conservative point
    # (fewest changed rungs) within 0.1 pt of the best, so the rule is not fitted
    # to val noise
    near = r[r.w10 >= best.w10 - 0.001].copy()
    near["changed"] = near.frac_up + near.frac_down
    pick = near.sort_values(["changed", "w10"], ascending=[True, False]).iloc[0]
    frozen = {"tau_up": float(pick.tau_up) if np.isfinite(pick.tau_up) else 1e9,
              "allow_up": bool(np.isfinite(pick.tau_up)),
              "tau_down": float(pick.tau_down), "snr_min": float(pick.snr_min)}
    print(f"\nbest w10 {best.w10:.4f}; frozen (most conservative within 0.1 pt): {frozen}  "
          f"val w10 {pick.w10:.4f}  w1 {pick.w1:.4f}  changed {pick.changed:.3f}")
    fac = decide(d, frozen["tau_up"], frozen["tau_down"], frozen["snr_min"], frozen["allow_up"])
    d["fac"] = fac
    d["hit0"] = np.abs(d.P1 / d.P_ref - 1) <= .1
    d["hit1"] = np.abs(d.P1 * fac / d.P_ref - 1) <= .1
    print("\nper class val w10, stage 1 -> rung:")
    print(d.groupby("cls")[["hit0", "hit1"]].mean().round(3).to_string())
    print("\nchanges: fixed", int((~d.hit0 & d.hit1).sum()), " broken", int((d.hit0 & ~d.hit1).sum()))
    Path(out).write_text(json.dumps(frozen, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
