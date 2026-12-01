"""
Stage 2 on all 68,990 real stars for the corrected-input reference model (v7_seed42), as in
supplement tab:s2-real: stage 1 / polish only / rung + polish, on all stars and on the hold-out.

  python s2_real_table.py      (after s2_full_seed42.sh)  -> controls/S2_REAL_V7.md
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import numpy as np
import pandas as pd

B = __import__("os").environ.get("DMDT_OUTPUT_ROOT", "reproduction_outputs")
HOLD = str(paths.artifact("holdout"))
HF = np.array([0.25, 1 / 3, 0.5, 1.0, 2.0, 3.0, 4.0])


def agree(P, ref):
    r = np.abs(P / ref - 1)
    h = (np.abs(P[:, None] * HF - ref[:, None]) / ref[:, None]).min(1)
    return {"w1": np.mean(r <= .01), "w10": np.mean(r <= .1), "w20": np.mean(r <= .2),
            "harm_w10": np.mean(h <= .1), "med_e": np.median(r)}


a = pd.read_parquet(f"{B}/v7_seed42/s2_full/polish_only.parquet")[["key", "cls", "P1", "P_ref", "P2"]].rename(columns={"P2": "P2_polish"})
b = pd.read_parquet(f"{B}/v7_seed42/s2_full/rung_polish.parquet")[["key", "P2", "factor"]]
d = a.merge(b, on="key")
d["hold"] = d.key.isin(set(pd.read_parquet(HOLD).sample_id))
arms = {"stage 1": "P1", "+ polish": "P2_polish", "+ rung + polish": "P2"}
L = ["# Stage 2 on real TESS, corrected-input reference model v7_seed42 (s2_real_table.py)", ""]
for name, m in (("all", np.ones(len(d), bool)), ("hold-out", d.hold.values)):
    L += [f"## {name} (n = {int(m.sum()):,})", "", "| arm | w1 | w10 | w20 | harm w10 | median e |", "|---|---|---|---|---|---|"]
    for an, col in arms.items():
        s = agree(d[col].values[m], d.P_ref.values[m])
        L.append(f"| {an} | {s['w1']:.3f} | {s['w10']:.3f} | {s['w20']:.3f} | {s['harm_w10']:.3f} | {s['med_e']:.3f} |")
    L.append("")
f = d.factor.values
L += [f"rung moves: up {np.mean(f > 1.01):.3f}, down {np.mean(f < 0.99):.3f} (all stars)", "",
      "## per class (all stars): w1 stage 1 -> rung+polish; w10 polish only -> rung+polish", "",
      "| class | n | w1 stage 1 | w1 rung+polish | w10 polish only | w10 rung+polish |", "|---|---|---|---|---|---|"]
for c, g in d.groupby("cls"):
    if len(g) < 100:
        continue
    s1, sp, s2 = (agree(g[k].values, g.P_ref.values) for k in ("P1", "P2_polish", "P2"))
    L.append(f"| {c} | {len(g):,} | {s1['w1']:.3f} | {s2['w1']:.3f} | {sp['w10']:.3f} | {s2['w10']:.3f} |")
open(f"{B}/controls/S2_REAL_V7.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
