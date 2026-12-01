"""Rung thresholds from injected aliases on v7 synthetic VAL.

Constraint first: a stage-1 period that is already right (k=1) must survive the
rule at least R1_MIN of the time -- stage 1 is right most of the time, so a rule
that breaks correct answers is worse than none.  Subject to that, maximise the
recall averaged over the wrong rungs k in {1/2, 2, 3, 4}, equally weighted (no
assumption about how often stage 1 makes each error, nothing from real data).
Frozen to runs/frozen_rung.json."""
import itertools, json, sys
import numpy as np, pandas as pd
from tune import decide
R1_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.97
d = pd.read_parquet("runs/v7inj_val_diag.parquet")
k_inj = pd.read_parquet("runs/inject_v7.parquet").query("split=='val'")
d = d.merge(k_inj[["global_id", "k_inj"]].rename(columns={"global_id": "key"}), on="key")
ks = sorted(d.k_inj.unique()); kv = d.k_inj.values
def recall(fac):
    hit = np.abs(d.P1.values * fac / d.P_ref.values - 1) <= .1
    return {k: float(hit[kv == k].mean()) for k in ks}
res = []
for tu, td, sm, fu, fd in itertools.product([0.1, 0.2, 0.3, 0.5, np.inf], [0.05, 0.1, 0.16, 0.25, 0.4, 0.6], [1, 5, 20],
                                            [0, 2, 5, 10, 30, 100], [1.5, 3, 5, 10, 30, 100, 1e9]):
    rc = recall(decide(d, tu, td, sm, np.isfinite(tu), True, fu, fd))
    res.append(dict(tau_up=tu, tau_down=td, snr_min=sm, F_up_min=fu, F_down_max=fd,
                    bal_wrong=np.mean([v for k, v in rc.items() if k != 1.0]), **{f"r{k:g}": v for k, v in rc.items()}))
r = pd.DataFrame(res)
ok = r[r.r1 >= R1_MIN].sort_values("bal_wrong", ascending=False)
print(f"constraint r1 >= {R1_MIN}: {len(ok)} of {len(r)} settings")
print(ok.head(8).round(3).to_string(index=False))
b = ok.iloc[0]
frozen = {"tau_up": float(b.tau_up) if np.isfinite(b.tau_up) else 1e9, "allow_up": bool(np.isfinite(b.tau_up)),
          "tau_down": float(b.tau_down), "snr_min": float(b.snr_min), "F_up_min": float(b.F_up_min), "F_down_max": float(b.F_down_max)}
json.dump(frozen, open("runs/frozen_rung.json", "w"), indent=1); print("frozen ->", frozen)
fac = decide(d, frozen["tau_up"], frozen["tau_down"], frozen["snr_min"], frozen["allow_up"], True, frozen["F_up_min"], frozen["F_down_max"])
d["ok"] = np.abs(d.P1 * fac / d.P_ref - 1) <= .1
print("\nper class x injected k recall (val):"); print(d.pivot_table(index="cls", columns="k_inj", values="ok").round(2).to_string())
