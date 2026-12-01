"""
Seed-replicated ablation table for the v7 model.  Reads whatever runs have finished and
been scored (eval_run.sh), so it can be re-run as runs land.  Writes ABLATIONS.md here.

  arms   full  : trial-12 recipe (density + wavelet, class head + SupCon, HL-Gauss)
         dens  : density channel only
         noaux : no auxiliary losses (lambda_aux = lambda_contrastive = 0)
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = Path(__import__("os").environ.get("DMDT_OUTPUT_ROOT", "reproduction_outputs"))
HOLD = set(pd.read_parquet(str(paths.artifact("holdout"))).sample_id)
REAL_H5 = str(paths.artifact("real_bank"))
SYN_H5 = str(paths.artifact("synth_h5"))
ARMS = {"full (density + wavelet, aux losses)": [B / f"v7_seed{s}" for s in ("42", "00", "01")],
        "density channel only": [B / f"abl/v7abl_dens_s{s}" for s in ("42", "00", "01")],
        "wavelet channel only": [B / f"abl/v7abl_wav_s{s}" for s in ("42", "00", "01")],
        "periodogram input (same backbone, head, loss, data)": [B / f"abl/v7abl_ls_s{s}" for s in ("42", "00", "01")],
        "structure-function input (1-D, from the density channel)": [B / f"abl/v7abl_sf_s{s}" for s in ("42", "00", "01")],
        "no auxiliary losses": [B / f"abl/v7abl_noaux_s{s}" for s in ("42", "00", "01")],
        "scalar head (Huber) instead of HL-Gauss": [B / f"abl/v7abl_scalar_s{s}" for s in ("42", "00", "01")],
        "random positional init (no log-lag prior)": [B / f"abl/v7abl_posrand_s{s}" for s in ("42", "00", "01")],
        "raw light-curve sequence (512 points)": [B / f"abl/v7abl_raw_s{s}" for s in ("42", "00", "01")]}
HF = np.array([1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4])
K, LO, HI = 224, -2.1549, 1.4728
EDGES = np.linspace(LO, HI, K + 1); C = 0.5 * (EDGES[1:] + EDGES[:-1])
CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]

with h5py.File(REAL_H5, "r") as f:
    g = f["metadata/ground_truth"]; RCLS = dict(zip(g["sample_id"].asstr()[:], g["table5_type"].asstr()[:]))


def sc(p, t):
    r = np.abs(p / t - 1); h = (np.abs(p[:, None] * HF - t[:, None]) / t[:, None]).min(1)
    return {"w10": np.mean(r <= .1), "w20": np.mean(r <= .2), "hw10": np.mean(h <= .1), "mae": np.mean(np.abs(np.log10(p / t)))}


def softmax(z):
    z = z.astype(np.float64); z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def run_metrics(d: Path):
    if not (d / "synth_test_logits.npz").exists() or not (d / "eval_69k/predictions.csv").exists():
        return None
    s = np.load(d / "synth_test_logits.npz", allow_pickle=True)
    ts = s["true_period"]; cls = s["cls"].astype(str)
    if "period_logits" in s:
        ps = softmax(s["period_logits"]); lp = ps @ C
    else:                                               # scalar head: the network's own estimate
        ps = None; lp = s["pred_log10"]
    out = {f"syn_{k}": v for k, v in sc(10 ** lp, ts).items()}
    if ps is not None:
        out["syn_w10_argmax"] = sc(10 ** C[ps.argmax(1)], ts)["w10"]
    for c in CLASSES:
        m = cls == c; out[f"syn_{c}"] = sc(10 ** lp[m], ts[m])["w10"]
        out[f"synmae_{c}"] = sc(10 ** lp[m], ts[m])["mae"]
    r = pd.read_csv(d / "eval_69k/predictions.csv")
    p, t = r.pred_period.values, r.true_period.values
    out.update({f"real_{k}": v for k, v in sc(p, t).items()})
    hm = r.sample_id.isin(HOLD).values
    out.update({f"hold_{k}": v for k, v in sc(p[hm], t[hm]).items()})
    rc = r.sample_id.map(RCLS).values
    for c in ("ROT", "GCAS", "DSCT", "EA", "EW"):
        m = rc == c; out[f"real_{c}"] = sc(p[m], t[m])["w10"]
    lg = d / "eval_69k/logits.npz"
    if lg.exists():
        z = np.load(lg, allow_pickle=True); pr = softmax(z["period_logits"])
        out["real_w10_argmax"] = sc(10 ** C[pr.argmax(1)], z["true_period"])["w10"]
    return out


def prior_entropy():
    with h5py.File(SYN_H5, "r") as f:
        g = f["metadata/ground_truth"]; P = g["period"][:]; cl = g["waveform"].asstr()[:]
    ent = {}
    for c in CLASSES:
        h, _ = np.histogram(np.log10(P[cl == c]), EDGES); q = h / h.sum(); q = q[q > 0]
        ent[c] = float(-(q * np.log(q)).sum())
    return ent


def fmt(v, k=3):
    v = np.asarray(v, float)
    return "--" if v.size == 0 else (f"{v.mean():.{k}f} ± {v.std():.{k}f}" if v.size > 1 else f"{v.mean():.{k}f} (1 seed)")


def main():
    res = {a: [m for m in (run_metrics(d) for d in ds) if m is not None] for a, ds in ARMS.items()}
    seeds = {a: [d.name for d in ds if run_metrics(d) is not None] for a, ds in ARMS.items()}
    L = ["# v7 ablations, mean ± std over seeds (summarize.py)", "",
         "Every arm is the trial-12 recipe with one change, trained on synth_v7 (template-disjoint split, split seed 42); "
         "model seeds listed per arm. Synthetic = v7 test split (14,742). Real = 68,990 catalogue stars; hold-out = 6,753. "
         "harm w10 counts P x {1/4,1/3,1/2,1,2,3,4} (oracle diagnostic).", ""]
    for a in ARMS:
        L.append(f"- **{a}**: {len(res[a])} seeds ({', '.join(seeds[a]) or 'none yet'})")
    cols = [("synth w10", "syn_w10"), ("synth w20", "syn_w20"), ("synth MAE", "syn_mae"), ("synth harm w10", "syn_hw10"),
            ("real w10", "real_w10"), ("real harm w10", "real_hw10"), ("real MAE", "real_mae"), ("hold-out w10", "hold_w10"), ("hold-out harm w10", "hold_hw10")]
    L += ["", "## Main table", "", "| arm | " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(fmt([m[k] for m in res[a]], 4 if "mae" in k else 3) for _, k in cols) + " |")
    L += ["", "## Real w10 by class and decoder", "", "| arm | ROT | GCAS | DSCT | EA | EW | real w10, argmax decoding | synth w10, argmax decoding |", "|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(fmt([m[f'real_{c}'] for m in res[a]]) for c in ("ROT", "GCAS", "DSCT", "EA", "EW"))
                 + f" | {fmt([m['real_w10_argmax'] for m in res[a] if 'real_w10_argmax' in m])} | {fmt([m['syn_w10_argmax'] for m in res[a] if 'syn_w10_argmax' in m])} |")
    L += ["", "## Synthetic w10 by class", "", "| class | " + " | ".join(ARMS) + " |", "|" + "---|" * (len(ARMS) + 1)]
    for c in CLASSES:
        L.append(f"| {c} | " + " | ".join(fmt([m[f'syn_{c}'] for m in res[a]]) for a in ARMS) + " |")
    ent = prior_entropy()
    L += ["", "## Does per-class error follow the width of the class period prior?", "",
          "Spearman rho between the entropy of each class's log-period prior and that class's synthetic MAE (10 classes). "
          "If the auxiliary class losses drove a classify-then-prior strategy, removing them should weaken the correlation.", "",
          "| arm | rho | p |", "|---|---|---|"]
    for a in ARMS:
        if res[a]:
            mae = [np.mean([m[f"synmae_{c}"] for m in res[a]]) for c in CLASSES]
            rho, pv = spearmanr([ent[c] for c in CLASSES], mae)
            L.append(f"| {a} | {rho:.2f} | {pv:.3f} |")
    base = res[list(ARMS)[0]]
    if base:
        L += ["", "## Difference from the full model (arm mean - full mean; seed spread of full in brackets)", "",
              "| arm | synth w10 | synth MAE | real w10 | hold-out w10 |", "|---|---|---|---|---|"]
        for a in list(ARMS)[1:]:
            if res[a]:
                row = []
                for k in ("syn_w10", "syn_mae", "real_w10", "hold_w10"):
                    dv = np.mean([m[k] for m in res[a]]) - np.mean([m[k] for m in base])
                    row.append(f"{dv:+.4f} [{np.std([m[k] for m in base]):.4f}]")
                L.append(f"| {a} | " + " | ".join(row) + " |")
    (B / "abl/ABLATIONS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
