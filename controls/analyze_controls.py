"""
Controls that need no training, scored from saved logits (synth_logits.py, eval_tess_69k_2ch.py --save-logits).

  C1 decoding     expectation (the trained decoder) vs argmax vs local-mode centroid
  C2 calibration  posterior width (std of log10 P) as an error signal: selective w10 and AUROC
  C3 priors       prior-only predictors (true class, predicted class) and per-class error vs prior entropy
  C4 templates    per-class w10 with a bootstrap over TEMPLATES (not curves)

  python analyze_controls.py run_dir [run_dir ...]       -> CONTROLS.md next to this script
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HL_LO, HL_HI, K = -2.1549, 1.4728, 224
EDGES = np.linspace(HL_LO, HL_HI, K + 1)
C = 0.5 * (EDGES[1:] + EDGES[:-1])
SYN_H5 = str(paths.artifact("synth_h5"))
REAL_H5 = str(paths.artifact("real_bank"))
HOLD = set(pd.read_parquet(str(paths.artifact("holdout"))).sample_id)
CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]
RNG = np.random.default_rng(0)
L: list[str] = []


def softmax(z):
    z = z.astype(np.float64); z -= z.max(1, keepdims=True); p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def decode(p):
    exp = p @ C
    am = p.argmax(1)
    idx = np.clip(am[:, None] + np.arange(-8, 9), 0, K - 1)
    w = np.take_along_axis(p, idx, 1)
    loc = (w * C[idx]).sum(1) / w.sum(1)
    width = np.sqrt(np.clip(p @ C ** 2 - exp ** 2, 0, None))
    return {"expectation": exp, "argmax": C[am], "local mode": loc}, width


def w(pred_log, true):
    r = np.abs(10 ** pred_log / true - 1)
    return np.mean(r <= .1), np.mean(r <= .2), np.mean(np.abs(pred_log - np.log10(true)))


def auroc(score, bad):
    s, b = np.asarray(score), np.asarray(bad, bool)
    if b.all() or (~b).all():
        return np.nan
    ranks = pd.Series(s).rank().values
    return (ranks[b].sum() - b.sum() * (b.sum() + 1) / 2) / (b.sum() * (~b).sum())


def table(title, header, rows):
    L.extend(["", f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    L.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)


def load(run):
    run = Path(run)
    s = np.load(run / "synth_test_logits.npz", allow_pickle=True)
    r = np.load(run / "eval_69k/logits.npz", allow_pickle=True)
    with h5py.File(REAL_H5, "r") as f:
        g = f["metadata/ground_truth"]; cmap = dict(zip(g["sample_id"].asstr()[:], g["table5_type"].asstr()[:]))
    rc = np.array([cmap[x] for x in r["sample_id"]])
    return {"synth": dict(p=softmax(s["period_logits"]), true=s["true_period"], cls=s["cls"].astype(str), tid=s["template_id"], aux=s["aux_logits"], gid=s["global_id"]),
            "real": dict(p=softmax(r["period_logits"]), true=r["true_period"], cls=rc, hold=np.isin(r["sample_id"], list(HOLD)), aux=r["aux_logits"])}


def training_prior(test_gid):
    with h5py.File(SYN_H5, "r") as f:
        g = f["metadata/ground_truth"]; P = g["period"][:]; cls = g["waveform"].asstr()[:]; gid = g["global_id"][:]
    m = ~np.isin(gid, test_gid) & np.isin(cls, CLASSES)
    d = pd.DataFrame({"cls": cls[m], "lp": np.log10(P[m])})
    out = {}
    for c, h in d.groupby("cls"):
        hist, _ = np.histogram(h.lp, EDGES); q = hist / hist.sum()
        out[c] = {"median": float(h.lp.median()), "mode": float(C[hist.argmax()]), "entropy": float(-(q[q > 0] * np.log(q[q > 0])).sum())}
    return out


def main(runs):
    data = {Path(r).name: load(r) for r in runs}
    names = list(data)
    # ---------------- C1 decoding
    rows = []
    for split in ("synth", "real", "real hold-out"):
        for dec in ("expectation", "argmax", "local mode"):
            vals = []
            for n in names:
                d = data[n]["synth" if split == "synth" else "real"]
                m = d["hold"] if split == "real hold-out" else np.ones(len(d["true"]), bool)
                pr, _ = decode(d["p"][m])
                vals.append(w(pr[dec], d["true"][m]))
            v = np.array(vals)
            rows.append([split, dec] + [f"{v[:, k].mean():.4f} ± {v[:, k].std():.4f}" for k in range(3)])
    table(f"C1. Decoding the same posterior three ways ({len(names)} seeds: {', '.join(names)})", ["set", "decoder", "w10", "w20", "MAE log10 P"], rows)

    # ---------------- C2 calibration
    rows = []
    for split in ("synth", "real hold-out"):
        for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
            vals, au = [], []
            for n in names:
                d = data[n]["synth" if split == "synth" else "real"]
                m = d["hold"] if split != "synth" else np.ones(len(d["true"]), bool)
                pr, wd = decode(d["p"][m]); t = d["true"][m]
                bad = np.abs(10 ** pr["expectation"] / t - 1) > .1
                keep = wd <= np.quantile(wd, cov)
                vals.append(1 - bad[keep].mean()); au.append(auroc(wd, bad))
            rows.append([split, f"{cov:.0%}", f"{np.mean(vals):.4f}", f"{np.mean(au):.3f}" if cov == 1.0 else ""])
    table("C2. Posterior width as an error signal (keep the narrowest posteriors)", ["set", "coverage", "w10 on kept", "AUROC width vs miss"], rows)

    # ---------------- C3 priors
    n0 = names[0]; S = data[n0]["synth"]; R = data[n0]["real"]
    pri = training_prior(S["gid"])
    rows = []
    for split, d, m in (("synth test", S, np.ones(len(S["true"]), bool)), ("real hold-out", R, R["hold"] & np.isin(R["cls"], CLASSES))):
        true_cls = d["cls"][m]; t = d["true"][m]
        pred_cls = np.array(CLASSES)[d["aux"][m].argmax(1)]
        for name, cl in (("prior median, TRUE class (upper bound)", true_cls), ("prior median, PREDICTED class", pred_cls)):
            pl = np.array([pri[c]["median"] for c in cl]); a = w(pl, t)
            rows.append([split, name, f"{a[0]:.3f}", f"{a[2]:.3f}"])
        pr, _ = decode(d["p"][m]); a = w(pr["expectation"], t)
        rows.append([split, f"model ({n0})", f"{a[0]:.3f}", f"{a[2]:.3f}"])
        rows.append([split, "class accuracy of the auxiliary head", f"{np.mean(pred_cls == true_cls):.3f}", ""])
    table("C3a. Can a class prior explain the accuracy?", ["set", "predictor", "w10", "MAE log10 P"], rows)
    rows, ent, err = [], [], []
    for c in CLASSES:
        mm = S["cls"] == c
        maes = [w(decode(data[n]["synth"]["p"][data[n]["synth"]["cls"] == c])[0]["expectation"], data[n]["synth"]["true"][data[n]["synth"]["cls"] == c])[2] for n in names]
        ent.append(pri[c]["entropy"]); err.append(np.mean(maes))
        rows.append([c, f"{pri[c]['entropy']:.2f}", f"{np.mean(maes):.4f}"])
    rho, pv = spearmanr(ent, err)
    rows.append(["Spearman rho (entropy, MAE)", f"{rho:.2f}", f"p = {pv:.3f}"])
    table("C3b. Per-class error vs the entropy of the class period prior (synthetic test)", ["class", "prior entropy (nats, 224 bins)", "MAE log10 P"], rows)

    # ---------------- C4 template bootstrap
    rows = []
    d = S
    pr, _ = decode(d["p"]); hit = np.abs(10 ** pr["expectation"] / d["true"] - 1) <= .1
    for c in CLASSES:
        m = d["cls"] == c; tids = d["tid"][m]; h = hit[m]
        ut = np.unique(tids); idx = {u: np.where(tids == u)[0] for u in ut}
        boots = []
        for _ in range(1000):
            pick = RNG.choice(ut, ut.size)
            sel = np.concatenate([idx[u] for u in pick]); boots.append(h[sel].mean())
        rows.append([c, int(m.sum()), int(ut.size), f"{h.mean():.3f}", f"[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]"])
    table(f"C4. Synthetic test w10 with a 95% bootstrap over templates ({n0})", ["class", "curves", "templates", "w10", "template-bootstrap 95% CI"], rows)

    # ---------------- C5 time-destroyed control (time_shuffle.py output, if present)
    ts = Path(__file__).with_name("time_shuffle_v7_seed42.parquet")
    if ts.exists():
        d = pd.read_parquet(ts)
        rows = []
        for s_, h in d.groupby("set"):
            r = {m: np.abs(h[f"P_{m}"] / h.P - 1) for m in ("ordered", "shuffled")}
            mae = {m: np.mean(np.abs(np.log10(h[f"P_{m}"] / h.P))) for m in r}
            rows.append([s_, len(h), f"{np.mean(r['ordered'] <= .1):.3f}", f"{np.mean(r['shuffled'] <= .1):.3f}", f"{mae['ordered']:.3f}", f"{mae['shuffled']:.3f}"])
        table("C5. Time-destroyed control (v7_seed42; magnitudes permuted across each curve's own timestamps, both channels rebuilt; <=100 curves per class)",
              ["set", "n", "ordered w10", "shuffled w10", "ordered MAE", "shuffled MAE"], rows)
        h = d[d.set == "synth"]
        table("C5b. Time-destroyed control per class (synthetic)", ["class", "ordered w10", "shuffled w10"],
              [[c, f"{np.mean(np.abs(g_.P_ordered / g_.P - 1) <= .1):.2f}", f"{np.mean(np.abs(g_.P_shuffled / g_.P - 1) <= .1):.2f}"] for c, g_ in h.groupby("cls")])

    out = Path(__file__).with_name("CONTROLS.md")
    out.write_text("# No-training controls on synth_v7 models (analyze_controls.py)\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
