"""
The auxiliary class head and the classify-then-prior question, from saved logits (no inference).

For every run with saved logits (synthetic test: <run>/synth_test_logits.npz; real:
<run>/eval_69k/logits.npz) and a trained class head (arms with lambda_aux = 0 are skipped):
  * class accuracy and macro-F1, synthetic test and real (ten training classes; all + hold-out);
  * per-class recall;
  * period w10 split by whether the class head is right or wrong. If the network found the
    period by recognising the class and emitting a typical period, w10 would collapse where
    the class is wrong.

  python class_head.py   -> controls/CLASS_HEAD.md
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

B = Path(__file__).resolve().parents[1]
REAL_H5 = str(paths.artifact("real_bank"))
HOLD = set(pd.read_parquet(str(paths.artifact("holdout"))).sample_id)
EDGES = np.linspace(-2.1549, 1.4728, 225); CENT = 0.5 * (EDGES[1:] + EDGES[:-1])


def exp_decode(logits):
    z = logits.astype(np.float64); z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    return p @ CENT


CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]
ARM = [("v7_seed", "reference (density + wavelet)"), ("v7abl_dens_", "density channel only"),
       ("v7abl_wav_", "wavelet channel only"), ("v7abl_ls_", "periodogram input"),
       ("v7abl_sf_", "structure-function input"), ("v7abl_raw_", "raw sequence"),
       ("v7abl_scalar_", "scalar head"), ("v7abl_posrand_", "random positional init")]


def real_classes():
    import h5py
    with h5py.File(REAL_H5, "r") as f:
        g = f["metadata/ground_truth"]
        return dict(zip(g["sample_id"].asstr()[:], g["table5_type"].asstr()[:]))


def macro_f1(t, p):
    f = []
    for c in CLASSES:
        tp = np.sum((t == c) & (p == c)); fp = np.sum((t != c) & (p == c)); fn = np.sum((t == c) & (p != c))
        if tp + fn == 0:
            continue
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def main():
    rc = real_classes()
    runs = [B / f"v7_seed{s}" for s in ("42", "00", "01")] + sorted((B / "abl").glob("v7abl_*_s*"))
    rows, per_cls, cond = [], [], []
    for d in runs:
        if not ((d / "synth_test_logits.npz").exists() and (d / "eval_69k/logits.npz").exists()):
            continue
        cfg = yaml.safe_load(open(d / "config.yaml")) if (d / "config.yaml").exists() else {}
        if float(cfg.get("loss", {}).get("lambda_aux", 1.0)) == 0.0:
            continue
        lab = next((l for p, l in ARM if d.name.startswith(p)), None)
        if lab is None:
            continue
        s = np.load(d / "synth_test_logits.npz", allow_pickle=True)
        st = s["cls"].astype(str); sp = np.array(CLASSES)[s["aux_logits"].argmax(1)]
        if "period_logits" not in s.files or s["period_logits"].shape[1] != 224:
            continue
        sok = np.abs(10 ** exp_decode(s["period_logits"]) / s["true_period"] - 1) < 0.1
        r = np.load(d / "eval_69k/logits.npz", allow_pickle=True)
        sid = r["sample_id"].astype(str)
        rt = np.array([rc.get(x, "") for x in sid]); rp = np.array(CLASSES)[r["aux_logits"].argmax(1)]
        rok = np.abs(10 ** exp_decode(r["period_logits"]) / r["true_period"] - 1) < 0.1
        tr = np.isin(rt, CLASSES); ho = tr & np.isin(sid, list(HOLD))
        rows.append(dict(arm=lab, run=d.name,
                         s_acc=np.mean(st == sp), s_f1=macro_f1(st, sp),
                         r_acc=np.mean(rt[tr] == rp[tr]), r_f1=macro_f1(rt[tr], rp[tr]),
                         h_acc=np.mean(rt[ho] == rp[ho]), h_f1=macro_f1(rt[ho], rp[ho])))
        for c in CLASSES:
            per_cls.append(dict(arm=lab, run=d.name, cls=c, s_rec=np.mean(sp[st == c] == c),
                                r_rec=np.mean(rp[rt == c] == c) if np.any(rt == c) else np.nan, r_n=int(np.sum(rt == c))))
        for name, t, p, ok, m in (("synthetic test", st, sp, sok, np.ones(len(st), bool)), ("real, training classes", rt, rp, rok, tr)):
            right = (t == p) & m; wrong = (t != p) & m
            cond.append(dict(arm=lab, run=d.name, set=name, share_right=right.sum() / m.sum(),
                             w10_right=ok[right].mean(), w10_wrong=ok[wrong].mean() if wrong.any() else np.nan))
    R, P, Cn = pd.DataFrame(rows), pd.DataFrame(per_cls), pd.DataFrame(cond)
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{np.mean(v):.3f}"  # noqa: E731
    order = [l for _, l in ARM if l in set(R.arm)]
    L = ["# Auxiliary class head (class_head.py)", "",
         "Ten training classes. Real labels are catalogue classes (Gao et al. 2025). Arms without a class loss are omitted "
         "(their head is untrained). Mean ± s.d. over seeds.", "",
         "## Class accuracy and macro-F1", "",
         "| arm | seeds | synth acc | synth macro-F1 | real acc | real macro-F1 | hold-out acc | hold-out macro-F1 |",
         "|---|---|---|---|---|---|---|---|"]
    for a in order:
        g = R[R.arm == a]
        L.append(f"| {a} | {len(g)} | {ms(g.s_acc)} | {ms(g.s_f1)} | {ms(g.r_acc)} | {ms(g.r_f1)} | {ms(g.h_acc)} | {ms(g.h_f1)} |")
    L += ["", "## Per-class recall, reference configuration (mean over seeds)", "",
          "| class | synth recall | real recall | real n |", "|---|---|---|---|"]
    g = P[P.arm == order[0]].groupby("cls").agg(s=("s_rec", "mean"), r=("r_rec", "mean"), n=("r_n", "first"))
    for c in CLASSES:
        L.append(f"| {c} | {g.loc[c, 's']:.3f} | {g.loc[c, 'r']:.3f} | {int(g.loc[c, 'n']):,} |")
    L += ["", "## Does the period depend on getting the class right?", "",
          "Period w10 on objects whose class the head gets right vs wrong. A classify-then-prior strategy would collapse on the wrong ones.", "",
          "| arm | set | class right (share) | w10, class right | w10, class wrong |", "|---|---|---|---|---|"]
    for a in order:
        for sname in ("synthetic test", "real, training classes"):
            g = Cn[(Cn.arm == a) & (Cn.set == sname)]
            L.append(f"| {a} | {sname} | {ms(g.share_right)} | {ms(g.w10_right)} | {ms(g.w10_wrong)} |")
    (B / "controls/CLASS_HEAD.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
