"""
Detail of the auxiliary class head, from saved logits (no inference). Complements class_head.py.

  * reference baselines: majority class (always ROT), class prior;
  * balanced accuracy (mean per-class recall) per arm, synthetic and real;
  * per-class precision / recall / F1 for reference and density only, synthetic and real;
  * row-normalised confusion matrices (mean over seeds), synthetic and real, reference and density only;
  * what the head calls the two catalogue classes absent from training (UV, YSO);
  * real accuracy against the catalogue's own class probability (table5_prob);
  * prior shift: training classes are balanced, real ones are not. Two post-hoc corrections of the class
    posterior (no retraining): (a) "catalogue prior": reweight by the real class shares counted on the
    non-hold-out stars, scored on the hold-out; (b) "EM prior": Saerens et al. (2002) EM estimate of the
    real class prior from the unlabelled real posteriors alone (no labels used), scored on all real stars.

  python class_detail.py   -> controls/CLASS_DETAIL.md
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

B = Path(__file__).resolve().parents[1]
REAL_H5 = str(paths.artifact("real_bank"))
HOLD = set(pd.read_parquet(str(paths.artifact("holdout"))).sample_id)
CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]
ARM = [("v7_seed", "reference"), ("v7abl_dens_", "density only"), ("v7abl_wav_", "wavelet only"),
       ("v7abl_ls_", "periodogram input"), ("v7abl_sf_", "structure-function input"),
       ("v7abl_scalar_", "scalar head"), ("v7abl_posrand_", "random positional init")]
DETAIL = ("reference", "density only")


def real_meta():
    with h5py.File(REAL_H5, "r") as f:
        g = f["metadata/ground_truth"]
        sid = g["sample_id"].asstr()[:]
        return dict(zip(sid, g["table5_type"].asstr()[:])), dict(zip(sid, g["table5_prob"][:]))


def prf(t, p):
    out = {}
    for c in CLASSES:
        tp = np.sum((t == c) & (p == c)); fp = np.sum((t != c) & (p == c)); fn = np.sum((t == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan
        out[c] = (pr, rc, 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan, int(tp + fn), int(tp + fp))
    return out


def conf(t, p):
    M = np.full((len(CLASSES), len(CLASSES)), np.nan)
    for i, c in enumerate(CLASSES):
        m = t == c
        if m.any():
            M[i] = [np.mean(p[m] == d) for d in CLASSES]
    return M


def main():
    rcls, rprob = real_meta()
    runs = [B / f"v7_seed{s}" for s in ("42", "00", "01")] + sorted((B / "abl").glob("v7abl_*_s*"))
    rows, prfs, confs, unseen, byprob = [], [], [], [], []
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
        if s["aux_logits"].shape[1] != 10:
            continue
        st = s["cls"].astype(str); sp = np.array(CLASSES)[s["aux_logits"].argmax(1)]
        r = np.load(d / "eval_69k/logits.npz", allow_pickle=True)
        sid = r["sample_id"].astype(str)
        rt = np.array([rcls.get(x, "") for x in sid]); rp = np.array(CLASSES)[r["aux_logits"].argmax(1)]
        pb = np.array([rprob.get(x, np.nan) for x in sid], float)
        tr = np.isin(rt, CLASSES); ho = tr & np.isin(sid, list(HOLD))
        bal = lambda t, p: np.nanmean([np.mean(p[t == c] == c) for c in CLASSES if np.any(t == c)])  # noqa: E731
        rows.append(dict(arm=lab, run=d.name, s_bal=bal(st, sp), r_bal=bal(rt[tr], rp[tr]), h_bal=bal(rt[ho], rp[ho]),
                         s_acc=np.mean(st == sp), r_acc=np.mean(rt[tr] == rp[tr]), n_real=int(tr.sum())))
        for setn, t, p in (("synthetic", st, sp), ("real", rt[tr], rp[tr])):
            for c, v in prf(t, p).items():
                prfs.append(dict(arm=lab, set=setn, cls=c, P=v[0], R=v[1], F=v[2], n=v[3], npred=v[4]))
            confs.append(dict(arm=lab, set=setn, M=conf(t, p)))
        for u in ("UV", "YSO"):
            m = rt == u
            unseen.append(dict(arm=lab, cls=u, n=int(m.sum()), **{c: np.mean(rp[m] == c) for c in CLASSES}))
        z = r["aux_logits"].astype(np.float64); z -= z.max(1, keepdims=True); q = np.exp(z); q /= q.sum(1, keepdims=True)
        ptr = np.array([np.mean(st == c) for c in CLASSES])
        nh = tr & ~np.isin(sid, list(HOLD))
        pcat = np.array([np.mean(rt[nh] == c) for c in CLASSES])
        qc = q * (pcat / ptr); pc = np.array(CLASSES)[qc.argmax(1)]
        pem = ptr.copy()
        for _ in range(200):
            w = q * (pem / ptr); w /= w.sum(1, keepdims=True); new = w[tr].mean(0)
            if np.abs(new - pem).max() < 1e-7:
                break
            pem = new
        pe = np.array(CLASSES)[w.argmax(1)]
        mf = lambda t, p: np.nanmean([v[2] for v in prf(t, p).values()])  # noqa: E731
        rows[-1].update(h_acc=np.mean(rt[ho] == rp[ho]), h_f1=mf(rt[ho], rp[ho]),
                        hc_acc=np.mean(rt[ho] == pc[ho]), hc_bal=bal(rt[ho], pc[ho]), hc_f1=mf(rt[ho], pc[ho]),
                        re_acc=np.mean(rt[tr] == pe[tr]), re_bal=bal(rt[tr], pe[tr]), re_f1=mf(rt[tr], pe[tr]),
                        r_f1=mf(rt[tr], rp[tr]), **{f"pem_{c}": v for c, v in zip(CLASSES, pem)})
        for lo, hi in ((0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)):
            m = tr & (pb >= lo) & (pb < hi)
            byprob.append(dict(arm=lab, bin=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(m.sum()), acc=np.mean(rt[m] == rp[m]),
                               bal=bal(rt[m], rp[m])))
    R, PR, U, BP = map(pd.DataFrame, (rows, prfs, unseen, byprob))
    order = [l for _, l in ARM if l in set(R.arm)]
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{np.mean(v):.3f}"  # noqa: E731

    # baselines from the real label distribution (training classes) and the synthetic test
    ref0 = next(d for d in runs if d.name == "v7_seed42")
    st0 = np.load(ref0 / "synth_test_logits.npz", allow_pickle=True)["cls"].astype(str)
    sid0 = np.load(ref0 / "eval_69k/logits.npz", allow_pickle=True)["sample_id"].astype(str)
    rt0 = np.array([rcls.get(x, "") for x in sid0]); rt0 = rt0[np.isin(rt0, CLASSES)]
    share = pd.Series(rt0).value_counts(normalize=True); sshare = pd.Series(st0).value_counts(normalize=True)
    L = ["# Auxiliary class head: detail (class_detail.py)", "",
         "Ten training classes. Real labels: Gao et al. (2025) Table 5 classes (a catalogue classifier, not ground truth). "
         "The no-auxiliary-loss arm has no trained class head; the scalar-head arm saved no real-data class logits; both are omitted. Mean ± s.d. over seeds.", "",
         "## Baselines", "",
         f"* Real, training classes: n = {len(rt0):,}. Always-ROT accuracy {share.max():.3f}, balanced accuracy 0.100, macro-F1 "
         f"{2 * share.max() / (1 + share.max()) / 10:.3f}. Chance under the class prior: accuracy {np.sum(share ** 2):.3f}.",
         f"* Synthetic test: n = {len(st0):,}; largest class share {sshare.max():.3f} ({sshare.idxmax()}).", "",
         "Real class shares: " + ", ".join(f"{c} {share.get(c, 0):.3f}" for c in CLASSES), "",
         "Synthetic test class shares: " + ", ".join(f"{c} {sshare.get(c, 0):.3f}" for c in CLASSES), "",
         "## Accuracy and balanced accuracy (mean per-class recall)", "",
         "| arm | seeds | synth acc | synth bal. acc | real acc | real bal. acc | hold-out bal. acc |", "|---|---|---|---|---|---|---|"]
    for a in order:
        g = R[R.arm == a]
        L.append(f"| {a} | {len(g)} | {ms(g.s_acc)} | {ms(g.s_bal)} | {ms(g.r_acc)} | {ms(g.r_bal)} | {ms(g.h_bal)} |")
    L += ["", "## Prior shift: post-hoc correction of the class posterior (no retraining)", "",
          "Raw = argmax of the head. Catalogue prior = reweighted by real class shares from the non-hold-out stars, scored on the hold-out. "
          "EM prior = prior estimated from the unlabelled real posteriors (Saerens et al. 2002), no labels used, scored on all real stars.", "",
          "| arm | hold-out raw acc / macro-F1 | hold-out, catalogue prior: acc / bal. acc / macro-F1 | all real raw acc / macro-F1 | all real, EM prior: acc / bal. acc / macro-F1 |",
          "|---|---|---|---|---|"]
    for a in order:
        g = R[R.arm == a]
        L.append(f"| {a} | {np.mean(g.h_acc):.3f} / {np.mean(g.h_f1):.3f} | {ms(g.hc_acc)} / {np.mean(g.hc_bal):.3f} / {np.mean(g.hc_f1):.3f} | "
                 f"{np.mean(g.r_acc):.3f} / {np.mean(g.r_f1):.3f} | {ms(g.re_acc)} / {np.mean(g.re_bal):.3f} / {np.mean(g.re_f1):.3f} |")
    L += ["", "EM-estimated real class prior (mean over seeds) vs catalogue shares:", "", "| class | catalogue | " + " | ".join(DETAIL) + " |", "|---|---|---|---|"]
    for c in CLASSES:
        L.append(f"| {c} | {share.get(c, 0):.3f} | " + " | ".join(f"{R[R.arm == a][f'pem_{c}'].mean():.3f}" for a in DETAIL) + " |")
    for a in DETAIL:
        for setn in ("synthetic", "real"):
            g = PR[(PR.arm == a) & (PR.set == setn)].groupby("cls").agg(P=("P", "mean"), R=("R", "mean"), F=("F", "mean"),
                                                                       n=("n", "first"), npred=("npred", "mean"))
            L += ["", f"## Per-class precision / recall / F1: {a}, {setn} (mean over seeds)", "",
                  "| class | n true | n predicted | precision | recall | F1 |", "|---|---|---|---|---|---|"]
            for c in CLASSES:
                L.append(f"| {c} | {int(g.loc[c, 'n']):,} | {g.loc[c, 'npred']:,.0f} | {g.loc[c, 'P']:.3f} | {g.loc[c, 'R']:.3f} | {g.loc[c, 'F']:.3f} |")
            M = np.nanmean([c["M"] for c in confs if c["arm"] == a and c["set"] == setn], axis=0)
            L += ["", f"## Confusion matrix (row = true, share of row; mean over seeds): {a}, {setn}", "",
                  "| true \\ predicted | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
            for i, c in enumerate(CLASSES):
                L.append(f"| {c} | " + " | ".join(f"**{v:.2f}**" if i == j else (f"{v:.2f}" if v >= 0.005 else "·")
                                                   for j, v in enumerate(M[i])) + " |")
    L += ["", "## Catalogue classes not in training (what the head calls them; mean over seeds)", "",
          "| arm | class | n | " + " | ".join(CLASSES) + " |", "|---|---|---" + "|---" * len(CLASSES) + "|"]
    for a in DETAIL:
        for u in ("UV", "YSO"):
            g = U[(U.arm == a) & (U.cls == u)]
            L.append(f"| {a} | {u} | {int(g.n.iloc[0])} | " + " | ".join(f"{g[c].mean():.2f}" for c in CLASSES) + " |")
    L += ["", "## Real accuracy by the catalogue's own class probability (table5_prob)", "",
          "| arm | catalogue prob. | n | accuracy | bal. acc |", "|---|---|---|---|---|"]
    for a in DETAIL:
        for b in BP.bin.unique():
            g = BP[(BP.arm == a) & (BP.bin == b)]
            L.append(f"| {a} | {b} | {int(g.n.iloc[0]):,} | {ms(g.acc)} | {ms(g.bal)} |")
    (B / "controls/CLASS_DETAIL.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
