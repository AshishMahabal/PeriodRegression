"""
Foldability on real data for every finished run (reference seeds and ablation arms).

Real stars have no true period, so the primary real-data score is how tightly the estimated
period folds the observed light curve, against the catalogue period on the same photometry.
For each run: its stage-1 predictions on the 6,753-star hold-out go through the frozen
stage 2 (stage2_gridfree/run.py), and every period is scored with origin-averaged
Stellingwerf theta (1440/n_b origins).

  gated     theta_cat(n_b = 15) < 0.7: the catalogue period folds the star at all
  same      stage-2 period within 10% of the catalogue period (same harmonic: theta favours
            longer periods, so only same-harmonic periods are compared)
  fold win  theta_s2 < theta_cat at n_b = 15

Reported per run, then mean +- s.d. per arm:
  fold win (all gated)        P(same and fold win | gated)          -- primary
  fold win (same harmonic)    P(fold win | gated, same)             -- in-sample protocol
  median theta, same harmonic: stage 2 vs catalogue
  fold win, no filter         P(theta_s2 < theta_cat) at n_b = 10 over all hold-out stars
  catalogue agreement         w1, w10 of the stage-2 period          -- secondary

  python fold_arms.py [--device cuda:1] [--procs 32]     -> controls/FOLD_ARMS.md
Runs already scored (fold/holdout_s2.parquet + fold/theta.parquet) are skipped.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__import__("os").environ.get("DMDT_OUTPUT_ROOT", "reproduction_outputs"))   # run directories
S2 = Path(__file__).resolve().parents[1] / "stage2"
sys.path.insert(0, str(S2))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # release root
import h5py  # noqa: E402
from dmdt_period import paths  # noqa: E402

REAL_H5 = str(paths.artifact("real_bank"))
HOLD = str(paths.artifact("holdout"))
GATE = 0.7   # the reference period folds the recording at all: theta_ref (n_b = 15) < 0.7


def read(sid):
    """Time-sorted light curve of one real recording, first observation at t = 0."""
    with h5py.File(REAL_H5, "r") as f:
        g = f["lightcurves"][sid]
        t, m, e = g["time"][:], g["mag"][:], g["magerr"][:]
    t, m, e = (np.asarray(x, np.float64) for x in (t, m, e))
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
    t, m, e = t[ok], m[ok], e[ok]
    o = np.argsort(t, kind="stable")
    return t[o] - t[o][0], m[o], e[o]

PY = sys.executable
NBS = (10, 15)
CAT_CACHE = B / "controls/fold_catalogue_theta.parquet"
ARM_OF = [("claytor_", "Claytor/Schochet CNN (published, retrained)"), ("blancato_", "Blancato 1-D CNN (published, retrained)"),
          ("lightpred", "LightPred (published, retrained)"),
          ("v7_seed", "full (density + wavelet, aux losses)"), ("v7abl_dens_", "density channel only"),
          ("v7abl_wav_", "wavelet channel only"), ("v7abl_ls_", "periodogram input (same backbone, head, loss, data)"),
          ("v7abl_sf_", "structure-function input (1-D, from the density channel)"),
("v7abl_noaux_", "no auxiliary losses"),
          ("v7abl_scalar_", "scalar head (Huber) instead of HL-Gauss"),
          ("v7abl_posrand_", "random positional init (no log-lag prior)")]


def _theta(args):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    from dmdt_period.fold import pdm
    sid, Ps = args
    t, m, _ = read(sid)
    v = float(m.var()); mc = m - m.mean()
    return sid, {(k, nb): pdm.theta(t, m, P, nbins=nb, var_tot=v, m_centred=mc) for k, P in Ps.items() for nb in NBS}


def thetas(jobs, procs):
    with ProcessPoolExecutor(procs) as ex:
        return dict(ex.map(_theta, jobs, chunksize=16))


def catalogue_theta(hold, procs):
    """theta at the reference period for every hold-out recording (hold: key, P_ref)."""
    if CAT_CACHE.exists():
        return pd.read_parquet(CAT_CACHE)
    out = thetas([(r.key, {"cat": r.P_ref}) for r in hold.itertuples()], procs)
    d = hold[["key", "P_ref"]].copy()
    for k in ("cat",):
        for nb in NBS:
            d[f"{k}_{nb}"] = [out[s][(k, nb)] for s in d.key]
    d.to_parquet(CAT_CACHE)
    return d


EXTRA: list = []          # extra run directories (published baselines), set by --extra


def runs():
    """Runs scored on the corrected (zero-based time) real inputs."""
    out = [B / f"v7_seed{s}" for s in ("42", "00", "01")] + sorted((B / "abl").glob("v7abl_*_s*"))
    ok = []
    for d in out:
        log = d / "eval69k.log"
        if (d / "eval_69k/predictions.csv").exists() and (
                (d / "eval_69k_abst").exists() or (log.exists() and "ls27_t0" in log.read_text(errors="ignore"))):
            ok.append(d)
    return ok + [Path(e) for e in EXTRA if (Path(e) / "eval_69k/predictions.csv").exists()]


def score_run(d: Path, hold_ids: set, cat: pd.DataFrame, device: str, procs: int):
    f = d / "fold"; f.mkdir(exist_ok=True)
    if not (f / "theta.parquet").exists():
        p = pd.read_csv(d / "eval_69k/predictions.csv")
        p[p.sample_id.isin(hold_ids)].to_csv(f / "holdout_stage1.csv", index=False)
        cfg = S2 / "runs/frozen_rung.json"
        r = subprocess.run([PY, str(S2 / "run.py"), "--source", "real", "--stage1", str(f / "holdout_stage1.csv"),
                            "--out", str(f / "holdout_s2.parquet"), "--cfg", str(cfg), "--device", device],
                           cwd=S2, capture_output=True, text=True)
        (f / "stage2.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise RuntimeError(f"stage 2 failed for {d.name}: see {f / 'stage2.log'}")
        s = pd.read_parquet(f / "holdout_s2.parquet")[["key", "cls", "P1", "P_ref", "P2"]]
        out = thetas([(r.key, {"s1": r.P1, "s2": r.P2}) for r in s.itertuples()], procs)
        for k in ("s1", "s2"):
            for nb in NBS:
                s[f"{k}_{nb}"] = [out[x][(k, nb)] for x in s.key]
        s.to_parquet(f / "theta.parquet")
    s = pd.read_parquet(f / "theta.parquet").merge(cat.drop(columns="P_ref"), on="key", how="inner")
    gated = s.cat_15 < GATE
    same = np.abs(s.P2 / s.P_ref - 1) <= 0.1
    win = s.s2_15 < s.cat_15
    g = s[gated]; gs = s[gated & same]
    e2 = np.abs(s.P2 / s.P_ref - 1); e1 = np.abs(s.P1 / s.P_ref - 1)
    return {
        "n": len(s), "n_gated": int(gated.sum()),
        "win_all": float((same & win)[gated].mean()),
        "same": float(same[gated].mean()),
        "win_same": float(win[gated & same].mean()),
        "med_s2": float(gs.s2_15.median()), "med_cat": float(gs.cat_15.median()),
        "win_nofilter": float((s.s2_10 < s.cat_10).mean()),
        "w1": float((e2 < 0.01).mean()), "w10": float((e2 < 0.1).mean()), "w10_s1": float((e1 < 0.1).mean()),
        "cls": {c: float((same & win)[gated & (s.cls == c)].mean()) for c in sorted(s.cls.unique())
                if (gated & (s.cls == c)).sum() >= 30},
    }


def ms(v, k=3):
    v = np.asarray(v, float)
    return f"{v.mean():.{k}f} ± {v.std(ddof=1):.{k}f}" if len(v) > 1 else f"{v[0]:.{k}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra run dirs with eval_69k/predictions.csv (published baselines); dir name must start with claytor_/blancato_/lightpred")
    ap.add_argument("--summary-only", action="store_true",
                    help="summarise the runs already scored; never start stage 2 (safe next to a running pass)")
    a = ap.parse_args()
    EXTRA.extend(a.extra)
    hold_ids = set(pd.read_parquet(HOLD).sample_id)
    first = runs()[0] / "eval_69k/predictions.csv"           # true_period = reference period
    ref = pd.read_csv(first)[["sample_id", "true_period"]]
    ref = ref[ref.sample_id.isin(hold_ids)].rename(columns={"sample_id": "key", "true_period": "P_ref"})
    cat = catalogue_theta(ref.sort_values("key").reset_index(drop=True), a.procs)
    res = {}
    for d in runs():
        if a.summary_only and not (d / "fold/theta.parquet").exists():
            continue
        try:
            res[d.name] = score_run(d, hold_ids, cat, a.device, a.procs)
            print(f"{d.name}: fold win {res[d.name]['win_all']:.3f}  (same-harmonic {res[d.name]['win_same']:.3f})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{d.name}: {e}", flush=True)
    arms = {}
    for name, r in res.items():
        lab = next(l for p, l in ARM_OF if name.startswith(p))
        arms.setdefault(lab, []).append((name, r))
    L = ["# Foldability on the real hold-out (fold_arms.py)", "",
         "Real stars have no true period; the primary real-data score is fold tightness against the catalogue period "
         "on the same photometry. Every run: its stage-1 hold-out predictions -> frozen stage 2 -> origin-averaged "
         f"theta (1440/n_b origins). Gated = catalogue folds (theta_cat < {GATE} at n_b 15). "
         "'Fold win' = stage-2 period on the catalogue's harmonic (within 10%) AND theta lower than the catalogue's, "
         "over all gated stars. Catalogue agreement (w1, w10 after stage 2) is secondary.", "",
         "## Main table", "",
         "| arm | seeds | fold win (all gated) | same harmonic | fold win within same harmonic | median theta same-harm: stage 2 / catalogue | fold win, no filter (n_b 10) | agreement w1 | agreement w10 | stage-1 w10 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, lab in ARM_OF:
        if lab not in arms:
            continue
        rs = [r for _, r in arms[lab]]
        g = lambda k: [r[k] for r in rs]  # noqa: E731
        L.append(f"| {lab} | {len(rs)} | {ms(g('win_all'))} | {ms(g('same'))} | {ms(g('win_same'))} | "
                 f"{np.mean(g('med_s2')):.4f} / {np.mean(g('med_cat')):.4f} | {ms(g('win_nofilter'))} | "
                 f"{ms(g('w1'))} | {ms(g('w10'))} | {ms(g('w10_s1'))} |")
    classes = sorted({c for r in res.values() for c in r["cls"]})
    L += ["", "## Fold win (all gated) per class", "", "| arm | " + " | ".join(classes) + " |",
          "|---|" + "---|" * len(classes)]
    for _, lab in ARM_OF:
        if lab in arms:
            rs = [r for _, r in arms[lab]]
            L.append(f"| {lab} | " + " | ".join(ms([r["cls"].get(c, np.nan) for r in rs]) for c in classes) + " |")
    # status: which runs are scored, which are being scored, which are still training
    expected = [f"v7_seed{x}" for x in ("42", "00", "01")] + sorted(p.stem for p in (B / "abl").glob("v7abl_*_s*.yaml"))
    ready = {d.name for d in runs()}
    def by_arm(names):
        g = {}
        for n in names:
            lab = next(l for p_, l in ARM_OF if n.startswith(p_))
            g.setdefault(lab, []).append("s" + n.split("_s")[-1].replace("eed", ""))
        return "; ".join(f"{k} ({', '.join(v)})" for k, v in g.items()) or "none"
    L += ["", "## Status", "",
          f"- scored: {by_arm([n for n in expected if n in res])}",
          f"- stage 2 and theta in progress: {by_arm([n for n in expected if n in ready and n not in res])}",
          f"- still training or awaiting real-data scoring: {by_arm([n for n in expected if n not in ready])}"]
    L += ["", "## Per run", "", "| run | n | n gated | fold win | same harmonic | fold win same-harm | w10 after stage 2 |",
          "|---|---|---|---|---|---|---|"]
    for n, r in sorted(res.items()):
        L.append(f"| {n} | {r['n']:,} | {r['n_gated']:,} | {r['win_all']:.3f} | {r['same']:.3f} | {r['win_same']:.3f} | {r['w10']:.3f} |")
    (B / "controls/FOLD_ARMS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
