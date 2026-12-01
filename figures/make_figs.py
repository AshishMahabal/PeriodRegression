"""
Figures for the supplementary material. Reads run outputs only (no inference).

  python make_figs.py            -> figs/*.pdf

Two-channel model = synthv7_runs/v7_seed{42,00,01}; density only = abl/v7abl_dens_s{42,00,01}.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm

ROOT = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data"))
B = ROOT / "dmdt_runs/synthv7_runs"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
HOLD = set(pd.read_parquet(str(paths.artifact("holdout"))).sample_id)
SYN_H5 = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data")) / "synth_tess_v7.h5"
SYN_CACHE = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data")) / "cache_model8_v3_wavmean_ls27_synthv7.h5"
REAL_H5 = ROOT / "data/outputs/tess_combined.h5"

REF = [B / f"v7_seed{s}" for s in ("42", "00", "01")]
DENS = [B / f"abl/v7abl_dens_s{s}" for s in ("42", "00", "01")]
CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]
EDGES = np.linspace(-2.1549, 1.4728, 225); CENT = 0.5 * (EDGES[1:] + EDGES[:-1])

# palette: reference instance, first three categorical slots (validated all-pairs, light mode)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, RULE = "#0b0b0b", "#52514e", "#8a8985", "#d9d8d4"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#dbe8f8", "#8fb7ea", "#2a78d6", "#123a6b"])

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.linewidth": 0.5, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "lines.linewidth": 1.2,
})
W1 = 6.3  # text width, inches


def softmax(z):
    z = z.astype(np.float64); z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def real(run):
    r = np.load(run / "eval_69k/logits.npz", allow_pickle=True)
    p = softmax(r["period_logits"]); y = p @ CENT
    s = np.sqrt(np.clip(p @ CENT ** 2 - y ** 2, 0, None))
    return dict(sid=r["sample_id"].astype(str), pref=r["true_period"].astype(float), p=10 ** y, w=s, aux=r["aux_logits"])


def synth(run):
    r = np.load(run / "synth_test_logits.npz", allow_pickle=True)
    p = softmax(r["period_logits"]); y = p @ CENT
    s = np.sqrt(np.clip(p @ CENT ** 2 - y ** 2, 0, None))
    return dict(gid=r["global_id"], cls=r["cls"].astype(str), pref=r["true_period"].astype(float), p=10 ** y, w=s,
                aux=r["aux_logits"])


def ok(d):
    return np.abs(d["p"] / d["pref"] - 1) < 0.1


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); plt.close(fig); print("wrote", name)


# --------------------------------------------------------------------------------------------- 1
def fig_dmdt():
    d = synth(REF[0]); good = ok(d)
    with h5py.File(SYN_H5, "r") as f:
        snr = f["metadata/ground_truth/snr"][:]
    pick = []
    for c, lo, hi in (("RRab", 0.45, 0.7), ("EA", 1.5, 4.0), ("ROT", 2.0, 6.0)):
        m = (d["cls"] == c) & good & (d["pref"] > lo) & (d["pref"] < hi)
        idx = np.where(m)[0]; q = snr[d["gid"][idx]]
        pick.append((c, int(d["gid"][idx[np.argsort(q)[int(0.8 * len(q))]]]), float(d["pref"][idx[np.argsort(q)[int(0.8 * len(q))]]])))
    fig, ax = plt.subplots(3, 3, figsize=(W1, 4.2), gridspec_kw=dict(height_ratios=[0.7, 1, 1], hspace=0.55, wspace=0.18))
    ext = [np.log10(0.007), np.log10(27), -4, 4]
    with h5py.File(SYN_H5, "r") as f, h5py.File(SYN_CACHE, "r") as cch:
        assert cch["global_ids"][pick[0][1]] == pick[0][1]
        for j, (c, gid, P) in enumerate(pick):
            g = f[f"{c}/SYN_{gid:07d}"]; t = g["time"][:]; m = g["mag"][:]
            a = ax[0, j]; a.plot(t - t[0], m, ".", ms=0.6, color=INK2, rasterized=True)
            a.invert_yaxis(); a.set_xlim(0, 27); a.set_title(f"{c},  $P$ = {P:.3g} d", loc="left", pad=3)
            a.set_xlabel("time (d)", labelpad=1)
            if j == 0:
                a.set_ylabel("mag")
            h = cch["histograms"][gid].astype(np.float64)
            for i, (name, img) in enumerate((("$H^0$ pair density", h[0]), ("$H^1$ wavelet-weighted", h[1]))):
                a = ax[1 + i, j]
                a.imshow(img, origin="lower", extent=ext, aspect="auto", cmap=SEQ,
                         norm=PowerNorm(0.5, 0, np.percentile(img[img > 0], 99.5)),
                         interpolation="nearest", rasterized=True)
                for k in range(1, 6):
                    if k * P < 27:
                        a.plot([np.log10(k * P)] * 2, [3.55, 4.0], color=ORANGE, lw=1.0, solid_capstyle="butt")
                a.set_xticks(np.log10([0.01, 0.1, 1, 10])); a.set_xticklabels(["0.01", "0.1", "1", "10"])
                a.set_yticks([-4, 0, 4])
                if j == 0:
                    a.set_ylabel("$\\Delta m$ (MAD units)")
                a.set_title(name, loc="left", pad=2, fontsize=7, color=INK2)
                if i == 1:
                    a.set_xlabel("$\\Delta t$ (d, log scale)", labelpad=1)
                for s in a.spines.values():
                    s.set_visible(False)
    save(fig, "fig_dmdt")
    return pick


# --------------------------------------------------------------------------------------------- 2
FS = [(0.25, "1/4"), (1 / 3, "1/3"), (0.5, "1/2"), (1, "1"), (2, "2"), (3, "3"), (4, "4")]


def land(d):
    r = d["p"] / d["pref"]; out = np.full(len(r), "none", dtype=object)
    for F, lab in sorted(FS, key=lambda x: x[0] != 1):
        hit = (out == "none") & (np.abs(F * r - 1) < 0.1); out[hit] = lab
    return out


def fig_pred_vs_ref():
    d = real(REF[0])
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.55), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.32))
    a = ax[0]; x, y = np.log10(d["pref"]), np.log10(d["p"])
    bins = np.linspace(-2.1, 1.45, 150)
    H, _, _ = np.histogram2d(x, y, bins=[bins, bins])
    a.imshow(H.T, origin="lower", extent=[bins[0], bins[-1]] * 2, cmap=SEQ, norm=LogNorm(1, H.max()), aspect="equal",
             interpolation="nearest", rasterized=True)
    for k, lab in ((0, ""), (np.log10(2), "2$\\times$"), (-np.log10(2), "½$\\times$")):
        a.plot(bins, bins + k, color=INK2 if not k else MUTED, lw=0.6, ls="-" if not k else (0, (3, 2)))
        if lab:
            a.text(-1.45 if k > 0 else -1.0, (-1.45 if k > 0 else -1.0) + k + (0.15 if k > 0 else -0.2), lab, color=INK2, fontsize=7, ha="center")
    tk = [-2, -1, 0, 1]; tl = ["0.01", "0.1", "1", "10"]
    a.set_xticks(tk); a.set_xticklabels(tl); a.set_yticks(tk); a.set_yticklabels(tl)
    a.set_xlim(bins[0], bins[-1]); a.set_ylim(bins[0], bins[-1])
    a.set_xlabel("reference period (d)"); a.set_ylabel("predicted period (d)")
    a.set_title("two-channel model, 68,990 real recordings", loc="left", pad=3)
    a = ax[1]
    labs = ["1/4", "1/3", "1/2", "1", "2", "3", "4", "none"]
    for k, (runs, col, name) in enumerate(((REF, BLUE, "two-channel"), (DENS, ORANGE, "density only"))):
        sh = np.array([[np.mean(land(real(r)) == l) for l in labs] for r in runs])
        xs = np.arange(len(labs)) + (k - 0.5) * 0.38
        a.bar(xs, sh.mean(0), width=0.36, color=col, label=name, linewidth=0)
        for xi, v in zip(xs, sh.mean(0)):
            if v > 0.1:
                a.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6, color=INK2)
    a.set_xticks(np.arange(len(labs))); a.set_xticklabels(labs)
    a.set_xlabel("factor $F$ with $F\\hat P$ within 10% of the reference")
    a.set_ylabel("share of recordings"); a.set_ylim(0, 0.8)
    a.legend(loc="upper left", handlelength=1.0)
    a.set_title("where predictions land (3 seeds)", loc="left", pad=3)
    save(fig, "fig_pred_vs_ref")


# --------------------------------------------------------------------------------------------- 3
PB = [0.007, 0.1, 0.3, 1, 3, 10, 27.01]


def by_period(d):
    b = np.digitize(d["pref"], PB) - 1; g = ok(d)
    return np.array([g[b == i].mean() for i in range(len(PB) - 1)])


def fig_by_period():
    fig, a = plt.subplots(figsize=(W1 * 0.62, 2.3))
    x = np.arange(len(PB) - 1)
    series = (("synthetic, two-channel", [synth(r) for r in REF], AQUA, (0, (3, 1.5))),
              ("real, density only", [real(r) for r in DENS], ORANGE, "-"),
              ("real, two-channel", [real(r) for r in REF], BLUE, "-"))
    for name, ds, col, ls in series:
        v = np.array([by_period(d) for d in ds]); m, s = v.mean(0), v.std(0, ddof=1)
        a.fill_between(x, m - s, m + s, color=col, alpha=0.15, lw=0)
        a.plot(x, m, ls=ls, color=col, marker="o", ms=3.5, mec="white", mew=0.6, label=name)
    cyc = [27 / np.sqrt(PB[i] * min(PB[i + 1], 27)) for i in range(len(PB) - 1)]
    a.set_xticks(x); a.set_xticklabels([f"{PB[i]:g}–{min(PB[i + 1], 27):g}\n≈{c:.0f} cyc" if c >= 1.5 else f"{PB[i]:g}–27\n≈{c:.1f} cyc"
                                        for i, c in enumerate(cyc)])
    h, l = a.get_legend_handles_labels(); a.legend(h[::-1], l[::-1], loc="lower left", handlelength=1.8)
    a.set_xlim(-0.3, x[-1] + 0.3); a.set_ylim(0, 1.02)
    a.set_xlabel("reference period (d) and cycles per sector"); a.set_ylabel("$w_{10}$ (synthetic) / agreement (real)")
    save(fig, "fig_by_period")


# --------------------------------------------------------------------------------------------- 4
ARMS = [  # name, real agreement all (mean, sd), fold win (mean, sd), kind
    ("two-channel", 0.608, 0.012, 0.597, 0.011, "main"),
    ("density only", 0.692, 0.004, 0.655, 0.002, "main2"),
    ("wavelet only", 0.574, 0.008, 0.566, 0.013, "arm"),
    ("periodogram tokens", 0.511, 0.023, 0.538, 0.016, "arm"),
    ("structure function", 0.642, 0.004, 0.619, 0.009, "arm"),
    ("no aux. losses", 0.618, 0.003, 0.606, 0.008, "arm"),
    ("random pos. init", 0.618, 0.004, 0.603, 0.004, "arm"),
    ("scalar head", 0.389, 0.006, 0.455, 0.005, "arm"),
    ("LightPred", 0.528, 0, 0.546, 0, "pub"),
    ("Claytor/Schochet", 0.388, 0, 0.479, 0, "pub"),
    ("Blancato et al.", 0.224, 0, 0.344, 0, "pub"),
]
LAB = {"two-channel": (0.545, 0.640), "density only": (0.692, 0.700), "wavelet only": (0.505, 0.600),
       "periodogram tokens": (0.548, 0.505), "structure function": (0.672, 0.585), "no aux. losses": (0.640, 0.545),
       "random pos. init": (0.600, 0.525), "scalar head": (0.405, 0.430), "LightPred": (0.455, 0.575),
       "Claytor/Schochet": (0.405, 0.480), "Blancato et al.": (0.240, 0.335)}


def fig_arms():
    fig, a = plt.subplots(figsize=(W1 * 0.62, 2.7))
    for name, xm, xs, ym, ys, kind in ARMS:
        col = {"main": BLUE, "main2": ORANGE, "arm": INK2, "pub": MUTED}[kind]
        mk = "o" if kind != "pub" else "s"
        a.errorbar(xm, ym, xerr=xs or None, yerr=ys or None, fmt=mk, ms=5 if kind.startswith("main") else 4,
                   color=col, mfc=col if kind != "pub" else "white", mec=col, mew=0.8, elinewidth=0.6, capsize=0)
        tx, ty = LAB[name]
        a.annotate(name, (xm, ym), (tx, ty), fontsize=6.5, ha="center" if name == "density only" else "left",
                   va="center", color=INK if kind.startswith("main") else INK2,
                   arrowprops=dict(arrowstyle="-", color=RULE, lw=0.5, shrinkA=1, shrinkB=3))
    a.set_xlim(0.2, 0.78); a.set_ylim(0.3, 0.9)
    a.set_xlabel("real agreement $w_{10}$ (68,990 recordings)"); a.set_ylabel("fold win (4,161 hold-out recordings)")
    save(fig, "fig_arms")


# --------------------------------------------------------------------------------------------- 5
COV = np.linspace(0.3, 1.0, 36)


def selective(d, mask):
    w, g = d["w"][mask], ok(d)[mask]; o = np.argsort(w)
    return np.array([g[o[: max(1, int(round(c * len(o))))]].mean() for c in COV])


def fig_selective():
    fig, a = plt.subplots(figsize=(W1 * 0.5, 2.3))
    ser = (("synthetic, two-channel", REF, synth, AQUA, (0, (3, 1.5))),
           ("real hold-out, density only", DENS, real, ORANGE, "-"),
           ("real hold-out, two-channel", REF, real, BLUE, "-"))
    for name, runs, fn, col, ls in ser:
        v = []
        for r in runs:
            d = fn(r); m = np.isin(d["sid"], list(HOLD)) if "sid" in d else np.ones(len(d["p"]), bool)
            v.append(selective(d, m))
        v = np.array(v); m_, s_ = v.mean(0), v.std(0, ddof=1)
        a.fill_between(COV * 100, m_ - s_, m_ + s_, color=col, alpha=0.15, lw=0)
        a.plot(COV * 100, m_, color=col, ls=ls)
        a.text(31, m_[0] + (0.012 if "synthetic" not in name else -0.045), name, fontsize=6.5, color=INK)
    a.set_xlim(102, 28); a.set_ylim(0.55, 1.01)
    a.set_xlabel("coverage (%), narrowest posteriors kept"); a.set_ylabel("$w_{10}$ / agreement on kept")
    save(fig, "fig_selective")


# --------------------------------------------------------------------------------------------- 6
def fig_confusion():
    with h5py.File(REAL_H5, "r") as f:
        g = f["metadata/ground_truth"]; rc = dict(zip(g["sample_id"].asstr()[:], g["table5_type"].asstr()[:]))
    Ms = []
    for r in REF:
        d = real(r); t = np.array([rc.get(x, "") for x in d["sid"]]); p = np.array(CLASSES)[d["aux"].argmax(1)]
        Ms.append(np.array([[np.mean(p[t == c] == e) for e in CLASSES] for c in CLASSES]))
    M = np.mean(Ms, 0)
    sd = synth(REF[0]); Ms2 = []
    for r in REF:
        d = synth(r); p = np.array(CLASSES)[d["aux"].argmax(1)]
        Ms2.append(np.array([[np.mean(p[d["cls"] == c] == e) for e in CLASSES] for c in CLASSES]))
    M2 = np.mean(Ms2, 0)
    fig, ax = plt.subplots(1, 2, figsize=(W1, 3.0), gridspec_kw=dict(wspace=0.08))
    for a, MM, ttl in ((ax[0], M2, "synthetic test (exact labels)"), (ax[1], M, "real recordings (catalogue labels)")):
        a.imshow(MM, cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        for i in range(10):
            for j in range(10):
                if MM[i, j] >= 0.05:
                    a.text(j, i, f"{MM[i, j]:.2f}".lstrip("0") if MM[i, j] < 1 else "1", ha="center", va="center",
                           fontsize=5.6, color="white" if MM[i, j] > 0.55 else INK)
        a.set_xticks(range(10)); a.set_xticklabels(CLASSES, rotation=60, ha="right")
        a.set_yticks(range(10)); a.set_yticklabels(CLASSES if a is ax[0] else [])
        a.set_title(ttl, loc="left", pad=3); a.set_xlabel("predicted class")
        for s in a.spines.values():
            s.set_visible(False)
        a.tick_params(length=0)
    ax[0].set_ylabel("true class")
    save(fig, "fig_confusion")


# --------------------------------------------------------------------------------------------- 7
def fig_theta():
    t = pd.read_parquet(B / "v7_seed42/fold/theta.parquet")
    c = pd.read_parquet(B / "controls/fold_catalogue_theta.parquet").drop(columns="P_ref")
    s = t.merge(c, on="key"); s = s[s.cat_15 < 0.7]
    same = np.abs(s.P2 / s.P_ref - 1) < 0.1; g = s[same]
    fig, ax = plt.subplots(1, 2, figsize=(W1, 2.45), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.3))
    a = ax[0]
    a.plot(g.cat_15, g.s2_15, ".", ms=1.4, color=BLUE, alpha=0.35, rasterized=True, mew=0)
    a.plot([0, 0.7], [0, 0.7], color=INK2, lw=0.6)
    a.set_xlim(0, 0.7); a.set_ylim(0, 0.7); a.set_aspect("equal")
    a.set_xlabel("$\\bar\\theta$, reference period"); a.set_ylabel("$\\bar\\theta$, refined prediction")
    a.text(0.03, 0.64, f"below the line: {(g.s2_15 < g.cat_15).mean():.1%}", fontsize=7)
    a.set_title(f"same harmonic, n = {len(g):,} (seed 42)", loc="left", pad=3)
    a = ax[1]
    for v, col, name in ((g.s2_15 - g.cat_15, BLUE, "refined prediction"),):
        v = np.sort(v.values); a.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=col, lw=1.1, label=name)
    a.axvline(0, color=INK2, lw=0.6); a.set_xlim(-0.05, 0.01); a.set_ylim(0, 1)
    a.set_xlabel("$\\Delta\\bar\\theta$ against the reference period"); a.set_ylabel("cumulative share")
    a.text(-0.049, 0.93, "tighter fold $\\leftarrow$", fontsize=7, color=INK2)
    a.legend(loc="center left", handlelength=1.2)
    save(fig, "fig_theta")


if __name__ == "__main__":
    print(fig_dmdt())
    fig_pred_vs_ref()
    fig_by_period()
    fig_arms()
    fig_selective()
    fig_confusion()
    fig_theta()


# --------------------------------------------------------------------------------------------- 8
FOLD_CLASSES = ["RRab", "DSCT", "EA", "EW", "ROT", "GCAS"]


def theta15(t, m, P, M=15, n_org=1440 // 15):
    ph = (t / P) % 1.0; tot = m.var()
    out = []
    for o in np.arange(n_org) / 1440:
        b = np.floor(((ph + o) % 1.0) * M).astype(int)
        num = den = 0.0
        for j in range(M):
            x = m[b == j]
            if len(x) >= 2:
                num += ((x - x.mean()) ** 2).sum(); den += len(x) - 1
        out.append(num / den / tot)
    return float(np.mean(out))


def fig_folds():
    t = pd.read_parquet(B / "v7_seed42/fold/theta.parquet")
    c = pd.read_parquet(B / "controls/fold_catalogue_theta.parquet").drop(columns="P_ref")
    s = t.merge(c, on="key"); s = s[(s.cat_15 < 0.7) & (np.abs(s.P2 / s.P_ref - 1) < 0.1) & (s.s2_15 < s.cat_15)]
    rng = np.random.default_rng(0)
    rows = [s[s.cls == k].iloc[rng.integers(0, (s.cls == k).sum())] for k in FOLD_CLASSES]
    fig, ax = plt.subplots(len(rows), 3, figsize=(W1, 1.3 * len(rows)),
                           gridspec_kw=dict(width_ratios=[1.3, 1, 1], hspace=0.9, wspace=0.25))
    with h5py.File(REAL_H5, "r") as f:
        for i, r in enumerate(rows):
            g = f[f"lightcurves/{r.key}"]; tt = g["time"][:]; mm = g["mag"][:].astype(float)
            ok_ = np.isfinite(tt) & np.isfinite(mm); tt, mm = tt[ok_] - tt[ok_][0], mm[ok_]
            a = ax[i, 0]; a.plot(tt, mm, ".", ms=0.5, color=INK2, rasterized=True, mew=0); a.invert_yaxis()
            a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
            a.set_xlim(0, 27.5); a.set_ylabel("instr. mag", labelpad=1)
            a.set_title(f"{r.cls}, TIC {int(r.key.split('_')[1])}\nreference $P$ = {r.P_ref:.6g} d, $\\bar\\theta$ = {r.cat_15:.3f}",
                        loc="left", pad=2, fontsize=6.8)
            for j, (P, lab) in enumerate(((r.P1, "first stage"), (r.P2, "refined"))):
                th = theta15(tt, mm, P)
                ph = (tt / P) % 1.0; b = ax[i, 1 + j]
                for k in (0, 1):
                    b.plot(ph + k, mm, ".", ms=0.5, color=BLUE if j else MUTED, alpha=0.5, rasterized=True, mew=0)
                e = np.linspace(0, 1, 51); idx = np.digitize(ph, e) - 1
                med = np.array([np.median(mm[idx == q]) if np.any(idx == q) else np.nan for q in range(50)])
                xc = 0.5 * (e[1:] + e[:-1]); b.plot(np.r_[xc, xc + 1], np.r_[med, med], color=INK, lw=0.8)
                b.invert_yaxis(); b.set_xlim(0, 2); b.set_xticks([0, 0.5, 1, 1.5, 2])
                b.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
                b.set_title(f"{lab}\n$P$ = {P:.6g} d, $\\bar\\theta$ = {th:.3f}", loc="left", pad=2, fontsize=6.8)
                if i == len(rows) - 1:
                    b.set_xlabel("phase", labelpad=1)
            if i == len(rows) - 1:
                a.set_xlabel("time (d)", labelpad=1)
            print(r.cls, r.key, r.P1, r.P2, r.P_ref, r.cat_15, r.s2_15)
    save(fig, "fig_folds")
