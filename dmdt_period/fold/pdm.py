"""Stellingwerf PDM theta and the local frequency snap, on the FULL light curve.

The frozen reference subsamples to `max_points = 5000` before computing anything
(`period_refine.refine_one`, first three lines).  This pipeline does not: it uses
every surviving cadence.  That is only affordable if theta is vectorised, so this
module replaces the reference's Python loop over phase bins with a `bincount`
formulation and evaluates the whole 81-point frequency grid in one pass.

    theta(P) = [ sum_k (n_k - 1) s_k^2 / sum_k (n_k - 1) ] / Var(m)

with bins holding fewer than two points excluded, as the reference and the spec
define it.  The bin count is `N_BINS = 15`, a deviation from the spec's n_b = 10
(see `N_BINS` below).  theta is additionally averaged over `n_align(n_b)` bin
origins (see `n_align`), which the spec does not specify at all and which
matters more than the bin count does.  The pooled numerator is computed as

    sum_k (n_k - 1) s_k^2 = sum_k ( S2_k - S1_k^2 / n_k )

from per-bin counts and power sums.  Magnitudes are centred first: TESS
instrumental magnitudes are ~ -11 with a variance of ~1e-4, so the uncentred
one-pass form would subtract two numbers near 2e6 to resolve a difference near
1e-4.  Centring is exact for theta (it is a ratio of variances) and removes the
cancellation entirely.

Why dropping the subsample matters here rather than being a free win: theta's
per-bin sample variance is the quantity being minimised, and at n = 5,000 over
10 bins a narrow eclipse contributes ~20 points to one bin.  The variance of
that bin's variance estimate is what sets how sharply the frequency grid can be
resolved, and it falls as 1/n_k.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

N_BINS = 15          # DEVIATION from the spec's n_b = 10; see below
PTS_PER_BIN = 20     # target occupancy when nbins="auto"
AUTO_MAX = 1000      # ceiling on the adaptive bin count


def auto_nbins(n: int, pts_per_bin: int = PTS_PER_BIN,
               lo: int = N_BINS, hi: int = AUTO_MAX) -> int:
    """Bin count chosen from the curve length rather than fixed at 10.

    n_b = 10 looked like the same pathology as Q95-Q5 one level up: a single
    resolution, chosen for sparse sampling, applied to data whose cadence
    resolves the feature.  A 6%-duty V eclipse gave theta = 0.81 at its true
    period and the snap locked onto ~2P, against theta = 0.019 and an exact
    snap at 200 bins.

    MOST OF THAT WAS BIN ALIGNMENT, NOT RESOLUTION.  Once theta is averaged
    over 1440/n_b bin origins (see `n_align`), n_b = 10 recovers 69.7% of the
    refine benchmark against 50.0% single-origin, and 53.4% on narrow duty
    against 18.0% -- ahead of n_b = 50 (64.6%) and n_b = 200 (56.7%) under the
    same averaging.  The residual resolution effect is real but small.  See
    bench/alignment.py for the matched control.

    theta falls monotonically with n_b and saturates at sigma^2 / Var(m), so
    "take the minimum over a ladder" would degenerate to "use the finest bins".
    The binding constraint is instead the stability of a per-bin variance
    estimate, which is set by occupancy -- hence a target of `pts_per_bin`.
    """
    return int(np.clip(n // max(pts_per_bin, 1), lo, hi))
# Why 15 rather than the spec's 10.  Measured on bench/refine_bench.py
# (31,200 refines, % recovered to 0.1% in log P), with bin origins averaged:
#
#   n_b      10     12     15     20     30     50
#   all    69.7   69.2   67.1   65.8   64.8   64.6
#   narrow 53.4   54.4   53.5   54.6   56.1   56.9
#   wide   87.1   84.8   81.4   78.0   74.0   72.7
#
# On this benchmark n_b = 10 is 2.6pt ahead overall and ties on narrow duty, so
# 15 is not the argmax here.  It is a deliberate hedge: the benchmark is
# injected shapes on real noise, its samples share host curves so the effective
# error bar is ~1-1.5pt, and 15 sits on the flat part of the curve while giving
# each bin 2/3 the phase width.  Note 1440/15 = 96 exactly, so the alignment
# sweep divides evenly.  `nbins=` overrides it everywhere; `align=1, nbins=10`
# recovers the spec definition exactly.
OVERSAMPLE = 5.0     # spec: Delta f = 1 / (5 T)
HALF_WIDTH = 40      # spec: j = -40 .. +40
HARMONICS = (1.0 / 3.0, 0.5, 1.0, 2.0, 3.0)
FOLD_MIN_CYCLES = 2.5


PHASE_SUBDIV = 1440  # phase alignments per cycle, shared by every bin count


def n_align(nbins: int, subdiv: int = PHASE_SUBDIV) -> int:
    """How many bin origins to average over: `subdiv / nbins`, at least 1.

    theta is NOT invariant to where the bin edges fall.  The partition into
    n_b bins has a free parameter -- the phase origin -- and a feature that
    straddles an edge is split between two bins, inflating both bins' WITHIN
    variance, while the same feature centred in a bin does not.  The effect is
    largest exactly where it hurts most: narrow features and few bins, i.e.
    eclipses at n_b = 10.  Since the snap picks the argmin over the frequency
    grid and each trial period lands the edges somewhere different, the
    alignment noise is aliased straight into the chosen period.

    Averaging theta over `subdiv/nbins` origins spanning one full bin width
    removes the dependence on an arbitrary choice.  The origins are equally
    spaced, so the union of edge positions is `subdiv` points for every n_b --
    the phase resolution of the alignment sweep is the same whether n_b is 10
    or 200.
    """
    return max(1, int(round(subdiv / max(int(nbins), 1))))


def _pooled_within_bin(ph: np.ndarray, mc: np.ndarray, nbins: int,
                       align: int = 1) -> float:
    """Pooled within-bin variance, averaged over `align` bin origins.

    `align = 1` is the single-origin reference definition (edges at k/n_b).

    Cost is independent of `align`.  The curve is binned ONCE at
    L = nbins * align sub-bins; every alignment is then a regroup of those
    same sub-bin power sums into runs of `align` consecutive sub-bins, and all
    L window sums come from one cumulative sum.  So 144 alignments cost one
    extra pass over 1,440 numbers, not 144 passes over 18,000 cadences.
    """
    S = max(1, int(align))
    L = nbins * S
    b = np.minimum((ph * L).astype(np.int64), L - 1)
    n = np.bincount(b, minlength=L).astype(np.float64)
    s1 = np.bincount(b, weights=mc, minlength=L)
    s2 = np.bincount(b, weights=mc * mc, minlength=L)
    if S == 1:
        use = n >= 2
        if not use.any():
            return np.nan
        num = float(np.sum(s2[use] - s1[use] ** 2 / n[use]))
        dof = float(np.sum(n[use] - 1.0))
        return num / dof if dof > 0 else np.nan

    def windows(a: np.ndarray) -> np.ndarray:
        """Sum of every run of S consecutive sub-bins, wrapping, one per start."""
        c = np.concatenate(([0.0], np.cumsum(np.concatenate([a, a[:S]]))))
        return c[S:S + L] - c[:L]

    wn, w1, w2 = windows(n), windows(s1), windows(s2)
    # alignment s puts bin j over the run starting at sub-bin (j*S - s) mod L
    idx = (np.arange(nbins)[None, :] * S - np.arange(S)[:, None]) % L
    cn, c1, c2 = wn[idx], w1[idx], w2[idx]         # (align, nbins)
    use = cn >= 2
    safe = np.where(use, cn, 1.0)
    num = np.where(use, c2 - c1 ** 2 / safe, 0.0).sum(axis=1)
    dof = np.where(use, cn - 1.0, 0.0).sum(axis=1)
    th = np.divide(num, dof, out=np.full(S, np.nan), where=dof > 0)
    return float(np.nanmean(th)) if np.isfinite(th).any() else np.nan


def _resolve(nbins, n: int) -> int:
    return auto_nbins(n) if nbins == "auto" else int(nbins)


def theta(t: np.ndarray, m: np.ndarray, P: float, *, nbins=N_BINS,
          var_tot: float | None = None, m_centred: np.ndarray | None = None,
          align: int | None = None) -> float:
    """Stellingwerf theta at one trial period.  `t` is relative time.

    `nbins="auto"` selects the bin count from the curve length (`auto_nbins`).
    `align` is the number of bin origins averaged over; `None` means
    `n_align(nbins)` = 1440/n_b, and `align=1` is the single-origin reference
    definition.  See `n_align` for why the average is the safer statistic.
    """
    nbins = _resolve(nbins, m.size)
    align = n_align(nbins) if align is None else align
    if not (np.isfinite(P) and P > 0):
        return np.nan
    if var_tot is None:
        var_tot = float(m.var())
    if not (var_tot > 0):
        return np.nan
    mc = m - m.mean() if m_centred is None else m_centred
    w = _pooled_within_bin(np.mod(t, P) / P, mc, nbins, align)
    return w / var_tot if np.isfinite(w) else np.nan


def theta_grid(t: np.ndarray, m: np.ndarray, periods: np.ndarray, *,
               nbins=N_BINS, var_tot: float | None = None,
               m_centred: np.ndarray | None = None,
               align: int | None = None) -> np.ndarray:
    """theta at many trial periods.  One `bincount` triple per period; the
    per-period cost is five linear passes over the curve, so a full 81-point
    grid on an 18,000-cadence curve is a few milliseconds."""
    nbins = _resolve(nbins, m.size)
    align = n_align(nbins) if align is None else align
    if var_tot is None:
        var_tot = float(m.var())
    mc = m - m.mean() if m_centred is None else m_centred
    out = np.full(len(periods), np.nan)
    if not (var_tot > 0):
        return out
    for i, P in enumerate(periods):
        if np.isfinite(P) and P > 0:
            w = _pooled_within_bin(np.mod(t, P) / P, mc, nbins, align)
            if np.isfinite(w):
                out[i] = w / var_tot
    return out


# The snap is a LOCAL refinement, so it must not be able to leave the harmonic
# it started on.  The spec's +/-40 steps of 1/(5T) span +/-8/T in frequency,
# which is local only while f0 >> 8/T, i.e. P0 << T/8 (~3 d on one sector).
# Past that the window reaches f -> 0: it scores 2x, 3x, 4x P0 and periods
# longer than the baseline, where theta is biased low (a fold with few cycles
# is a time-ordered smoothing), and the argmin takes them.  Measured on the v6
# cohort: 36.5% of foldable stars moved >10% off the catalogue period and 25.6%
# kept fewer than FOLD_MIN_CYCLES cycles at P_ref; S3 then folded 2-/3-/4-hump
# templates.  Two guards, both no-ops for short periods:
#   |f - f0| <= REFINE_DF_FRAC * f0      P_ref in [0.75, 1.5] x P0: no harmonic
#   T / P_ref >= min(FOLD_MIN_CYCLES, T / P0)   never fewer cycles than the gate
# j = 0 (P0 itself) always survives, so the grid is never empty.
REFINE_DF_FRAC = 1.0 / 3.0


def refine_grid(P0: float, T: float, *, oversample: float = OVERSAMPLE,
                half: int = HALF_WIDTH, df_frac: float | None = REFINE_DF_FRAC,
                min_cycles: float | None = FOLD_MIN_CYCLES) -> np.ndarray:
    """The spec's local frequency grid f_j = 1/P0 + j/(5T), j = -40..+40,
    returned as periods with non-positive frequencies dropped, and confined to
    the starting harmonic (see REFINE_DF_FRAC).  `df_frac=None, min_cycles=None`
    is the spec grid exactly."""
    if not (np.isfinite(P0) and P0 > 0):
        return np.empty(0)
    T = max(T, 1e-3)
    f0 = 1.0 / P0
    f = f0 + np.arange(-half, half + 1) / (oversample * T)
    keep = f > 0
    if df_frac is not None:
        keep &= np.abs(f - f0) <= df_frac * f0 * (1.0 + 1e-12)
    if min_cycles is not None:
        keep &= f * T >= min(min_cycles, f0 * T) * (1.0 - 1e-12)
    return 1.0 / f[keep]


LADDER = (10, 50, 200, "auto")


def _contrast(th: np.ndarray) -> float:
    """How identifiable the period is at this resolution: the depth of the
    trough relative to the typical theta on the grid.  Scale-free, so it is
    comparable between bin counts even though theta itself is not."""
    ok = np.isfinite(th)
    if ok.sum() < 5:
        return -np.inf
    lo = float(np.nanmin(th))
    typ = float(np.nanmedian(th))
    return (typ - lo) / typ if typ > 0 else -np.inf


def local_refine(t: np.ndarray, m: np.ndarray, P0: float, T: float, *,
                 nbins=N_BINS, var_tot: float | None = None,
                 m_centred: np.ndarray | None = None, align: int | None = None,
                 ladder: Tuple = LADDER, return_detail: bool = False):
    """Snap P0 to the smallest theta on the local frequency grid.

    Returns `(theta_ref, P_ref)`.  Ties and all-NaN grids fall back to P0, as in
    the reference.

    `nbins="multi"` does not fix the phase resolution, and it is a measured
    null (46.5% recovered, worse than every fixed bin count).  It was built
    when no single bin count won; with bin origins averaged, n_b = 10 wins
    outright, so the ladder is retained only for ablations.  theta itself
    cannot arbitrate between resolutions,
    because it falls monotonically with n_b and so always prefers the finest
    grid.  What is comparable across resolutions is the *contrast* -- how deep
    the trough is relative to the typical theta on the frequency grid -- which
    is a scale-free measure of how identifiable the period is at that
    resolution.  "multi" evaluates the ladder and takes the argmin of whichever
    resolution shows the sharpest trough.
    """
    Ps = refine_grid(P0, T, oversample=OVERSAMPLE, half=HALF_WIDTH)
    if Ps.size == 0:
        return (np.nan, P0, {}) if return_detail else (np.nan, P0)
    if nbins not in ("multi", "morph"):
        th = theta_grid(t, m, Ps, nbins=nbins, var_tot=var_tot,
                        m_centred=m_centred, align=align)
        if not np.isfinite(th).any():
            return (np.nan, P0, {}) if return_detail else (np.nan, P0)
        j = int(np.nanargmin(th))
        out = (float(th[j]), float(Ps[j]))
        return out + ({"nbins": _resolve(nbins, m.size)},) if return_detail else out

    if nbins == "morph":
        # resolution informed by the object's own morphology, measured
        # independently by the amplitude estimator: it reports the phase
        # resolution at which the folded excursion is largest relative to
        # noise, which is exactly "how narrow is the feature".
        from .amplitude import multiscale_ptp
        _, ad = multiscale_ptp(t, m, None, P0, return_detail=True)
        nb = int(np.clip(int(ad.get("nbins", 0)) // 8, 10, 400))
        th = theta_grid(t, m, Ps, nbins=nb, var_tot=var_tot,
                        m_centred=m_centred, align=align)
        if not np.isfinite(th).any():
            return (np.nan, P0, {}) if return_detail else (np.nan, P0)
        j = int(np.nanargmin(th))
        out = (float(th[j]), float(Ps[j]))
        return out + ({"nbins": nb},) if return_detail else out

    best = None
    for nb in ladder:
        th = theta_grid(t, m, Ps, nbins=nb, var_tot=var_tot,
                        m_centred=m_centred, align=align)
        c = _contrast(th)
        if best is None or c > best[0]:
            best = (c, th, _resolve(nb, m.size))
    if best is None or not np.isfinite(best[1]).any():
        return (np.nan, P0, {}) if return_detail else (np.nan, P0)
    c, th, nb = best
    j = int(np.nanargmin(th))
    out = (float(th[j]), float(Ps[j]))
    return out + ({"nbins": nb, "contrast": c},) if return_detail else out


def theta_transfer(t: np.ndarray, m: np.ndarray, P: float, fit: np.ndarray, *,
                   nbins=N_BINS, align: int | None = None) -> float:
    """Unexplained variance of the HELD-OUT points about a template built from
    `fit`, at period P.  Averaged over bin origins like `theta`.

    theta asks "how tight is the fold".  This asks the strictly harder question
    "does a waveform learned HERE predict the points THERE".  Which points go
    in `fit` decides what is being tested:

      interleaved halves -> a control.  Both halves span the same epochs, so a
        waveform that drifts still predicts its neighbour cadences.  This
        differs from theta only by estimator noise.
      first half vs second half IN TIME -> the drift test.  A strictly periodic
        star (an eclipser, an RR Lyrae) has the same waveform in both halves and
        scores the same as the interleaved control.  A spotted rotator does not.

    The DIFFERENCE between the two is the point.  Noise, amplitude and duty
    cycle inflate both equally; only drift separates them, so the difference is
    a duty-cycle-free measure of how strictly periodic the star is -- which is
    exactly what `characterize` claims to route on and what raw theta cannot
    measure (theta correlates with EA amplitude at Spearman -0.42).
    """
    nbins = _resolve(nbins, m.size)
    align = n_align(nbins) if align is None else align
    if not (np.isfinite(P) and P > 0):
        return np.nan
    fit = np.asarray(fit, bool)
    ev = ~fit
    if fit.sum() < nbins * 2 or ev.sum() < nbins * 2:
        return np.nan
    me = m[ev]
    sse_tot = float(((me - me.mean()) ** 2).sum())
    if sse_tot <= 0:
        return np.nan

    S, L = max(1, int(align)), nbins * max(1, int(align))
    b = np.minimum((np.mod(t, P) / P * L).astype(np.int64), L - 1)
    bf, be = b[fit], b[ev]
    nf = np.bincount(bf, minlength=L).astype(np.float64)
    sf = np.bincount(bf, weights=m[fit], minlength=L)
    ne = np.bincount(be, minlength=L).astype(np.float64)
    se = np.bincount(be, weights=me, minlength=L)
    qe = np.bincount(be, weights=me * me, minlength=L)

    def windows(a):
        c = np.concatenate(([0.0], np.cumsum(np.concatenate([a, a[:S]]))))
        return c[S:S + L] - c[:L]

    wnf, wsf, wne, wse, wqe = map(windows, (nf, sf, ne, se, qe))
    idx = (np.arange(nbins)[None, :] * S - np.arange(S)[:, None]) % L
    cnf, csf = wnf[idx], wsf[idx]
    cne, cse, cqe = wne[idx], wse[idx], wqe[idx]
    # template from the fit half; where it is unsupported, fall back to the
    # evaluation half's own mean, which costs that bin its full variance
    ok = cnf >= 2
    tmpl = np.where(ok, csf / np.where(ok, cnf, 1.0), me.mean())
    sse = (cqe - 2.0 * tmpl * cse + tmpl ** 2 * cne).sum(axis=1)
    return float(np.mean(sse) / sse_tot)


def drift(t: np.ndarray, m: np.ndarray, P: float, *, nbins=N_BINS,
          align: int | None = None) -> tuple:
    """(theta_time, theta_ctl, excess).  See `theta_transfer`.

    `theta_time` splits the curve in half IN TIME and predicts each half from
    the other; `theta_ctl` does the same with interleaved halves, which span the
    same epochs.  `excess = theta_time - theta_ctl` is the drift.
    """
    n = len(t)
    order = np.argsort(t, kind="stable")
    first = np.zeros(n, bool)
    first[order[: n // 2]] = True
    inter = (np.arange(n) % 2) == 0
    tt = np.nanmean([theta_transfer(t, m, P, first, nbins=nbins, align=align),
                     theta_transfer(t, m, P, ~first, nbins=nbins, align=align)])
    tc = np.nanmean([theta_transfer(t, m, P, inter, nbins=nbins, align=align),
                     theta_transfer(t, m, P, ~inter, nbins=nbins, align=align)])
    return float(tt), float(tc), float(tt - tc)
