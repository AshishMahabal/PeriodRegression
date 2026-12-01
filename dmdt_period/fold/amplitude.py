"""Raw amplitude estimators, and why Q95-Q5 is the wrong one.

The frozen pipeline uses

    A_raw = Q95(m) - Q5(m)

(`period_refine.refine_one`, and the spec's S1 step 2).  That statistic asks
"how far apart are the 5th and 95th percentiles of the magnitude distribution",
which is a question about how *often* the star is faint, not how faint it gets.
For a detached eclipser with a 4% duty cycle every in-eclipse cadence sits above
Q95, so the eclipse contributes nothing and A_raw measures the out-of-eclipse
scatter instead.  PROGRESS #10 records the size of the error: ~2x understatement
typically, ~5x at the 10th percentile.

This is the same statistic failing that PACE_TESS.md §1 describes one level down
-- MAD reports a 2-mag eclipsing binary as constant because 95% of its cadences
are out of eclipse.  A percentile range cannot see a low-duty-cycle feature, and
no choice of percentile fixes it: pushing to Q99.5-Q0.5 buys duty cycles above
0.5% at the price of tracking the single worst outlier.

The fix is to stop measuring the magnitude *distribution* and measure the
star's *model* instead.  `model_ptp` below is the recommended estimator: the
peak-to-peak of the adaptive-bandwidth robust phase model already built for
PACE-T, which resolves a narrow eclipse by construction (that is the property
the PACE bake-off's row 6 vs row 7 comparison isolates) and is immune to single
outliers because the fit is Tukey-biweight reweighted.  Objects with no trusted
period fall back to the same fit on the time axis.

Every estimator here has the signature `f(t, m, e, P) -> float` and returns a
magnitude range.  `raw_amplitude()` is the production entry point.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .pace_tess import MIN_GAIN, phase_model, shorth, time_model, trimmed_spread

MIN_CYCLES = 2.5     # below this a fold is not defined; use the time model


# ── the incumbent and its neighbours ────────────────────────────────────────
def q95_q5(t, m, e=None, P=None) -> float:
    """The frozen statistic.  Kept so the change is always quantifiable."""
    lo, hi = np.percentile(m, [5, 95])
    return float(hi - lo)


def percentile_range(t, m, e=None, P=None, lo=0.5, hi=99.5) -> float:
    """A wider percentile range.  Shown in the benchmark to demonstrate that
    widening the window is not a fix, only a different bias."""
    a, b = np.percentile(m, [lo, hi])
    return float(b - a)


def peak_to_peak(t, m, e=None, P=None) -> float:
    """max - min.  An upper bound, and a pure outlier statistic."""
    return float(np.max(m) - np.min(m))


def shorth_range(t, m, e=None, P=None, k=99.7) -> float:
    """Distance from the shortest-half mode to the robust extremes.

    The mode locks onto the out-of-eclipse level even at low duty (that is what
    `shorth` is for), so the two tails are measured from the right baseline.
    Still a distribution statistic, so it still cannot separate a real 0.2%-duty
    eclipse from the worst few outliers.
    """
    mode, _ = shorth(m)
    hi = np.percentile(m, k)
    lo = np.percentile(m, 100.0 - k)
    return float(max(hi - mode, 0.0) + max(mode - lo, 0.0))


def binned_ptp(t, m, e=None, P=None, nbins=None) -> float:
    """Peak-to-peak of the phase-binned median.  Needs a period.

    Resolves any feature wider than one bin and is robust inside a bin, but the
    bin width is a fixed smoothing scale: a feature narrower than 1/nbins is
    averaged against its own baseline and shrinks.  This is the estimator-level
    version of the template bake-off's binned-vs-local-linear result.
    """
    if not (P and np.isfinite(P) and P > 0):
        return np.nan
    n = m.size
    if nbins is None:
        nbins = int(np.clip(n // 40, 20, 400))
    ph = np.mod(t, P) / P
    b = np.minimum((ph * nbins).astype(np.int64), nbins - 1)
    o = np.argsort(b, kind="stable")
    bs, ms = b[o], m[o]
    ed = np.searchsorted(bs, np.arange(nbins + 1))
    med = np.array([np.median(ms[ed[i]:ed[i + 1]]) if ed[i + 1] - ed[i] >= 3
                    else np.nan for i in range(nbins)])
    if np.isfinite(med).sum() < 4:
        return np.nan
    return float(np.nanmax(med) - np.nanmin(med))


# ── the recommended estimator ───────────────────────────────────────────────
def model_ptp(t, m, e=None, P=None, *, min_gain: float = MIN_GAIN,
              return_detail: bool = False):
    """Peak-to-peak of the star's own robust model.  The production estimator.

    With a trusted period this is the adaptive-bandwidth local-linear phase
    model: bandwidth is chosen per phase node, so a 0.5%-duty eclipse is
    followed rather than smeared, and the Tukey reweighting means a cosmic ray
    cannot set the range.  Without one it is the same fit on the time axis,
    which is admissible at 2-min cadence (see PACE_TESS.md §3).

    A model has a noise floor: on a genuinely constant star the fitted curve
    still wiggles by a few times the local standard error, so `model_ptp` would
    report a small positive amplitude where `q95_q5` reports the noise width.
    The floor is estimated from the model's own residual scale and the local
    point density and removed in quadrature, so a flat star returns ~0.
    """
    n = m.size
    used = "time"
    gain = 0.0
    if P and np.isfinite(P) and P > 0:
        ph = np.mod(t, P) / P
        mod, sc, _ = phase_model(ph, m)
        var_m = max(trimmed_spread(m), 1e-9) ** 2
        gain = 1.0 - (max(trimmed_spread(m - mod), 1e-12) ** 2) / var_m
        if gain >= min_gain:
            used = "phase"
    if used == "time":
        mod, sc = time_model(t, m)
    raw = float(np.max(mod) - np.min(mod))

    # noise floor: the model is a local average of ~n_eff points with residual
    # scale sigma, so its sampling wiggle has scale sigma/sqrt(n_eff); the
    # peak-to-peak of that over the fit's effective degrees of freedom is a few
    # of those.  Measured against a flat-star null in bench/amplitude_bench.py.
    sigma = float(np.median(sc))
    n_eff = max(n / 128.0, 4.0)             # ~ points per resolution element
    floor = 4.0 * sigma / np.sqrt(n_eff)
    corrected = float(np.sqrt(max(raw ** 2 - floor ** 2, 0.0)))
    if return_detail:
        return corrected, {"raw": raw, "floor": floor, "used": used,
                           "gain": float(gain), "sigma": sigma}
    return corrected


def raw_amplitude(t, m, e=None, P=None, *, baseline: Optional[float] = None,
                  min_cycles: float = MIN_CYCLES, return_detail: bool = False):
    """Production entry point: the amplitude S1 should report.

    Folds only when the object covers at least `min_cycles` cycles, matching
    the spec's foldability gate, so the fold statistic and the amplitude agree
    about whether a period was usable.
    """
    T = float(t[-1] - t[0]) if baseline is None else baseline
    usable = bool(P and np.isfinite(P) and P > 0
                  and np.isfinite(T) and T / P >= min_cycles)
    return multiscale_ptp(t, m, e, P if usable else None,
                          return_detail=return_detail)


# ── the multiscale estimator ────────────────────────────────────────────────
LADDER = (25, 50, 100, 200, 400, 800, 1600, 3200)
MIN_PER_BIN = 5
FLOOR_C = 3.0            # calibrated against the flat-star null; see bench/amplitude_bench.py


def _binned_median(ph, m, nbins, min_per_bin=MIN_PER_BIN):
    """Per-bin medians and the robust residual scatter about them."""
    b = np.minimum((ph * nbins).astype(np.int64), nbins - 1)
    o = np.argsort(b, kind="stable")
    bs, ms = b[o], m[o]
    ed = np.searchsorted(bs, np.arange(nbins + 1))
    med = np.full(nbins, np.nan)
    for i in range(nbins):
        a, z = ed[i], ed[i + 1]
        if z - a >= min_per_bin:
            med[i] = np.median(ms[a:z])
    occ = np.isfinite(med)
    if occ.sum() < 4:
        return med, occ, np.nan, 0.0
    r = m - med[b]
    r = r[np.isfinite(r)]
    sigma = float(1.4826 * np.median(np.abs(r - np.median(r)))) if r.size else np.nan
    n_bar = float(np.median((ed[1:] - ed[:-1])[occ]))
    return med, occ, sigma, n_bar


def multiscale_ptp(t, m, e=None, P=None, *, ladder=LADDER, c=FLOOR_C,
                   return_detail: bool = False):
    """Largest noise-corrected folded excursion across a ladder of phase
    resolutions.  The recommended raw-amplitude estimator.

    A single smoothing scale cannot work.  Coarse bins have a low noise floor
    but average a narrow eclipse against its own baseline; fine bins resolve the
    eclipse but their medians scatter, and on a flat star the widest of a few
    thousand noisy bin medians is not small.  Committing to either is the
    mistake Q95-Q5 makes in a different coordinate.

    So evaluate the folded peak-to-peak at every resolution and subtract, in
    quadrature, the peak-to-peak that pure noise would have produced at that
    same resolution:

        A_k    = sqrt( max( ptp_k^2 - floor_k^2, 0 ) )
        floor_k= c * 1.2533 * sigma_k / sqrt(n_k) * sqrt(2 ln K_k)

    where `sigma_k` is the robust residual scatter about the binned model,
    `n_k` the typical bin occupancy, and the last factor is the expected range
    of K_k independent bin medians.  Report `A = max_k A_k`.

    A broad signal is then measured at a coarse scale where the floor is
    negligible, a 0.2%-duty eclipse at a fine scale where the floor is larger
    but the eclipse is far larger still, and a flat star returns ~0 at every
    scale because nothing exceeds its own floor.
    """
    if not (P and np.isfinite(P) and P > 0):
        a, d = model_ptp(t, m, e, None, return_detail=True)
        d["used"] = "time(no period)"
        d["se"] = d["floor"] / 4.0
        d["nbins"] = 0
        return (a, d) if return_detail else a
    n = m.size
    ph = np.mod(t, P) / P
    best, best_k, best_se, per_scale = 0.0, 0, np.nan, []
    for K in ladder:
        if K * MIN_PER_BIN > n:
            break
        med, occ, sigma, n_bar = _binned_median(ph, m, K)
        if not np.isfinite(sigma) or n_bar <= 0 or occ.sum() < 4:
            continue
        ptp = float(np.nanmax(med) - np.nanmin(med))
        se = 1.2533 * sigma / np.sqrt(n_bar)      # SE of one bin median
        floor = c * se * np.sqrt(2.0 * np.log(max(int(occ.sum()), 2)))
        a = float(np.sqrt(max(ptp ** 2 - floor ** 2, 0.0)))
        per_scale.append((K, ptp, floor, a))
        if a > best:
            best, best_k, best_se = a, K, float(se)
    if return_detail:
        return best, {"used": "phase", "nbins": best_k, "se": best_se,
                      "per_scale": per_scale}
    return best


ESTIMATORS = {
    "q95_q5 (incumbent)": q95_q5,
    "q99.5_q0.5": lambda t, m, e, P: percentile_range(t, m, e, P),
    "peak_to_peak": peak_to_peak,
    "shorth_range": shorth_range,
    "binned_ptp": binned_ptp,
    "model_ptp": model_ptp,
    "multiscale_ptp (proposed)": multiscale_ptp,
}
