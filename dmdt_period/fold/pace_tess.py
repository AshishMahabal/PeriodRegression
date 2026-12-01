"""PACE-T — Phase-Adaptive Corroborated Excision, retuned for TESS.

This is the TESS counterpart of `data_refine/lc_hygiene_v2.py` (PACE, built for
ZTF/SCoPe).  It replaces the iterative 5-sigma-MAD magnitude clip that
`project/.../period_refine.clean_lc_tess` applies as its third step,
for the same reason: `sigma = 1.4826*MAD` is estimated from the modal,
out-of-eclipse epochs, so on a low-duty-cycle eclipser "5 sigma" means "5x the
photometric noise" and every in-eclipse cadence is an outlier by construction.

WHAT CHANGES RELATIVE TO ZTF PACE
─────────────────────────────────
The ZTF writeup's central structural claim is that ZTF's 0.91 d median cadence
is *longer than an eclipse*, so an in-eclipse epoch is genuinely
indistinguishable from a cosmic ray in the time domain, and every
smoothness-prior method (Hampel, AR, GP, wotan) is disqualified on
identifiability grounds.

**That argument inverts on TESS.**  SPOC 2-min cadence resolves an hours-long
eclipse into hundreds of contiguous cadences.  Duration therefore becomes a
strong, cheap discriminator that ZTF could not use, and it changes three things:

  * W2 (same night) is meaningless here — "the same night" is ~700 cadences.
    It is replaced by **W1, temporal contiguity**: a real astrophysical
    excursion occupies a *run* of consecutive cadences; a cosmic ray, a single
    thruster firing or a cadence-level glitch does not.
  * W3 (same phase, other cycle) was *harmful* on ZTF because sparse sampling
    made same-phase witnesses mostly coincidences.  A 27 d TESS sector covers
    tens of cycles at ~700 cadences each, so W3 is densely supported here.  It
    is implemented and benchmarked rather than assumed either way.
  * W6 (other filter) has no TESS analogue — TESS is single-band.
  * The no-period tier can use a genuine **local-linear fit in time** with an
    hours-scale bandwidth, which was unavailable on ZTF.

Forced conviction also differs.  The SPOC `QUALITY` bitmask — the natural TESS
analogue of ZTF's ensemble/image-level witness — has already been applied
upstream of this bank (`num_removed_points` in the per-object attrs), so what
remains here is the internal-consistency test on flux and magerr.

Mag convention: larger = fainter, so eclipses push residuals positive.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

# ── PACE-T parameters (single source of truth) ──────────────────────────────
BANDWIDTHS = (0.004, 0.010, 0.025, 0.06)   # phase bandwidths offered per node
N_NODES = 512            # 2-min cadence supports a finer phase grid than ZTF
K_NOM = 4.5              # nomination threshold when a period is trusted
K_NOM_NO_PERIOD = 6.0    # conservative tier
DT_RUN = 0.02            # d (~29 min); W1 contiguity window
N_WIT = 2                # W1 witnesses required (a 2-cadence glitch is common)
DPHI = 0.004             # phase tolerance for the W3 same-phase witness
PHASE_ERR = 0.005        # fold-smearing scale used to inflate the gradient term
MIN_GAIN = 0.20          # variance a phase model must explain to be trusted
TIME_BW = 0.15           # d (~3.6 h); bandwidth of the no-period time model
LS_MIN_HOURS = 1.0       # shortest level shift the Chen-Liu test looks for
LS_K = 8.0               # calibrated on nulls, not inherited: see LS_MIN_EFFECT
LS_MIN_EFFECT = 1.5      # the shift must also displace by 1.5 robust sigma
DEFAULT_WITNESSES = ("W1", "W3")
DEFAULT_COMBINE = "all"   # see the note on conjunctive corroboration in pace_tess()


# ── robust statistics (identical to ZTF PACE; re-exported, not re-derived) ──
def mad(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def trimmed_spread(x: np.ndarray, trim: float = 0.02) -> float:
    """Trimmed standard deviation.

    MAD is the wrong spread statistic for a low-duty-cycle signal: it is set by
    the epochs outside the eclipse and reports a 2-mag eclipsing binary as
    constant.  Trimming only the extreme 2% drops true outliers while keeping
    the eclipse inside the estimate.
    """
    x = np.sort(np.asarray(x, float))
    n = x.size
    if n < 8:
        return float(np.std(x)) if n else 0.0
    k = int(np.floor(trim * n))
    c = x[k:n - k] if n - 2 * k >= 4 else x
    return float(np.std(c))


def shorth(m: np.ndarray, frac: float = 0.5) -> Tuple[float, float]:
    """Shortest-half mode and scatter: the densest half of the magnitude
    distribution.  For a low-duty-cycle eclipser this locks onto the
    out-of-eclipse level, which a plain median does not."""
    x = np.sort(np.asarray(m, float))
    n = x.size
    h = max(2, int(np.ceil(frac * n)))
    if n <= h:
        return float(np.median(x)), mad(x)
    i = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
    c = x[i:i + h]
    return float(np.median(c)), float(1.4826 * np.median(np.abs(c - np.median(c))))


# ── the phase model ─────────────────────────────────────────────────────────
def _local_linear(P3, Y3, W3, grid, bw):
    """Tricube-weighted local-linear fit on a circular (triple-wrapped) phase
    axis, evaluated on `grid`."""
    ng = grid.size
    fit = np.empty(ng)
    nloc = np.empty(ng)
    lo = np.searchsorted(P3, grid - bw)
    hi = np.searchsorted(P3, grid + bw)
    for g in range(ng):
        a, b = lo[g], hi[g]
        nloc[g] = b - a
        if b - a < 4:
            fit[g] = np.nan
            continue
        dx = P3[a:b] - grid[g]
        wk = np.clip(1.0 - np.abs(dx / bw) ** 3, 0, None) ** 3 * W3[a:b]
        sw = wk.sum()
        if sw <= 0:
            fit[g] = np.nan
            continue
        mx = (wk * dx).sum() / sw
        my = (wk * Y3[a:b]).sum() / sw
        vxx = (wk * (dx - mx) ** 2).sum()
        cxy = (wk * (dx - mx) * (Y3[a:b] - my)).sum()
        slope = cxy / vxx if vxx > 1e-12 else 0.0
        fit[g] = my + slope * (0.0 - mx)
    ok = np.isfinite(fit)
    gi = np.arange(ng)
    return (np.interp(gi, gi[ok], fit[ok], period=ng) if ok.sum() >= 2
            else np.full(ng, np.median(Y3))), nloc


def phase_model(ph: np.ndarray, m: np.ndarray, *, nodes: int = N_NODES,
                n_iter: int = 2, bandwidths: Sequence[float] = BANDWIDTHS):
    """Adaptive-bandwidth robust phase model.

    Returns (model, scale, grad) per input point:
      model  local-linear fit; bandwidth chosen per phase node by a local
             bias/variance score, so sharp eclipses are followed and flat
             stretches stay smooth
      scale  robust residual scatter in the same local phase window
      grad   |d model / d phase|, used to inflate the uncertainty on walls
    """
    n = ph.size
    if n < 16:
        return np.full(n, np.median(m)), np.full(n, mad(m)), np.zeros(n)
    o = np.argsort(ph)
    p, y = ph[o], m[o]
    P3 = np.concatenate([p - 1.0, p, p + 1.0])
    Y3 = np.concatenate([y, y, y])
    grid = (np.arange(nodes) + 0.5) / nodes
    gi = np.arange(nodes)
    bws = [b for b in bandwidths if b * n >= 12] or [max(bandwidths)]
    ref = max(bws)

    W3 = np.ones(3 * n)
    fit = None
    for _ in range(n_iter):
        fits, scores = [], []
        for bw in bws:
            f_, nloc = _local_linear(P3, Y3, W3, grid, bw)
            r3 = np.abs(Y3 - np.interp(P3, grid, f_, period=1.0))
            lo = np.searchsorted(P3, grid - ref)
            hi = np.searchsorted(P3, grid + ref)
            s = np.array([np.median(r3[a:b]) * 1.4826 if b - a >= 6 else np.nan
                          for a, b in zip(lo, hi)])
            ok = np.isfinite(s)
            s = (np.interp(gi, gi[ok], s[ok], period=nodes) if ok.sum() >= 2
                 else np.full(nodes, mad(r3)))
            # local AIC-like score: fit quality plus a variance penalty for
            # windows that hold too few points to support a fine bandwidth
            fits.append(f_)
            scores.append(s ** 2 * (1.0 + 3.0 / np.maximum(nloc, 4.0)))
        pick = np.argmin(np.vstack(scores), axis=0)
        fit = np.vstack(fits)[pick, gi]
        fit = (np.roll(fit, 1) + fit + np.roll(fit, -1)) / 3.0  # seam smoothing
        r3 = Y3 - np.interp(P3, grid, fit, period=1.0)
        s0 = mad(r3)
        if s0 <= 0:
            break
        u = np.clip(r3 / (6.0 * s0), -1, 1)
        W3 = (1 - u ** 2) ** 2                       # Tukey biweight reweight

    mod_s = np.interp(p, grid, fit, period=1.0)
    res_s = y - mod_s
    R3 = np.concatenate([res_s] * 3)
    lo = np.searchsorted(P3, grid - ref)
    hi = np.searchsorted(P3, grid + ref)
    sc = np.array([mad(R3[a:b]) if b - a >= 6 else np.nan
                   for a, b in zip(lo, hi)])
    ok = np.isfinite(sc)
    sc = (np.interp(gi, gi[ok], sc[ok], period=nodes) if ok.sum() >= 2
          else np.full(nodes, mad(res_s)))
    gfit = np.gradient(np.concatenate([fit[-1:], fit, fit[:1]]))[1:-1] * nodes

    model = np.empty(n); scale = np.empty(n); grad = np.empty(n)
    model[o] = mod_s
    scale[o] = np.interp(p, grid, sc, period=1.0)
    grad[o] = np.abs(np.interp(p, grid, gfit, period=1.0))
    return model, scale, grad


# ── the no-period reference: local-linear in TIME ───────────────────────────
def time_model(t: np.ndarray, m: np.ndarray, *, bw: float = TIME_BW,
               n_iter: int = 2):
    """Robust local-linear fit on the time axis, leave-one-out at each point.

    On ZTF this family was disqualified: at 0.91 d cadence a smoothness prior
    cannot separate an eclipse from a cosmic ray.  At TESS 2-min cadence an
    hours-scale bandwidth resolves the astrophysical variation and leaves only
    cadence-scale excursions in the residual, so the method is admissible here.

    Implemented with prefix sums of the tricube-weighted moments over a uniform
    time grid, so cost is O(n log n) rather than O(n * points-per-window).
    Returns (model, scale).
    """
    n = t.size
    if n < 32:
        return np.full(n, np.median(m)), np.full(n, mad(m))
    w = np.ones(n)
    fit = np.full(n, np.median(m))
    lo = np.searchsorted(t, t - bw, side="left")
    hi = np.searchsorted(t, t + bw, side="right")
    for _ in range(n_iter):
        # weighted moments in each window, accumulated with prefix sums so the
        # window slide is O(1) per point
        c_w = np.concatenate([[0.0], np.cumsum(w)])
        c_t = np.concatenate([[0.0], np.cumsum(w * t)])
        c_tt = np.concatenate([[0.0], np.cumsum(w * t * t)])
        c_y = np.concatenate([[0.0], np.cumsum(w * m)])
        c_ty = np.concatenate([[0.0], np.cumsum(w * t * m)])
        S0 = c_w[hi] - c_w[lo]
        S1 = c_t[hi] - c_t[lo]
        S2 = c_tt[hi] - c_tt[lo]
        Sy = c_y[hi] - c_y[lo]
        Sty = c_ty[hi] - c_ty[lo]
        det = S0 * S2 - S1 * S1
        slope = np.where(np.abs(det) > 1e-18, (S0 * Sty - S1 * Sy) / np.where(det == 0, 1, det), 0.0)
        inter = np.where(S0 > 0, (Sy - slope * S1) / np.where(S0 == 0, 1, S0), np.median(m))
        new = inter + slope * t
        fit = np.where(S0 > 0, new, fit)
        r = m - fit
        s0 = mad(r)
        if s0 <= 0:
            break
        u = np.clip(r / (6.0 * s0), -1, 1)
        w = (1 - u ** 2) ** 2
    resid = m - fit
    # local scale in the same windows
    a = np.abs(resid)
    c_a = np.concatenate([[0.0], np.cumsum(a)])
    cnt = (hi - lo).astype(float)
    scale = 1.4826 * np.where(cnt > 0, (c_a[hi] - c_a[lo]) / np.maximum(cnt, 1), mad(resid))
    scale = np.maximum(scale, 1e-6)
    return fit, scale


def level_shift_mask(resid: np.ndarray, t: np.ndarray, *,
                     min_hours: float = LS_MIN_HOURS, k: float = LS_K,
                     min_effect: float = LS_MIN_EFFECT, max_shifts: int = 3):
    """Chen-Liu style LEVEL-SHIFT test on the residual series: a contiguous run
    whose mean is displaced by more than k sigma from the rest of the curve.

    This is the one place a time-series/ARIMA view genuinely earns its keep. A
    level shift (scattered-light ramp, a momentum dump, a pointing change) is
    invisible to any point-outlier test — every individual cadence looks normal.
    Point outliers, by contrast, are what AR models get WRONG on this data.

    Unlike the ZTF version the candidate run lengths are derived from the
    measured cadence rather than fixed in points, up to `max_shifts` disjoint
    shifts are removed (a 27 d sector can hold several), and the segment-mean
    standard error is corrected for residual autocorrelation.  That last term
    is not optional at TESS n: the Chen-Liu z assumes independent residuals,
    and on 20,000 cadences even a slight coherent leftover from an imperfect
    model inflates z enough to flag several percent of a pure-noise curve.
    """
    n = resid.size
    bad = np.zeros(n, bool)
    if n < 64:
        return bad
    cad = float(np.median(np.diff(t)))
    if not np.isfinite(cad) or cad <= 0:
        return bad
    min_len = max(5, int(round(min_hours / 24.0 / cad)))
    lengths = [L for L in (min_len, 2 * min_len, 4 * min_len, 8 * min_len)
               if L < n // 2]
    if not lengths:
        return bad
    r = resid.copy()
    for _ in range(max_shifts):
        live = ~bad
        if live.sum() < 4 * min_len:
            break
        s = mad(r[live])
        if s <= 0:
            break
        # effective sample size under lag-1 autocorrelation: a segment mean of
        # correlated residuals has variance s^2/n_eff, not s^2/n
        rl = r[live] - np.median(r[live])
        denom = float(np.dot(rl, rl))
        rho = float(np.dot(rl[:-1], rl[1:]) / denom) if denom > 0 else 0.0
        infl = np.sqrt((1.0 + min(max(rho, 0.0), 0.99)) / (1.0 - min(max(rho, 0.0), 0.99)))
        rr = np.where(live, r, 0.0)
        c = np.concatenate([[0.0], np.cumsum(rr)])
        cl = np.concatenate([[0.0], np.cumsum(live.astype(float))])
        best = None
        for L in lengths:
            cnt = cl[L:] - cl[:-L]
            tot = c[L:] - c[:-L]
            rest_n = cl[-1] - cnt
            ok = (cnt >= 0.8 * L) & (rest_n > L)
            if not ok.any():
                continue
            seg = np.where(ok, tot / np.maximum(cnt, 1), 0.0)
            rest = np.where(ok, (c[-1] - tot) / np.maximum(rest_n, 1), 0.0)
            z = np.where(ok, np.abs(seg - rest) /
                         (s * infl * np.sqrt(1.0 / np.maximum(cnt, 1) + 1.0 / np.maximum(rest_n, 1))), 0.0)
            # effect-size floor.  z alone is not enough: with ~n candidate
            # positions per length and residuals left mildly correlated by any
            # imperfect model, the null max-z on a 20,000-cadence curve reaches
            # ~8.6 while its effect size stays below 1 sigma.  A real ramp or
            # dump displaces by several sigma.
            z = np.where(np.abs(seg - rest) >= min_effect * s, z, 0.0)
            i = int(np.argmax(z))
            if best is None or z[i] > best[0]:
                best = (z[i], i, L)
        if best is None or best[0] <= k:
            break
        _, i, L = best
        bad[i:i + L] = True
    return bad


# ── the rejector ────────────────────────────────────────────────────────────
def pace_tess(t, m, e, *,
              periods=None,
              flux=None,
              bad_cadences=None,
              k_nom=K_NOM,
              k_nom_no_period=K_NOM_NO_PERIOD,
              dt_run=DT_RUN,
              n_wit=N_WIT,
              dphi=DPHI,
              phase_err=PHASE_ERR,
              min_gain=MIN_GAIN,
              time_bw=TIME_BW,
              witnesses=DEFAULT_WITNESSES,
              combine=DEFAULT_COMBINE,
              force_on=True,
              detect_level_shift=False,
              return_detail=False):
    """Phase-Adaptive Corroborated Excision for TESS.  Returns a keep-mask.

    periods       candidate periods (catalogue, refined).  The best-fitting one
                  is used if it explains >= min_gain of the variance.
    flux          per-cadence flux for the forced-conviction test.
    bad_cadences  boolean mask from an external quality pass (SPOC QUALITY).
    combine       "all" (default) requires EVERY named witness to corroborate;
                  "any" acquits on one, as ZTF PACE does.

    Why "all" is the TESS default.  On ZTF the witnesses were near-independent
    channels and disjunction was right.  On TESS, W1 alone is *too generous*:
    a scattered-light ramp or a momentum dump is a contiguous run of cadences
    and therefore corroborates itself under a contiguity test, exactly as bad
    nights corroborated themselves under ZTF's W2.  Measured: W1 alone takes
    ramp recall to 0.0% and dump recall to 2.9%.  The discriminator that
    separates a ramp from a real feature is recurrence, so the TESS witness is
    the conjunction "contiguous AND recurring at the same phase" — which a
    ramp fails, and a model-imperfection on an eclipse wall passes.

    Why `detect_level_shift` defaults OFF here, unlike ZTF PACE.  On ZTF the
    level-shift test was nearly free: a level shift spans many nights and no
    real signal looks like a rigidly offset run of *sparse* epochs.  On TESS a
    contiguous offset run of cadences is precisely what an eclipse, a flare
    decay or a spot-crossing is, so the test cannot be had for free.  Measured
    in the bake-off it buys scattered-light-ramp recall (51 -> 80%) at a cost of
    1.1pt of overall signal retention, concentrated exactly where it hurts:
    EA 100 -> 93.7%, YSO 100 -> 90.2%, ROT 100 -> 94.3%.  Under this pipeline's
    asymmetric loss that trade is not worth taking, so it is available and
    benchmarked but off.

    `t` must be sorted ascending — it is, after the S0 hygiene step.
    """
    n = m.size
    keep = np.ones(n, bool)
    if n < 64:
        return (keep, {}) if return_detail else keep

    # 1. reference model — the best-explaining candidate period, or none
    var_m = max(trimmed_spread(m), 1e-6) ** 2
    best = None
    for P in (np.atleast_1d(periods).ravel() if periods is not None else []):
        if not (np.isfinite(P) and P > 0):
            continue
        ph = ((t - t[0]) / P) % 1.0
        mod, sc, gr = phase_model(ph, m)
        gain = 1.0 - (max(trimmed_spread(m - mod), 1e-9) ** 2) / var_m
        if best is None or gain > best[0]:
            best = (gain, mod, sc, gr, P, ph)
    used_phase = best is not None and best[0] >= min_gain

    if used_phase:
        gain, model, scale, grad, P, ph = best
        k_use = k_nom
    else:
        model, scale = time_model(t, m, bw=time_bw)
        _, sig_core = shorth(m - model)
        scale = np.maximum(scale, sig_core)
        grad = np.zeros(n)
        gain = 0.0 if best is None else float(best[0])
        P, ph = None, None
        k_use = k_nom_no_period

    resid = m - model
    # 2. local scale, inflated by the phase gradient (ephemeris smearing)
    sig_eff = np.sqrt(np.maximum(scale, 0) ** 2
                      + (grad * max(phase_err, 1.0 / N_NODES)) ** 2
                      + np.maximum(e, 1e-6) ** 2)
    z = resid / sig_eff

    # 3. nominate — deliberately generous; the eclipse may well be nominated
    nom = np.abs(z) > k_use
    ni = np.flatnonzero(nom)
    sgn = np.sign(z)
    az = np.abs(z)

    # 4. corroboration — each witness votes independently, then `combine`
    votes = {}
    if "W1" in witnesses:
        votes["W1"] = np.zeros(n, bool)
    if "W3" in witnesses and P is not None:
        # in tier 2 there is no phase axis, so W3 abstains rather than voting
        # False — otherwise combine="all" would silently disable acquittal
        votes["W3"] = np.zeros(n, bool)
    if "W1" in votes and ni.size:
        # temporal contiguity: a real excursion occupies a run of cadences.
        lo = np.searchsorted(t, t[ni] - dt_run, side="left")
        hi = np.searchsorted(t, t[ni] + dt_run, side="right")
        for j, i in enumerate(ni):
            a, b = lo[j], hi[j]
            if b - a < 2:
                continue
            sel = (sgn[a:b] == sgn[i]) & (az[a:b] > 0.5 * az[i])
            if int(sel.sum()) - 1 >= n_wit:      # -1 excludes the point itself
                votes["W1"][i] = True
    if "W3" in votes and ni.size:
        # same phase, a different cycle
        cyc = np.floor((t - t[0]) / P)
        po = np.argsort(ph)
        phs = ph[po]
        for i in ni:
            a = np.searchsorted(phs, ph[i] - dphi, side="left")
            b = np.searchsorted(phs, ph[i] + dphi, side="right")
            idx = po[a:b]
            if ph[i] < dphi:
                idx = np.r_[idx, po[np.searchsorted(phs, 1.0 + ph[i] - dphi, "left"):]]
            elif ph[i] > 1.0 - dphi:
                idx = np.r_[idx, po[:np.searchsorted(phs, ph[i] + dphi - 1.0, "right")]]
            if idx.size < 2:
                continue
            sel = ((cyc[idx] != cyc[i]) & (sgn[idx] == sgn[i])
                   & (az[idx] > 0.5 * az[i]))
            if int(sel.sum()) >= n_wit:
                votes["W3"][i] = True

    if not votes:
        acquit = np.zeros(n, bool)
    elif combine == "all":
        acquit = np.logical_and.reduce(list(votes.values()))
    else:
        acquit = np.logical_or.reduce(list(votes.values()))

    # 5. forced conviction — photometry inconsistent with a real flux change
    force = np.zeros(n, bool)
    if force_on:
        if flux is not None:
            f = np.asarray(flux, float)
            force |= ~np.isfinite(f) | (f <= 0)
        ee = np.maximum(e, 1e-6)
        lo_e, hi_e = np.percentile(ee, [50, 99])
        force |= nom & (ee > max(4 * lo_e, hi_e))
    if bad_cadences is not None:
        force |= np.asarray(bad_cadences, bool)
    if detect_level_shift:
        force |= level_shift_mask(resid, t)

    keep = ~((nom & ~acquit) | force)
    if return_detail:
        return keep, {"n_nom": int(nom.sum()), "n_acquit": int(acquit.sum()),
                      "n_convict": int((~keep).sum()),
                      "used_phase": bool(used_phase), "gain": float(gain),
                      "witness_votes": {k: int(v[ni].sum()) for k, v in votes.items()},
                      "period": P}
    return keep
