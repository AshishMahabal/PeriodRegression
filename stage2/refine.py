"""
Grid-free stage 2 for the TESS dm-dt period regressor.

Stage 1 (DmdtViT, no LS) returns one period P0.  On real TESS its misses are
mostly harmonic -- it lands on 2x/3x/4x the catalogue period far more often than
anywhere else -- and its hits are imprecise at the 1% level.  Stage 2 fixes both
from the light curve itself, and never enumerates trial periods:

1. RUNG.  Fit ONE Fourier series at the base frequency f_b = 1/(2 P0) with J
   harmonics.  A curve with period 2P0/m is exactly the sub-model that keeps only
   the harmonics j = m, 2m, 3m, ...  So the candidates
        2P0 (m=1), P0 (m=2), P0/2 (m=4), P0/3 (m=6), P0/4 (m=8)
   are nested column subsets of one design matrix, and choosing between them is
   a nested-model test, not a search.  The test statistic is the fraction of the
   SIGNAL power (noise-corrected) that the shorter period fails to explain:
        loss(fine | coarse) = (RSS_fine - RSS_coarse - dp * s2) / (TSS - RSS_coarse)
   theta is deliberately NOT used to pick the rung: it is biased toward the
   longer period, which is exactly the direction stage 1 already errs in.
2. POLISH.  Gauss-Newton on the K-harmonic chi^2 at the chosen period, the
   amplitudes profiled out (envelope theorem), run coarse-to-fine over growing
   time spans so a start that is off by more than one cycle over the full
   baseline still lands in the right basin.  A step is accepted only if chi^2
   does not rise.

Thresholds are chosen on the synthetic VAL split (tune.py) and frozen before
anything touches the synthetic test split or real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

TWO_PI = 2.0 * np.pi


@dataclass
class RefineConfig:
    J: int = 48                 # harmonics of f_b = 1/(2 P0) in the rung design
    nyq_frac: float = 0.45      # keep j * f_b below this fraction of 1/(median cadence)
    tau_up: float = 0.35        # promote to 2P0 if dropping its odd harmonics loses more
    tau_down: float = 0.10      # demote to P0/k if that loses less than this
    F_up_min: float = 0.0       # ...and promote only if the extra harmonics are significant (F >= this)
    F_down_max: float = 1e9     # ...and demote only if the dropped harmonics are NOT (F < this)
    snr_min: float = 5.0        # signal power / noise power needed to decide anything
    allow_up: bool = True
    allow_down: bool = True
    K_polish: int = 8           # harmonics in the Gauss-Newton polish
    steps_per_span: int = 8
    final_steps: int = 30
    min_cycles_span: float = 3.0
    polish: bool = True
    ridge: float = 1e-9


# ── batching ──────────────────────────────────────────────────────────────────

def pad_batch(curves, dev, max_points=None, rng=None):
    """List of (t, m, e) -> padded float64 tensors t, y, w, valid, plus T and dt_med.

    t is shifted to start at 0; y is centred (weighted mean); w = 1/e^2 normalised
    to mean 1 over valid points; padding has w = 0.  `max_points` subsamples
    uniformly at random (fixed rng) for speed; None keeps every cadence.
    """
    out = []
    for t, m, e in curves:
        t = np.asarray(t, np.float64); m = np.asarray(m, np.float64); e = np.asarray(e, np.float64)
        ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 0)
        t, m, e = t[ok], m[ok], e[ok]
        o = np.argsort(t, kind="stable"); t, m, e = t[o], m[o], e[o]
        if max_points and t.size > max_points:
            keep = np.sort((rng or np.random.default_rng(0)).choice(t.size, max_points, replace=False))
            t, m, e = t[keep], m[keep], e[keep]
        out.append((t - t[0], m, np.clip(e, 1e-4, None)))
    L = max(len(c[0]) for c in out)
    B = len(out)
    T = np.zeros((B, L)); Y = np.zeros((B, L)); W = np.zeros((B, L)); V = np.zeros((B, L), bool)
    span = np.zeros(B); dtm = np.zeros(B)
    for i, (t, m, e) in enumerate(out):
        n = t.size
        T[i, :n] = t; V[i, :n] = True
        w = 1.0 / e ** 2; w = w / w.mean()
        W[i, :n] = w
        Y[i, :n] = m - np.sum(w * m) / np.sum(w)
        span[i] = t[-1] if n else 0.0
        dtm[i] = np.median(np.diff(t)) if n > 2 else np.nan
    f = lambda a: torch.as_tensor(a, device=dev)
    return f(T), f(Y), f(W), f(V), span, dtm


# ── Fourier design pieces ─────────────────────────────────────────────────────

def _normal_eq(t, y, w, f, J):
    """A = X'WX, b = X'Wy for X = [1, cos(2 pi j f t), sin(2 pi j f t)], j=1..J."""
    B, L = t.shape
    j = torch.arange(1, J + 1, device=t.device, dtype=t.dtype).view(1, J, 1)
    ph = TWO_PI * j * f.view(B, 1, 1) * t.unsqueeze(1)
    X = torch.cat([torch.ones(B, 1, L, dtype=t.dtype, device=t.device), torch.cos(ph), torch.sin(ph)], 1)
    Xw = X * w.unsqueeze(1)
    return Xw @ X.transpose(1, 2), (Xw * y.unsqueeze(1)).sum(-1)


def _rss_subset(A, b, yy, cols, ridge):
    """Weighted RSS of the sub-model on `cols` (LongTensor of column indices)."""
    As = A[:, cols][:, :, cols]
    bs = b[:, cols]
    scale = As.diagonal(dim1=-2, dim2=-1).abs().amax(-1).clamp_min(1.0).view(-1, 1, 1)
    As = As + ridge * scale * torch.eye(len(cols), dtype=A.dtype, device=A.device)
    c = torch.linalg.solve(As, bs.unsqueeze(-1)).squeeze(-1)
    return yy - (bs * c).sum(-1)


def _cols_for(m, J):
    """Column indices (in the [1, cos_1..cos_J, sin_1..sin_J] layout) of harmonics j = m, 2m, ..."""
    js = list(range(m, J + 1, m))
    return [0] + js + [J + j for j in js], len(js)


@torch.no_grad()
def rung_select(t, y, w, P0, span, dtm, cfg: RefineConfig):
    """Return (factor, diagnostics): factor in {2, 1, 1/2, 1/3, 1/4} multiplies P0."""
    B = t.shape[0]
    dev = t.device
    P0t = torch.as_tensor(P0, device=dev, dtype=t.dtype)
    fb = 1.0 / (2.0 * P0t)
    # Nyquist-safe harmonic count per object; one J for the batch (the minimum
    # that every object can support would starve long periods, so cap per object
    # by zeroing the weights of nothing -- instead clamp J to the batch's safe max
    # and let the ridge handle the rare collinear column)
    jmax = np.floor(cfg.nyq_frac / np.maximum(dtm, 1e-6) / (0.5 / np.asarray(P0)))
    J = int(max(8, min(cfg.J, np.nanmin(jmax) if np.isfinite(jmax).any() else cfg.J)))
    J -= J % 8 if J >= 16 else 0
    A, b = _normal_eq(t, y, w, fb, J)
    yy = (w * y * y).sum(-1)
    n = w.gt(0).sum(-1).to(t.dtype)
    rss, p = {}, {}
    for m in (1, 2, 4, 6, 8):
        cols, nh = _cols_for(m, J)
        if nh == 0:
            continue
        rss[m] = _rss_subset(A, b, yy, torch.tensor(cols, device=dev), cfg.ridge)
        p[m] = len(cols)
    s2 = rss[1] / (n - p[1]).clamp_min(1.0)                      # noise level, full model
    sig = (yy - rss[1] - (p[1] - 1) * s2)                         # signal power, noise-corrected
    snr = sig / ((p[1] - 1) * s2).clamp_min(1e-30)

    def loss(fine, coarse):
        num = rss[fine] - rss[coarse] - (p[coarse] - p[fine]) * s2
        # signal power of the coarse model; floored at 1e-3 of the total so a
        # signal-free curve gives a large finite loss (it then fails snr_min anyway)
        den = torch.maximum(yy - rss[coarse] - (p[coarse] - 1) * s2, 1e-3 * yy)
        return num / den

    def fstat(fine, coarse):
        """F statistic of the harmonics the finer period drops: large = they are real."""
        dp = float(p[coarse] - p[fine])
        return ((rss[fine] - rss[coarse]) / dp) / s2.clamp_min(1e-300)

    l_up = loss(2, 1)                                            # P0 vs 2P0
    l_d = {k: loss(m, 2) for k, m in ((2, 4), (3, 6), (4, 8)) if m in rss}
    F_up = fstat(2, 1)
    F_d = {k: fstat(m, 2) for k, m in ((2, 4), (3, 6), (4, 8)) if m in rss}
    fac = torch.ones(B, dtype=t.dtype, device=dev)
    decide = snr > cfg.snr_min
    if cfg.allow_up:
        up = decide & (l_up > cfg.tau_up) & (F_up >= cfg.F_up_min)
        fac = torch.where(up, torch.full_like(fac, 2.0), fac)
    else:
        up = torch.zeros(B, dtype=torch.bool, device=dev)
    if cfg.allow_down:
        can = decide & ~up
        big = torch.full_like(fac, 1e30)
        ok2 = can & (l_d.get(2, big) < cfg.tau_down) & (F_d.get(2, big) < cfg.F_down_max)
        ok3 = can & (l_d.get(3, big) < cfg.tau_down) & (F_d.get(3, big) < cfg.F_down_max)
        ok4 = ok2 & (l_d.get(4, big) < cfg.tau_down) & (F_d.get(4, big) < cfg.F_down_max)
        # prefer the shortest period the data allow; P0/3 and P0/2 cannot both
        # hold for a real signal, so when both pass take the better-fitting one
        both = ok2 & ok3
        pick3 = ok3 & (~ok2 | (both & (l_d.get(3, fac) < l_d.get(2, fac))))
        fac = torch.where(ok2 & ~pick3, torch.full_like(fac, 0.5), fac)
        fac = torch.where(pick3, torch.full_like(fac, 1.0 / 3.0), fac)
        fac = torch.where(ok4 & ~pick3, torch.full_like(fac, 0.25), fac)
    diag = {"l_up": l_up, "snr": snr, "F_up": F_up, **{f"l_down{k}": v for k, v in l_d.items()},
            **{f"F_down{k}": v for k, v in F_d.items()}, "J": J}
    return fac, diag


# ── Gauss-Newton polish ───────────────────────────────────────────────────────

def _gn_state(t, y, w, nu, K, ridge):
    B, L = t.shape
    k = torch.arange(1, K + 1, device=t.device, dtype=t.dtype).view(1, K, 1)
    ph = TWO_PI * k * nu.view(B, 1, 1) * t.unsqueeze(1)
    c, s = torch.cos(ph), torch.sin(ph)
    X = torch.cat([torch.ones(B, 1, L, dtype=t.dtype, device=t.device), c, s], 1)
    Xw = X * w.unsqueeze(1)
    A = Xw @ X.transpose(1, 2)
    b = (Xw * y.unsqueeze(1)).sum(-1, keepdim=True)
    A = A + ridge * torch.eye(A.shape[-1], dtype=A.dtype, device=A.device) * \
        A.diagonal(dim1=-2, dim2=-1).abs().amax(-1).view(B, 1, 1).clamp_min(1.0)
    coef = torch.linalg.solve(A, b)
    fit = (coef * X).sum(1)
    a_k, b_k = coef[:, 1:K + 1], coef[:, K + 1:]
    dfit = (TWO_PI * k * t.unsqueeze(1) * (-a_k.view(B, K, 1) * s + b_k.view(B, K, 1) * c)).sum(1)
    r = y - fit
    return r, dfit, (w * r * r).sum(-1)


@torch.no_grad()
def _gn(t, y, w, nu, K, steps, trust_abs, ridge):
    r, dfit, chi2 = _gn_state(t, y, w, nu, K, ridge)
    for _ in range(steps):
        g = -2.0 * (w * r * dfit).sum(-1)
        h = 2.0 * (w * dfit * dfit).sum(-1)
        step = torch.where(h > 0, -g / h.clamp_min(1e-300), torch.zeros_like(g))
        step = torch.maximum(torch.minimum(step, trust_abs), -trust_abs)
        nu_try = nu + step
        r2, d2, c2 = _gn_state(t, y, w, nu_try, K, ridge)
        take = (c2 <= chi2) & torch.isfinite(c2)
        nu = torch.where(take, nu_try, nu)
        r = torch.where(take.unsqueeze(1), r2, r)
        dfit = torch.where(take.unsqueeze(1), d2, dfit)
        chi2 = torch.where(take, c2, chi2)
    return nu


@torch.no_grad()
def polish(t, y, w, P, span, cfg: RefineConfig):
    """Coarse-to-fine Gauss-Newton on 1/P over growing time spans."""
    dev, dt = t.device, t.dtype
    nu = 1.0 / torch.as_tensor(P, device=dev, dtype=dt)
    Tfull = torch.as_tensor(span, device=dev, dtype=dt).clamp_min(1e-3)
    for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2):
        Ts = Tfull * frac
        use = (Ts * nu) >= cfg.min_cycles_span                  # only spans with enough cycles
        if not bool(use.any()):
            continue
        ws = w * (t <= Ts.view(-1, 1)).to(dt)
        trust = 0.25 / Ts                                        # a quarter cycle of drift
        nu_new = _gn(t, y, ws, nu, cfg.K_polish, cfg.steps_per_span, trust, cfg.ridge)
        nu = torch.where(use, nu_new, nu)
    trust = 0.25 / Tfull
    nu = _gn(t, y, w, nu, cfg.K_polish, cfg.final_steps, trust, cfg.ridge)
    return (1.0 / nu).cpu().numpy()


def refine_batch(curves, P0, cfg: RefineConfig, dev, max_points=None):
    """Stage 2 on one batch: returns dict of P_rung (after the rung test) and P2 (after polish)."""
    t, y, w, v, span, dtm = pad_batch(curves, dev, max_points)
    P0 = np.asarray(P0, np.float64)
    fac, diag = rung_select(t, y, w, P0, span, dtm, cfg)
    P_r = P0 * fac.cpu().numpy()
    P2 = polish(t, y, w, P_r, span, cfg) if cfg.polish else P_r
    return {"P_rung": P_r, "P2": P2, "factor": fac.cpu().numpy(),
            **{k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in diag.items()}}
