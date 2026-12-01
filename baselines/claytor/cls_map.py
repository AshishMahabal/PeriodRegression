"""GPU port of the 'chunky Lomb-Scargle' input of Schochet et al. (2026) / Claytor et al. (2022).

Reference implementation: pyasassn.wavelet.LS_wavelet (skypatrol repo, cloned next to this
folder). For every (time centre t_c, frequency nu) cell it runs a weighted Lomb-Scargle with
PSD normalisation, where each observation's error is inflated by a Gaussian window
w = exp(-((x - t_c) / dt)^2 / 2), dt = Gamma / nu, and divides the power by sqrt(2 pi) dt.

astropy's weighted LS with fit_mean=True, center_data=True is the generalised Lomb-Scargle
(Zechmeister & Kurster 2009). Its tau-rotated form equals the rotation-free form

    p = (SS*YC^2 + CC*YS^2 - 2*CS*YC*YS) / (CC*SS - CS^2),

with centred, weight-normalised moments, so each cell needs only eight weighted sums over the
observations. With per-observation weights W = w^2 / e^2 these are one batched matmul per
frequency: (T x N) @ (N x 8).

Then, as in their inject_noise.py: adaptive average pool to 64 x 64, NaN/inf -> 0, per-image
min-max to uint8. The image is laid out (frequency, time) so that the CNN's (1, k) max-pools act
on the time axis, which is what their paper describes.

Departures from the published pipeline, both forced by the task:
  * the period axis spans 0.025-125 d, log-spaced, instead of 1-30 d linear, because the
    labels here run from 0.03 to 120 d;
  * cells with fewer than two effective (Kish) observations are set to 0 instead of being
    filled by cubic scipy.interpolate.griddata. In the reference those cells hold round-off
    (0/0, inf, or arbitrary finite values that differ between astropy's own code paths), and a
    cubic fill of them overshoots and can set the per-image min-max scale. Every cell with a
    defined periodogram matches pyasassn.LS_wavelet to ~1e-12 relative (check_cls.py).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

P_LO, P_HI = 0.007, 27.0   # TESS task: the label range (was 0.025-125 d for ZTF)
N_T, N_F, OUT = 128, 128, 64
GAMMA = 2.0
NEFF_MIN = 2
DT = torch.float64      # float32 moves the ill-conditioned few-point cells that set the min-max scale


def period_grid(n_f=N_F, p_lo=P_LO, p_hi=P_HI):
    return np.logspace(np.log10(p_lo), np.log10(p_hi), n_f)


def cls_power(x, y, e, valid, tt, ff, gamma=GAMMA, neff_min=None):
    """Raw CLS power for a batch.

    x, y, e : (B, N) float64 / float32 / float32, padded
    valid   : (B, N) bool
    tt      : (B, T) float64 time centres
    ff      : (F,)   float64 frequencies (1/d)
    returns (B, F, T) float32 power, NaN where no observation carries weight.
    """
    B, N = x.shape
    dev = x.device
    neff_min = NEFF_MIN if neff_min is None else neff_min
    ff = torch.as_tensor(ff, dtype=torch.float64, device=dev)
    # phases in float64, reduced mod 2 pi, then trig in float32: t*nu reaches 1e5 cycles
    ph = torch.remainder(x.unsqueeze(1) * ff.view(1, -1, 1), 1.0) * (2 * math.pi)   # (B,F,N)
    c = torch.cos(ph).to(DT)
    s = torch.sin(ph).to(DT)
    yv = torch.where(valid, y, torch.zeros_like(y)).to(DT)
    yv = yv - (yv.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1))  # offset only
    yv = torch.where(valid, yv, torch.zeros_like(yv)).unsqueeze(1)                   # (B,1,N)
    ones = torch.ones_like(c)
    feats = torch.stack([ones, yv.expand_as(c), c, s, c * c, s * c, yv * c, yv * s], -1)  # (B,F,N,8)

    ef = torch.where(valid, e.to(DT), torch.full_like(e.to(DT), float("inf")))   # padding: dy = inf
    dt = (gamma / ff).to(DT)                                               # (F,)
    # z = (x - t_c) / dt, formed in float64 then cast: x - t_c is exact enough in f64
    dx = (x.unsqueeze(1) - tt.unsqueeze(2)).to(DT)                           # (B,T,N)
    z = dx.unsqueeze(1) / dt.view(1, -1, 1, 1)                                 # (B,F,T,N)
    # exactly the reference's float64 steps: w = exp(-z^2/2), dy = e / w, weight = dy^-2. The
    # underflow of w and the overflow of dy^2 then drop the same far points the reference drops,
    # so the same cells come out empty (NaN) -- which matters, because those are the cells the
    # cubic griddata fill later invents values for.
    w = torch.exp(-0.5 * z * z)
    W = (ef.view(B, 1, 1, N) / w) ** -2
    Sm = torch.matmul(W, feats)                                                # (B,F,T,8)

    sw = Sm[..., 0]
    m = Sm / sw.unsqueeze(-1)
    ybar, C, S, CCr, CSr, YCr, YSr = m[..., 1], m[..., 2], m[..., 3], m[..., 4], m[..., 5], m[..., 6], m[..., 7]
    YC = YCr - ybar * C
    YS = YSr - ybar * S
    CC = CCr - C * C
    SS = (1.0 - CCr) - S * S
    CS = CSr - C * S
    den = CC * SS - CS * CS
    p = (SS * YC * YC + CC * YS * YS - 2.0 * CS * YC * YS) / den
    p = p * 0.5 * sw                                                           # psd: 0.5 * sum(dy^-2)
    p = p / (math.sqrt(2 * math.pi) * dt.view(1, -1, 1))
    # A cell with fewer than two effective observations has no defined periodogram. The
    # reference returns 0/0, inf or a finite value there depending on round-off (astropy's own
    # 'slow' and 'cython' paths disagree on such cells), so no rule reproduces it bit for bit.
    # Here such cells are empty, and to_image / build_maps.finish set empty cells to 0.
    neff = sw * sw / (W * W).sum(-1)                  # Kish effective number of observations
    p = torch.where(torch.isfinite(p) & (neff >= neff_min), p, torch.full_like(p, float("nan")))
    return p


def to_image(p):
    """(B, F, T) raw power -> (B, 64, 64) uint8, as their inject_noise.py."""
    pooled = F.adaptive_avg_pool2d(p.unsqueeze(1), (OUT, OUT)).squeeze(1)
    pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
    lo = pooled.amin((1, 2), keepdim=True)
    sc = pooled - lo
    hi = sc.amax((1, 2), keepdim=True)
    sc = torch.where(hi > 0, sc * (255.0 / hi), torch.zeros_like(sc))
    return sc.to(torch.uint8)                     # numpy astype truncates; so does .to(uint8)


def time_grid(x, valid, n_t=N_T):
    big = torch.finfo(torch.float64).max
    lo = torch.where(valid, x, torch.full_like(x, big)).amin(1)
    hi = torch.where(valid, x, torch.full_like(x, -big)).amax(1)
    u = torch.linspace(0, 1, n_t, dtype=torch.float64, device=x.device)
    return lo.unsqueeze(1) + (hi - lo).unsqueeze(1) * u.view(1, -1)
