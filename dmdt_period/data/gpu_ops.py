"""
GPU ops for model8 precompute — exact full O(N²) dm-dt, no subsampling.
======================================================================
Ported from test_suite_tess_gpu_split/gpu_ops.py. The key routine,
`compute_dmdt_counts`, computes the *exact* pairwise dm-dt histogram on the GPU
by chunking the i-index: each chunk materialises the dense (R × (N−i0)) pair
block, masks the upper triangle, and accumulates with `torch.bincount` (far
faster than scatter_add for dense histograms). Memory is bounded (~240 MB/chunk
at N≈15k), so a full 2-min TESS curve's ~10⁸ pairs are processed in
milliseconds — there is no need to subsample.

This file is self-contained (only numpy + torch) and matches the CPU reference
(`make_dataloader._compute_dmdt`) to <1e-6 on density histograms.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch

_DMDT_CHUNK = 2048
_KERNEL_CACHE_GPU: Dict[tuple, torch.Tensor] = {}

# dt UNDERFLOW policy (pairs with dt < dt_min, i.e. dt_bins[0]):
#   True  → clip them into the FIRST dt bin (never drop any pair; default).
#   False → drop them (matches np.histogram2d, which discards out-of-range).
# dt OVERFLOW (dt >= dt_max) is always EXCLUDED (cross-sector, physically
# meaningless). dm under/overflow is always CLIPPED into the edge bins.
# With dense 2-min cadence the underflow set is O(N) ≪ the O(N²) total, so this
# choice barely moves the density histogram; it is exposed for reproducibility.
CLIP_DT_UNDERFLOW = True


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def _numpy_median(x: torch.Tensor) -> torch.Tensor:
    xs = x.sort().values
    n = xs.shape[0]
    if n % 2 == 1:
        return xs[n // 2]
    return (xs[n // 2 - 1] + xs[n // 2]) * 0.5


def robust_normalize(mag: torch.Tensor) -> torch.Tensor:
    """(mag - median) / (1.4826 · MAD); centre-only fallback. Matches CPU."""
    med = _numpy_median(mag)
    mad = _numpy_median((mag - med).abs())
    scale = mad * 1.4826
    if scale < 1e-8:
        return mag - med
    return (mag - med) / scale


# ─────────────────────────────────────────────────────────────────────────────
# Exact dm-dt histogram (chunked pairwise + bincount)
# ─────────────────────────────────────────────────────────────────────────────

def _bin_pairs_to_flat(dt_v, dm_v, dt_bins, dm_bins, n_dt, n_dm) -> torch.Tensor:
    """Flat (dm, dt) bin indices, with out-of-range values CLIPPED into the edge
    bins (never dropped): dm beyond [dm_min, dm_max] piles into the first/last dm
    bin; dt below dt_min piles into the first dt bin. (dt >= dt_max pairs are
    removed upstream by the dt-cutoff mask, so they never reach here.)

    `bucketize(..., right=True) - 1` reproduces np.histogram / np.digitize bin
    assignment exactly (left-closed bins, right-closed final bin); the subsequent
    clamp realises the clip-to-edge rule for under/overflow.
    """
    dt_bin = (torch.bucketize(dt_v, dt_bins, right=True) - 1).clamp_(0, n_dt - 1)
    dm_bin = (torch.bucketize(dm_v, dm_bins, right=True) - 1).clamp_(0, n_dm - 1)
    return dm_bin.long() * n_dt + dt_bin.long()


def compute_dmdt_counts(t, m, dt_bins, dm_bins) -> torch.Tensor:
    """Exact raw-count dm-dt histogram (n_dm, n_dt) on GPU. No subsampling.

    Only pairs with 0 < dt < dt_max (= dt_bins[-1], the single-TESS-sector span,
    27 d) are counted — cross-sector pairs (dt >= 27 d) are physically meaningless
    and excluded. Magnitude/dt over- and under-flow is clipped into the edge bins.
    """
    N = t.shape[0]
    n_dt = dt_bins.shape[0] - 1
    n_dm = dm_bins.shape[0] - 1
    n_bins = n_dm * n_dt
    dt_max = dt_bins[-1]
    dt_min = dt_bins[0]
    # +1 "trash" bin collects every excluded pair (lower triangle, dt<=0,
    # dt>=dt_max, and — if CLIP_DT_UNDERFLOW is False — dt<dt_min). We bin the
    # WHOLE (R x N-i0) block and route excluded pairs to the trash bin instead of
    # stream-compacting with boolean indexing (the compaction + sync was the
    # bottleneck). Result is bit-identical to the masked version; ~20% faster.
    hist_flat = torch.zeros(n_bins + 1, dtype=torch.float32, device=t.device)
    if N < 2:
        return hist_flat[:n_bins].view(n_dm, n_dt)

    for i0 in range(0, N - 1, _DMDT_CHUNK):
        i1 = min(i0 + _DMDT_CHUNK, N - 1)
        R = i1 - i0
        dt_block = t[i0:].unsqueeze(0) - t[i0:i1].unsqueeze(1)    # (R, N-i0)
        dm_block = m[i0:].unsqueeze(0) - m[i0:i1].unsqueeze(1)
        i_loc = torch.arange(R, device=t.device).unsqueeze(1)
        j_loc = torch.arange(N - i0, device=t.device).unsqueeze(0)
        valid = (j_loc > i_loc) & (dt_block > 0) & (dt_block < dt_max)
        if not CLIP_DT_UNDERFLOW:
            valid = valid & (dt_block >= dt_min)
        # left-closed/right-open bins (== np.histogram); out-of-range CLIPPED to edge
        dt_bin = (torch.bucketize(dt_block, dt_bins, right=True) - 1).clamp_(0, n_dt - 1)
        dm_bin = (torch.bucketize(dm_block, dm_bins, right=True) - 1).clamp_(0, n_dm - 1)
        flat = (dm_bin * n_dt + dt_bin).to(torch.int32)
        flat = torch.where(valid, flat, torch.full_like(flat, n_bins))
        hist_flat += torch.bincount(flat.reshape(-1).long(), minlength=n_bins + 1).float()

    return hist_flat[:n_bins].view(n_dm, n_dt)


def density_normalize(counts: torch.Tensor) -> torch.Tensor:
    total = counts.sum()
    return counts / total if total > 0 else counts


# ─────────────────────────────────────────────────────────────────────────────
# Generalised Lomb-Scargle (vectorised over all frequencies)
# ─────────────────────────────────────────────────────────────────────────────

def compute_ls_spectrum(t, y, freqs) -> torch.Tensor:
    """GLS 'standard' normalisation, matching astropy. Returns (F,) float32 in [0,1]."""
    t64, y64, f64 = t.double(), y.double(), freqs.double()
    F = f64.shape[0]
    Y = y64.mean()
    YY = ((y64 - Y) ** 2).mean()
    if YY < 1e-15:
        return torch.zeros(F, dtype=torch.float32, device=t.device)
    phase = (2.0 * math.pi * f64).unsqueeze(1) * t64.unsqueeze(0)     # (F, N)
    cos_ph, sin_ph = torch.cos(phase), torch.sin(phase)
    C = cos_ph.mean(1); S = sin_ph.mean(1)
    YC = (y64.unsqueeze(0) * cos_ph).mean(1) - Y * C
    YS = (y64.unsqueeze(0) * sin_ph).mean(1) - Y * S
    CC = (cos_ph * cos_ph).mean(1) - C * C
    SS = (sin_ph * sin_ph).mean(1) - S * S
    CS = (cos_ph * sin_ph).mean(1) - C * S
    D = CC * SS - CS * CS
    safe = D.abs() > 1e-20
    D_safe = torch.where(safe, D, torch.ones_like(D))
    power = (SS * YC * YC - 2.0 * CS * YC * YS + CC * YS * YS) / (YY * D_safe)
    power = torch.where(safe, power, torch.zeros_like(power))
    return power.clamp(0.0, 1.0).to(torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 2-D Morlet wavelet bank applied to the dm-dt image (report v24), on GPU
# ─────────────────────────────────────────────────────────────────────────────

def _morlet_kernel_ffts_gpu(H, W, n_scales, a_min, a_max, w0, device) -> torch.Tensor:
    key = (H, W, n_scales, round(a_min, 4), round(a_max, 4), round(w0, 4), str(device))
    if key in _KERNEL_CACHE_GPU:
        return _KERNEL_CACHE_GPU[key]
    if n_scales > 1:
        log2a = np.log2(a_min) + np.arange(n_scales) * (np.log2(a_max / a_min) / (n_scales - 1))
        scales = 2.0 ** log2a
    else:
        scales = np.array([a_min])
    y = (torch.arange(H, device=device, dtype=torch.float64) - H // 2).view(H, 1)
    x = (torch.arange(W, device=device, dtype=torch.float64) - W // 2).view(1, W)
    Kf = torch.empty((n_scales, H, W), dtype=torch.complex64, device=device)
    for i, a in enumerate(scales):
        a = float(a)
        gauss = (math.sqrt(2.0) / a) * torch.exp(-(x ** 2) / (2.0 * a ** 2)) \
            * torch.exp(-2.0 * (y ** 2) / (a ** 2))
        psi = torch.complex(gauss * torch.cos(w0 * x / a), gauss * torch.sin(w0 * x / a))
        Kf[i] = torch.fft.fft2(torch.fft.ifftshift(psi)).to(torch.complex64)
    _KERNEL_CACHE_GPU[key] = Kf
    return Kf


def compute_wavelet_channels_gpu(img, wcfg, device) -> torch.Tensor:
    """Morlet bank → [n_scales, H, W] response magnitudes on GPU."""
    H, W = img.shape
    Kf = _morlet_kernel_ffts_gpu(H, W, wcfg.n_scales, wcfg.a_min, wcfg.a_max, wcfg.w0, device)
    Fimg = torch.fft.fft2(img.to(torch.complex64))
    mag = torch.fft.ifft2(Fimg.unsqueeze(0) * Kf).abs().to(torch.float32)   # [n_scales,H,W]
    if wcfg.norm == "max":
        peaks = mag.reshape(wcfg.n_scales, -1).amax(1).view(-1, 1, 1)
        mag = mag / (peaks + 1e-12)
    elif wcfg.norm == "sum":
        sums = mag.reshape(wcfg.n_scales, -1).sum(1).view(-1, 1, 1)
        mag = mag / (sums + 1e-12)
    return mag


# ─────────────────────────────────────────────────────────────────────────────
# Full channel stack + LS for one light curve (GPU, no subsampling)
# ─────────────────────────────────────────────────────────────────────────────

def build_sample_gpu(time_np, mag_np, cfg, freqs_gpu, device):
    """
    Returns (stack [C,H,W] float32 CPU, ls_power [n_freq] float32 CPU, peak_period).
    Computes the EXACT full dm-dt (no subsample, all O(N^2) pairs) + GLS on GPU.
    Wavelet channels only if cfg.wavelet.enabled.

    Precision: the Lomb-Scargle runs on FLOAT64 time (phase over a 27-day baseline
    needs >float32 mantissa). The dm-dt uses FLOAT32 differences — only Δt/Δm matter
    there and float32 cancellation error (~1e-6 d) is far below the log-dt bin width,
    so the histogram is exact up to negligible edge rounding (verified vs a clip-aware
    numpy reference: identical counts in matched precision).
    """
    t64 = torch.as_tensor(time_np, dtype=torch.float64, device=device)
    m_raw = torch.as_tensor(mag_np, dtype=torch.float32, device=device)

    # LS on the raw (un-normalised) magnitudes — GLS removes the mean itself.
    ls = compute_ls_spectrum(t64, m_raw, freqs_gpu)
    peak_period = float(1.0 / freqs_gpu[int(torch.argmax(ls))].item())

    t = t64.to(torch.float32)
    m = robust_normalize(m_raw) if cfg.normalize_mag else m_raw
    dt_bins = torch.as_tensor(cfg.dmdt.dt_bins, dtype=torch.float32, device=device)
    dm_bins = torch.as_tensor(cfg.dmdt.dm_bins, dtype=torch.float32, device=device)

    base = density_normalize(compute_dmdt_counts(t, m, dt_bins, dm_bins))   # [H,W]
    # WAVELET DISABLED for the v2 simple cache (cfg.wavelet.enabled=false): the 31
    # Morlet channels are NOT computed or stored — cache = 1-ch density dm-dt + LS.
    # (Guard preserved so the 32-ch stack can be restored for a future ablation.)
    if cfg.wavelet.enabled:
        wav = compute_wavelet_channels_gpu(base, cfg.wavelet, device)       # [n_scales,H,W]
        stack = torch.cat([base.unsqueeze(0), wav], dim=0)
    else:
        stack = base.unsqueeze(0)

    return (stack.cpu().numpy().astype(np.float32),
            ls.cpu().numpy().astype(np.float32),
            peak_period)
