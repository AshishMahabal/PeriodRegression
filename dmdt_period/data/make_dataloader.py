"""
TESS Synthetic Light-Curve DataLoader
=====================================
Reads the TESS-cadence synthetic HDF5 dataset (+ a precomputed cache) and
returns PyTorch DataLoaders for direct log10(period) regression.

The cache holds the full O(N^2) two-channel dm-dt image of every curve
(density + wavelet-weighted, data/features.py); /ls_spectra is optional and is
present only in the periodogram-tokens ablation cache (data/build_ls_cache.py).

Returned batch dict
-------------------
  histogram      : FloatTensor [C, n_dm_bins, n_dt_bins]   (C = 1 + n_wavelet)
  ls_spectrum    : FloatTensor [n_freq]
  period         : FloatTensor scalar  (log10 days if config.log_period)
  waveform_label : LongTensor  scalar
  harmonic_label : LongTensor  scalar
  global_id      : LongTensor  scalar
  snr            : FloatTensor scalar

Training I/O
------------
The cache is LZF-compressed HDF5. Shuffled
random reads cost ~1 ms/sample and stall the GPU once the page cache goes cold.
Set ``cache_in_memory: true`` (default) to preload the cache into RAM once at
startup; ``__getitem__`` then indexes numpy
arrays and training stays compute-bound.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from dmdt_period.paths import resolve_roots

log = logging.getLogger(__name__)

# Pad value for raw light-curve sequences (PDM aux loss). Chosen far below any
# real observation time so obs_mask inference is unambiguous.
PAD_SENTINEL: float = -9999.0


# ─────────────────────────────────────────────────────────────────────────────
# Class registries
# ─────────────────────────────────────────────────────────────────────────────

# Canonical variability classes of the object-anchored TESS dataset — 11 classes.
TESS_CLASSES: List[str] = [
    "Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd", "YSO",
]
WAVEFORM_LABELS: Dict[str, int] = {c: i for i, c in enumerate(TESS_CLASSES)}
NUM_CLASSES: int = len(WAVEFORM_LABELS)   # 11


def build_label_map(waveforms) -> Dict[str, int]:
    """
    Class→index map derived from the dataset itself (sorted unique waveform
    names). Keeps the loader dataset-agnostic: it works for the 11-class
    object-anchored TESS data AND any other class set (e.g. the legacy abstract
    generator) without code changes. The model's `num_classes` must equal
    `len(build_label_map(...))`; build_dataloaders logs this so a mismatch is
    visible immediately.
    """
    return {c: i for i, c in enumerate(sorted(set(map(str, waveforms))))}

# Harmonic-ratio classes (cached label, not used by any reported model).
# ratio = P_LSpeak / P_true is matched to the nearest of these; else "other".
HARMONIC_RATIOS: Tuple[float, ...] = (1.0, 0.5, 2.0, 1.0 / 3.0, 3.0)
HARMONIC_OTHER: int = len(HARMONIC_RATIOS)            # index 5 = "other"
NUM_HARMONIC_CLASSES: int = len(HARMONIC_RATIOS) + 1  # 6


def harmonic_label(p_true: float, p_lspeak: float, rel_tol: float = 0.06) -> int:
    """Classify the LS-peak / true-period ratio into a harmonic class."""
    if p_true <= 0 or p_lspeak <= 0 or not np.isfinite(p_lspeak):
        return HARMONIC_OTHER
    ratio = p_lspeak / p_true
    for k, r in enumerate(HARMONIC_RATIOS):
        if abs(ratio - r) <= rel_tol * r:
            return k
    return HARMONIC_OTHER


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DmdtConfig:
    """dm-dt grid. dt may be linear or geometrically (log) spaced."""

    dt_min:    float = 0.007      # days (~10 min) — must be > 0 for log spacing
    dt_max:    float = 27.0       # days (single TESS sector)
    n_dt_bins: int   = 128
    dt_scale:  str   = "log"      # "log" | "linear"

    dm_min:    float = -4.0
    dm_max:    float =  4.0
    n_dm_bins: int   = 64

    max_points: int  = 2000       # subsample cap before O(N²) pairwise dm-dt

    @property
    def dt_bins(self) -> np.ndarray:
        if self.dt_scale == "log":
            lo = max(self.dt_min, 1e-6)
            return np.geomspace(lo, self.dt_max, self.n_dt_bins + 1)
        return np.linspace(self.dt_min, self.dt_max, self.n_dt_bins + 1)

    @property
    def dm_bins(self) -> np.ndarray:
        return np.linspace(self.dm_min, self.dm_max, self.n_dm_bins + 1)

    @property
    def dt_bin_centres(self) -> np.ndarray:
        e = self.dt_bins
        if self.dt_scale == "log":
            return np.sqrt(e[:-1] * e[1:])      # geometric centre
        return 0.5 * (e[:-1] + e[1:])

    @property
    def image_shape(self) -> Tuple[int, int]:
        return (self.n_dm_bins, self.n_dt_bins)


@dataclass
class WaveletConfig:
    """Fixed 2-D Morlet wavelet bank applied to the dm-dt image (disabled in every reported config)."""

    enabled:  bool  = True
    n_scales: int   = 31
    a_min:    float = 2.0
    a_max:    float = 64.0
    w0:       float = 6.0
    norm:     str   = "max"       # per-channel normalisation: "max" | "sum" | "none"
    # precomputed=True  → the 31 wavelet channels are baked into the cache (the
    #   cache stores 1+n_scales channels; dataloader serves the full stack).
    # precomputed=False → the cache stores ONLY the density channel (1×) and the
    #   model expands 1→32 on the fly via a fixed WaveletFrontEnd (same Morlet
    #   bank, GPU FFT). Shrinks the cache ~32× (86 GB→2.7 GB) for a ~4% compute
    #   cost, killing the HDF5 random-read stall. The model.wavelet_frontend flag
    #   must then be true and model.in_channels = 1+n_scales.
    precomputed: bool = True


@dataclass
class LsConfig:
    """Lomb-Scargle frequency grid (ascending frequency = descending period)."""

    n_freq:     int   = 512
    period_min: float = 0.007     # days = dt_min (shortest dm-dt lag bin, ~10 min); Nyquist ~0.003 d
    period_max: float = 27.0      # days = dt_max, single TESS sector; matches dm-dt/wavelet/HL grids

    @property
    def frequencies(self) -> np.ndarray:
        return np.geomspace(1.0 / self.period_max, 1.0 / self.period_min, self.n_freq)


@dataclass
class LoaderConfig:
    """Full configuration for the dataloader."""

    h5_path: str

    dmdt:     DmdtConfig    = field(default_factory=DmdtConfig)
    wavelet:  WaveletConfig = field(default_factory=WaveletConfig)
    ls:       LsConfig      = field(default_factory=LsConfig)

    base_hist: str = "density"          # "density" | "wavelet_weighted" |
                                        # "density+wavelet_weighted" (2-ch early fusion)

    train_frac: float = 0.80
    val_frac:   float = 0.10
    seed: int = 42

    normalize_mag: bool = True
    hist_norm: str = "density"
    log_period: bool = True

    # Variability classes to drop from the dataset before the split (e.g. ["YSO"]).
    # Filtering happens on the source index only — the cache is index-aligned by
    # global_id, so no cache/data regeneration is needed. build_label_map then
    # yields len(TESS_CLASSES) - len(exclude_classes) classes automatically; set
    # model.num_classes to match. Empty list = keep all 11 classes (default).
    exclude_classes: List[str] = field(default_factory=list)

    # Per-image contrast transform applied ONLY to the wavelet channel (ch1) at load
    # time: ch1 -> ch1**ch1_power, then re-normalised to sum=1. 1.0 = no-op (default).
    # dm-dt / mean-power maps are extremely peaky; 0.5 (sqrt) or 0.25 compresses the
    # dynamic range so the CNN sees the fainter harmonic structure, not just the ridge.
    # Applies only when the cache is 2-channel; ch0 (density) is left untouched.
    ch1_power: float = 1.0

    batch_size:       int  = 256
    num_workers:      int  = 8
    pin_memory:       bool = True
    prefetch_factor:  int  = 4

    cache_h5_path: Optional[str] = None
    # Preload /histograms + /ls_spectra into RAM once (avoids HDF5 random I/O).
    # "auto" preloads when estimated footprint fits in ~70% of available RAM.
    cache_in_memory: Union[bool, str] = True

    # Emit raw light curves (times_raw / mag / obs_mask) per sample so the PDM
    # aux loss can fold at the predicted period. Each curve is evenly subsampled
    # from the source HDF5 to at most `pdm_max_points` points (a strided read, so
    # I/O stays cheap even though the cached histograms live in RAM).
    load_raw_lc:    bool = False
    pdm_max_points: int  = 512

    # ── Ablation switch: channel selection at load time ────────────────────────
    # When set, __getitem__ slices the cached [C, H, W] histogram down to these
    # channel indices AFTER the ch1_power contrast transform (e.g. [0] serves
    # density-only from the existing 2-ch density+wavelet_weighted cache, no
    # cache rebuild needed). model.in_channels must be set to len(channel_select)
    # to match. None (default) serves every cached channel, unchanged.
    channel_select: Optional[List[int]] = None

    @property
    def n_channels(self) -> int:
        """Channels stored in the cache (and served per sample).

        Base channels come from ``base_hist``: 1 for "density"/"wavelet_weighted",
        2 for "density+wavelet_weighted" (early fusion). When the wavelet bank
        is applied on the fly (wavelet.precomputed=False) the cache holds only the
        base channel(s); the model's WaveletFrontEnd expands it to 1+n_scales. When
        precomputed, the full stack is cached. The 2-ch fusion base is mutually
        exclusive with the 32-ch Morlet bank (guarded in __post_init__).
        """
        base = 2 if self.base_hist == "density+wavelet_weighted" else 1
        if self.wavelet.enabled and self.wavelet.precomputed:
            return base + self.wavelet.n_scales
        return base

    def __post_init__(self):
        if self.train_frac + self.val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1.0")
        if self.base_hist not in ("density", "wavelet_weighted", "density+wavelet_weighted"):
            raise ValueError(
                "base_hist must be 'density', 'wavelet_weighted', or "
                f"'density+wavelet_weighted', got {self.base_hist!r}")
        # 2-ch early fusion defines the channel layout itself; do not also
        # stack the 32-ch Morlet image bank on top of it.
        if self.base_hist == "density+wavelet_weighted" and self.wavelet.enabled:
            raise ValueError(
                "base_hist='density+wavelet_weighted' (2-ch fusion) is mutually "
                "exclusive with wavelet.enabled=true (32-ch Morlet bank). Set "
                "wavelet.enabled: false for the fusion input.")
        if self.dmdt.dt_scale not in ("log", "linear"):
            raise ValueError(f"dmdt.dt_scale must be 'log' or 'linear', got {self.dmdt.dt_scale!r}")

    @classmethod
    def from_yaml(cls, path: str) -> "LoaderConfig":
        with open(path) as fh:
            raw = resolve_roots(yaml.safe_load(fh))
        dl       = raw.get("dataloader", {})
        dmdt_r   = dl.pop("dmdt", {})
        wav_r    = dl.pop("wavelet", {})
        ls_r     = dl.pop("ls", {})
        return cls(
            dmdt=DmdtConfig(**dmdt_r) if dmdt_r else DmdtConfig(),
            wavelet=WaveletConfig(**wav_r) if wav_r else WaveletConfig(),
            ls=LsConfig(**ls_r) if ls_r else LsConfig(),
            **dl,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Signal-processing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _robust_normalize(mag: np.ndarray) -> np.ndarray:
    med = np.median(mag)
    mad = np.median(np.abs(mag - med))
    scale = mad * 1.4826
    if scale < 1e-8:
        return mag - med
    return (mag - med) / scale


def _subsample(time: np.ndarray, mag: np.ndarray, max_points: int,
               rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform-at-random subsample to <= max_points (preserves cadence stats)."""
    n = len(time)
    if max_points <= 0 or n <= max_points:
        return time, mag
    idx = np.sort(rng.choice(n, size=max_points, replace=False))
    return time[idx], mag[idx]


def _compute_dmdt(time, mag, dt_bins, dm_bins, hist_norm: str) -> np.ndarray:
    """Density dm-dt histogram over explicit (possibly log) bin edges."""
    N = len(time)
    if N < 2:
        return np.zeros((len(dm_bins) - 1, len(dt_bins) - 1), dtype=np.float32)
    i_idx, j_idx = np.triu_indices(N, k=1)
    dt = time[j_idx] - time[i_idx]
    dm = mag[j_idx] - mag[i_idx]
    hist, _, _ = np.histogram2d(dm, dt, bins=[dm_bins, dt_bins])
    if hist_norm == "density":
        s = hist.sum()
        if s > 0:
            hist /= s
    elif hist_norm == "log1p":
        hist = np.log1p(hist)
    return hist.astype(np.float32)


# ── Morlet 1-D CWT power (used by the V22 wavelet-weighted binning) ───────────

def _morlet_cwt_power(sig: np.ndarray, dt_grid: float, scales: np.ndarray,
                      w0: float = 6.0) -> np.ndarray:
    """Analytic Morlet CWT power |W(s,t)|² (Torrence & Compo normalisation)."""
    n = len(sig)
    sig = sig - sig.mean()
    sigf = np.fft.fft(sig)
    omega = 2.0 * np.pi * np.fft.fftfreq(n, d=dt_grid)      # rad / day
    norm = np.pi ** -0.25
    power = np.empty((len(scales), n), dtype=np.float64)
    heaviside = (omega > 0).astype(np.float64)
    for i, s in enumerate(scales):
        psi_hat = norm * np.sqrt(2.0 * np.pi * s / dt_grid) * heaviside \
            * np.exp(-0.5 * (s * omega - w0) ** 2)
        power[i] = np.abs(np.fft.ifft(sigf * psi_hat)) ** 2
    return power


def _compute_wavelet_weighted_dmdt(time, mag, dt_bins, dm_bins,
                                   w0: float = 6.0, n_scales: int = 64) -> np.ndarray:
    """
    V22 "wavelet based binning transformation": each pair contributes its
    wavelet power (at the scale matching its dt separation) instead of unit count.

    v2 fix (2026-07-06): the original scheme summed CWT power per bin, so bins are
    dominated by the *number* of pairs (∝ baseline−dt), not by periodic power. Because
    large-dt pairs are combinatorially far more numerous, the channel piled weight at
    large dt and never localized the period for short-period objects (period << baseline
    = the bulk of TESS pulsators). Result: ch1 collapsed onto density's support
    (Spearman≈0.8) and added no signal. We now deposit the *mean* CWT power per pair per
    bin (Laplace-smoothed by +1 count) so a bin's value reflects "how periodic are the
    pairs that land here" independent of how many there are. This localizes the period
    for short AND long periods and decorrelates the channel from density
    (Spearman 0.9→~0.5). See ../analysis.md §8, §10 and the FIX-A validation.
    """
    N = len(time)
    if N < 4:
        return np.zeros((len(dm_bins) - 1, len(dt_bins) - 1), dtype=np.float32)

    dt_obs = np.diff(time)
    med = np.median(dt_obs[dt_obs > 0]) if np.any(dt_obs > 0) else (dt_bins[1] - dt_bins[0])
    grid_dt = max(med / 2.0, 1e-4)
    tg = np.arange(time[0], time[-1] + grid_dt, grid_dt)
    if len(tg) < 8:
        return _compute_dmdt(time, mag, dt_bins, dm_bins, "density")
    mg = np.interp(tg, time, mag)

    # scales whose Morlet pseudo-period spans the dt grid
    p_lo = max(dt_bins[1], 2 * grid_dt)
    p_hi = dt_bins[-1]
    periods = np.geomspace(p_lo, p_hi, n_scales)
    scales = periods * (w0 + np.sqrt(2.0 + w0 ** 2)) / (4.0 * np.pi)
    power = _morlet_cwt_power(mg, grid_dt, scales, w0)        # [n_scales, len(tg)]

    i_idx, j_idx = np.triu_indices(N, k=1)
    dt = time[j_idx] - time[i_idx]
    dm = mag[j_idx] - mag[i_idx]

    gi = np.clip(((time - time[0]) / grid_dt).astype(int), 0, len(tg) - 1)
    log_p = np.log(periods)
    pair_logdt = np.log(np.clip(dt, periods[0], periods[-1]))
    sidx = np.clip(np.searchsorted(log_p, pair_logdt), 0, n_scales - 1)
    w = 0.5 * (power[sidx, gi[i_idx]] + power[sidx, gi[j_idx]])

    # v2: count-debiased mean CWT power per bin (Laplace-smoothed) — see docstring.
    wsum, _, _ = np.histogram2d(dm, dt, bins=[dm_bins, dt_bins], weights=w)
    cnt,  _, _ = np.histogram2d(dm, dt, bins=[dm_bins, dt_bins])
    hist = wsum / (cnt + 1.0)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist.astype(np.float32)


# ── 2-D Morlet wavelet bank applied to the dm-dt image (report v24) ───────────

_KERNEL_CACHE: Dict[tuple, np.ndarray] = {}


def _morlet_kernel_ffts(H: int, W: int, n_scales: int,
                        a_min: float, a_max: float, w0: float) -> np.ndarray:
    """
    FFTs of `n_scales` centred 2-D analytic Morlet kernels (cached by shape).

    psi_k(x,y) = (sqrt2/a) exp(i w0 x/a) exp(-x²/2a²) exp(-2 y²/a²)
      x → dt axis (columns, W),  y → dm axis (rows, H)
    Scales are base-2 log-spaced in [a_min, a_max].
    """
    key = (H, W, n_scales, round(a_min, 4), round(a_max, 4), round(w0, 4))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    if n_scales > 1:
        log2a = np.log2(a_min) + np.arange(n_scales) * (np.log2(a_max / a_min) / (n_scales - 1))
        scales = 2.0 ** log2a
    else:
        scales = np.array([a_min])

    y = (np.arange(H) - H // 2).reshape(H, 1)      # dm
    x = (np.arange(W) - W // 2).reshape(1, W)      # dt
    Kf = np.empty((n_scales, H, W), dtype=np.complex64)
    for i, a in enumerate(scales):
        psi = (np.sqrt(2.0) / a) * np.exp(1j * w0 * x / a) \
            * np.exp(-(x ** 2) / (2.0 * a ** 2)) * np.exp(-2.0 * (y ** 2) / (a ** 2))
        Kf[i] = np.fft.fft2(np.fft.ifftshift(psi)).astype(np.complex64)

    _KERNEL_CACHE[key] = Kf
    return Kf


def _compute_wavelet_channels(img: np.ndarray, wcfg: WaveletConfig) -> np.ndarray:
    """Apply the Morlet bank to a dm-dt image → [n_scales, H, W] response magnitudes."""
    H, W = img.shape
    Kf = _morlet_kernel_ffts(H, W, wcfg.n_scales, wcfg.a_min, wcfg.a_max, wcfg.w0)
    F = np.fft.fft2(img)
    resp = np.fft.ifft2(F[None, :, :] * Kf)            # [n_scales, H, W] complex
    mag = np.abs(resp).astype(np.float32)
    if wcfg.norm == "max":
        peaks = mag.reshape(wcfg.n_scales, -1).max(axis=1).reshape(-1, 1, 1)
        mag = mag / (peaks + 1e-12)
    elif wcfg.norm == "sum":
        sums = mag.reshape(wcfg.n_scales, -1).sum(axis=1).reshape(-1, 1, 1)
        mag = mag / (sums + 1e-12)
    return mag


def build_channel_stack(time: np.ndarray, mag: np.ndarray, cfg: LoaderConfig,
                        rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Build the [C, H, W] channel stack for one light curve.

    Base layout (from cfg.base_hist):
      "density"                  : ch0 = density dm-dt                    → (1, H, W)
      "wavelet_weighted"         : ch0 = v22 wavelet-weighted dm-dt       → (1, H, W)
      "density+wavelet_weighted" : ch0 = density, ch1 = wavelet-weighted  → (2, H, W)
                                   (v22 2-ch early fusion)
    ch (Cbase..)  : 31 Morlet wavelet-scale responses of ch0 (if wavelet.enabled;
                    not combined with the 2-ch fusion base — see LoaderConfig).
    """
    rng = rng or np.random.default_rng(0)
    dt_bins = cfg.dmdt.dt_bins
    dm_bins = cfg.dmdt.dm_bins

    t_s, m_s = _subsample(time, mag, cfg.dmdt.max_points, rng)
    if cfg.base_hist == "wavelet_weighted":
        base = _compute_wavelet_weighted_dmdt(t_s, m_s, dt_bins, dm_bins,
                                              w0=cfg.wavelet.w0)[None, :, :]
    elif cfg.base_hist == "density+wavelet_weighted":
        # v22 early-fusion base: [density, wavelet-weighted] stacked as (2, H, W).
        dens = _compute_dmdt(t_s, m_s, dt_bins, dm_bins, cfg.hist_norm)
        wavw = _compute_wavelet_weighted_dmdt(t_s, m_s, dt_bins, dm_bins, w0=cfg.wavelet.w0)
        base = np.stack([dens, wavw], axis=0)                  # [2, H, W]
    else:
        base = _compute_dmdt(t_s, m_s, dt_bins, dm_bins, cfg.hist_norm)[None, :, :]

    if not cfg.wavelet.enabled:
        return base                                            # [Cbase, H, W]
    # 32-ch Morlet image bank operates on the single-channel base image.
    wav = _compute_wavelet_channels(base[0], cfg.wavelet)      # [n_scales, H, W]
    return np.concatenate([base, wav], axis=0)                 # [Cbase+n_scales, H, W]


# ─────────────────────────────────────────────────────────────────────────────
# Index + split
# ─────────────────────────────────────────────────────────────────────────────

class _SampleRecord:
    __slots__ = ("global_id", "waveform", "period", "snr", "template_id", "sample_id")

    def __init__(self, global_id, waveform, period, snr, template_id, sample_id):
        self.global_id = global_id
        self.waveform = waveform
        self.period = period
        self.snr = snr
        self.template_id = template_id
        self.sample_id = sample_id     # HDF5 group name; naming width varies by dataset


def _load_index(h5_path: str) -> List[_SampleRecord]:
    with h5py.File(h5_path, "r") as f:
        gt = f["metadata"]["ground_truth"]
        gids = gt["global_id"][:]
        wavs = gt["waveform"].asstr()[:]
        pers = gt["period"][:]
        snrs = gt["snr"][:]
        # sample_id is the exact per-curve group name (e.g. "SYN_0164999"); read
        # it verbatim so raw-LC lookups never depend on a hard-coded pad width.
        if "sample_id" in gt:
            sids = gt["sample_id"].asstr()[:]
        else:
            sids = [f"SYN_{int(g):06d}" for g in gids]
        # template_id enables the group-aware split (no morphology in two splits).
        # Fallback: if absent (legacy data), each curve is its own group -> random split.
        if "template_id" in gt:
            tids = gt["template_id"][:]
        else:
            print("[dataloader] WARNING: no 'template_id' in dataset -> split is NOT "
                  "group-aware (morphology may leak across train/val/test).")
            tids = gids
    return [_SampleRecord(int(g), w, float(p), float(s), int(t), str(sid))
            for g, w, p, s, t, sid in zip(gids, wavs, pers, snrs, tids, sids)]


def _stratified_split(records, train_frac, val_frac, seed):
    """Per-class, GROUP-AWARE split by template_id (P7): all curves sharing a
    template land in the same split, so no morphology appears in two splits and
    reported val/test MAE measures generalization, not memorization."""
    rng = np.random.default_rng(seed)
    by_class: Dict[str, List[_SampleRecord]] = {}
    for rec in records:
        by_class.setdefault(rec.waveform, []).append(rec)
    train, val, test = [], [], []
    for waveform in sorted(by_class):
        recs = by_class[waveform]
        # group this class's records by template_id
        groups: Dict[int, List[_SampleRecord]] = {}
        for r in recs:
            groups.setdefault(r.template_id, []).append(r)
        gids = list(groups.keys())
        rng.shuffle(gids)
        n = len(recs)
        n_tr, n_va = int(train_frac * n), int(val_frac * n)
        # walk whole groups, accumulating curves until each split's quota is met
        cnt = 0
        for g in gids:
            grp = groups[g]
            if cnt < n_tr:
                train.extend(grp)
            elif cnt < n_tr + n_va:
                val.extend(grp)
            else:
                test.extend(grp)
            cnt += len(grp)
    return train, val, test


# ─────────────────────────────────────────────────────────────────────────────
# In-memory cache (eliminates HDF5 random-read stalls during training)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _CacheStore:
    histograms: np.ndarray       # [N, C, H, W] float16
    ls_spectra: np.ndarray       # [N, n_freq] float32
    harmonic_labels: np.ndarray  # [N] int8
    # Raw light curves for the PDM aux loss (populated only when load_raw_lc).
    # Evenly subsampled to L points per curve, aligned by global_id, pad = sentinel.
    raw_times: Optional[np.ndarray] = None  # [N, L] float32
    raw_mags:  Optional[np.ndarray] = None  # [N, L] float32
    raw_n:     Optional[np.ndarray] = None  # [N]    int32  (valid points per curve)


def _even_subsample_idx(n: int, L: int) -> np.ndarray:
    """Evenly-spaced unique indices into a length-n curve, capped at L points."""
    if n > L:
        return np.unique(np.linspace(0, n - 1, L).round().astype(np.int64))
    return np.arange(n, dtype=np.int64)


def _preload_raw_lc(h5_path: str, records: List["_SampleRecord"], L: int,
                    normalize_mag: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read every curve's (time, demeaned-mag), subsample to ≤L points, and pack
    into gid-aligned [N, L] arrays in RAM. Reads each full array once (fast on the
    lzf source) rather than fancy-indexing compressed chunks per item."""
    n_total = max(r.global_id for r in records) + 1
    log.info(f"Preloading raw light curves into RAM: {h5_path} (L={L}, N={n_total:,})")
    t0 = time.perf_counter()
    times = np.full((n_total, L), PAD_SENTINEL, dtype=np.float32)
    mags  = np.zeros((n_total, L), dtype=np.float32)
    n_arr = np.zeros(n_total, dtype=np.int32)
    with h5py.File(h5_path, "r") as f:
        for rec in records:
            grp = f[rec.waveform][rec.sample_id]
            t = grp["time"][:].astype(np.float32)
            m = grp["mag"][:].astype(np.float32)
            idx = _even_subsample_idx(len(t), L)
            ts, ms = t[idx], m[idx]
            if normalize_mag:
                ms = _robust_normalize(ms).astype(np.float32)
            k = len(idx)
            gid = rec.global_id
            times[gid, :k] = ts
            mags[gid, :k]  = ms
            n_arr[gid]     = k
    dt = time.perf_counter() - t0
    log.info(f"Preloaded {len(records):,} raw curves in {dt:.1f}s "
             f"({(times.nbytes + mags.nbytes)/1e9:.2f} GB RAM)")
    return times, mags, n_arr


def _available_ram_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _estimate_cache_ram_bytes(hist_shape: Tuple[int, ...], ls_shape: Tuple[int, ...]) -> int:
    n = hist_shape[0]
    hist_bytes = int(np.prod(hist_shape)) * 2          # float16 on disk/in RAM
    ls_bytes = int(np.prod(ls_shape)) * 4              # float32
    harm_bytes = n
    return hist_bytes + ls_bytes + harm_bytes


def _should_preload_cache(config: LoaderConfig, hist_shape: Tuple[int, ...],
                          ls_shape: Tuple[int, ...]) -> bool:
    mode = config.cache_in_memory
    if mode is False or str(mode).lower() == "false":
        return False
    if mode is True or str(mode).lower() == "true":
        return True
    if str(mode).lower() != "auto":
        raise ValueError(
            f"cache_in_memory must be true/false/auto, got {config.cache_in_memory!r}"
        )
    need = _estimate_cache_ram_bytes(hist_shape, ls_shape)
    avail = _available_ram_bytes()
    if avail <= 0:
        log.warning("cache_in_memory=auto but RAM unavailable; using HDF5 reads")
        return False
    ok = need <= int(0.70 * avail)
    log.info(
        f"cache_in_memory=auto: need ~{need/1e9:.1f} GB, "
        f"avail ~{avail/1e9:.1f} GB → {'preload' if ok else 'HDF5'}"
    )
    return ok


def _preload_cache(cache_path: str) -> _CacheStore:
    log.info(f"Preloading cache into RAM: {cache_path}")
    t0 = time.perf_counter()
    with h5py.File(cache_path, "r") as cf:
        hist = np.asarray(cf["histograms"], dtype=np.float16)
        ls = (np.asarray(cf["ls_spectra"], dtype=np.float32) if "ls_spectra" in cf
              else np.zeros((len(hist), 0), dtype=np.float32))
        if "harmonic_labels" in cf:
            harm = np.asarray(cf["harmonic_labels"], dtype=np.int8)
        else:
            harm = np.zeros(len(hist), dtype=np.int8)
    dt = time.perf_counter() - t0
    nbytes = hist.nbytes + ls.nbytes + harm.nbytes
    log.info(
        f"Preloaded {len(hist):,} samples in {dt:.1f}s "
        f"({nbytes/1e9:.1f} GB RAM; random read ≈0 vs ~1 ms/sample from HDF5)"
    )
    return _CacheStore(histograms=hist, ls_spectra=ls, harmonic_labels=harm)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class TessSyntheticDataset(Dataset):
    """
    Reads a precomputed cache containing:
        /histograms     [N, C, H, W]  float16/float32   (C = 1 + n_wavelet)
        /ls_spectra     [N, n_freq]    float32
        /harmonic_labels[N]            int8   (optional; default 0 if absent)
        /global_ids     [N]            int64  == 0..N-1
    """

    def __init__(self, h5_path: str, records: List[_SampleRecord], config: LoaderConfig,
                 label_map: Optional[Dict[str, int]] = None,
                 cache_store: Optional[_CacheStore] = None):
        self.h5_path = h5_path
        self.records = records
        self.config = config
        self.label_map = label_map if label_map is not None else WAVEFORM_LABELS
        self._cache_store = cache_store
        self._cache_path = config.cache_h5_path
        self._cache_file: Optional[h5py.File] = None
        # Source HDF5 handle (raw light curves), opened lazily per worker when
        # load_raw_lc is set. The histogram cache lives in RAM; this is only
        # touched for the small strided time/mag reads the PDM loss needs.
        self._src_file: Optional[h5py.File] = None

    def _cache(self) -> h5py.File:
        if self._cache_store is not None:
            raise RuntimeError("HDF5 cache requested but in-memory store is active")
        if self._cache_file is None or not self._cache_file.id.valid:
            self._cache_file = h5py.File(self._cache_path, "r")
        return self._cache_file

    def _source(self) -> h5py.File:
        if self._src_file is None or not self._src_file.id.valid:
            self._src_file = h5py.File(self.h5_path, "r")
        return self._src_file

    def _read_raw_lc(self, rec: "_SampleRecord") -> Tuple[np.ndarray, np.ndarray]:
        """Evenly-subsampled (time, demeaned-mag) for the PDM fold, float32.

        Serves from the RAM store when available (zero I/O); otherwise reads the
        FULL array once and subsamples in numpy — fancy-indexing the lzf-compressed
        source per item is ~40x slower and starves the GPU."""
        store = self._cache_store
        if store is not None and store.raw_times is not None:
            gid = rec.global_id
            k = int(store.raw_n[gid])
            return store.raw_times[gid, :k], store.raw_mags[gid, :k]

        grp = self._source()[rec.waveform][rec.sample_id]
        t = grp["time"][:].astype(np.float32)
        m = grp["mag"][:].astype(np.float32)
        idx = _even_subsample_idx(len(t), int(self.config.pdm_max_points))
        time, mag = t[idx], m[idx]
        if self.config.normalize_mag:
            mag = _robust_normalize(mag).astype(np.float32)
        return time, mag

    def __del__(self):
        if self._cache_file is not None and self._cache_file.id.valid:
            self._cache_file.close()
        if self._src_file is not None and self._src_file.id.valid:
            self._src_file.close()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        gid = rec.global_id
        if self._cache_store is not None:
            store = self._cache_store
            hist = store.histograms[gid]
            ls = store.ls_spectra[gid]
            harm = int(store.harmonic_labels[gid])
        else:
            cf = self._cache()
            hist = cf["histograms"][gid]
            ls = cf["ls_spectra"][gid] if "ls_spectra" in cf else np.zeros(0, dtype=np.float32)
            if "harmonic_labels" in cf:
                harm = int(cf["harmonic_labels"][gid])
            else:
                harm = 0

        hist = np.asarray(hist, dtype=np.float32)
        if hist.ndim == 2:
            hist = hist[None, :, :]
        # Contrast transform on the wavelet channel only (ch1); no-op when ch1_power==1.
        p = self.config.ch1_power
        if p != 1.0 and hist.shape[0] >= 2:
            c1 = np.power(hist[1], p)
            s = c1.sum()
            hist[1] = c1 / s if s > 0 else c1
        if self.config.channel_select is not None:
            hist = hist[self.config.channel_select]
        hist_t = torch.from_numpy(np.ascontiguousarray(hist))
        ls_t = torch.from_numpy(np.asarray(ls, dtype=np.float32))

        period = np.log10(rec.period) if self.config.log_period else rec.period
        sample = {
            "histogram":      hist_t,
            "ls_spectrum":    ls_t,
            "period":         torch.tensor(period, dtype=torch.float32),
            "waveform_label": torch.tensor(self.label_map[rec.waveform], dtype=torch.long),
            "harmonic_label": torch.tensor(harm, dtype=torch.long),
            "global_id":      torch.tensor(rec.global_id, dtype=torch.long),
            "snr":            torch.tensor(rec.snr, dtype=torch.float32),
        }
        if self.config.load_raw_lc:
            time, mag = self._read_raw_lc(rec)
            sample["times_raw"] = torch.from_numpy(time)
            sample["mag"]       = torch.from_numpy(mag)
        return sample


# ─────────────────────────────────────────────────────────────────────────────
# Collate (raw light curves → padded batch for the PDM loss)
# ─────────────────────────────────────────────────────────────────────────────

def _collate_with_raw(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack fixed-size fields; right-pad variable-length raw sequences and build
    an obs_mask. Used only when load_raw_lc is enabled."""
    out: Dict[str, torch.Tensor] = {}
    for key in batch[0]:
        if key in ("times_raw", "mag"):
            continue
        out[key] = torch.stack([item[key] for item in batch])

    max_len = max(int(item["times_raw"].numel()) for item in batch)
    B = len(batch)
    times = torch.full((B, max_len), PAD_SENTINEL, dtype=torch.float32)
    mags  = torch.zeros((B, max_len), dtype=torch.float32)
    mask  = torch.zeros((B, max_len), dtype=torch.bool)
    for i, item in enumerate(batch):
        n = int(item["times_raw"].numel())
        times[i, :n] = item["times_raw"]
        mags[i, :n]  = item["mag"]
        mask[i, :n]  = True
    out["times_raw"] = times
    out["mag"]       = mags
    out["obs_mask"]  = mask
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Public factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(config: LoaderConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    if not Path(config.h5_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{config.h5_path}'. Run generator.py first."
        )
    if config.cache_h5_path is None:
        raise ValueError(
            "a precomputed cache is required (histograms). "
            "Set dataloader.cache_h5_path and run data/build_cache.py first."
        )
    cache_path = config.cache_h5_path
    if not Path(cache_path).exists():
        raise FileNotFoundError(
            f"Cache not found at '{cache_path}'. Run data/build_cache.py."
        )

    with h5py.File(cache_path, "r") as cf:
        for key in ("histograms", "global_ids"):
            if key not in cf:
                raise ValueError(f"Cache '{cache_path}' missing /{key}. Regenerate.")
        cached_ids = cf["global_ids"][:]
        n_cache = len(cached_ids)
        if not np.array_equal(cached_ids, np.arange(n_cache)):
            raise ValueError(f"Cache global_ids not contiguous 0..{n_cache-1}. Regenerate.")
        hist_shape = cf["histograms"].shape
        ls_shape = cf["ls_spectra"].shape if "ls_spectra" in cf else (n_cache, 0)
        has_harm = "harmonic_labels" in cf

    cache_C = hist_shape[1] if len(hist_shape) == 4 else 1
    if cache_C != config.n_channels:
        raise ValueError(
            f"Cache has {cache_C} channels but config expects {config.n_channels} "
            f"(wavelet.enabled={config.wavelet.enabled}, n_scales={config.wavelet.n_scales}). "
            "Regenerate the cache or fix the config."
        )
    log.info(
        f"Cache         : {cache_path}  (N={n_cache:,}, hist={hist_shape}, "
        f"ls={ls_shape}, harmonic_labels={'yes' if has_harm else 'NO (→0)'})"
    )

    records = _load_index(config.h5_path)
    if config.exclude_classes:
        drop = set(config.exclude_classes)
        n_before = len(records)
        dropped = sum(1 for r in records if r.waveform in drop)
        records = [r for r in records if r.waveform not in drop]
        log.warning(
            f"  exclude_classes={sorted(drop)} → dropped {dropped:,}/{n_before:,} "
            f"curves; {len(records):,} remain. (cache untouched; indexed by global_id)"
        )
        if not records:
            raise ValueError(f"exclude_classes={sorted(drop)} removed every sample.")
    label_map = build_label_map(r.waveform for r in records)
    log.info(f"  {len(records)} samples across {len(label_map)} classes: "
             f"{list(label_map.keys())}")
    log.warning(
        f"  → set model.num_classes = {len(label_map)} (waveform-class head + SupCon)"
    ) if len(label_map) != NUM_CLASSES else None
    train_recs, val_recs, test_recs = _stratified_split(
        records, config.train_frac, config.val_frac, config.seed
    )
    log.info(f"  Split → train={len(train_recs):,} val={len(val_recs):,} test={len(test_recs):,}")

    cache_store: Optional[_CacheStore] = None
    if _should_preload_cache(config, hist_shape, ls_shape):
        cache_store = _preload_cache(cache_path)
        # Raw light curves live in the (lzf-compressed) source h5; fancy-indexing
        # them per item starves the GPU, so preload them into RAM here too.
        if config.load_raw_lc:
            rt, rm, rn = _preload_raw_lc(
                config.h5_path, records, int(config.pdm_max_points), config.normalize_mag,
            )
            cache_store.raw_times, cache_store.raw_mags, cache_store.raw_n = rt, rm, rn
    elif config.load_raw_lc:
        log.warning(
            "load_raw_lc=true but the histogram cache is not preloaded (cache_in_memory "
            "off); raw light curves will be read from the source h5 per item (slow)."
        )

    def _make(subset, shuffle):
        ds = TessSyntheticDataset(
            config.h5_path, subset, config, label_map=label_map, cache_store=cache_store,
        )
        use_workers = config.num_workers > 0
        return DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=shuffle,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory and torch.cuda.is_available(),
            prefetch_factor=config.prefetch_factor if use_workers else None,
            persistent_workers=use_workers,
            collate_fn=_collate_with_raw if config.load_raw_lc else None,
        )

    return (
        _make(train_recs, True),
        _make(val_recs, False),
        _make(test_recs, False),
    )
