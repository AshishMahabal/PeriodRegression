"""
Per-curve network inputs (the input of the reported model):

  ch0  density dm-dt, full O(N^2)            [2, 64, 128] float16, channel 0
  ch1  wavelet mean-power dm-dt, full O(N^2) [2, 64, 128] float16, channel 1

features_fused — ch1_fused (Triton) pair kernel with float64 accumulation: one CWT,
two pair passes (ch1 on the float64-normalised mags, ch0 on the float32-normalised
mags). This is what builds the synthetic and the real caches.  The torch reference
implementations (gpu_ops.compute_dmdt_counts for ch0, build_ch1_full_gpu.ch1_gpu_full
for ch1) agree with it to one float16 ulp.

_ls_harm is the periodogram of the periodogram-tokens ablation only; no input of the
reported model uses it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # release root
from dmdt_period.data.gpu_ops import (  # noqa: E402
    compute_ls_spectrum, density_normalize, robust_normalize,
)
from dmdt_period.data import (  # noqa: E402
    build_ch1_full_gpu as b1, ch1_fused as CF,
)
from dmdt_period.data.make_dataloader import (  # noqa: E402
    LoaderConfig, _robust_normalize, harmonic_label,
)

PKG = Path(__file__).resolve().parents[2]
FINAL_CFG = PKG / "configs/v7_seed42.yaml"    # the reported configuration
KEY = ("log", 64, 128)


def load_cfg(path: Path = FINAL_CFG) -> LoaderConfig:
    cfg = LoaderConfig.from_yaml(str(path))
    assert not cfg.wavelet.enabled and cfg.normalize_mag
    assert cfg.base_hist == "density+wavelet_weighted"
    assert cfg.dmdt.image_shape == (64, 128)
    # ch1 module takes its grid from the config at import: must equal ours.
    assert np.array_equal(b1.DT_BINS, cfg.dmdt.dt_bins), "ch1 dt grid != config grid"
    assert np.array_equal(b1.DM_BINS, cfg.dmdt.dm_bins), "ch1 dm grid != config grid"
    assert (cfg.ls.period_min, cfg.ls.period_max, cfg.ls.n_freq) == (0.007, 27.0, 512)
    return cfg


def fused_families(cfg: LoaderConfig):
    """Single log family at 64x128 over the configured range; must equal cfg's edges."""
    d = cfg.dmdt
    dt_e, dm_e, pools = CF.plan_family(d.dt_min, d.dt_max, d.dm_min, d.dm_max,
                                       [(d.n_dm_bins, d.n_dt_bins)], dt_log=True)
    assert np.array_equal(dt_e, d.dt_bins) and np.array_equal(dm_e, d.dm_bins)
    assert pools == {(64, 128): (1, 1)}
    return [("log", dt_e, dm_e, pools)]


def _ls_harm(t64: np.ndarray, m32: np.ndarray, period: float, freqs_gpu, dev, n_freq: int):
    """build_ls_cache exactly: GLS on float64 time + float32 raw mag; len<3 -> zeros/'other'."""
    if len(t64) < 3:
        return np.zeros(n_freq, np.float32), np.int8(harmonic_label(float(period), np.nan))
    ls = compute_ls_spectrum(torch.as_tensor(t64, dtype=torch.float64, device=dev),
                             torch.as_tensor(m32, dtype=torch.float32, device=dev), freqs_gpu)
    peak = float(1.0 / freqs_gpu[int(torch.argmax(ls))].item())
    return ls.cpu().numpy().astype(np.float32), np.int8(harmonic_label(float(period), peak))


# ── fused (production) ─────────────────────────────────────────────────────────

def prep_fused(t: np.ndarray, m: np.ndarray, fams) -> dict:
    """CPU half (safe to run in reader threads). t float64, m float32 as stored."""
    t64 = t.astype(np.float64)
    m_raw = m.astype(np.float64)
    p = CF.ch1_prep(t64, _robust_normalize(m_raw), b1.W0, b1.N_SCALES,
                    fams[0][1], fams[0][2], b1._scales)
    p["m32"] = m.astype(np.float32)
    return p


def features_fused(p: dict, period: float, cfg: LoaderConfig, fams, freqs_gpu, dev):
    """GPU half: hist [2,H,W] float16.

    The reference normalises magnitudes TWICE, differently: ch0 in float32 on the GPU
    (gpu_ops.robust_normalize, build_sample_gpu) and ch1 in float64 with numpy
    (build_ch1_full_gpu). TESS magnitudes are quantised, so many pairs share one dm and
    a last-digit difference moves whole groups across a dm-bin edge (measured: up to
    ~4k pixels / 1.5% on 15 of 200 curves when ch0 used the float64 normalisation).
    So ch0 gets its own pair pass on the reference's float32-normalised magnitudes; the
    CWT power bank does not depend on those, so it is computed once and shared."""
    dt_e, dm_e = fams[0][1], fams[0][2]
    sh = CF._cwt_power(p, dev)                       # m = float64-normalised (ch1 reference)
    wsum, cnt = CF._run_pair(sh, dt_e, dm_e, dev)
    ch1 = CF._norm_hist(wsum, cnt).cpu().numpy().astype(np.float32)
    m_ref = robust_normalize(torch.as_tensor(p["m32"], dtype=torch.float32, device=dev))
    _, cnt0 = CF._run_pair(dict(sh, m=m_ref.contiguous()), dt_e, dm_e, dev)
    ch0 = density_normalize(cnt0).cpu().numpy().astype(np.float32)
    hist = np.stack([ch0.astype(np.float16), ch1.astype(np.float16)], axis=0)
    return hist

