"""
Full-O(N^2) (NO subsample) wavelet-weighted mean-power ch1 (torch reference; any device).
ch1[bin] = mean CWT-power per pair (Laplace +1), binning convention matched to the
GPU density ch0 (compute_dmdt_counts): dt underflow clipped into edge bin, dt>=dt_max
dropped. ch1_numpy_full is the numpy full-LC reference.
"""
import os, sys, math, time, argparse
import numpy as np, h5py, torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from dmdt_period.data.make_dataloader import LoaderConfig, _robust_normalize

CFG = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "configs" / "v7_seed42.yaml")
_DMDT_CHUNK = 2048

cfg = LoaderConfig.from_yaml(CFG)
DT_BINS = np.asarray(cfg.dmdt.dt_bins, np.float64)
DM_BINS = np.asarray(cfg.dmdt.dm_bins, np.float64)
W0 = float(cfg.wavelet.w0)
N_SCALES = 64


def _grid_and_cwt_np(t, m, grid_dt, periods, scales):
    tg = np.arange(t[0], t[-1] + grid_dt, grid_dt)
    mg = np.interp(tg, t, m)
    n = len(mg); sig = mg - mg.mean(); sigf = np.fft.fft(sig)
    om = 2 * np.pi * np.fft.fftfreq(n, d=grid_dt); nrm = np.pi ** -0.25; hv = (om > 0).astype(float)
    power = np.empty((len(scales), n))
    for i, s in enumerate(scales):
        psi = nrm * np.sqrt(2 * np.pi * s / grid_dt) * hv * np.exp(-0.5 * (s * om - w0_) ** 2)
        power[i] = np.abs(np.fft.ifft(sigf * psi)) ** 2
    return tg, power


def _scales(t, grid_dt):
    p_lo = max(DT_BINS[1], 2 * grid_dt); p_hi = DT_BINS[-1]
    periods = np.geomspace(p_lo, p_hi, N_SCALES)
    scales = periods * (W0 + math.sqrt(2 + W0 ** 2)) / (4 * math.pi)
    return periods, scales


def ch1_numpy_full(t, m):
    """Reference: full O(N^2), clip dt-underflow into edge, drop dt>=dt_max, mean-power."""
    global w0_; w0_ = W0
    N = len(t); n_dt = len(DT_BINS) - 1; n_dm = len(DM_BINS) - 1
    d = np.diff(t); med = np.median(d[d > 0]); grid_dt = max(med / 2, 1e-4)
    periods, scales = _scales(t, grid_dt)
    tg, power = _grid_and_cwt_np(t, m, grid_dt, periods, scales)
    gi = np.clip(((t - t[0]) / grid_dt).astype(int), 0, len(tg) - 1)
    logper = np.log(periods); dt_max = DT_BINS[-1]
    i, j = np.triu_indices(N, k=1)
    dt = t[j] - t[i]; dm = m[j] - m[i]
    keep = (dt > 0) & (dt < dt_max)
    i, j, dt, dm = i[keep], j[keep], dt[keep], dm[keep]
    sidx = np.clip(np.searchsorted(logper, np.log(np.clip(dt, periods[0], periods[-1]))), 0, N_SCALES - 1)
    w = 0.5 * (power[sidx, gi[i]] + power[sidx, gi[j]])
    dtb = np.clip(np.digitize(dt, DT_BINS) - 1, 0, n_dt - 1)          # clip underflow -> edge
    dmb = np.clip(np.digitize(dm, DM_BINS) - 1, 0, n_dm - 1)
    flat = dmb * n_dt + dtb
    wsum = np.bincount(flat, weights=w, minlength=n_dm * n_dt).reshape(n_dm, n_dt)
    cnt = np.bincount(flat, minlength=n_dm * n_dt).reshape(n_dm, n_dt)
    hist = wsum / (cnt + 1.0); s = hist.sum()
    if s > 0: hist /= s
    return hist.astype(np.float32)


def ch1_gpu_full(t_np, m_np, dev):
    N = len(t_np); n_dt = len(DT_BINS) - 1; n_dm = len(DM_BINS) - 1; n_bins = n_dm * n_dt
    d = np.diff(t_np); med = np.median(d[d > 0]); grid_dt = max(med / 2, 1e-4)
    periods, scales = _scales(t_np, grid_dt)
    tg = np.arange(t_np[0], t_np[-1] + grid_dt, grid_dt)
    mg = np.interp(tg, t_np, m_np)
    n = len(mg)
    # CWT (float64 for accuracy) -> power [n_scales, n] float32 on GPU
    mg_t = torch.as_tensor(mg, dtype=torch.float64, device=dev)
    sig = mg_t - mg_t.mean(); sigf = torch.fft.fft(sig)
    om = (2 * math.pi * torch.fft.fftfreq(n, d=grid_dt)).to(dev, torch.float64)
    nrm = math.pi ** -0.25; hv = (om > 0).to(torch.float64)
    sc = torch.as_tensor(scales, dtype=torch.float64, device=dev)
    psi = nrm * torch.sqrt(2 * math.pi * sc[:, None] / grid_dt) * hv[None, :] * torch.exp(-0.5 * (sc[:, None] * om[None, :] - W0) ** 2)
    power = (torch.fft.ifft(sigf[None, :] * psi, dim=1).abs() ** 2).to(torch.float32)   # [S, n]
    t = torch.as_tensor(t_np, dtype=torch.float32, device=dev)
    m = torch.as_tensor(m_np, dtype=torch.float32, device=dev)
    dt_edges = torch.as_tensor(DT_BINS, dtype=torch.float32, device=dev)
    dm_edges = torch.as_tensor(DM_BINS, dtype=torch.float32, device=dev)
    logper = torch.log(torch.as_tensor(periods, dtype=torch.float32, device=dev))
    gi = torch.clamp(((t - t[0]) / grid_dt).long(), 0, n - 1)
    dt_max = float(DT_BINS[-1]); p0 = float(periods[0]); p1 = float(periods[-1])
    wsum = torch.zeros(n_bins + 1, dtype=torch.float32, device=dev)
    cnt = torch.zeros(n_bins + 1, dtype=torch.float32, device=dev)
    for i0 in range(0, N - 1, _DMDT_CHUNK):
        i1 = min(i0 + _DMDT_CHUNK, N - 1); R = i1 - i0
        dtb = t[i0:].unsqueeze(0) - t[i0:i1].unsqueeze(1)     # [R, N-i0]
        dmb = m[i0:].unsqueeze(0) - m[i0:i1].unsqueeze(1)
        iloc = torch.arange(R, device=dev).unsqueeze(1); jloc = torch.arange(N - i0, device=dev).unsqueeze(0)
        valid = (jloc > iloc) & (dtb > 0) & (dtb < dt_max)
        sidx = torch.clamp(torch.searchsorted(logper, torch.log(dtb.clamp(p0, p1)).contiguous()), 0, N_SCALES - 1)
        gi_i = gi[i0:i1].unsqueeze(1).expand(R, N - i0)
        gi_j = gi[i0:].unsqueeze(0).expand(R, N - i0)
        w = 0.5 * (power[sidx, gi_i] + power[sidx, gi_j])
        dtbin = (torch.bucketize(dtb, dt_edges, right=True) - 1).clamp_(0, n_dt - 1)
        dmbin = (torch.bucketize(dmb, dm_edges, right=True) - 1).clamp_(0, n_dm - 1)
        flat = (dmbin * n_dt + dtbin)
        flat = torch.where(valid, flat, torch.full_like(flat, n_bins)).reshape(-1).long()
        wv = torch.where(valid, w, torch.zeros_like(w)).reshape(-1)
        wsum += torch.bincount(flat, weights=wv, minlength=n_bins + 1)
        cnt += torch.bincount(flat, minlength=n_bins + 1).float()
    wsum = wsum[:n_bins].view(n_dm, n_dt); cnt = cnt[:n_bins].view(n_dm, n_dt)
    hist = wsum / (cnt + 1.0); s = hist.sum()
    if s > 0: hist = hist / s
    return hist.cpu().numpy().astype(np.float32)

