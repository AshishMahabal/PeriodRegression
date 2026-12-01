#!/usr/bin/env python
"""
regen_ls_35d.py — rebuild ONLY the /ls_spectra (+ /harmonic_labels) of the 2-ch
wavmean cache at the SAME range as the dm-dt / wavelet: period [dt_min, dt_max] =
[0.007, 27] d  (was the ZTF-inherited [0.01, 120] d).

Why: TESS single-sector data has a ~27 d baseline, so an LS periodogram cannot
measure periods > ~27 d — the old 120 d ceiling put ~16% of the 512 frequency
bins on unmeasurable (window-function / red-noise) periods. We match LS EXACTLY
to the dm-dt lag axis and the wavelet scales, both of which are bounded by the
cached histogram grid [dt_min, dt_max] = [0.007, 27] d. (The HL-Gauss prediction
grid is set separately to [dt_min, 1.1*dt_max] = [0.007, 29.7] d — the 10% upper
margin gives the distributional target room to smooth above the longest ~27 d
periods; measurement representations get no such margin, they are physically
capped at the baseline.)

The histograms (dm-dt density ch0 + wavelet-mean ch1) are UNCHANGED — we
`shutil.copy` the cache so /histograms stays byte-identical, then overwrite only
/ls_spectra and /harmonic_labels (LS-peak → harmonic ratio) in place. LS uses the
exact same GLS code as the original precompute (gpu_ops.compute_ls_spectrum on
raw float64-time magnitudes).

Run (repo root, the environment of requirements.txt):
  CUDA_VISIBLE_DEVICES=1 python \
    datasets/synthetic/regen_ls_35d.py
Resumable: re-run to continue from the last flushed index.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from dmdt_period.data.gpu_ops import compute_ls_spectrum
from dmdt_period.data.make_dataloader import harmonic_label

_OUT = __import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data")
# Defaults = the 165k synthetic training cache. Override via CLI for the 69k
# real-eval cache (--src .../tess_combined.h5 --old-cache <69k> --new-cache <69k_ls27>
# --lc-group lightcurves). Both caches MUST use the identical LS grid so the model
# sees consistent LS input at train and eval time.
SRC_H5    = f"{_OUT}/synth_tess_v2.h5"
OLD_CACHE = f"{_OUT}/cache_model8_v3_wavmean.h5"
NEW_CACHE = f"{_OUT}/cache_model8_v3_wavmean_ls27.h5"

PERIOD_MIN = 0.007     # = dmdt dt_min (shortest dm-dt lag bin, ~10 min; actual cadence ~2 min)
PERIOD_MAX = 27.0      # = dmdt dt_max (single-sector baseline; matches wavelet)
N_FREQ     = 512
FLUSH_EVERY = 2000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_H5)
    ap.add_argument("--old-cache", default=OLD_CACHE)
    ap.add_argument("--new-cache", default=NEW_CACHE)
    ap.add_argument("--lc-group", default=None,
                    help="HDF5 group holding LCs as [group][sample_id] (e.g. 'lightcurves' "
                         "for tess_combined.h5). Default: LCs at [waveform][sample_id].")
    args = ap.parse_args()
    src_h5, old_cache, new_cache = args.src, args.old_cache, args.new_cache
    lc_group = args.lc_group

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    freqs = np.geomspace(1.0 / PERIOD_MAX, 1.0 / PERIOD_MIN, N_FREQ)   # ascending freq
    freqs_gpu = torch.as_tensor(freqs, dtype=torch.float64, device=dev)
    print(f"[regen_ls] device={dev}  LS grid: period[{PERIOD_MIN},{PERIOD_MAX}] d, "
          f"n_freq={N_FREQ}  (freq {freqs[0]:.4f}..{freqs[-1]:.2f} cyc/d)")

    # gid → (waveform, sample_id, true_period) from the source ground truth
    with h5py.File(src_h5, "r") as f:
        gt = f["metadata"]["ground_truth"]
        gids = gt["global_id"][:]
        wavs = gt["waveform"].asstr()[:]
        pers = gt["period"][:]
        sids = gt["sample_id"].asstr()[:] if "sample_id" in gt else \
               np.array([f"SYN_{int(g):06d}" for g in gids])
    order = {int(g): i for i, g in enumerate(gids)}   # global_id → gt row

    if not Path(new_cache).exists():
        print(f"[regen_ls] copying {Path(old_cache).name} → {Path(new_cache).name} "
              f"(histograms preserved byte-identical) …")
        shutil.copy2(old_cache, new_cache)

    with h5py.File(new_cache, "r+") as cf:
        n = cf["ls_spectra"].shape[0]
        assert cf["ls_spectra"].shape[1] == N_FREQ, "n_freq mismatch — grid size changed"
        cache_gids = cf["global_ids"][:]
        start = int(cf.attrs.get("ls_regen_done", 0))
        print(f"[regen_ls] N={n:,}  resuming from {start:,}")

        dset_ls = cf["ls_spectra"]; dset_harm = cf["harmonic_labels"]
        t0 = time.perf_counter()
        with h5py.File(src_h5, "r") as src:
            for idx in range(start, n):
                gid = int(cache_gids[idx])            # cache row idx → global_id
                row = order[gid]
                w, sid, tp = wavs[row], sids[row], float(pers[row])
                grp = src[lc_group][sid] if lc_group else src[w][sid]
                t = np.asarray(grp["time"][:], dtype=np.float64)
                m = np.asarray(grp["mag"][:],  dtype=np.float32)
                if len(t) >= 3:
                    t_gpu = torch.as_tensor(t, dtype=torch.float64, device=dev)
                    m_gpu = torch.as_tensor(m, dtype=torch.float32, device=dev)
                    ls = compute_ls_spectrum(t_gpu, m_gpu, freqs_gpu)
                    power = ls.cpu().numpy().astype(np.float32)
                    peak_period = float(1.0 / freqs[int(np.argmax(power))])
                else:
                    power = np.zeros(N_FREQ, dtype=np.float32)
                    peak_period = np.nan
                dset_ls[idx] = power
                dset_harm[idx] = np.int8(harmonic_label(tp, peak_period))
                if (idx + 1) % FLUSH_EVERY == 0:
                    cf.attrs["ls_regen_done"] = idx + 1
                    cf.flush()
                    rate = (idx + 1 - start) / (time.perf_counter() - t0)
                    eta = (n - idx - 1) / max(rate, 1e-9)
                    print(f"  {idx+1:,}/{n:,}  {rate:.0f} LC/s  ETA {eta/60:.1f} min", flush=True)

        cf.attrs["ls_regen_done"] = n
        cf.attrs["ls_period_min"] = PERIOD_MIN
        cf.attrs["ls_period_max"] = PERIOD_MAX
        cf.attrs["ls_n_freq"] = N_FREQ
        cf.flush()
    print(f"[regen_ls] DONE → {new_cache}  ({time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
