"""Clean per-stage timing of the dm-dt image (both channels) on real TESS light curves, idle GPU.

Stages per curve: CPU prep (robust normalisation, uniform-grid interpolation, scale grid);
GPU CWT power bank; ch1 pair pass; ch0 pair pass; normalisation. The 512-frequency LS spectrum
(not used by the network) is timed separately for comparison with the cache-build log (25 ms/lc,
which included it plus HDF5 I/O).

  CUDA_VISIBLE_DEVICES=0 python bench_dmdt_timing.py [n]
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))   # release root
from dmdt_period import paths  # noqa: E402
import sys, time
import h5py, numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from dmdt_period.data import features as SF
from dmdt_period.data import ch1_fused as CF

REAL = str(paths.artifact("real_bank"))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
dev = torch.device("cuda")
cfg = SF.load_cfg(); fams = SF.fused_families(cfg)
freqs = torch.as_tensor(cfg.ls.frequencies, dtype=torch.float64, device=dev)
dt_e, dm_e = fams[0][1], fams[0][2]
with h5py.File(REAL, "r") as f:
    sid = f["metadata/ground_truth/sample_id"].asstr()[:]
    pick = np.random.default_rng(0).choice(len(sid), n + 20, replace=False)
    lcs = []
    for k in pick:
        g = f["lightcurves"][sid[k]]
        t = g["time"][:].astype(np.float64); m = g["mag"][:]
        ok = np.isfinite(t) & np.isfinite(m); t, m = t[ok], m[ok]
        lcs.append((t - t.min(), m))
sync = torch.cuda.synchronize
T = {k: [] for k in ("prep", "cwt", "pair1", "pair0", "norm", "ls")}
N = []
for i, (t, m) in enumerate(lcs):
    a = time.perf_counter(); p = SF.prep_fused(t, m, fams); b = time.perf_counter()
    sync(); c = time.perf_counter()
    sh = CF._cwt_power(p, dev); sync(); d = time.perf_counter()
    wsum, cnt = CF._run_pair(sh, dt_e, dm_e, dev); sync(); e = time.perf_counter()
    m_ref = SF.robust_normalize(torch.as_tensor(p["m32"], dtype=torch.float32, device=dev))
    _, cnt0 = CF._run_pair(dict(sh, m=m_ref.contiguous()), dt_e, dm_e, dev); sync(); f_ = time.perf_counter()
    ch1 = CF._norm_hist(wsum, cnt); ch0 = SF.density_normalize(cnt0); h = torch.stack([ch0, ch1]).cpu(); sync(); g_ = time.perf_counter()
    SF._ls_harm(t, m.astype(np.float32), 1.0, freqs, dev, cfg.ls.n_freq); sync(); h_ = time.perf_counter()
    if i < 20:
        continue
    N.append(len(t))
    for k, v in zip(T, (b - a, d - c, e - d, f_ - e, g_ - f_, h_ - g_)):
        T[k].append(1000 * v)
med = {k: float(np.median(v)) for k, v in T.items()}; mean = {k: float(np.mean(v)) for k, v in T.items()}
gpu_both = np.array(T["cwt"]) + np.array(T["pair1"]) + np.array(T["pair0"]) + np.array(T["norm"])
both_all = gpu_both + np.array(T["prep"])
dens_gpu = np.array(T["pair0"]) + np.array(T["norm"]) / 2
print(f"{torch.cuda.get_device_name(0)}; {n} real curves; median N = {int(np.median(N))} points")
for k in T:
    print(f"  {k:6s} median {med[k]:7.2f} ms   mean {mean[k]:7.2f} ms")
print(f"both channels, GPU only      : median {np.median(gpu_both):.2f} ms, mean {gpu_both.mean():.2f} ms")
print(f"both channels, incl. CPU prep : median {np.median(both_all):.2f} ms, mean {both_all.mean():.2f} ms")
one = np.array(T["cwt"]) + np.array(T["pair1"]) + np.array(T["norm"]) + np.array(T["prep"])
print(f"both channels, ONE pair pass (H0 from the same counts), incl. prep: median {np.median(one):.2f} ms, mean {one.mean():.2f} ms, p90 {np.percentile(one,90):.2f} ms")
print(f"density only (one pair pass)  : median {np.median(dens_gpu):.2f} ms, mean {dens_gpu.mean():.2f} ms")
print(f"512-freq LS (not a network input): median {med['ls']:.2f} ms")
