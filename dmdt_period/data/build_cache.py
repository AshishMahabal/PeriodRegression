"""
Build the trial-51 training cache for synth_tess_v6.h5 (the converted synth_v6 product).

Same layout, grids and dtypes as cache_model8_v3_wavmean_ls27.h5 (the cache the reported
model trained on). Per-curve features: synthv6_features.features_fused (ch1_fused Triton
kernel, ch0+ch1 in one pair pass; LS/harmonic by the reference code). Agreement with the
reference build is measured by `python synthv6_features.py` (LS/harm bit-exact, ch0/ch1
to one float16 ulp).

Driver as the bench_2gpu: one process per GPU; reader threads (own h5 handle each,
CPU prep off the GPU thread) feed a bounded queue drained by consumer threads, each on
its own CUDA stream.

  build     : --part/--nparts split the SHARD list in contiguous blocks; shards saved as
              .npz (resumable: existing shards are skipped)
  assemble  : shards -> one cache h5 (/histograms /ls_spectra /harmonic_labels /global_ids)
  check     : scan every row for non-finite / empty histograms and spectra; recompute a
              random sample and diff against the cache

Run (repo root, the environment of requirements.txt):
  CUDA_VISIBLE_DEVICES=0 python .../build_cache_synthv6.py build --part 0 --nparts 2 &
  CUDA_VISIBLE_DEVICES=1 python .../build_cache_synthv6.py build --part 1 --nparts 2 &
  python .../build_cache_synthv6.py assemble
  CUDA_VISIBLE_DEVICES=0 python .../build_cache_synthv6.py check
"""
from __future__ import annotations

import argparse
import glob
import os
import queue
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # release root
from dmdt_period.data.features import (  # noqa: E402
    features_fused, fused_families, load_cfg, prep_fused,
)

OUTDIR = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data"))
# Overridable so a regenerated product (e.g. synth_tess_v7.h5) gets its own cache
# and shard directory without touching the v6 artifacts.
SRC = Path(os.environ.get("SYNTH_CACHE_SRC", OUTDIR / "synth_tess_v6.h5"))
CACHE = Path(os.environ.get("SYNTH_CACHE_OUT", OUTDIR / "cache_model8_v3_wavmean_ls27_synthv6.h5"))
REF_CACHE = OUTDIR / "cache_model8_v3_wavmean_ls27.h5"
SHARDS = Path(os.environ.get("SYNTH_CACHE_SHARDS", OUTDIR / "synthv6_cache_shards"))
SHARD = 5000


def _index(src: Path):
    with h5py.File(src, "r") as f:
        gt = f["metadata/ground_truth"]
        gids = gt["global_id"][:].astype(np.int64)
        assert np.array_equal(gids, np.arange(len(gids))), "global_id must be 0..N-1 in row order"
        return (gt["sample_id"].asstr()[:], gt["waveform"].asstr()[:],
                gt["period"][:].astype(np.float64))


def build(part: int, nparts: int, readers: int, streams: int) -> None:
    cfg = load_cfg(); fams = fused_families(cfg)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    freqs = torch.as_tensor(cfg.ls.frequencies, dtype=torch.float64, device=dev)
    sids, wavs, pers = _index(SRC)
    n = len(sids)
    starts = list(range(0, n, SHARD))
    mine = starts[part * len(starts) // nparts:(part + 1) * len(starts) // nparts]
    SHARDS.mkdir(parents=True, exist_ok=True)
    H, W = cfg.dmdt.image_shape
    compiled = False
    t_glob = time.time(); n_done = 0

    for s0 in mine:
        s1 = min(s0 + SHARD, n)
        path = SHARDS / f"shard_{s0:07d}_{s1:07d}.npz"
        if path.exists():
            print(f"[part {part}] skip existing {path.name}", flush=True)
            continue
        R = s1 - s0
        hist = np.zeros((R, 2, H, W), np.float16)
        ls = np.zeros((R, cfg.ls.n_freq), np.float32)
        harm = np.zeros(R, np.int8)
        filled = np.zeros(R, bool)
        errors: list = []

        work: queue.Queue = queue.Queue()
        for g in range(s0, s1):
            work.put(g)
        for _ in range(readers):
            work.put(None)
        ready: queue.Queue = queue.Queue(maxsize=readers * 4)
        alive = [readers]; lock = threading.Lock()

        def reader():
            try:
                with h5py.File(SRC, "r") as src:
                    while True:
                        g = work.get()
                        if g is None:
                            break
                        grp = src[wavs[g]][sids[g]]
                        ready.put((g, prep_fused(grp["time"][:], grp["mag"][:], fams)))
            except Exception as e:                      # surface, never hang
                errors.append(e)
            finally:
                with lock:
                    alive[0] -= 1
                    if alive[0] == 0:
                        for _ in range(streams):
                            ready.put(None)

        def process(item):
            g, p = item
            k = g - s0
            hist[k], ls[k], harm[k] = features_fused(p, pers[g], cfg, fams, freqs, dev)
            filled[k] = True

        def consumer():
            stream = torch.cuda.Stream(device=dev)
            try:
                with torch.cuda.stream(stream):
                    while True:
                        item = ready.get()
                        if item is None:
                            break
                        process(item)
            except Exception as e:
                errors.append(e)
                while ready.get() is not None:          # drain so readers never block
                    pass

        t0 = time.time()
        rs = [threading.Thread(target=reader, daemon=True) for _ in range(readers)]
        for th in rs:
            th.start()
        if not compiled:                                # Triton compile once, single-threaded
            process(ready.get()); torch.cuda.synchronize(); compiled = True
        cs = [threading.Thread(target=consumer) for _ in range(streams)]
        for th in cs:
            th.start()
        for th in cs + rs:
            th.join()
        torch.cuda.synchronize()
        if errors:
            raise RuntimeError(f"shard {s0}:{s1} failed") from errors[0]
        assert filled.all(), f"shard {s0}:{s1}: {int((~filled).sum())} curves not filled"

        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, hist=hist, ls=ls, harm=harm, s0=s0, s1=s1)
        os.replace(tmp, path)
        n_done += R
        el = time.time() - t_glob
        left = sum(min(s + SHARD, n) - s for s in mine if s > s0)
        print(f"[part {part}] saved {path.name}  {1000*(time.time()-t0)/R:.1f} ms/lc  "
              f"ETA {left*el/n_done/60:.1f} min", flush=True)
    print(f"[part {part}] DONE in {(time.time()-t_glob)/60:.1f} min", flush=True)


def assemble() -> None:
    cfg = load_cfg()
    sids, _, _ = _index(SRC)
    n = len(sids)
    H, W = cfg.dmdt.image_shape
    if CACHE.exists():
        raise SystemExit(f"{CACHE} exists; delete it first (refusing to overwrite).")
    files = sorted(glob.glob(str(SHARDS / "shard_*.npz")))
    covered = np.zeros(n, bool)
    tmp = CACHE.with_suffix(".h5.partial")
    with h5py.File(tmp, "w") as c, h5py.File(REF_CACHE, "r") as ref:
        dh = c.create_dataset("histograms", shape=(n, 2, H, W), dtype=np.float16,
                              chunks=(1, 2, H, W), compression="lzf")
        dl = c.create_dataset("ls_spectra", shape=(n, cfg.ls.n_freq), dtype=np.float32,
                              chunks=(min(2579, n), 8), compression="lzf")
        dm = c.create_dataset("harmonic_labels", shape=(n,), dtype=np.int8,
                              chunks=(min(10313, n),), compression="lzf")
        for p in files:
            z = np.load(p)
            s0, s1 = int(z["s0"]), int(z["s1"])
            assert z["hist"].shape == (s1 - s0, 2, H, W) and not covered[s0:s1].any(), p
            dh[s0:s1] = z["hist"]; dl[s0:s1] = z["ls"]; dm[s0:s1] = z["harm"]
            covered[s0:s1] = True
            print(f"assembled {Path(p).name}", flush=True)
        assert covered.all(), f"{int((~covered).sum())} curves missing: build incomplete"
        c.create_dataset("global_ids", data=np.arange(n, dtype=np.int64),
                         chunks=(min(2579, n),), compression="lzf")
        for k, v in ref.attrs.items():          # same grid/provenance keys as the reference
            c.attrs[k] = v
        c.attrs["n_done"] = n
        c.attrs["n_samples"] = n
        c.attrs["ls_regen_done"] = n
        c.attrs["source_h5"] = SRC.name
        c.attrs["ch1_variant"] = ("wavelet_weighted_meanpow_fullLC_v3 (count-debiased, no "
                                  "subsample) via ch1_fused, float64 accumulation")
        c.attrs["note"] = ("ch0+ch1 one pair pass (ch1_fused), LS+harmonic by gpu_ops GLS "
                           "(synthv6_features.features_fused); reference recipe to one float16 ulp")
    tmp.rename(CACHE)
    print(f"wrote {CACHE}", flush=True)


def check(n_sample: int = 64) -> None:
    cfg = load_cfg(); fams = fused_families(cfg)
    dev = torch.device("cuda:0")
    freqs = torch.as_tensor(cfg.ls.frequencies, dtype=torch.float64, device=dev)
    sids, wavs, pers = _index(SRC)
    n = len(sids)
    with h5py.File(CACHE, "r") as c:
        assert c["histograms"].shape == (n, 2, 64, 128) and c["ls_spectra"].shape == (n, 512)
        assert c["histograms"].dtype == np.float16 and c["ls_spectra"].dtype == np.float32
        assert np.array_equal(c["global_ids"][:], np.arange(n))
        bad = empty = ls_bad = 0
        for s in range(0, n, 5000):
            h = c["histograms"][s:s + 5000].astype(np.float32)
            l = c["ls_spectra"][s:s + 5000]
            bad += int((~np.isfinite(h)).any(axis=(1, 2, 3)).sum())
            sums = h.sum(axis=(2, 3))
            empty += int(((sums[:, 0] < 0.9) | (sums[:, 1] < 0.9)).sum())
            ls_bad += int(((~np.isfinite(l)).any(1) | (l.max(1) <= 0)).sum())
        harm = c["harmonic_labels"][:]
        print(f"scan {n:,}: nonfinite hist {bad}  channel-sum<0.9 {empty}  bad LS {ls_bad}  "
              f"harmonic counts {np.bincount(harm, minlength=6).tolist()}", flush=True)
        rows = np.sort(np.random.default_rng(1).choice(n, n_sample, replace=False))
        ex0 = exl = exh = 0; d1 = 0.0
        with h5py.File(SRC, "r") as src:
            for g in rows:
                grp = src[wavs[g]][sids[g]]
                h, l, hm = features_fused(prep_fused(grp["time"][:], grp["mag"][:], fams),
                                          pers[g], cfg, fams, freqs, dev)
                ex0 += int(np.array_equal(h[0], c["histograms"][g, 0]))   # integer counts
                exl += int(np.array_equal(l, c["ls_spectra"][g]))
                exh += int(hm == c["harmonic_labels"][g])
                d1 = max(d1, float(np.abs(h[1].astype(np.float32)
                                          - c["histograms"][g, 1].astype(np.float32)).max()))
        print(f"recompute {n_sample}: ch0 exact {ex0}  ls exact {exl}  harm exact {exh}  "
              f"ch1 max|d| {d1:.2e}", flush=True)
    ok = (bad == empty == ls_bad == 0 and ex0 == exl == exh == n_sample and d1 < 1e-5)
    print("CHECK", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "assemble", "check"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--readers", type=int, default=6)
    ap.add_argument("--streams", type=int, default=3)
    a = ap.parse_args()
    {"build": lambda: build(a.part, a.nparts, a.readers, a.streams),
     "assemble": assemble, "check": check}[a.mode]()
