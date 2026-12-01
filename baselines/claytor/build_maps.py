"""
Claytor et al. (2022) / Schochet et al. (2026) input image for every row of a 10-minute binned
store (../build_binned.py): the 'chunky Lomb-Scargle' power on a 128 x 128 (period x time)
grid, average-pooled to 64 x 64 and min-max scaled to uint8, exactly as cls_map.py (the GPU
port verified against pyasassn.LS_wavelet). Observations are the non-empty 10-minute bins
(time = bin centre, magnitude = bin mean, error = bin standard error). Period axis 0.007-27 d,
log-spaced (the task's label range).

  python build_maps_tess.py --store ../data/synth_binned.h5 --out maps/synth.npy
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import h5py
import numpy as np
import torch

from cls_map import N_F, N_T, OUT, cls_power, period_grid, time_grid

DT = 10.0 / 1440.0


def finish(p):
    p = np.nan_to_num(np.array(p, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    q = p.reshape(OUT, N_F // OUT, OUT, N_T // OUT).mean((1, 3))
    q = q - q.min()
    mx = q.max()
    q = q * (255.0 / mx) if mx > 0 else q
    return q.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=40000, help="B * L per GPU batch")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rows", default=None, help="optional .npy of row indices to build (others stay 0)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    ff = 1.0 / period_grid()
    with h5py.File(a.store, "r") as f:
        cnt = f["count"][:]
    nv = (cnt > 0).sum(1)
    N = len(nv)
    rows = np.load(a.rows) if a.rows else np.arange(N)
    order = rows[np.argsort(nv[rows], kind="stable")]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".partial.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(N, OUT, OUT))
    t0 = time.time()
    with h5py.File(a.store, "r") as f, Pool(a.workers) as pool:
        M, E = f["mag"], f["err"]
        pending, i, m = [], 0, len(order)
        while i < m:
            L = max(int(nv[order[min(i + 1, m) - 1]]), 3)
            B = max(1, a.budget // L)
            while B > 1 and int(nv[order[min(i + B, m) - 1]]) * B > a.budget:
                B = max(1, a.budget // int(nv[order[min(i + B, m) - 1]]))
            idx = np.sort(order[i:i + B])
            L = max(int(nv[idx].max()), 3)
            mag, err, c = M[idx], E[idx], cnt[idx]
            x = np.zeros((len(idx), L)); y = np.zeros((len(idx), L)); e = np.ones((len(idx), L))
            valid = np.zeros((len(idx), L), bool)
            for j in range(len(idx)):
                k = np.nonzero(c[j])[0]
                n = len(k)
                x[j, :n] = (k + 0.5) * DT; y[j, :n] = mag[j, k]; e[j, :n] = np.maximum(err[j, k], 1e-5)
                valid[j, :n] = True
            xt, yt, et = (torch.as_tensor(v, device=dev) for v in (x, y, e))
            vt = torch.as_tensor(valid, device=dev)
            with torch.no_grad():
                p = cls_power(xt, yt, et, vt, time_grid(xt, vt), ff).cpu().numpy()
            pending.append((idx, pool.map_async(finish, list(p), chunksize=4)))
            while pending and (pending[0][1].ready() or len(pending) > 8):
                r, res = pending.pop(0)
                out[r] = np.stack(res.get())
            i += len(idx)
            if (i // max(B, 1)) % 100 == 0:
                el = time.time() - t0
                print(f"{i:,}/{m:,} (L={L}, B={B})  {el:.0f}s  eta {el / max(i, 1) * (m - i):.0f}s", flush=True)
        for r, res in pending:
            out[r] = np.stack(res.get())
    out.flush(); del out
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {m:,} images in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
