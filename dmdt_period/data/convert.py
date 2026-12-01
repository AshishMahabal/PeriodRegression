"""
Convert the calibrated TESS product synth_v6.h5 (generator S5) into the source
layout the trial-51 pipeline reads (the layout of synth_tess_v2.h5):

    /<class>/SYN_nnnnnnn/{time float64, mag float32, magerr float32}
    /metadata/ground_truth/{global_id, sample_id, waveform, period, snr, template_id, ...}

synth_v6 stores only the painted magnitudes (flat `mag` + `offsets`); times and magerr
live in donors.h5, found through `donor_sample_row`. The painter (s5_resynth._one)
used t = time_offset[window] as float64, shifted to t[0] = 0, so that is exactly the
time written here.

global_id = synth_v6 row index (0..N-1, contiguous, as the cache requires). All 11
classes are kept, as in synth_tess_v2.h5; YSO is dropped at load time by
dataloader.exclude_classes. synth_v6's own template split is kept as
ground_truth/split_v6 for provenance only; the loader re-splits by template_id.

Verification (--verify, run after writing): for every curve, time length == n_points,
mag == the synth_v6 slice, times sorted; and for a sample, pdm.theta(t, m, P) recomputed
on the written curve reproduces the stored theta_synth (proves each curve sits on its
own donor's timestamps).

Run (repo root, the environment of requirements.txt):
    python datasets/synthetic/convert_synthv6.py
    python datasets/synthetic/convert_synthv6.py --verify
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

TESSGEN = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data") + "/generator")
SYNTH = TESSGEN / "final_pipeline/outputs/synth_v6.h5"
DONORS = TESSGEN / "final_pipeline/outputs/donors.h5"
OUT = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data") + "/synth_tess_v6.h5")


def _load(synth: Path, donors: Path):
    t0 = time.time()
    with h5py.File(synth, "r") as s:
        assert Path(s.attrs["donors_h5"]).resolve() == donors.resolve(), s.attrs["donors_h5"]
        meta = {k: s[k][:] for k in s.keys() if k != "mag"}
        mag = s["mag"][:]
        sattrs = dict(s.attrs)
    with h5py.File(donors, "r") as d:
        doff = d["offsets"][:]
        tic = d["tic_id"][:]
        toff = d["time_offset"][:]
        derr = d["magerr"][:]
    print(f"loaded synth + donors in {time.time()-t0:.0f}s", flush=True)
    return meta, mag, sattrs, doff, tic, toff, derr


def _windows(meta, doff):
    off = meta["offsets"]; npts = meta["n_points"]; dsr = meta["donor_sample_row"]
    a, b = doff[dsr], doff[dsr + 1]
    assert np.array_equal(np.diff(off), npts), "synth offsets disagree with n_points"
    assert np.array_equal(b - a, npts), "donor window length != n_points"
    return off, a, b


def convert(out: Path, synth: Path = SYNTH, donors: Path = DONORS) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; delete it first (refusing to overwrite).")
    meta, mag, sattrs, doff, tic, toff, derr = _load(synth, donors)
    off, a, b = _windows(meta, doff)
    n = len(meta["P"])
    cls = meta["cls"].astype(str)
    sids = np.array([f"SYN_{k:07d}" for k in range(n)])
    t0 = time.time()
    tmp = out.with_suffix(".h5.partial")
    with h5py.File(tmp, "w") as f:
        groups = {c: f.create_group(c) for c in sorted(set(cls))}
        for k in range(n):
            t = toff[a[k]:b[k]].astype(np.float64)
            t = t - t[0]                                  # == s5_resynth._one
            g = groups[cls[k]].create_group(sids[k])
            g.create_dataset("time", data=t, chunks=True, compression="lzf")
            g.create_dataset("mag", data=mag[off[k]:off[k + 1]], chunks=True, compression="lzf")
            g.create_dataset("magerr", data=derr[a[k]:b[k]], chunks=True, compression="lzf")
            g.attrs["global_id"] = k
            g.attrs["waveform"] = str(cls[k])
            g.attrs["period"] = float(meta["P"][k])
            g.attrs["template_id"] = int(meta["template_index"][k])
            if (k + 1) % 10000 == 0:
                el = time.time() - t0
                print(f"  {k+1:,}/{n:,}  {el/60:.1f} min  ETA {(n-k-1)*el/(k+1)/60:.1f} min",
                      flush=True)

        gt = f.create_group("metadata").create_group("ground_truth")
        S = h5py.string_dtype()
        gt.create_dataset("global_id", data=np.arange(n, dtype=np.int32))
        gt.create_dataset("local_id", data=np.zeros(n, np.int32))
        gt.create_dataset("sample_id", data=sids.astype(object), dtype=S)
        gt.create_dataset("waveform", data=cls.astype(object), dtype=S)
        gt.create_dataset("period", data=meta["P"].astype(np.float64))
        gt.create_dataset("snr", data=meta["snr"].astype(np.float32))
        gt.create_dataset("template_id", data=meta["template_index"].astype(np.int64))
        gt.create_dataset("amplitude", data=meta["amplitude"].astype(np.float32))
        gt.create_dataset("asym_param", data=meta["asym_s"].astype(np.float32))
        gt.create_dataset("baseline", data=meta["baseline"].astype(np.float32))
        gt.create_dataset("num_points", data=meta["n_points"].astype(np.int32))
        gt.create_dataset("partial", data=meta["is_partial"].astype(bool))
        gt.create_dataset("route", data=meta["route"].astype(str).astype(object), dtype=S)
        gt.create_dataset("theta_synth", data=meta["theta_synth"].astype(np.float32))
        gt.create_dataset("theta_snap", data=meta["theta_snap"].astype(np.float32))
        gt.create_dataset("recovered", data=meta["recovered"].astype(bool))
        gt.create_dataset("donor_tic", data=tic[meta["donor_sample_row"]].astype(np.int64))
        gt.create_dataset("donor_sample_row", data=meta["donor_sample_row"].astype(np.int64))
        gt.create_dataset("synth_v6_row", data=np.arange(n, dtype=np.int64))
        gt.create_dataset("split_v6", data=meta["split"].astype(str).astype(object), dtype=S)

        f.attrs["n_done"] = n
        f.attrs["total_samples"] = n
        f.attrs["time_dtype"] = "float64 (relative to t0)"
        f.attrs["recipe"] = ("synth_v6 (generator S5 resynthesis, calibrated) converted; "
                             "time = donors.time_offset[window] - first, as painted")
        f.attrs["source_synth"] = str(synth)
        f.attrs["source_donors"] = str(donors)
        for k_, v in sattrs.items():
            f.attrs[f"synth_v6_{k_}"] = v
    tmp.rename(out)
    print(f"wrote {out} in {(time.time()-t0)/60:.1f} min", flush=True)


def verify(out: Path, synth: Path = SYNTH, donors: Path = DONORS, n_theta: int = 300) -> None:
    sys.path.insert(0, str(TESSGEN))
    from dmdt_period.fold import pdm                                  # noqa: E402
    meta, mag, _, doff, _, toff, _ = _load(synth, donors)
    off, a, b = _windows(meta, doff)
    n = len(meta["P"]); cls = meta["cls"].astype(str)
    bad_len = bad_mag = bad_time = unsorted = nonfinite = 0
    with h5py.File(out, "r") as f:
        gt = f["metadata/ground_truth"]
        assert np.array_equal(gt["global_id"][:], np.arange(n))
        assert np.array_equal(gt["waveform"].asstr()[:], cls)
        assert np.array_equal(gt["period"][:], meta["P"])
        assert np.array_equal(gt["template_id"][:], meta["template_index"])
        sids = gt["sample_id"].asstr()[:]
        for k in range(n):
            g = f[cls[k]][sids[k]]
            t = g["time"][:]; m = g["mag"][:]
            ref_t = toff[a[k]:b[k]].astype(np.float64); ref_t = ref_t - ref_t[0]
            bad_len += int(len(t) != meta["n_points"][k] or len(m) != len(t))
            bad_mag += int(not np.array_equal(m, mag[off[k]:off[k + 1]]))
            bad_time += int(not np.array_equal(t, ref_t))
            unsorted += int(np.any(np.diff(t) < 0))
            nonfinite += int(not (np.isfinite(t).all() and np.isfinite(m).all()))
            if (k + 1) % 20000 == 0:
                print(f"  checked {k+1:,}/{n:,}", flush=True)
        print(f"curves {n:,}: bad_len {bad_len}  bad_mag {bad_mag}  bad_time {bad_time}  "
              f"unsorted_time {unsorted}  nonfinite {nonfinite}", flush=True)
        # theta_synth was measured by the painter on (t, float64 m, P); we have float32 m,
        # so agreement is to float32 rounding, and a wrong donor window would miss by O(1).
        rng = np.random.default_rng(0)
        rows = np.sort(rng.choice(n, n_theta, replace=False))
        rel = []
        for k in rows:
            g = f[cls[k]][sids[k]]
            th = float(pdm.theta(g["time"][:], g["mag"][:].astype(np.float64), float(meta["P"][k])))
            rel.append(abs(th - meta["theta_synth"][k]) / max(abs(meta["theta_synth"][k]), 1e-12))
        rel = np.asarray(rel)
        print(f"theta_synth recomputed on {n_theta} curves: max rel diff {rel.max():.2e}, "
              f"median {np.median(rel):.2e}", flush=True)
    ok = bad_len == bad_mag == bad_time == unsorted == nonfinite == 0 and rel.max() < 1e-4
    print("VERIFY", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--synth", type=Path, default=SYNTH,
                    help="S5 product to convert (default synth_v6.h5; e.g. outputs_v7/synth_v7.h5)")
    ap.add_argument("--donors", type=Path, default=DONORS)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    (verify(args.out, args.synth, args.donors) if args.verify
     else convert(args.out, args.synth, args.donors))
