"""Fused Triton kernel for ch1 wavelet-weighted mean-power dm-dt.
Replicates build_ch1_full_gpu.ch1_gpu_full's pair loop exactly (same binning
semantics) but computes every pair in-register and atomic-adds into wsum/cnt,
eliminating the ~10 materialized 37M-element intermediates."""
import math
import numpy as np, torch
import triton, triton.language as tl


@triton.jit
def _bsearch_right(ptr, n, x):
    # count of edges <= x  == torch.searchsorted(edges, x, side='right')
    lo = tl.zeros_like(x).to(tl.int32)
    hi = tl.full(x.shape, n, tl.int32)
    for _ in range(0, 16):
        mid = (lo + hi) // 2
        go = mid < hi
        e = tl.load(ptr + tl.where(go, mid, 0), mask=go, other=0.0)
        le = e <= x
        lo = tl.where(go & le, mid + 1, lo)
        hi = tl.where(go & (~le), mid, hi)
    return lo


@triton.jit
def _bsearch_left(ptr, n, x):
    # count of edges < x  == torch.searchsorted(edges, x, side='left')
    lo = tl.zeros_like(x).to(tl.int32)
    hi = tl.full(x.shape, n, tl.int32)
    for _ in range(0, 16):
        mid = (lo + hi) // 2
        go = mid < hi
        e = tl.load(ptr + tl.where(go, mid, 0), mask=go, other=0.0)
        lt = e < x
        lo = tl.where(go & lt, mid + 1, lo)
        hi = tl.where(go & (~lt), mid, hi)
    return lo


@triton.jit
def _pair_kernel(
    t_ptr, m_ptr, gi_ptr, power_ptr,
    dt_edges_ptr, dm_edges_ptr, periods_ptr,
    wsum_ptr, cnt_ptr,
    dt2_edges_ptr, dm2_edges_ptr, wsum2_ptr, cnt2_ptr,
    N, n_grid, n_dt, n_dm, n_scales, n_dt2, n_dm2,
    dt_max, p0, p1, dt2_lo, dt2_w,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr, HAS_G2: tl.constexpr,
    SHARE_DM: tl.constexpr, LIN_DT2: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i0 = pid_i * BLOCK_I
    j0 = pid_j * BLOCK_J
    # skip tiles fully in the lower triangle (all j <= i)
    if j0 + BLOCK_J - 1 <= i0:
        return
    offs_i = i0 + tl.arange(0, BLOCK_I)
    offs_j = j0 + tl.arange(0, BLOCK_J)
    mi = offs_i < N
    mj = offs_j < N
    ti = tl.load(t_ptr + tl.where(mi, offs_i, 0), mask=mi, other=0.0)
    mmi = tl.load(m_ptr + tl.where(mi, offs_i, 0), mask=mi, other=0.0)
    gii = tl.load(gi_ptr + tl.where(mi, offs_i, 0), mask=mi, other=0)
    tj = tl.load(t_ptr + tl.where(mj, offs_j, 0), mask=mj, other=0.0)
    mmj = tl.load(m_ptr + tl.where(mj, offs_j, 0), mask=mj, other=0.0)
    gij = tl.load(gi_ptr + tl.where(mj, offs_j, 0), mask=mj, other=0)

    # (BLOCK_I, BLOCK_J) pairwise
    dt = tj[None, :] - ti[:, None]
    dm = mmj[None, :] - mmi[:, None]
    valid = (offs_j[None, :] > offs_i[:, None]) & mi[:, None] & mj[None, :] \
            & (dt > 0.0) & (dt < dt_max)

    # scale index: reference does searchsorted(log(periods), log(clip(dt,p0,p1)),'left').
    # log is strictly monotonic, so this == searchsorted(periods, clip(dt,p0,p1),'left')
    # exactly (in real arithmetic) — computing it WITHOUT the log avoids tl.log's
    # approximation error, which was the sole source of wsum divergence.
    dtc = tl.minimum(tl.maximum(dt, p0), p1)
    sidx = _bsearch_left(periods_ptr, n_scales, dtc)
    sidx = tl.minimum(tl.maximum(sidx, 0), n_scales - 1)

    # dt/dm bins: searchsorted(edges,'right')-1, clamp  (== bucketize right=True -1)
    dtbin = _bsearch_right(dt_edges_ptr, n_dt + 1, dt) - 1
    dtbin = tl.minimum(tl.maximum(dtbin, 0), n_dt - 1)
    dmbin = _bsearch_right(dm_edges_ptr, n_dm + 1, dm) - 1
    dmbin = tl.minimum(tl.maximum(dmbin, 0), n_dm - 1)

    # w = 0.5*(power[sidx, gi_i] + power[sidx, gi_j])
    idx_i = sidx * n_grid + gii[:, None]
    idx_j = sidx * n_grid + gij[None, :]
    pi = tl.load(power_ptr + idx_i, mask=valid, other=0.0)
    pj = tl.load(power_ptr + idx_j, mask=valid, other=0.0)
    # accumulate the weight in float64: a single dm-dt bin can collect >10^5 pairs
    # with weights ~10^4, so the running sum reaches ~10^10 — well past float32's
    # 24-bit mantissa. float64 atomics keep the mean-power exact.
    w = 0.5 * (pi.to(tl.float64) + pj.to(tl.float64))

    flat = dmbin * n_dt + dtbin
    flat = tl.where(valid, flat, 0)
    tl.atomic_add(wsum_ptr + flat, tl.where(valid, w, 0.0), mask=valid)
    tl.atomic_add(cnt_ptr + flat, tl.where(valid, 1.0, 0.0).to(tl.float64), mask=valid)

    # optional 2nd output grid (e.g. a LINEAR-dt dm-dt) — scattered from the SAME
    # pair loop: dt/dm/w/valid are already computed, so a linear grid that cannot
    # pool from the log grid still costs only a second bin+atomic, not a 2nd O(N^2)
    # pass. Same range/semantics; only the edge arrays differ.
    if HAS_G2:
        if LIN_DT2:
            # uniform edges -> bin is O(1) arithmetic (matches bucketize right=True -1
            # exactly for interior values): floor((dt-lo)/w), clamped.
            dtb2 = tl.floor((dt - dt2_lo) / dt2_w).to(tl.int32)
        else:
            dtb2 = _bsearch_right(dt2_edges_ptr, n_dt2 + 1, dt) - 1
        dtb2 = tl.minimum(tl.maximum(dtb2, 0), n_dt2 - 1)
        if SHARE_DM:
            dmb2 = dmbin        # identical dm axis -> reuse grid-1's dm bin (n_dm2==n_dm)
        else:
            dmb2 = _bsearch_right(dm2_edges_ptr, n_dm2 + 1, dm) - 1
            dmb2 = tl.minimum(tl.maximum(dmb2, 0), n_dm2 - 1)
        flat2 = dmb2 * n_dt2 + dtb2
        flat2 = tl.where(valid, flat2, 0)
        tl.atomic_add(wsum2_ptr + flat2, tl.where(valid, w, 0.0), mask=valid)
        tl.atomic_add(cnt2_ptr + flat2, tl.where(valid, 1.0, 0.0).to(tl.float64), mask=valid)


def ch1_prep(t_np, m_np, W0, N_SCALES, DT_BINS, DM_BINS, _scales_fn):
    """CPU-only stage: irregular->uniform grid interp + scale grid. Cheap but pure
    Python/NumPy, so it runs in the reader/prefetch threads — never on the GPU
    consumer thread — to keep the GPU fed. Returns a dict consumed by ch1_gpu()."""
    d = np.diff(t_np); med = np.median(d[d > 0]); grid_dt = max(med / 2, 1e-4)
    periods, scales = _scales_fn(t_np, grid_dt)
    tg = np.arange(t_np[0], t_np[-1] + grid_dt, grid_dt)
    mg = np.interp(tg, t_np, m_np)
    return dict(t_np=t_np, m_np=m_np, mg=mg, grid_dt=grid_dt,
                periods=periods, scales=scales, nn=len(mg),
                W0=W0, N_SCALES=N_SCALES, DT_BINS=DT_BINS, DM_BINS=DM_BINS)


def _cwt_power(prep, dev):
    """Shared front half: CWT power bank (FFT) + t/m/grid-index/period tensors.
    These depend only on the light curve and the 64-scale wavelet grid — NOT on the
    dm-dt output edges — so multiple output grids (log + linear, many sizes) reuse
    ONE CWT and the pair kernel is the only per-grid work."""
    t_np = prep["t_np"]; m_np = prep["m_np"]; mg = prep["mg"]
    grid_dt = prep["grid_dt"]; periods = prep["periods"]; scales = prep["scales"]
    nn = prep["nn"]; W0 = prep["W0"]; N_SCALES = prep["N_SCALES"]
    N = len(t_np)

    mg_t = torch.as_tensor(mg, dtype=torch.float64, device=dev)
    sig = mg_t - mg_t.mean(); sigf = torch.fft.fft(sig)
    om = (2 * math.pi * torch.fft.fftfreq(nn, d=grid_dt)).to(dev, torch.float64)
    nrm = math.pi ** -0.25; hv = (om > 0).to(torch.float64)
    sc = torch.as_tensor(scales, dtype=torch.float64, device=dev)
    psi = nrm * torch.sqrt(2 * math.pi * sc[:, None] / grid_dt) * hv[None, :] \
        * torch.exp(-0.5 * (sc[:, None] * om[None, :] - W0) ** 2)
    power = (torch.fft.ifft(sigf[None, :] * psi, dim=1).abs() ** 2).to(torch.float32).contiguous()
    t = torch.as_tensor(t_np, dtype=torch.float32, device=dev)
    m = torch.as_tensor(m_np, dtype=torch.float32, device=dev)
    periods_t = torch.as_tensor(periods, dtype=torch.float32, device=dev).contiguous()
    gi = torch.clamp(((t - t[0]) / grid_dt).long(), 0, nn - 1).to(torch.int32).contiguous()
    return dict(power=power.reshape(-1), t=t, m=m, gi=gi, periods_t=periods_t,
                N=N, nn=nn, N_SCALES=N_SCALES,
                p0=float(periods[0]), p1=float(periods[-1]))


def _run_pair(sh, dt_edges, dm_edges, dev, BLOCK_I=32, BLOCK_J=128,
              dt2_edges=None, dm2_edges=None, lin_dt2=False):
    """One pair-kernel launch over the shared CWT `sh`. Returns raw (wsum, cnt)
    float64 [n_dm, n_dt] for the primary grid. If dt2_edges/dm2_edges are given, a
    SECOND grid (e.g. linear-dt) is scattered from the same pair loop and returned
    too: ((wsum1,cnt1),(wsum2,cnt2)). Both grids share range/pairs/weights.

    Fast paths for the 2nd grid: if its dm axis equals grid-1's (identical linspace,
    same n_dm) the dm bin is reused (no 2nd dm bsearch); if `lin_dt2` its uniform dt
    bin is computed by arithmetic (no dt bsearch). Both are exact for interior values.
    """
    n_dt = len(dt_edges) - 1; n_dm = len(dm_edges) - 1
    dt_e = torch.as_tensor(dt_edges, dtype=torch.float32, device=dev).contiguous()
    dm_e = torch.as_tensor(dm_edges, dtype=torch.float32, device=dev).contiguous()
    dt_max = float(dt_edges[-1])
    wsum = torch.zeros(n_dm * n_dt, dtype=torch.float64, device=dev)
    cnt = torch.zeros(n_dm * n_dt, dtype=torch.float64, device=dev)

    has_g2 = dt2_edges is not None
    share_dm = False; dt2_lo = 0.0; dt2_w = 1.0
    if has_g2:
        n_dt2 = len(dt2_edges) - 1; n_dm2 = len(dm2_edges) - 1
        dt2_e = torch.as_tensor(dt2_edges, dtype=torch.float32, device=dev).contiguous()
        dm2_e = torch.as_tensor(dm2_edges, dtype=torch.float32, device=dev).contiguous()
        wsum2 = torch.zeros(n_dm2 * n_dt2, dtype=torch.float64, device=dev)
        cnt2 = torch.zeros(n_dm2 * n_dt2, dtype=torch.float64, device=dev)
        share_dm = (n_dm2 == n_dm and np.array_equal(np.asarray(dm_edges, np.float32),
                                                     np.asarray(dm2_edges, np.float32)))
        dt2_lo = float(dt2_edges[0]); dt2_w = (float(dt2_edges[-1]) - dt2_lo) / n_dt2
    else:                                        # dummies (compiled out by HAS_G2)
        n_dt2 = n_dm2 = 1; dt2_e = dm2_e = dt_e; wsum2 = cnt2 = wsum

    grid = (triton.cdiv(sh["N"], BLOCK_I), triton.cdiv(sh["N"], BLOCK_J))
    _pair_kernel[grid](
        sh["t"], sh["m"], sh["gi"], sh["power"], dt_e, dm_e, sh["periods_t"],
        wsum, cnt, dt2_e, dm2_e, wsum2, cnt2,
        sh["N"], sh["nn"], n_dt, n_dm, sh["N_SCALES"], n_dt2, n_dm2,
        dt_max, sh["p0"], sh["p1"], dt2_lo, dt2_w,
        BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J, HAS_G2=has_g2,
        SHARE_DM=share_dm, LIN_DT2=(has_g2 and lin_dt2),
    )
    g1 = (wsum.view(n_dm, n_dt), cnt.view(n_dm, n_dt))
    if has_g2:
        return g1, (wsum2.view(n_dm2, n_dt2), cnt2.view(n_dm2, n_dt2))
    return g1


def _norm_hist(wsum, cnt):
    """(wsum, cnt) float64 grids -> normalised ch1 histogram (GPU float64)."""
    hist = wsum / (cnt + 1.0); s = hist.sum()
    return torch.where(s > 0, hist / s, hist)


def ch1_gpu_tensor(prep, dev, BLOCK_I=32, BLOCK_J=128):
    """Same as ch1_gpu() but returns the normalized histogram as a GPU float64
    tensor WITHOUT the blocking .cpu() sync — for depth-2 software pipelining,
    where the caller issues the next curve's kernels before copying this result
    back (async, pinned). Math is identical to ch1_gpu()."""
    sh = _cwt_power(prep, dev)
    wsum, cnt = _run_pair(sh, prep["DT_BINS"], prep["DM_BINS"], dev, BLOCK_I, BLOCK_J)
    return _norm_hist(wsum, cnt)          # GPU float64 [n_dm, n_dt]


def ch1_gpu(prep, dev, BLOCK_I=32, BLOCK_J=128):
    """GPU-only stage: CWT power bank (FFT) + fused pair kernel. All heavy work
    on the device; the caller (GPU consumer thread) does no NumPy."""
    sh = _cwt_power(prep, dev)
    wsum, cnt = _run_pair(sh, prep["DT_BINS"], prep["DM_BINS"], dev, BLOCK_I, BLOCK_J)
    return _norm_hist(wsum, cnt).cpu().numpy().astype(np.float32)


def ch1_fused(t_np, m_np, dev, W0, N_SCALES, DT_BINS, DM_BINS, _scales_fn,
              BLOCK_I=32, BLOCK_J=128):
    """Convenience: CPU prep + GPU stage in one call (unchanged output)."""
    prep = ch1_prep(t_np, m_np, W0, N_SCALES, DT_BINS, DM_BINS, _scales_fn)
    return ch1_gpu(prep, dev, BLOCK_I, BLOCK_J)


# ─────────────────────────────────────────────────────────────────────────────
# Multiple dm-dt sizes from ONE kernel pass (§6d of gpu_ops.md)
# ─────────────────────────────────────────────────────────────────────────────
# Each pair's contribution (w, count) is independent of the output resolution, so
# we run the pair kernel once at the FINEST grid and derive every coarser size by
# block-sum-pooling (wsum, cnt) — bit-identical to a direct kernel at that size
# (ch0 exactly, ch1 to float64 round-off). Requires every requested size to be an
# integer block-pool of the finest over the SAME dt/dm range (resolution variants).

def _refine_edges(edges, factor, log):
    """Insert factor-1 points inside every bin so `edges` == refined[::factor]
    exactly. Geometric split for log (positive) axes, arithmetic otherwise —
    placement only splits a bin into sub-bins that pooling re-merges, so the
    coarse grid it pools back to is bit-identical to `edges`."""
    e = np.asarray(edges, dtype=np.float64)
    if factor == 1:
        return e
    frac = np.arange(factor) / factor
    segs = []
    for a, b in zip(e[:-1], e[1:]):
        if log and a > 0 and b > 0:
            segs.append(a * (b / a) ** frac)
        else:
            segs.append(a + (b - a) * frac)
    segs.append(e[-1:])
    return np.concatenate(segs)


def plan_multi_sizes(base_dt, base_dm, sizes, dt_log=True):
    """Given the base cfg edge arrays and a list of (n_dm, n_dt) sizes, build the
    finest edge grid (lcm resolution on each axis, refined from the base so the
    base grid pools back bit-identically) and the per-size pool factors.

    Returns (dt_fine, dm_fine, pools) where pools[(n_dm,n_dt)] = (f_dm, f_dt)."""
    from math import gcd
    from functools import reduce
    lcm = lambda a, b: a * b // gcd(a, b)
    b_ndt = len(base_dt) - 1
    b_ndm = len(base_dm) - 1
    ndt_f = reduce(lcm, [s[1] for s in sizes] + [b_ndt])
    ndm_f = reduce(lcm, [s[0] for s in sizes] + [b_ndm])
    dt_f = _refine_edges(base_dt, ndt_f // b_ndt, log=dt_log)
    dm_f = _refine_edges(base_dm, ndm_f // b_ndm, log=False)
    pools = {}
    for (n_dm, n_dt) in sizes:
        if ndt_f % n_dt or ndm_f % n_dm:
            raise ValueError(f"size {n_dm}x{n_dt} is not an integer pool of the "
                             f"finest {ndm_f}x{ndt_f} grid")
        pools[(n_dm, n_dt)] = (ndm_f // n_dm, ndt_f // n_dt)
    return dt_f, dm_f, pools


def _pool2d(x, f_dm, f_dt):
    """Block-sum a [n_dm, n_dt] tensor by (f_dm, f_dt)."""
    if f_dm == 1 and f_dt == 1:
        return x
    D, T = x.shape
    return x.view(D // f_dm, f_dm, T // f_dt, f_dt).sum(dim=(1, 3))


def _kernel_wsum_cnt(prep, dev, BLOCK_I=32, BLOCK_J=128):
    """Run the pair kernel and return the raw (wsum, cnt) float64 grids at the
    prep's (finest) resolution — the shared front half of ch1_gpu()."""
    sh = _cwt_power(prep, dev)
    return _run_pair(sh, prep["DT_BINS"], prep["DM_BINS"], dev, BLOCK_I, BLOCK_J)


def plan_family(dt_min, dt_max, dm_min, dm_max, sizes, dt_log=True,
                finest_dt=None, finest_dm=None):
    """One nesting FAMILY (a single dt SCALE): build its own finest grid — geomspace
    (log) or linspace (linear) over [dt_min,dt_max] × [dm_min,dm_max] at the per-axis
    lcm of the family's counts — and the per-size pool factors. Unlike
    plan_multi_sizes this anchors to no cfg base count, so a log family and a linear
    family are planned independently. geomspace/linspace(range, L)[::L//n] ==
    the size-n grid exactly (verified), so every size pools bit-identically.

    finest_dt/finest_dm override the lcm finest (must be a multiple of every size's
    count on that axis). Widening the finest cuts atomic contention; matching a
    linear family's finest_dm to the log family's lets the fused kernel reuse the dm
    bin. Returns (dt_fine, dm_fine, pools) with pools[(n_dm,n_dt)] = (f_dm, f_dt)."""
    from math import gcd
    from functools import reduce
    lcm = lambda a, b: a * b // gcd(a, b)
    sizes = [(int(nd), int(nt)) for (nd, nt) in sizes]
    ndt_f = finest_dt or reduce(lcm, [nt for (_, nt) in sizes])
    ndm_f = finest_dm or reduce(lcm, [nd for (nd, _) in sizes])
    dt_f = (np.geomspace(dt_min, dt_max, ndt_f + 1) if dt_log
            else np.linspace(dt_min, dt_max, ndt_f + 1))
    dm_f = np.linspace(dm_min, dm_max, ndm_f + 1)
    pools = {}
    for (nd, nt) in sizes:
        if ndt_f % nt or ndm_f % nd:
            raise ValueError(f"size {nd}x{nt} is not an integer pool of the finest "
                             f"{ndm_f}x{ndt_f} grid")
        pools[(nd, nt)] = (ndm_f // nd, ndt_f // nt)
    return dt_f, dm_f, pools


def _pool_norm(wsum_f, cnt_f, pools, scale, out):
    """Pool one family's raw (wsum, cnt) to every size, normalise, and store into
    `out` keyed by (scale, n_dm, n_dt) — the scale tag keeps a log and a linear grid
    of the SAME (n_dm,n_dt) distinct."""
    for (n_dm, n_dt), (f_dm, f_dt) in pools.items():
        ws = _pool2d(wsum_f, f_dm, f_dt)
        cn = _pool2d(cnt_f, f_dm, f_dt)
        h = ws / (cn + 1.0); s = h.sum()
        if s > 0:
            h = h / s
        tot = cn.sum()
        c = cn / tot if tot > 0 else cn
        out[(scale, n_dm, n_dt)] = (c.to(torch.float32).cpu().numpy(),
                                    h.to(torch.float32).cpu().numpy())


def ch0_ch1_multi(prep, dev, pools, BLOCK_I=32, BLOCK_J=128):
    """One kernel pass at the finest grid (prep built with the finest edges) →
    (ch0, ch1) for every requested size via pooling. `pools` from plan_multi_sizes.

    Returns {(n_dm, n_dt): (ch0 [n_dm,n_dt] f32, ch1 [n_dm,n_dt] f32)} on CPU.
    ch0 = cnt/cnt.sum(); ch1 = (wsum/(cnt+1)) normalised — matching the reference."""
    wsum_f, cnt_f = _kernel_wsum_cnt(prep, dev, BLOCK_I, BLOCK_J)
    out = {}
    for (n_dm, n_dt), (f_dm, f_dt) in pools.items():
        ws = _pool2d(wsum_f, f_dm, f_dt)
        cn = _pool2d(cnt_f, f_dm, f_dt)
        h = ws / (cn + 1.0); s = h.sum()
        if s > 0:
            h = h / s
        tot = cn.sum()
        c = cn / tot if tot > 0 else cn
        out[(n_dm, n_dt)] = (c.to(torch.float32).cpu().numpy(),
                             h.to(torch.float32).cpu().numpy())
    return out


def ch0_ch1_scaled(prep, dev, families, BLOCK_I=32, BLOCK_J=128):
    """Multi-SCALE builder. `families` is a list of (scale, dt_fine, dm_fine, pools)
    from plan_family — at most one log and one linear grid. The CWT is computed ONCE
    and, when both scales are present, BOTH finest grids are scattered from a single
    pair loop (the fused 2-grid kernel), so a linear-dt dm-dt that cannot pool from
    the log grid still adds no second O(N^2) pass. Each family is then pooled to all
    of its sizes.

    Returns {(scale, n_dm, n_dt): (ch0 f32, ch1 f32)} on CPU."""
    if len(families) > 2:
        raise ValueError("ch0_ch1_scaled fuses at most 2 grids (one per scale); "
                         f"got {len(families)} families")
    # primary grid = the log-spaced family (needs the dt bsearch anyway); the linear
    # family rides as grid-2 with the uniform-dt fast path + shared dm bin.
    fams = sorted(families, key=lambda f: 0 if f[0] == "log" else 1)
    sh = _cwt_power(prep, dev)
    out = {}
    if len(fams) == 2:
        (s1, dt1, dm1, p1), (s2, dt2, dm2, p2) = fams
        (ws1, cn1), (ws2, cn2) = _run_pair(sh, dt1, dm1, dev, BLOCK_I, BLOCK_J,
                                           dt2_edges=dt2, dm2_edges=dm2,
                                           lin_dt2=(s2 == "linear"))
        _pool_norm(ws1, cn1, p1, s1, out)
        _pool_norm(ws2, cn2, p2, s2, out)
    else:
        (s1, dt1, dm1, p1) = fams[0]
        ws1, cn1 = _run_pair(sh, dt1, dm1, dev, BLOCK_I, BLOCK_J)
        _pool_norm(ws1, cn1, p1, s1, out)
    return out
