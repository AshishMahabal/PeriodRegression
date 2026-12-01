"""
DmdtViT — vision transformer for period regression from the dm-dt image
========================================================================

Architecture overview
---------------------
    CNN Stem → Patch tokens [B, 256, 256] → Transformer
    Two special tokens: [CLS] (waveform identity), [PERIOD] (period regression)

Output heads:
    period_pred  : [B, 1]  — log10(period [days])
    embedding    : [B, embedding_dim] — L2-normalised, for SupCon loss
    aux_logits   : [B, num_classes]   — waveform class logits
    backbone     : [B, 256] — [PERIOD] token (for analysis)

input_mode "ls" / "sf" / "raw" replace the image by a 1-D token sequence for the
input-representation ablations; the transformer, tokens and heads are shared.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ViTConfig:
    """Architectural hyperparameters for DmdtViT."""

    # ── dm-dt histogram grid ─────────────────────────────────────────────────
    n_dm_bins:      int   = 64
    n_dt_bins:      int   = 128
    dt_max:         float = 27.0    # days (single TESS sector)
    dt_min:         float = 0.007   # days (~10 min); lower edge for log-dt pos-enc
    dt_log:         bool  = True    # log-spaced dt axis

    # ── Input ─────────────────────────────────────────────────────────────────
    in_channels:    int   = 32

    # ── Input normalization ────────────────────────────────────────────────────
    # When True, a BatchNorm2d(in_channels) is applied to the raw dm-dt input
    # before the first stem conv, giving each input channel its own learned
    # per-channel scale/shift, so the density and wavelet-weighted
    # channels — which live on different scales — are normalized before fusion.
    input_batchnorm: bool = False

    # ── On-the-fly wavelet front-end ───────────────────────────────────────────
    # When True the model receives the 1-channel density dm-dt and expands it to
    # in_channels (= 1 + wav_n_scales) with a FIXED Morlet bank (GPU FFT) before
    # the learned stem — identical maths to the precompute path, just recomputed
    # each forward (~4% step cost) instead of read from a 32× larger cache.
    # When False the model expects the full in_channels stack already cached.
    wavelet_frontend: bool  = False
    wav_n_scales:     int   = 31
    wav_a_min:        float = 2.0
    wav_a_max:        float = 64.0
    wav_w0:           float = 6.0
    wav_norm:         str   = "max"   # per-channel norm: "max" | "sum" | "none"

    # ── dm-dt Patch ───────────────────────────────────────────────────────────
    stem_channels:  int   = 32
    patch_dm:       int   = 4
    patch_dt:       int   = 8

    # ── dm-dt Transformer ─────────────────────────────────────────────────────
    embed_dim:      int   = 256
    depth:          int   = 6
    n_heads:        int   = 8
    ffn_ratio:      int   = 4
    drop_path_rate: float = 0.10

    # ── Output heads ──────────────────────────────────────────────────────────
    embedding_dim:        int = 128
    dropout:              float = 0.30

    # ── Period head ─────────────────────────────────────────────────────────────
    # "hlgauss" : distributional regression-as-classification head (HL-Gauss).
    #             Predicts a softmax over hl_num_bins log10(period) bins and
    #             decodes log10 P̂ as the distribution's expectation
    #             (Imani & White 2018; Stop Regressing 2024).
    # "scalar"  : legacy LN→FC→GELU→Dropout→FC scalar head (pre-HL-Gauss baseline).
    head_type:      str   = "hlgauss"
    hl_num_bins:    int   = 192      # number of log10(period) bins (≈4.8%/bin over the grid)
    hl_lo:          float = -2.1549  # grid lower edge log10(0.007 d) = dt_min
    hl_hi:          float = 1.4728   # grid upper edge log10(29.7 d)  = 1.1 * dt_max
    hl_sigma_bins:  float = 2.0      # target-smoothing Gaussian std, in bin widths

    num_classes:          int = 10  # YSO-excluded final model (full raw dataset = 11 incl. YSO)

    # ── LS encoder ────────────────────────────────────────────────────────────
    # n_freq must match LsConfig.n_freq in make_dataloader.py / train.yaml
    ls_n_freq:      int   = 512    # LS spectrum length (frequency bins)
    ls_patch_size:  int   = 16     # freq bins per LS patch → 512/16 = 32 tokens
    ls_embed_dim:   int   = 128    # token width inside LSEncoder
    ls_depth:       int   = 3      # number of transformer blocks in LSEncoder
    ls_n_heads:     int   = 4      # attention heads in LSEncoder (head_dim = 32)
    ls_drop_path:   float = 0.05   # max stochastic depth in LSEncoder
    # period_min / period_max define the frequency grid used for the sinusoidal
    # positional encoding initialisation. Must match LsConfig in train.yaml.
    ls_period_min:  float = 0.007  # days = dt_min; MUST match the cache LS grid (PE init over freqs)
    ls_period_max:  float = 27.0   # days = dt_max (single sector); matches dm-dt/wavelet

    # ── Ablation switches: input representation and positional prior ───────────
    # input_mode "dmdt" (default) reads the dm-dt image. "ls" reads the cached
    # periodogram instead, cut into ls_patch_size patches and passed through the
    # SAME transformer blocks and heads (a periodogram-input network under matched
    # supervision). "sf" collapses the density channel to the 1-D structure
    # function -- per-dt moments of dm -- and passes that through the same blocks
    # (the classical lag-domain statistic, without the dm distribution). "raw"
    # reads the light curve itself: up to pdm_max_points evenly subsampled
    # (time, magnitude) points, one token each (a raw-sequence network).
    input_mode:     str   = "dmdt"
    # pos_init "physical" (default): sinusoidal at log(dt) and dm index.
    # "random": trunc-normal (std 0.02), i.e. no physical prior on the lag axis.
    pos_init:       str   = "physical"

    @property
    def n_dm_patches(self) -> int:
        return self.n_dm_bins // self.patch_dm

    @property
    def n_dt_patches(self) -> int:
        return self.n_dt_bins // self.patch_dt

    @property
    def n_patches(self) -> int:
        return self.n_dm_patches * self.n_dt_patches

    @property
    def ls_n_patches(self) -> int:
        return self.ls_n_freq // self.ls_patch_size

    def __post_init__(self):
        if self.n_dm_bins % self.patch_dm != 0:
            raise ValueError(
                f"n_dm_bins ({self.n_dm_bins}) must be divisible by "
                f"patch_dm ({self.patch_dm})"
            )
        if self.n_dt_bins % self.patch_dt != 0:
            raise ValueError(
                f"n_dt_bins ({self.n_dt_bins}) must be divisible by "
                f"patch_dt ({self.patch_dt})"
            )
        if self.embed_dim % self.n_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"n_heads ({self.n_heads})"
            )
        if self.ls_n_freq % self.ls_patch_size != 0:
            raise ValueError(
                f"ls_n_freq ({self.ls_n_freq}) must be divisible by "
                f"ls_patch_size ({self.ls_patch_size})"
            )
        if self.ls_embed_dim % self.ls_n_heads != 0:
            raise ValueError(
                f"ls_embed_dim ({self.ls_embed_dim}) must be divisible by "
                f"ls_n_heads ({self.ls_n_heads})"
            )

    @classmethod
    def from_yaml(cls, path: str) -> "ViTConfig":
        with open(path) as fh:
            raw = yaml.safe_load(fh)
        model_raw = raw.get("model", {})
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in model_raw.items() if k in valid})


# ─────────────────────────────────────────────────────────────────────────────
# Shared building blocks  (DropPath, Attention, FFN, TransformerBlock)
# ─────────────────────────────────────────────────────────────────────────────

class DropPath(nn.Module):
    """Stochastic Depth: drops entire residual branches during training."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep  = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = torch.empty(shape, dtype=x.dtype, device=x.device)
        mask.bernoulli_(keep).div_(keep)
        return x * mask


class Attention(nn.Module):
    """Multi-head self-attention with Flash Attention when available."""

    _use_flash: bool = hasattr(F, "scaled_dot_product_attention")

    def __init__(self, embed_dim: int, n_heads: int):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale    = self.head_dim ** -0.5
        self.qkv      = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.proj     = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, dh   = self.n_heads, self.head_dim

        qkv = self.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if self._use_flash:
            x = F.scaled_dot_product_attention(q, k, v)
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            x    = attn @ v

        x = x.transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


class FFN(nn.Module):
    """Position-wise Feed-Forward Network: Linear → GELU → Linear."""

    def __init__(self, embed_dim: int, ffn_ratio: int = 4):
        super().__init__()
        hidden   = embed_dim * ffn_ratio
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block with stochastic depth."""

    def __init__(self, embed_dim: int, n_heads: int, ffn_ratio: int, drop_path: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = Attention(embed_dim, n_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn   = FFN(embed_dim, ffn_ratio)
        self.dp1   = DropPath(drop_path)
        self.dp2   = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dp1(self.attn(self.norm1(x)))
        x = x + self.dp2(self.ffn(self.norm2(x)))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# dm-dt stream
# ─────────────────────────────────────────────────────────────────────────────

class PatchEmbed(nn.Module):
    """CNN stem + patch projection for the dm-dt histogram."""

    def __init__(
        self,
        in_channels: int,
        embed_dim:   int,
        patch_dm:    int,
        patch_dt:    int,
        stem_ch:     int = 32,
        input_bn:    bool = False,
    ):
        super().__init__()
        # optional per-channel BatchNorm on the raw input, before the first
        # conv, so channels on different scales (density vs wavelet-weighted) are
        # normalized ahead of early fusion. Identity when input_bn is False.
        self.input_norm = nn.BatchNorm2d(in_channels) if input_bn else nn.Identity()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.GELU(),
            nn.Conv2d(stem_ch, stem_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.GELU(),
        )
        self.proj = nn.Conv2d(
            stem_ch, embed_dim,
            kernel_size=(patch_dm, patch_dt),
            stride=(patch_dm, patch_dt),
            bias=True,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.input_norm(x)
        x = self.stem(x)
        x = self.proj(x)
        B, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class WaveletFrontEnd(nn.Module):
    """
    Fixed 2-D Morlet wavelet bank, applied on the fly (not used by the reported models).

    Maps the 1-channel density dm-dt image to a (1 + n_scales)-channel stack:

        channel 0      : the density image itself (unchanged)
        channel 1..n   : |Morlet_a ⊛ density| at n_scales log-spaced scales,
                         per-channel normalised (max/sum/none)

    This reproduces, bit-for-bit (up to float16), the channels the precompute
    path bakes into the cache (``gpu_ops.compute_wavelet_channels_gpu``): the
    Morlet kernel FFTs are built by the *same* routine, so a 1-channel cache +
    this front-end is equivalent to the old 32-channel cache while storing 32×
    less on disk. The transform has no learnable parameters — the learned mixing
    happens in the stem conv right after.
    """

    def __init__(self, H: int, W: int, n_scales: int,
                 a_min: float, a_max: float, w0: float, norm: str = "max"):
        super().__init__()
        # Reuse the exact kernel builder used by the precompute (guarantees the
        # on-the-fly channels match the cached ones). Build on CPU; the buffer
        # moves to the model's device with .to()/.cuda().
        from dmdt_period.data.gpu_ops import (
            _morlet_kernel_ffts_gpu,
        )
        Kf = _morlet_kernel_ffts_gpu(
            H, W, n_scales, a_min, a_max, w0, torch.device("cpu")
        ).clone()                                   # [n_scales, H, W] complex64
        self.n_scales = n_scales
        self.norm = norm
        # persistent=False: derivable from config, no need to bloat checkpoints.
        self.register_buffer("Kf", Kf, persistent=False)

    @torch.no_grad()   # fixed transform; nothing upstream needs gradients
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 1, H, W] density → [B, 1 + n_scales, H, W] stack."""
        dens = x[:, 0].to(torch.float32)                      # [B, H, W]
        Fimg = torch.fft.fft2(dens.to(torch.complex64))       # [B, H, W]
        mag = torch.fft.ifft2(
            Fimg.unsqueeze(1) * self.Kf.unsqueeze(0)          # [B, n_scales, H, W]
        ).abs().to(torch.float32)
        if self.norm == "max":
            peaks = mag.flatten(2).amax(2).view(-1, self.n_scales, 1, 1)
            mag = mag / (peaks + 1e-12)
        elif self.norm == "sum":
            sums = mag.flatten(2).sum(2).view(-1, self.n_scales, 1, 1)
            mag = mag / (sums + 1e-12)
        return torch.cat([dens.unsqueeze(1), mag], dim=1)     # [B, 1+n_scales, H, W]


class FactorizedPosEmbed(nn.Module):
    """
    Factorized 2D positional embedding for dm × dt patch grids.

    E_pos[i, j] = E_dm[i] + E_dt[j]

    E_dm is initialised with a standard sinusoidal encoding at integer patch
    indices 0..n-1 instead of trunc_normal — the dm axis has no physical day
    scale, so an ordered sinusoidal prior gives the model a structured starting
    point over neighbouring dm rows. It remains trainable.

    E_dt is sinusoidally initialised at the *physical* time-lag of each dt patch.
    For a log-spaced dt axis the patch centres are geometric and
    we encode log10(dt_centre), so equal embedding steps correspond to equal
    *ratios* of time-lag — the natural scale for periods.

    Both are trainable — the initialisation is a starting point, not fixed.
    """

    def __init__(
        self,
        n_dm_patches: int,
        n_dt_patches: int,
        embed_dim:    int,
        dt_min:       float,
        dt_max:       float,
        patch_dt:     int,
        dt_log:       bool = True,
        init:         str  = "physical",
    ):
        super().__init__()
        self.n_dm = n_dm_patches
        self.n_dt = n_dt_patches

        dm_init = self._sinusoidal(n_dm_patches, embed_dim)
        centres = self._dt_patch_centres(n_dt_patches, patch_dt, dt_min, dt_max, dt_log)
        dt_init = self._sinusoidal_dt(centres, embed_dim, dt_log)
        if init == "random":                                  # ablation: no physical prior
            dm_init = torch.nn.init.trunc_normal_(torch.empty_like(dm_init), std=0.02)
            dt_init = torch.nn.init.trunc_normal_(torch.empty_like(dt_init), std=0.02)
        elif init != "physical":
            raise ValueError(f"Unknown pos_init '{init}'. Use 'physical' or 'random'.")
        self.dm_embed = nn.Parameter(dm_init)                 # trainable, not fixed
        self.dt_embed = nn.Parameter(dt_init)

    @staticmethod
    def _sinusoidal(n: int, d: int) -> torch.Tensor:
        """Standard sinusoidal encoding at integer patch indices 0..n-1."""
        pos = torch.arange(n, dtype=torch.float32)
        div_term = torch.exp(
            torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d)
        )
        emb = torch.zeros(n, d)
        emb[:, 0::2] = torch.sin(pos.unsqueeze(1) * div_term.unsqueeze(0))
        emb[:, 1::2] = torch.cos(pos.unsqueeze(1) * div_term.unsqueeze(0))
        return emb

    @staticmethod
    def _dt_patch_centres(n_patches, patch_dt, dt_min, dt_max, dt_log) -> torch.Tensor:
        """Physical (day) centre of each dt patch from the bin-edge grid."""
        n_bins = n_patches * patch_dt
        if dt_log:
            edges = torch.logspace(math.log10(max(dt_min, 1e-6)),
                                   math.log10(dt_max), n_bins + 1)
        else:
            edges = torch.linspace(dt_min, dt_max, n_bins + 1)
        bin_centres = 0.5 * (edges[:-1] + edges[1:])          # [n_bins]
        patch_centres = bin_centres.reshape(n_patches, patch_dt).mean(dim=1)
        return patch_centres                                  # [n_patches]

    @staticmethod
    def _sinusoidal_dt(dt_centres: torch.Tensor, d: int, dt_log: bool) -> torch.Tensor:
        n = dt_centres.shape[0]
        # encode log10(dt) for a log axis (equal steps ↔ equal period ratios)
        arg = torch.log10(torch.clamp(dt_centres, min=1e-6)) if dt_log else dt_centres
        div_term = torch.exp(
            torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d)
        )
        emb = torch.zeros(n, d)
        emb[:, 0::2] = torch.sin(arg.unsqueeze(1) * div_term.unsqueeze(0))
        emb[:, 1::2] = torch.cos(arg.unsqueeze(1) * div_term.unsqueeze(0))
        return emb

    def forward(self, H: int, W: int) -> torch.Tensor:
        dm  = self.dm_embed[:H]
        dt  = self.dt_embed[:W]
        pos = dm.unsqueeze(1) + dt.unsqueeze(0)
        return pos.reshape(H * W, -1)


class SeqTokenEmbed(nn.Module):
    """
    1-D token embedding for the input-representation ablations (ViTConfig.input_mode).

    "ls": the periodogram [B, n_freq] is cut into patches of `patch` frequencies,
          projected to D, with the log-frequency sinusoidal init of LSEncoder.
    "sf": the density channel [B, C, n_dm, n_dt] is collapsed over dm to three
          per-dt statistics -- log pair mass, mean |dm|, and the structure function
          E[dm^2] -- cut into patches of `patch` dt bins, projected to D, with the
          physical log(dt) sinusoidal init of FactorizedPosEmbed.
    """

    def __init__(self, mode: str, config: "ViTConfig", D: int):
        super().__init__()
        self.mode = mode
        if mode == "ls":
            self.patch = config.ls_patch_size
            self.n_tok = config.ls_n_freq // self.patch
            in_dim = self.patch
            pos = LSEncoder._logfreq_sinusoidal(self.n_tok, D, config.ls_n_freq,
                                                config.ls_period_min, config.ls_period_max)
        elif mode == "sf":
            self.patch = config.patch_dt
            self.n_tok = config.n_dt_bins // self.patch
            in_dim = 3 * self.patch
            centres = FactorizedPosEmbed._dt_patch_centres(self.n_tok, self.patch, config.dt_min,
                                                           config.dt_max, config.dt_log)
            pos = FactorizedPosEmbed._sinusoidal_dt(centres, D, config.dt_log)
            dm_edges = torch.linspace(-4.0, 4.0, config.n_dm_bins + 1)   # normalised-dm grid of the cache
            self.register_buffer("dm_c", 0.5 * (dm_edges[1:] + dm_edges[:-1]))
        elif mode == "raw":
            # time feature: t/T plus sin/cos of 2*pi*t/tau for 32 log-spaced tau in
            # [dt_min, dt_max] -- a fixed timestamp encoding, not a period search
            self.register_buffer("tau", torch.logspace(math.log10(config.dt_min), math.log10(config.dt_max), 32))
            in_dim = 1 + 1 + 64
            pos = torch.zeros(1, D)            # order carries no information; time is in the features
        else:
            raise ValueError(f"Unknown input_mode '{mode}'. Use 'dmdt', 'ls', 'sf' or 'raw'.")
        self.proj = nn.Linear(in_dim, D)
        self.norm = nn.LayerNorm(D)
        self.pos = nn.Parameter(pos)

    def forward(self, x: torch.Tensor, ls: torch.Tensor, raw=None) -> torch.Tensor:
        if self.mode == "raw":
            t, m, mask = raw                                         # [B, L] each
            t0 = t.masked_fill(~mask, float("inf")).amin(1, keepdim=True)
            t = torch.where(mask, t - t0, torch.zeros_like(t)).float()
            ph = 2 * math.pi * t.unsqueeze(-1) / self.tau            # [B, L, 32]
            z = torch.cat([(t / 27.0).unsqueeze(-1), m.float().unsqueeze(-1), ph.sin(), ph.cos()], -1)
            return (self.norm(self.proj(z)) + self.pos) * mask.unsqueeze(-1).to(z.dtype)
        if self.mode == "ls":
            B = ls.shape[0]
            z = ls.float().reshape(B, self.n_tok, self.patch)
        else:
            dens = x[:, 0].float()                                   # [B, n_dm, n_dt] density channel
            B = dens.shape[0]
            mass = dens.sum(1)                                       # [B, n_dt]
            p = dens / mass.clamp_min(1e-12).unsqueeze(1)
            mabs = (p * self.dm_c.abs().view(1, -1, 1)).sum(1)
            sf = (p * (self.dm_c ** 2).view(1, -1, 1)).sum(1)
            feats = torch.stack([torch.log10(mass + 1e-8), mabs, sf], -1)   # [B, n_dt, 3]
            z = feats.reshape(B, self.n_tok, self.patch * 3)
        return self.norm(self.proj(z)) + self.pos.unsqueeze(0)


# ─────────────────────────────────────────────────────────────────────────────
# LS stream  (positional initialisation of the periodogram-tokens ablation)
# ─────────────────────────────────────────────────────────────────────────────

class LSEncoder(nn.Module):
    """
    1D Vision Transformer encoder for the Lomb-Scargle power spectrum.

    Input
    -----
    ls_spectrum : [B, n_freq]
        Normalised LS power at log-spaced frequencies (ascending frequency
        order, values in [0, 1]).

    Processing
    ----------
    1. Split into n_patches = n_freq / patch_size non-overlapping windows.
       Each window is a flat vector of patch_size power values.
    2. Project each patch to ls_embed_dim via a shared linear layer.
    3. Add learned positional embeddings initialised at log(freq_j) so the
       model starts with a physics-aware prior about the frequency scale of
       each patch.
    4. Pass through `depth` transformer blocks (self-attention over all patches
       simultaneously — the LS transformer has a short enough sequence that
       global context is cheap).
    5. Apply final LayerNorm.

    Output
    ------
    tokens : [B, n_patches, ls_embed_dim]
        One context token per frequency patch.

    Positional encoding initialisation
    -----------------------------------
    The centre log-frequency of patch j is:
        log_freq_j = 0.5 * (log(freq_left) + log(freq_right))
    where freq_left and freq_right are the geomspace boundaries of the patch.
    A sinusoidal encoding at log_freq_j gives the model a meaningful starting
    representation of the frequency axis without hard-coding any fixed values.
    """

    def __init__(
        self,
        n_freq:      int,
        patch_size:  int,
        embed_dim:   int,
        depth:       int,
        n_heads:     int,
        ffn_ratio:   int,
        drop_path:   float,
        period_min:  float,
        period_max:  float,
    ):
        super().__init__()
        self.n_patches  = n_freq // patch_size
        self.patch_size = patch_size

        # ── Patch projection ──────────────────────────────────────────────────
        self.patch_proj = nn.Linear(patch_size, embed_dim, bias=True)
        self.patch_norm = nn.LayerNorm(embed_dim)

        # ── Positional embedding (log-frequency sinusoidal init) ──────────────
        pos_init = self._logfreq_sinusoidal(
            self.n_patches, embed_dim, n_freq, period_min, period_max
        )
        self.pos_embed = nn.Parameter(pos_init)   # trainable, init is a prior

        # ── Transformer blocks ─────────────────────────────────────────────────
        dp_rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, ffn_ratio, dp_rates[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _logfreq_sinusoidal(
        n_patches:  int,
        embed_dim:  int,
        n_freq:     int,
        period_min: float,
        period_max: float,
    ) -> torch.Tensor:
        """
        Sinusoidal positional encoding at the log-centre-frequency of each patch.

        freq_j = geomspace(1/period_max, 1/period_min, n_freq)
        For patch p covering freq indices [p*ps, (p+1)*ps):
            log_freq_centre = 0.5 * (log(freq[p*ps]) + log(freq[(p+1)*ps - 1]))
        Normalised so the range spans [0, 2π] → natural sinusoidal period.
        """
        freq_min = 1.0 / period_max
        freq_max = 1.0 / period_min
        # Centre log-frequencies of each patch
        ps        = n_freq // n_patches
        # Patch j covers freq indices j*ps .. (j+1)*ps - 1
        # In geomspace, log(freq_i) = log(freq_min) + i * log(freq_max/freq_min) / (n_freq-1)
        log_f_min = math.log(freq_min)
        log_f_max = math.log(freq_max)
        step      = (log_f_max - log_f_min) / max(n_freq - 1, 1)

        # Centre index of patch j: (j + 0.5) * ps
        centre_idx = torch.arange(n_patches, dtype=torch.float32) * ps + (ps - 1) * 0.5
        log_freqs  = log_f_min + centre_idx * step   # [n_patches]

        # Normalise to [0, 2π]
        log_freqs_norm = (log_freqs - log_f_min) / max(log_f_max - log_f_min, 1e-8)
        log_freqs_norm = log_freqs_norm * 2 * math.pi   # [n_patches]

        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32)
            * -(math.log(10000.0) / embed_dim)
        )
        emb           = torch.zeros(n_patches, embed_dim)
        emb[:, 0::2]  = torch.sin(log_freqs_norm.unsqueeze(1) * div_term.unsqueeze(0))
        emb[:, 1::2]  = torch.cos(log_freqs_norm.unsqueeze(1) * div_term.unsqueeze(0))
        return emb

    def forward(self, ls: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ls : [B, n_freq]  — LS power spectrum, values in [0, 1]

        Returns:
            tokens : [B, n_patches, ls_embed_dim]
        """
        B = ls.shape[0]

        # Split into patches: [B, n_patches, patch_size]
        x = ls.reshape(B, self.n_patches, self.patch_size)

        # Project and normalise
        x = self.patch_norm(self.patch_proj(x))   # [B, n_patches, embed_dim]

        # Add positional encoding
        x = x + self.pos_embed.unsqueeze(0)        # [B, n_patches, embed_dim]

        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)    # [B, n_patches, embed_dim]

        return x


# ─────────────────────────────────────────────────────────────────────────────
# Period head  — HL-Gauss distributional head
# ─────────────────────────────────────────────────────────────────────────────

class HLGaussHead(nn.Module):
    """
    Distributional period head — regression as classification (HL-Gauss).

    Reference: Imani & White, "Improving Regression Performance with
    Distributional Losses" (ICML 2018); Farebrother et al., "Stop Regressing:
    Training Value Functions via Classification for Scalable Deep RL"
    (DeepMind, 2024).

    Instead of regressing a single scalar, the head predicts a categorical
    distribution over a fixed grid of `n_bins` log10(period) bins. Training uses
    cross-entropy against a Gaussian-smoothed soft target (built in losses.py),
    which injects the ordinal structure of the task and yields better-scaled
    gradients than MSE/Huber. The scalar log10 P̂ is decoded as the expectation
    of the predicted distribution over the bin centres.

    Buffers
    -------
    edges   : [n_bins + 1]  bin edges in log10(period) space (used by the loss
              to construct soft targets — single source of truth for the grid).
    centers : [n_bins]      bin centres (used here to decode the expectation).
    sigma   : float         target-smoothing std in log10 units (= sigma_bins
              × bin width); exposed so the loss uses the identical value.
    """

    def __init__(
        self,
        embed_dim:  int,
        n_bins:     int   = 128,
        lo:         float = -0.80,
        hi:         float = 1.60,
        sigma_bins: float = 2.0,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, n_bins),
        )

        edges = torch.linspace(lo, hi, n_bins + 1)
        centers = 0.5 * (edges[1:] + edges[:-1])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)
        self.sigma = float(sigma_bins) * float(edges[1] - edges[0])

    def forward(self, tok: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tok : [B, D]  the [PERIOD] token representation.

        Returns:
            logits : [B, n_bins]  unnormalised bin scores (consumed by the loss).
            pred   : [B, 1]       decoded log10 P̂ = E[bin centres] (for metrics).
        """
        logits = self.proj(tok)                                   # [B, K]
        probs  = logits.softmax(dim=-1)                           # [B, K]
        pred   = (probs * self.centers).sum(dim=-1, keepdim=True)   # [B, 1]
        return logits, pred


# ─────────────────────────────────────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────────────────────────────────────

class DmdtViT(nn.Module):
    """
    ViT for period regression from the dm-dt image.

    forward() signature
    -------------------
        outputs = model(histogram, ls_spectrum)

        histogram   : [B, C, n_dm_bins, n_dt_bins]  — density-normalised
        ls_spectrum : [B, n_freq]                    — read only by input_mode "ls"

    Returned dict
    -------------
        period_pred : [B, 1]   log10(period [days])
        embedding   : [B, 128] L2-normalised (for SupCon)
        aux_logits  : [B, 6]   waveform-class logits
        backbone    : [B, 256] [PERIOD] token (for analysis)
    """

    def __init__(self, config: ViTConfig):
        super().__init__()
        self.config = config
        D = config.embed_dim

        # ── On-the-fly wavelet front-end (expands 1→in_channels) ───────────────
        self.wavelet_frontend = (
            WaveletFrontEnd(
                H=config.n_dm_bins, W=config.n_dt_bins,
                n_scales=config.wav_n_scales,
                a_min=config.wav_a_min, a_max=config.wav_a_max,
                w0=config.wav_w0, norm=config.wav_norm,
            )
            if config.wavelet_frontend else None
        )
        if config.wavelet_frontend and config.in_channels != 1 + config.wav_n_scales:
            raise ValueError(
                f"wavelet_frontend expands 1→{1 + config.wav_n_scales} channels but "
                f"in_channels={config.in_channels}. Set in_channels = 1 + wav_n_scales."
            )

        # ── dm-dt stream (or a 1-D input for the representation ablations) ─────
        self.input_mode = config.input_mode
        self.patch_embed = PatchEmbed(
            in_channels=config.in_channels,
            embed_dim=D,
            patch_dm=config.patch_dm,
            patch_dt=config.patch_dt,
            stem_ch=config.stem_channels,
            input_bn=config.input_batchnorm,
        ) if config.input_mode == "dmdt" else None
        self.seq_embed = (SeqTokenEmbed(config.input_mode, config, D)
                          if config.input_mode != "dmdt" else None)

        self.cls_token    = nn.Parameter(torch.zeros(1, 1, D))
        self.period_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed    = FactorizedPosEmbed(
            n_dm_patches=config.n_dm_patches,
            n_dt_patches=config.n_dt_patches,
            embed_dim=D,
            dt_min=config.dt_min,
            dt_max=config.dt_max,
            patch_dt=config.patch_dt,
            dt_log=config.dt_log,
            init=config.pos_init,
        ) if config.input_mode == "dmdt" else None
        self.cls_pos    = nn.Parameter(torch.zeros(1, 1, D))
        self.period_pos = nn.Parameter(torch.zeros(1, 1, D))

        dp_rates = [
            r.item()
            for r in torch.linspace(0, config.drop_path_rate, config.depth)
        ]
        self.blocks = nn.ModuleList([
            TransformerBlock(D, config.n_heads, config.ffn_ratio, dp_rates[i])
            for i in range(config.depth)
        ])
        self.norm = nn.LayerNorm(D)

        # ── Output heads  ─────────────────────────────────────────────────────
        # Period head reads the [PERIOD] token. Two flavours:
        #   "hlgauss" — distributional regression-as-classification (default).
        #   "scalar"  — legacy LN→FC→GELU→Dropout→FC scalar head (baseline).
        self.head_type = config.head_type
        if config.head_type == "hlgauss":
            self.period_head = HLGaussHead(
                embed_dim=D,
                n_bins=config.hl_num_bins,
                lo=config.hl_lo,
                hi=config.hl_hi,
                sigma_bins=config.hl_sigma_bins,
            )
        elif config.head_type == "scalar":
            self.period_head = nn.Sequential(
                nn.LayerNorm(D),
                nn.Linear(D, D // 2),
                nn.GELU(),
                nn.Dropout(p=config.dropout),
                nn.Linear(D // 2, 1),
            )
        else:
            raise ValueError(
                f"Unknown head_type '{config.head_type}'. Use 'hlgauss' or 'scalar'."
            )
        self.embedding_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, config.embedding_dim),
        )
        self.aux_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, config.num_classes),
        )

        self._init_weights()
        n_params = self.count_parameters()
        log.info(
            f"DmdtViT initialised: {n_params:,} parameters | "
            f"dm-dt seq_len={config.n_patches + 2}"
        )

    # ── Weight initialisation ─────────────────────────────────────────────────

    def _init_weights(self):
        for param in [
            self.cls_token, self.period_token,
            self.cls_pos,   self.period_pos,
        ]:
            nn.init.trunc_normal_(param, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # LSEncoder.pos_embed is already initialised via _logfreq_sinusoidal —
        # do NOT overwrite it here.

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(
        self,
        x:           torch.Tensor,   # [B, 1, n_dm_bins, n_dt_bins]
        ls_spectrum: torch.Tensor,   # [B, n_freq]
        raw=None,                    # (times, mags, mask) [B, L]; input_mode "raw" only
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x            : [B, 1, n_dm_bins, n_dt_bins]  dm-dt histogram
            ls_spectrum  : [B, n_freq]                    LS power spectrum

        Returns:
            dict with keys: period_pred, embedding, aux_logits, backbone
        """
        B = x.shape[0]

        # ── Optional fixed wavelet front-end: [B,1,H,W] → [B,in_channels,H,W] ──
        if self.wavelet_frontend is not None:
            x = self.wavelet_frontend(x)

        # ── Stream 1: dm-dt ViT ───────────────────────────────────────────────
        if self.seq_embed is None:
            tokens, H, W = self.patch_embed(x)         # [B, N, D]
            pos          = self.pos_embed(H, W)         # [N, D]
            tokens       = tokens + pos.unsqueeze(0)    # [B, N, D]
        else:                                           # input-representation ablation
            tokens = self.seq_embed(x, ls_spectrum, raw)  # [B, N', D]

        cls    = (self.cls_token    + self.cls_pos).expand(B, -1, -1)     # [B, 1, D]
        period = (self.period_token + self.period_pos).expand(B, -1, -1)  # [B, 1, D]
        seq    = torch.cat([cls, period, tokens], dim=1)                   # [B, N+2, D]

        for block in self.blocks:
            seq = block(seq)
        seq = self.norm(seq)     # [B, N+2, D]

        cls_out    = seq[:, 0]   # [B, D]
        period_out = seq[:, 1]   # [B, D]  — [PERIOD] token

        # ── Output heads ──────────────────────────────────────────────────────
        embedding   = F.normalize(self.embedding_head(cls_out), dim=1)   # [B, 128]
        aux_logits  = self.aux_head(cls_out)                             # [B, 6]

        out = {
            "embedding":   embedding,
            "aux_logits":  aux_logits,
            "backbone":    period_out,   # [PERIOD] repr for analysis
        }

        if self.head_type == "hlgauss":
            # logits feed the HL-Gauss cross-entropy loss; period_pred (the
            # decoded expectation) feeds metrics and downstream evaluation.
            period_logits, period_pred = self.period_head(period_out)    # [B,K], [B,1]
            out["period_logits"] = period_logits
        else:
            period_pred = self.period_head(period_out)                   # [B, 1]
        out["period_pred"] = period_pred
        return out

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def no_weight_decay_params(self) -> List[str]:
        """
        Parameter names that must be excluded from AdamW weight decay.

        Includes standard exclusions (bias, LN, BN, positional embeddings,
        tokens) plus the LS encoder's positional embedding.
        """
        _no_wd_keywords = (
            "bias",
            "norm",
            "cls_token", "period_token",
            "cls_pos",   "period_pos",
            "dm_embed",  "dt_embed",     # dm-dt factorized pos embeddings
            "ls_encoder.pos_embed",      # LS positional embedding
        )
        return [
            name
            for name, _ in self.named_parameters()
            if any(kw in name for kw in _no_wd_keywords)
        ]

    @classmethod
    def from_yaml(cls, path: str) -> "DmdtViT":
        return cls(ViTConfig.from_yaml(path))
