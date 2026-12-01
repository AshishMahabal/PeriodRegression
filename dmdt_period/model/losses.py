"""
Loss Functions for Period Regression
======================================
Three composable losses combined via CombinedLoss:

  1. HuberPeriodLoss   — robust regression on log10(period).
                         Huber is used instead of MSE because the period
                         distribution has outlier-like tails in log-space;
                         Huber down-weights them without ignoring them entirely.

  2. SupConLoss        — Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).
                         Pulls together L2-normalised embeddings of samples
                         from the same waveform class; pushes apart different classes.
                         More stable and theoretically grounded than the pairwise
                         contrastive loss in the original DmdtNet.

  3. AuxCELoss         — Cross-entropy on the auxiliary waveform-class head.
                         Acts as a regulariser: forces the backbone to learn
                         morphology-discriminative features alongside regression.

CombinedLoss wraps all three with configurable weights and returns both the
scalar total loss and a dict of individual components for logging.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Loss configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LossConfig:
    """Weights and hyperparameters for CombinedLoss."""

    lambda_period:      float = 1.00
    lambda_contrastive: float = 0.50
    lambda_aux:         float = 0.20
    lambda_harmonic:    float = 0.10   # harmonic head; 0 disables it
    lambda_pdm:         float = 0.00   # removed auxiliary loss; must stay 0

    # Period loss: "hlgauss" (distributional, default) or "huber" (legacy scalar).
    period_loss:        str   = "hlgauss"
    period_delta:       float = 0.20   # Huber transition point (log10-day units)
    supcon_temperature: float = 0.07   # NT-Xent / SupCon temperature
    label_smoothing:    float = 0.05   # label smoothing for auxiliary CE head

    # PDM sub-config (only used when lambda_pdm > 0). Requires the dataloader to
    # emit raw light curves (load_raw_lc: true → times_raw / mag / obs_mask).
    pdm_n_bins:           int   = 10
    pdm_bin_sigma:        float = 0.05
    pdm_eps:              float = 1e-6
    pdm_log10_period_min: float = -2.1549  # match the HL-Gauss head grid (hl_lo)
    pdm_log10_period_max: float =  1.4728  # match the HL-Gauss head grid (hl_hi)


# ─────────────────────────────────────────────────────────────────────────────
# Individual losses
# ─────────────────────────────────────────────────────────────────────────────

class HuberPeriodLoss(nn.Module):
    """
    Huber (smooth L1) loss on log10(period) predictions.

    Quadratic for |error| < delta, linear beyond — robust to the few
    samples where the model is wildly wrong early in training.
    """

    def __init__(self, delta: float = 0.5):
        super().__init__()
        self.delta = delta

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        pred   : [B, 1] or [B]
        target : [B]
        """
        return F.huber_loss(pred.squeeze(), target, delta=self.delta)


def hl_gauss_soft_labels(
    target: torch.Tensor,
    edges:  torch.Tensor,
    sigma:  float,
) -> torch.Tensor:
    """
    Gaussian-smoothed soft labels for the HL-Gauss head.

    For each target log10(period), places a Gaussian of std `sigma` (in log10
    units) at the target and integrates its mass into each bin via the analytic
    CDF (erf), then renormalises. Integrating the CDF — rather than sampling the
    pdf at bin centres — gives exact, leak-free bin masses even when sigma is
    comparable to the bin width.

    Args:
        target : [B]        ground-truth log10(period).
        edges  : [K + 1]    bin edges in log10(period) space.
        sigma  : float      smoothing std in log10 units.

    Returns:
        q : [B, K]  per-bin probability masses summing to 1 along dim -1.
    """
    # Match target's device & dtype — the loss module is not moved to the GPU by
    # the trainer, so the edges buffer may live on CPU while target is on CUDA.
    edges = edges.to(device=target.device, dtype=target.dtype)
    # CDF of N(target, sigma^2) evaluated at every bin edge → [B, K+1]
    cdf = 0.5 * (1.0 + torch.erf(
        (edges.unsqueeze(0) - target.unsqueeze(1)) / (sigma * math.sqrt(2.0))
    ))
    q = cdf[:, 1:] - cdf[:, :-1]                       # mass per bin, [B, K]
    return q / q.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class HLGaussLoss(nn.Module):
    """
    Histogram (HL-Gauss) cross-entropy loss for distributional period regression.

    Cross-entropy between the head's predicted bin distribution and a
    Gaussian-smoothed soft target. The grid (`edges`, `sigma`) is shared with
    HLGaussHead so the soft labels and the decode use identical bins.

    Reference: Imani & White (ICML 2018); Farebrother et al. "Stop Regressing"
    (DeepMind 2024).
    """

    def __init__(self, edges: torch.Tensor, sigma: float):
        super().__init__()
        self.register_buffer("edges", edges.detach().clone())
        self.sigma = float(sigma)

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        logits : [B, K]  unnormalised bin scores from HLGaussHead.
        target : [B]     ground-truth log10(period).
        """
        q    = hl_gauss_soft_labels(target, self.edges, self.sigma)  # [B, K]
        logp = F.log_softmax(logits.float(), dim=-1)                 # [B, K]
        return -(q * logp).sum(dim=-1).mean()


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.

    Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.

    For each anchor i, all samples sharing its class label are positives.
    The loss is the mean negative log-probability of the anchor's positives
    under a softmax over the full batch (minus self).

    Requires embeddings to be L2-normalised (cosine similarity ≡ dot product).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,
        labels:     torch.Tensor,
    ) -> torch.Tensor:
        """
        embeddings : [B, D]  L2-normalised
        labels     : [B]     long tensor of class indices
        """
        B      = embeddings.size(0)
        device = embeddings.device

        # Pairwise cosine similarity — [B, B]
        sim = torch.mm(embeddings, embeddings.T) / self.temperature

        # Exclude diagonal (self-similarity)
        mask_self = ~torch.eye(B, dtype=torch.bool, device=device)

        # Positive pairs: same label, different sample
        mask_pos = (
            labels.unsqueeze(0) == labels.unsqueeze(1)
        ) & mask_self  # [B, B]

        # If no sample has a positive partner, loss is undefined → return 0
        n_pos = mask_pos.sum(dim=1).float()   # [B]
        valid = n_pos > 0
        if not valid.any():
            return embeddings.sum() * 0.0      # zero with grad attached

        # Numerically stable softmax: subtract row-wise max before exp
        sim_max = sim.detach().max(dim=1, keepdim=True).values
        exp_sim = torch.exp(sim - sim_max)

        # Zero out self in denominator
        denom = (exp_sim * mask_self.float()).sum(dim=1, keepdim=True) + 1e-8  # [B, 1]

        log_prob = sim - sim_max - torch.log(denom)               # [B, B]

        # For each anchor, mean over its positives
        loss_per_anchor = -(mask_pos.float() * log_prob).sum(dim=1) / (n_pos + 1e-8)

        return loss_per_anchor[valid].mean()


class AuxCELoss(nn.Module):
    """
    Cross-entropy loss on the auxiliary waveform-class head.

    Optional label smoothing discourages over-confident class predictions,
    which improves the quality of the learned representations.
    """

    def __init__(self, label_smoothing: float = 0.05):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        logits : [B, C]
        labels : [B]  long tensor
        """
        return self.ce(logits, labels)


# ─────────────────────────────────────────────────────────────────────────────
# Combined loss
# ─────────────────────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Weighted combination of all three losses.

      total = λ_period · L_period
            + λ_contrastive · L_supcon
            + λ_aux · L_aux

    forward() returns (total, components) where components is a plain dict
    of detached scalar tensors for the training logger.
    """

    def __init__(
        self,
        config: LossConfig,
        period_grid: Optional[Tuple[torch.Tensor, float]] = None,
    ):
        super().__init__()
        self.config          = config
        self.period_kind     = config.period_loss
        if config.period_loss == "hlgauss":
            if period_grid is None:
                raise ValueError(
                    "period_loss='hlgauss' requires period_grid=(edges, sigma); "
                    "pass model.period_head.edges and .sigma from the trainer."
                )
            edges, sigma = period_grid
            self.period_loss = HLGaussLoss(edges, sigma)
        elif config.period_loss == "huber":
            self.period_loss = HuberPeriodLoss(delta=config.period_delta)
        else:
            raise ValueError(
                f"Unknown period_loss '{config.period_loss}'. Use 'hlgauss' or 'huber'."
            )
        self.supcon_loss     = SupConLoss(temperature=config.supcon_temperature)
        self.aux_loss        = AuxCELoss(label_smoothing=config.label_smoothing)
        self.harmonic_loss   = AuxCELoss(label_smoothing=config.label_smoothing)

        self.pdm_loss = None

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch:   Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Parameters
        ----------
        outputs : dict returned by the configured period model
            Keys: period_pred [B,1], embedding [B,D], aux_logits [B,C]
        batch : dict from SyntheticLCDataset.__getitem__ (collated)
            Keys: period [B], waveform_label [B], histogram [B,1,H,W], ...

        Returns
        -------
        total   : scalar loss tensor (differentiable)
        components : dict of float values for logging
            Keys: loss_total, loss_period, loss_supcon, loss_aux
        """
        cfg = self.config

        if self.period_kind == "hlgauss":
            l_period = self.period_loss(outputs["period_logits"], batch["period"])
        else:
            l_period = self.period_loss(outputs["period_pred"], batch["period"])
        l_supcon = self.supcon_loss(
            outputs["embedding"],
            batch["waveform_label"],
        )
        l_aux = self.aux_loss(
            outputs["aux_logits"],
            batch["waveform_label"],
        )

        total = (
            cfg.lambda_period      * l_period
            + cfg.lambda_contrastive * l_supcon
            + cfg.lambda_aux         * l_aux
        )

        components = {
            "loss_total":  0.0,        # filled at the end
            "loss_period": l_period.item(),
            "loss_supcon": l_supcon.item(),
            "loss_aux":    l_aux.item(),
        }

        # Harmonic head (optional): only if enabled and the batch carries labels.
        if cfg.lambda_harmonic > 0 and "harmonic_logits" in outputs \
                and "harmonic_label" in batch:
            l_harm = self.harmonic_loss(
                outputs["harmonic_logits"],
                batch["harmonic_label"],
            )
            total = total + cfg.lambda_harmonic * l_harm
            components["loss_harmonic"] = l_harm.item()

        # PDM (optional): differentiable phase-dispersion aux on the raw fold.
        components["loss_pdm"] = 0.0
        if self.pdm_loss is not None and cfg.lambda_pdm > 0:
            if "times_raw" not in batch or "mag" not in batch:
                raise RuntimeError(
                    "lambda_pdm > 0 but batch is missing 'times_raw'/'mag'. Set "
                    "dataloader.load_raw_lc: true so raw light curves are emitted."
                )
            l_pdm = self.pdm_loss(
                period_pred = outputs["period_pred"],
                times_raw   = batch["times_raw"],
                mag         = batch["mag"],
                obs_mask    = batch.get("obs_mask", None),
            )
            total = total + cfg.lambda_pdm * l_pdm
            components["loss_pdm"] = l_pdm.item()

        components["loss_total"] = total.item()
        return total, components
