"""
Period Prediction Metrics
==========================
Pure-function metric suite for evaluating period regression quality.

All functions accept numpy arrays and return plain dicts of Python floats
so they can be passed directly to any logger (CSV, TensorBoard, wandb, etc.).

Metric glossary
---------------
mae_log       : Mean absolute error in log10(period) space.
                The primary regression metric — scale-invariant.
mae_days      : Mean absolute error in calendar days.
                Intuitive but dominated by long-period objects.
mre           : Mean relative error = mean(|Δ| / P_true).
                Scale-invariant, interpretable as fractional accuracy.
within_10pct  : Fraction of predictions within 10 % of the true period.
within_20pct  : Fraction of predictions within 20 % of the true period.
rmse_log      : Root mean squared error in log10 space (sensitive to outliers).
"""

from __future__ import annotations

import numpy as np
from typing import Dict


def compute_period_metrics(
    preds:      np.ndarray,
    targets:    np.ndarray,
    log_period: bool = True,
) -> Dict[str, float]:
    """
    Compute the full metric suite for a set of period predictions.

    Parameters
    ----------
    preds      : 1-D array of model outputs (log10-days if log_period, else days).
    targets    : 1-D ground-truth array in the same units.
    log_period : If True, convert to days via 10**x before computing day-space metrics.

    Returns
    -------
    dict of float, keys prefixed ready for concatenation with a split prefix.
    """
    preds   = np.asarray(preds,   dtype=np.float64).ravel()
    targets = np.asarray(targets, dtype=np.float64).ravel()

    if log_period:
        preds_days   = 10.0 ** preds
        targets_days = 10.0 ** targets
        log_err      = np.abs(preds - targets)
    else:
        preds_days   = preds
        targets_days = targets
        log_err      = np.abs(np.log10(preds_days + 1e-8) - np.log10(targets_days + 1e-8))

    day_err = np.abs(preds_days - targets_days)
    rel_err = day_err / (targets_days + 1e-8)

    return {
        "mae_log":      float(log_err.mean()),
        "rmse_log":     float(np.sqrt((log_err ** 2).mean())),
        "mae_days":     float(day_err.mean()),
        "mre":          float(rel_err.mean()),
        "within_10pct": float((rel_err < 0.10).mean()),
        "within_20pct": float((rel_err < 0.20).mean()),
    }


def prefix_metrics(metrics: Dict[str, float], prefix: str) -> Dict[str, float]:
    """Prepend 'prefix/' to every key."""
    return {f"{prefix}/{k}": v for k, v in metrics.items()}
