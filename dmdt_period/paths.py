"""
Release-local path resolution
=============================
The development scripts in this package were written against absolute paths on
the machine that produced the published artifacts. For the release those
constants are resolved here instead, so that nothing outside the release
directory is referenced and the whole pipeline can be relocated freely.

Three roots drive every artifact path:

==============  ==========================================================
``project``     the release directory itself (read-only: code + configs)
``data``        large inputs and intermediates (light curves, caches)
``output``      run outputs (checkpoints, predictions, reports)
==============  ==========================================================

Resolution order for ``data`` and ``output`` (first hit wins):

1. the ``DMDT_DATA_ROOT`` / ``DMDT_OUTPUT_ROOT`` environment variables;
2. the ``roots:`` block of ``configs/reproduction.yaml``;
3. ``<project>/reproduction_data`` and ``<project>/reproduction_outputs``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG: Path = PROJECT_ROOT / "configs" / "reproduction.yaml"

_ENV_DATA_ROOT = "DMDT_DATA_ROOT"
_ENV_OUTPUT_ROOT = "DMDT_OUTPUT_ROOT"


def _config_roots() -> Dict[str, str]:
    if not DEFAULT_CONFIG.exists():
        return {}
    try:
        with DEFAULT_CONFIG.open() as fh:
            return (yaml.safe_load(fh) or {}).get("roots", {}) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _resolve(env_var: str, config_key: str, fallback: str) -> Path:
    raw = os.environ.get(env_var) or _config_roots().get(config_key) or fallback
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def data_root() -> Path:
    """Root for the real light curves, the generator outputs and the network-input caches."""
    return _resolve(_ENV_DATA_ROOT, "data_root", "reproduction_data")


def output_root() -> Path:
    """Root for run outputs: one directory per trained run, plus abl/ and controls/."""
    return _resolve(_ENV_OUTPUT_ROOT, "output_root", "reproduction_outputs")


def generator_root() -> Path:
    """Output directory of the public generator run with the two changes (generator/)."""
    return data_root() / "generator_v7"


def artifact(name: str) -> Path:
    """Release-local default location of a named pipeline artifact."""
    d = data_root()
    locations = {
        # real recordings (one sector per star) and the generator's source hold-out
        "real_bank":        d / "tess_combined.h5",
        "holdout":          generator_root() / "holdout.parquet",
        # synthetic corpus in training layout and its network-input cache
        "synth_h5":         d / "synth_tess_v7.h5",
        "synth_cache":      d / "cache_synth_v7.h5",
        "synth_cache_shards": d / "cache_synth_v7_shards",
        # real network inputs, rebuilt from zero-based timestamps
        "real_cache":       d / "cache_real_t0.h5",
        "real_ch1_shards":  d / "ch1_shards_real_t0",
        # periodogram-tokens ablation only: the same caches with a periodogram column
        "synth_ls_cache":   d / "cache_synth_v7_ls.h5",
        "real_ls_cache":    d / "cache_real_t0_ls.h5",
        # class-blind control (generator run with FP_UNIFORM_LOGP=1)
        "uniform_generator": d / "generator_v7_uniformP",
        "uniform_h5":       d / "synth_uniformP_v7.h5",
        # retrained published estimators
        "baselines":        d / "baselines",
    }
    if name not in locations:
        raise KeyError(f"unknown artifact {name!r}; known: {sorted(locations)}")
    return locations[name]


_ROOT_TOKENS = {
    "${data_root}": data_root,
    "${output_root}": output_root,
    "${project_root}": lambda: PROJECT_ROOT,
}


def resolve_roots(value):
    """Recursively substitute ``${...}`` root tokens in a parsed config."""
    if isinstance(value, dict):
        return {k: resolve_roots(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_roots(v) for v in value]
    if isinstance(value, str):
        for token, getter in _ROOT_TOKENS.items():
            if token in value:
                value = value.replace(token, str(getter()))
        return value
    return value
