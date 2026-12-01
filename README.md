# Can We Regress Periods from Differential Representations?

Code for the paper *Can We Regress Periods from Differential Representations?*
by Tejas Lohia\*, Matthew Graham, Pavlos Protopapas and Ashish Mahabal\* (\*equal contribution).

Paper: arXiv:XXXX.XXXXX

## Overview

Period estimation is usually a search: candidate periods are scored against the data and the
best one wins. This repository regresses the period directly instead, from a representation
that never scores a trial period.

1. **dm-dt image.** Every pair of observations contributes its time difference Δt and value
   difference Δm. The pairs are binned on a logarithmic Δt axis into two channels: a density
   channel and a wavelet channel. A periodic signal leaves bands at multiples of the period,
   and changing the period shifts the bands along the lag axis.
2. **Network.** A convolutional stem and a transformer read the image and output a
   distribution over log period (HL-Gauss head), with auxiliary class losses.
3. **Second stage.** A harmonic test and a Gauss-Newton polish refine the network's estimate
   without searching a grid of trial periods.
4. **Evaluation on real data.** The period is scored by how tightly it folds the observed
   light curve: the Stellingwerf θ statistic with 15 phase bins, averaged over 96 bin origins.

Headline results from the paper, with the mean ± s.d. over three seeds:

| Setting | Result |
|---|---|
| Synthetic TESS test set | 0.942 ± 0.001 of periods within 10%, MAE in log₁₀ P 0.0168 ± 0.0005 |
| Real TESS hold-out | the period folds tighter than the reference period for 59.7% of the recordings the reference folds |

## Installation

```
git clone https://github.com/AshishMahabal/PeriodRegression.git
cd PeriodRegression
pip install -r requirements.txt
```

The dm-dt kernels need a CUDA GPU (PyTorch with Triton). A training run takes about
2.5 hours on one 48 GB GPU.

## Data

Data and outputs are not stored in this repository. Every path resolves through
`dmdt_period/paths.py`:

```
export DMDT_DATA_ROOT=/path/to/data       # light curves and network-input caches
export DMDT_OUTPUT_ROOT=/path/to/outputs  # checkpoints, predictions, reports
```

The same keys can be set in `configs/reproduction.yaml`. Without either, the roots default to
`reproduction_data/` and `reproduction_outputs/` in the repository. Config files use the
tokens `${data_root}`, `${output_root}` and `${project_root}`.

- **Synthetic training corpus.** Difficulty-calibrated TESS light curves with exact periods
  (Lohia & Mahabal 2026, [Zenodo record 23195170](https://zenodo.org/records/23195170)).
  `dmdt_period/data/convert.py` converts it to the training layout.
- **Real TESS light curves.** One sector per star, stored as `tess_combined.h5` under the data
  root. They are not redistributed here.

`paths.artifact(name)` lists every file a script expects under the data root.

## Pipeline

Each script documents its arguments in its docstring and with `--help`.

| Step | Script |
|---|---|
| Convert the synthetic corpus | `dmdt_period/data/convert.py` (then `--verify`) |
| Build network inputs (synthetic) | `dmdt_period/data/build_cache.py build`, then `assemble` and `check` |
| Build network inputs (real) | `dmdt_period/data/build_real_cache.py` |
| Train | `python dmdt_period/train.py --config configs/v7_seed42.yaml` |
| First-stage periods on real recordings | `python dmdt_period/eval_real.py --checkpoint <run>/checkpoints/best.pt --config <run config>` |
| Second stage | `python stage2/run.py --source real --stage1 <predictions.csv> --out <out.parquet> --cfg stage2/runs/frozen_rung.json` |
| Fold statistic and fold win on the hold-out | `python stage2/score_real.py`, `python controls/fold_arms.py` |
| Figures | `python figures/make_figs.py` |

The headline model is `configs/v7_seed{42,00,01}.yaml` (three seeds). The ablation arms are
in `configs/abl/`: density only, wavelet only, periodogram tokens, structure-function tokens,
no auxiliary losses, scalar head and random positional initialization, each with three seeds.

## Repository layout

| Path | Contents | Paper |
|---|---|---|
| `dmdt_period/data/features.py`, `gpu_ops.py`, `ch1_fused.py`, `build_ch1_full_gpu.py` | Density and wavelet channels of the dm-dt image | Sec. 3, App. B |
| `dmdt_period/data/build_cache.py`, `build_real_cache.py`, `make_dataloader.py` | Network-input caches and data loading | |
| `dmdt_period/data/convert.py` | Synthetic corpus to training layout | App. C |
| `dmdt_period/model/dmdtnet.py`, `losses.py` | Network, HL-Gauss period head, class losses | Sec. 5, App. D |
| `dmdt_period/train.py`, `processor/` | Training loop and metrics | |
| `dmdt_period/eval_real.py` | Inference on real recordings | |
| `dmdt_period/fold/pdm.py` | Fold statistic θ (15 bins, 96 origins) | App. G |
| `stage2/` | Harmonic test and Gauss-Newton polish, with frozen thresholds in `stage2/runs/` | Sec. 6, App. E |
| `configs/` | Headline model and ablation arms | App. J |
| `controls/` | Time-order, class-prior, class-blind and class-head controls, fold arms | App. J, L, M |
| `baselines/` | Retrained published learned estimators (see `baselines/README.md`) | App. K |
| `figures/make_figs.py` | Figures of the main paper | |

## License

The code in this repository is released under the Apache License 2.0 (`LICENSE`). Files in
`baselines/` copied from other projects keep their original licenses, listed in
`baselines/README.md`.

## Citation

```bibtex
@article{lohia2026regress,
  title   = {Can We Regress Periods from Differential Representations?},
  author  = {Lohia, Tejas and Graham, Matthew and Protopapas, Pavlos and Mahabal, Ashish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
