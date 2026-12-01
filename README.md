<div align="center">

# Can We Regress Periods from Differential Representations?

**Tejas Lohia**<sup>1,2,\*</sup> · **Matthew Graham**<sup>2</sup> · **Pavlos Protopapas**<sup>3</sup> · **Ashish Mahabal**<sup>2,\*</sup>

<sup>1</sup>IIT Gandhinagar · <sup>2</sup>Caltech · <sup>3</sup>Harvard University · <sup>\*</sup>Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)

<img src="assets/dmdt_example.png" width="60%" alt="dm-dt image of a periodic series">

**Period estimation without a search.** All pairs of observations form a dm-dt image whose bands
sit at multiples of the period, and a network regresses the period directly from it.

</div>

## Overview

- **Grid-free:** no trial periods are scored or folded at any stage.
- **Works on irregular sampling:** the image is built from pairs, so gaps and uneven spacing need no resampling.
- **94.2%** of periods within 10% on synthetic data, against 59.9% for a periodogram.
- **Transfers** to video repetition counting, tide gauges, circadian rhythms and a second survey.

## Examples

<img src="assets/examples.png" width="100%" alt="Series, dm-dt image, network output and fold for three real recordings">

<sub>Three real hold-out recordings. Left to right: the series, its dm-dt image (triangles at P, 2P, 3P), the
network's distribution over the period, and the fold at the predicted period (θ: lower is tighter).</sub>

## Method

<img src="assets/architecture.png" width="100%" alt="Architecture overview">

<sub>The two-channel dm-dt image (pair density and wavelet power) is encoded by a convolutional stem and a
transformer. The `[PERIOD]` token is decoded by a distributional head over log-period bins. A short
second stage, with no learned parameters, picks the harmonic and polishes the estimate.</sub>

## Results

| Method | Synthetic w10 ↑ | Synthetic MAE ↓ | Real fold win ↑ |
|---|:---:|:---:|:---:|
| Lomb-Scargle (1 term) | 0.599 | 0.240 | – |
| LightPred, retrained | 0.885 | 0.030 | 0.546 |
| Periodogram input, same network | 0.909 | 0.025 | 0.538 |
| **dm-dt (ours)** | **0.942** | **0.017** | **0.597** |

<sub>w10: fraction within 10% of the true period. MAE in log₁₀ P. Fold win: on real hold-out recordings,
how often the predicted period lands on the reference harmonic and folds tighter. dm-dt: mean of three seeds.</sub>

<details>
<summary><b>Full comparison</b></summary>

| Method | Synthetic w10 ↑ | Synthetic MAE ↓ | Real fold win ↑ | Real agreement |
|---|:---:|:---:|:---:|:---:|
| Lomb-Scargle (1 term) | 0.599 | 0.240 | – | 0.815 |
| Lomb-Scargle (2 terms) | 0.626 | 0.255 | – | 0.523 |
| Blancato et al., retrained | 0.213 | 0.111 | 0.344 | 0.215 |
| Claytor/Schochet, retrained | 0.733 | 0.054 | 0.479 | 0.381 |
| LightPred, retrained | 0.885 | 0.030 | 0.546 | 0.520 |
| Periodogram input, same network | 0.909 ± 0.007 | 0.025 | 0.538 ± 0.016 | 0.501 |
| **dm-dt, two channels (headline)** | **0.942 ± 0.001** | **0.017** | 0.597 ± 0.011 | 0.605 ± 0.014 |
| dm-dt, density only (ablation) | 0.937 ± 0.002 | 0.020 | **0.655 ± 0.002** | 0.685 ± 0.005 |

Real agreement is the fraction within 10% of the reference period. The reference periods are periodogram
peaks, so this column favours the periodogram and is not an accuracy.
</details>

<details>
<summary><b>Other domains</b></summary>

| Data | Measure | dm-dt | Best other |
|---|---|:---:|:---:|
| Survey 2, 90 d | fold win ↑ | **0.852** | 0.688 (LS) |
| Survey 2, 25% of points | fold win ↑ | **0.753** | 0.652 (LS) |
| Survey 2, first 27 d | fold win ↑ | 0.184 | 0.172 (LS) |
| Tides, 60 d | tighter / looser vs. LS | **1,017** / 752 | |
| Tides, 60 d | tighter / looser vs. harmonic LS | **770** / 731 | |
| Circadian (TimeTrial), 2 h | ROC-AUC ↑ | **0.966** | 0.931 (ARSER) |
| QUVA (video) | MAE ↓ / OBO ↑ | **0.311** / **0.563** | 0.495 / 0.250 |
| UCFRep (video) | MAE ↓ / OBO ↑ | 0.608 / **0.457** | **0.461** / 0.333 |

Video: trained on RepCount only, no fine-tuning; best other is FRRC. LS: Lomb-Scargle. OBO: off-by-one accuracy.
</details>

<details>
<summary><b>Ablations</b></summary>

| Variant | Synthetic w10 ↑ | Synthetic MAE ↓ | Real fold win ↑ | Real agreement |
|---|:---:|:---:|:---:|:---:|
| Two channels (headline) | **0.942 ± 0.001** | **0.0168** | 0.597 ± 0.011 | 0.608 ± 0.012 |
| Density only | 0.937 ± 0.002 | 0.0199 | **0.655 ± 0.002** | **0.692 ± 0.004** |
| Wavelet only | 0.934 ± 0.002 | 0.0175 | 0.566 ± 0.013 | 0.574 ± 0.008 |
| Periodogram tokens | 0.909 ± 0.007 | 0.0248 | 0.538 ± 0.016 | 0.511 ± 0.023 |
| Structure-function tokens | 0.918 ± 0.003 | 0.0262 | 0.619 ± 0.009 | 0.642 ± 0.004 |
| No auxiliary losses | 0.939 ± 0.000 | 0.0179 | 0.606 ± 0.008 | 0.618 ± 0.003 |
| Scalar head (Huber) | 0.844 ± 0.004 | 0.0317 | 0.455 ± 0.005 | 0.389 ± 0.006 |
| Random positional init. | **0.942 ± 0.000** | 0.0169 | 0.603 ± 0.004 | 0.618 ± 0.004 |
</details>

## Gallery

<details>
<summary><b>dm-dt images, one per class</b></summary>
<img src="assets/gallery_dmdt.png" width="100%" alt="dm-dt images per class">
</details>

<details>
<summary><b>Folds at the predicted period</b></summary>
<img src="assets/gallery_folds.png" width="100%" alt="Folds at the predicted period">
</details>

<details>
<summary><b>Attribution maps</b></summary>
<img src="assets/gallery_attribution.png" width="100%" alt="Attribution maps">
</details>

<details>
<summary><b>Predicted distributions</b></summary>
<img src="assets/gallery_posterior.png" width="100%" alt="Predicted period distributions">
</details>

<details>
<summary><b>Other domains</b></summary>
<img src="assets/gallery_domains.png" width="100%" alt="Other domains">
</details>

## Getting started

```bash
git clone https://github.com/AshishMahabal/PeriodRegression.git
cd PeriodRegression
pip install -r requirements.txt

export DMDT_DATA_ROOT=/path/to/data       # series and network-input caches
export DMDT_OUTPUT_ROOT=/path/to/outputs  # checkpoints and predictions

python dmdt_period/train.py --config configs/v7_seed42.yaml
```

Needs a CUDA GPU; one training run takes about 2.5 h on a 48 GB card. The synthetic training corpus is on
[Zenodo (record 23195170)](https://zenodo.org/records/23195170).

<details>
<summary><b>Full pipeline</b></summary>

```bash
python dmdt_period/data/convert.py                # synthetic corpus -> training layout
python dmdt_period/data/build_cache.py build      # network inputs (then: assemble, check)
python dmdt_period/data/build_real_cache.py       # real-recording inputs
python dmdt_period/train.py --config configs/v7_seed42.yaml
python dmdt_period/eval_real.py --checkpoint <run>/checkpoints/best.pt --config <run config>
python stage2/run.py --source real --stage1 <predictions.csv> --out <real.parquet> --cfg stage2/runs/frozen_rung.json
python stage2/score_real.py && python controls/fold_arms.py
```

Each script documents its arguments with `--help`. Ablation configs are in `configs/abl/`, controls in
`controls/`, retrained baselines in `baselines/`. Data paths resolve through `dmdt_period/paths.py`.
</details>

<details>
<summary><b>Repository structure</b></summary>

```
dmdt_period/   data (dm-dt channels, caches), model, training, inference, fold statistic
stage2/        harmonic test and Gauss-Newton polish
configs/       headline model (3 seeds) and ablation arms
controls/      control experiments and fold scoring
baselines/     retrained published estimators
figures/       paper figures
```
</details>

## Citation

```bibtex
@article{lohia2026regress,
  title   = {Can We Regress Periods from Differential Representations?},
  author  = {Lohia, Tejas and Graham, Matthew and Protopapas, Pavlos and Mahabal, Ashish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

Code released under [Apache 2.0](LICENSE). Third-party files in `baselines/` keep their own licenses.
