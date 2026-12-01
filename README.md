<div align="center">

# Can We Regress Periods from Differential Representations?

**Tejas Lohia**<sup>1,2,\*</sup> · **Matthew Graham**<sup>2</sup> · **Pavlos Protopapas**<sup>3</sup> · **Ashish Mahabal**<sup>2,\*</sup>

<sup>1</sup>Indian Institute of Technology Gandhinagar · <sup>2</sup>California Institute of Technology · <sup>3</sup>Harvard University
<br><sup>\*</sup>Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg)

<img src="assets/dmdt_example.png" width="62%" alt="dm-dt image of a periodic series">

*Every pair of observations contributes one point (Δt, Δm). At lags that are multiples of the
period, Δm contracts and the image shows bands. Changing the period shifts the bands along the
logarithmic lag axis, so period estimation becomes a spatial pattern-recognition problem.*

</div>

---

## TL;DR

Period estimation is almost always a **search**: a grid of candidate periods is scored against
the data and the best one wins, so the answer is limited by the grid. We regress the period
**directly** from a pairwise **dm-dt image** of the observations, which never scores a trial
period. A convolutional-transformer network trained only on synthetic signals with exact
periods beats periodograms and retrained published learned estimators on synthetic data, and
folds real recordings tighter than the retrained models. The same image and network transfer
to **video repetition counting**, a **second survey of irregular recordings**, **tide gauges**
and **circadian gene expression**.

## Examples

<div align="center">
<img src="assets/examples.png" width="100%" alt="Three real recordings: series, dm-dt image, network output and fold at the predicted period">
</div>

Three real recordings from the hold-out set, from three different classes, picked by the same
fixed rule as the paper's gallery. From left to right:

1. **Series.** One irregularly sampled 27-day recording, coloured by observation time.
2. **dm-dt image.** All pairs of observations. Triangles mark P, 2P and 3P of the predicted
   period, and the bands of the image sit at these lags.
3. **Network output.** The distribution over the period, with the final predicted period (solid)
   and the reference period (dashed).
4. **Fold.** The series folded at the predicted period. θ is the phase dispersion at the
   predicted period and θ<sub>ref</sub> at the reference period; lower means a tighter fold.

## Highlights

- **Grid-free.** No stage folds the data at, or scores it against, a set of trial periods. The
  network outputs a distribution over log period, and a short second stage only checks whether
  a small multiple or fraction of the estimate fits better.
- **Accurate.** On synthetic irregularly sampled series the model places **94.2%** of periods within 10%
  of the truth, against **59.9%** for a Lomb-Scargle periodogram and **88.5%** for the best
  retrained published model.
- **Tighter folds on real data.** On real recordings, where no true period exists, the
  refined period folds the series tighter than the reference period for **59.7%** of the
  recordings the reference folds, and for **82.8%** of those on the reference harmonic.
- **Reads the right evidence.** Attribution and deletion experiments show that the prediction
  relies on the band regions of the image. Shuffling the time order drops accuracy from 0.945
  to 0.038.
- **Calibrated reject option.** The width of the predicted distribution ranks errors with an
  AUROC of 0.91 on synthetic and 0.72 on real data.
- **Fast.** About 14 ms per recording for the image on one GPU, 0.5 ms for the network and
  10.9 ms for the second stage.

## Method

<div align="center">
<img src="assets/architecture.png" width="92%" alt="Architecture overview">
</div>

1. **dm-dt image.** All pairs (i < j) of a recording are binned by Δt on a logarithmic axis and
   by Δm into a 64 × 128 image with two channels: the **pair density** and a **wavelet channel**
   (mean wavelet power per pair).
2. **Network.** A convolutional stem cuts the image into patches and a transformer relates
   their positions along the lag axis. The `[PERIOD]` token is decoded by a **distributional
   (HL-Gauss) head over log-period bins**, and `[CLS]` carries auxiliary class losses used only
   in training.
3. **Second stage.** A harmonic test decides whether a small multiple or fraction of the
   estimate fits the data better, and a Gauss-Newton polish sharpens it. This stage has no
   learned parameters and searches no grid.
4. **Evaluation on real data.** Real periods come from search methods and need not be correct,
   so the main real-data measure is **fold quality**: the phase-dispersion statistic θ
   (15 bins, averaged over 96 bin origins) of the recording folded at the period. Lower θ
   means a tighter fold.

## Results

### Irregularly sampled series (primary benchmark)

Synthetic: 14,742 test series from templates never seen in training. Real: 68,990 recordings
from a public time-domain survey, with a hold-out of 6,753 that no part of the synthetic
generator used. Means ±
s.d. over three seeds. Retrained published models use one seed.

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

- **w10**: fraction of periods within 10% of the truth. **MAE**: mean absolute error in log₁₀ P.
- **Fold win**: among hold-out recordings that the reference period folds (θ < 0.7, 4,161
  recordings), the fraction where the refined period lies within 10% of the reference and folds
  tighter.
- **Real agreement**: fraction within 10% of the reference period. The reference periods are
  the highest Lomb-Scargle peak of each recording, so this column rewards reproducing a
  periodogram and is not an accuracy.

### Other domains

The same image and network, applied without a domain-specific architecture.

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

Survey 2 is a second set of irregular recordings: the model is fine-tuned on its reference
periods and scored over the 2,204 recordings the reference folds; the thinned rows are not
retrained. Video is trained on RepCount only and evaluated without
fine-tuning; "best other" is FRRC, the lowest published MAE among exemplar-free counters
trained on RepCount. LS: Lomb-Scargle; OBO: off-by-one accuracy.

### Ablations

Three seeds per arm. Real agreement on all 68,990 recordings, fold win on the hold-out.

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

The two-dimensional pair density beats a periodogram and a structure function under identical
supervision, and the distributional head matters most.

## Gallery

<details open>
<summary><b>dm-dt images of one real recording per class</b> (triangles mark P*, 2P* and 3P* of the reference period)</summary>
<br>
<img src="assets/gallery_dmdt.png" width="100%" alt="dm-dt images per class">
</details>

<details open>
<summary><b>Real recordings folded at the predicted period</b> (θ: model, θ*: reference; colour: observation time)</summary>
<br>
<img src="assets/gallery_folds.png" width="100%" alt="Folds at the predicted period">
</details>

<details>
<summary><b>Integrated-gradient attribution concentrates on the band columns</b></summary>
<br>
<img src="assets/gallery_attribution.png" width="100%" alt="Attribution maps">
</details>

<details>
<summary><b>Predicted distributions over the period</b></summary>
<br>
<img src="assets/gallery_posterior.png" width="100%" alt="Predicted period distributions">
</details>

<details>
<summary><b>Other domains: video, tides, a second survey, circadian genes</b></summary>
<br>
<img src="assets/gallery_domains.png" width="100%" alt="Other domains">
</details>

## Installation

```bash
git clone https://github.com/AshishMahabal/PeriodRegression.git
cd PeriodRegression
pip install -r requirements.txt
```

Requires Python ≥ 3.9 and a CUDA GPU (the dm-dt kernels use PyTorch with Triton). A training
run takes about 2.5 hours on one 48 GB GPU.

## Data

Data and outputs are not stored in the repository. All paths resolve through
[`dmdt_period/paths.py`](dmdt_period/paths.py):

```bash
export DMDT_DATA_ROOT=/path/to/data       # raw series and network-input caches
export DMDT_OUTPUT_ROOT=/path/to/outputs  # checkpoints, predictions, reports
```

The same keys can be set in [`configs/reproduction.yaml`](configs/reproduction.yaml); without
either, the roots default to `reproduction_data/` and `reproduction_outputs/`. Config files use
the tokens `${data_root}`, `${output_root}` and `${project_root}`.

| Input | Source |
|---|---|
| Synthetic training corpus | Difficulty-calibrated synthetic series with exact periods (Lohia & Mahabal 2026, [Zenodo record 23195170](https://zenodo.org/records/23195170)). [`dmdt_period/data/convert.py`](dmdt_period/data/convert.py) converts it to the training layout. |
| Real recordings | The real-recording file `paths.artifact("real_bank")` under the data root. Not redistributed here. |

`paths.artifact(name)` lists every file the scripts expect under the data root.

## Reproducing the paper

Each script documents its arguments in its docstring and with `--help`.

```bash
# 1. Synthetic corpus -> training layout -> network inputs
python dmdt_period/data/convert.py && python dmdt_period/data/convert.py --verify
python dmdt_period/data/build_cache.py build      # then: assemble, check
python dmdt_period/data/build_real_cache.py       # real-recording inputs

# 2. Train the headline model (three seeds: v7_seed42, v7_seed00, v7_seed01)
python dmdt_period/train.py --config configs/v7_seed42.yaml

# 3. First-stage periods on real recordings
python dmdt_period/eval_real.py --checkpoint <run>/checkpoints/best.pt --config <run config>

# 4. Second stage with the frozen thresholds
python stage2/run.py --source real --stage1 <predictions.csv> --out <real.parquet> \
       --cfg stage2/runs/frozen_rung.json

# 5. Fold statistic and fold win on the hold-out
python stage2/score_real.py
python controls/fold_arms.py
```

| Experiment | Where |
|---|---|
| Ablation arms (density only, wavelet only, periodogram tokens, structure-function tokens, no auxiliary losses, scalar head, random positional init.) | [`configs/abl/`](configs/abl/), three seeds each |
| Time-order, class-prior, class-blind and class-head controls | [`controls/`](controls/) |
| Retrained published estimators | [`baselines/`](baselines/) |
| Main-paper figures | [`figures/make_figs.py`](figures/make_figs.py) |

## Repository structure

```
PeriodRegression/
├── dmdt_period/
│   ├── data/          # dm-dt channels (features, gpu_ops, ch1_fused), caches, data loading
│   ├── model/         # network and HL-Gauss period head (dmdtnet.py, losses.py)
│   ├── processor/     # training loop and metrics
│   ├── fold/          # fold statistic θ (pdm.py), input cleaning
│   ├── train.py       # training entry point
│   ├── eval_real.py   # inference on real recordings
│   └── paths.py       # data and output roots
├── stage2/            # harmonic test and Gauss-Newton polish, frozen thresholds in runs/
├── configs/           # headline model (3 seeds) and ablation arms (configs/abl/)
├── controls/          # controls and fold-arm scoring
├── baselines/         # retrained published estimators (see baselines/README.md)
├── figures/           # main-paper figures
└── assets/            # README images
```

| Path | Paper |
|---|---|
| `dmdt_period/data/` | Sec. 3, App. B, App. C |
| `dmdt_period/model/` | Sec. 5, App. D |
| `stage2/` | Sec. 6, App. E |
| `dmdt_period/fold/pdm.py` | App. G |
| `configs/abl/` | App. J |
| `baselines/` | App. K |
| `controls/` | App. J, L, M |

## Citation

If you find this work useful, please cite:

```bibtex
@article{lohia2026regress,
  title   = {Can We Regress Periods from Differential Representations?},
  author  = {Lohia, Tejas and Graham, Matthew and Protopapas, Pavlos and Mahabal, Ashish},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). Files in `baselines/` copied
from other projects keep their original licenses, listed in
[`baselines/README.md`](baselines/README.md).
