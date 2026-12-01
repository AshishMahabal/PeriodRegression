# Retrained published estimators

These scripts retrain published learned period estimators from scratch on the same TESS
corpus, split and target range as the dm-dt model (Appendix K of the paper).

| Path | Method |
|---|---|
| `build_binned.py` | 10-minute binned light curves shared by the sequence baselines |
| `seqbase/train_seq.py` | Blancato et al. (2022) 1-D CNN and Kamai & Perets (2025) LightPred |
| `claytor/` | Claytor et al. (2022) CNN on light-curve maps |
| `summarize.py` | Collects the scores of every baseline into one table |

## Third-party code

Some files are verbatim copies of upstream code. They keep their original licenses, which
are separate from the Apache-2.0 license of the rest of this repository.

| Files | Source | License |
|---|---|---|
| `seqbase/lightpred_models_published.py`, `seqbase/Astroconf/` | [lightPred](https://github.com/IlayMalinyak/lightPred), Kamai & Perets (2025). Its `Astroconf` folder is based on [Astroconformer](https://github.com/panjiashu/Astroconformer), Pan et al. (2024). | MIT, Copyright (c) 2024 Ilay Kamai & Hagai Perets |
| `seqbase/theia_model_published.py` | [theia-net](https://github.com/kblancato/theia-net), Blancato et al. (2022) | MIT |

### Claytor et al. (2022) model file

`claytor/train.py` imports `ConvNet` and `Laplacian_NLL` from `claytor/model_published.py`.
That file is a verbatim copy of the model definition in the authors' `asas-sn-cnn` code
(step `2-train-cnn`), and it is not redistributed here. To run this baseline, copy those two
definitions from the authors' release into `claytor/model_published.py`.
