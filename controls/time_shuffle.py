"""
Time-destroyed control: permute each light curve's magnitudes across its own timestamps
(same sampling, same magnitude distribution, no temporal order), rebuild both dm-dt
channels with the production feature code, and predict.  If the network were reading the
class and regressing to its period prior, accuracy would survive; if it reads recurrence,
accuracy falls to the prior-only level.  The unshuffled curves go through the same code
as a check.

  python time_shuffle.py <run_config.yaml> <best.pt> <out.parquet> [n_per_class]
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))   # release root
from dmdt_period import paths  # noqa: E402
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dmdt_period.data.features import (  # noqa: E402
    features_fused, fused_families, load_cfg, prep_fused)
from dmdt_period.eval_real import _apply_ch1_power  # noqa: E402
from dmdt_period.model.dmdtnet import DmdtViT, ViTConfig  # noqa: E402

SYN_H5 = str(paths.artifact("synth_h5"))
REAL_H5 = str(paths.artifact("real_bank"))
HOLD = str(paths.artifact("holdout"))
CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]

cfg_path, ckpt, out = sys.argv[1:4]
NPC = int(sys.argv[4]) if len(sys.argv) > 4 else 100
rng = np.random.default_rng(0)
dev = torch.device("cuda:0")
y = yaml.safe_load(open(cfg_path)); y["model"]["num_classes"] = 10
power = float(y["dataloader"]["ch1_power"]); chsel = y["dataloader"].get("channel_select")
model = DmdtViT(ViTConfig(**y["model"]))
model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model_state_dict"]); model.to(dev).eval()
fcfg = load_cfg(); fams = fused_families(fcfg)
freqs = torch.as_tensor(fcfg.ls.frequencies, dtype=torch.float64, device=dev)

# --- the curves: synthetic test (template-disjoint) and real hold-out, n per class
syn = np.load(Path(ckpt).parents[1] / "synth_test_logits.npz", allow_pickle=True)
with h5py.File(SYN_H5, "r") as f:
    sids = f["metadata/ground_truth/sample_id"].asstr()[:]
sd = pd.DataFrame({"gid": syn["global_id"], "cls": syn["cls"].astype(str), "P": syn["true_period"]})
sd = sd.groupby("cls", group_keys=False).apply(lambda h: h.sample(min(NPC, len(h)), random_state=0))
hold = pd.read_parquet(HOLD)
with h5py.File(REAL_H5, "r") as f:
    g = f["metadata/ground_truth"]
    rmap = pd.DataFrame({"sid": g["sample_id"].asstr()[:], "cls": g["table5_type"].asstr()[:], "P": g["period"][:]})
rd = rmap[rmap.sid.isin(hold.sample_id) & rmap.cls.isin(CLASSES) & (rmap.P < 27)]
rd = rd.groupby("cls", group_keys=False).apply(lambda h: h.sample(min(NPC, len(h)), random_state=0))

jobs = [("synth", c, P, ("syn", s)) for c, P, s in zip(sd.cls, sd.P, sids[sd.gid.values])] + \
       [("real", c, P, ("real", s)) for c, P, s in zip(rd.cls, rd.P, rd.sid)]
fs, fr = h5py.File(SYN_H5, "r"), h5py.File(REAL_H5, "r")
rows = []
with torch.no_grad():
    for k, (src, c, P, (kind, sid)) in enumerate(jobs):
        grp = fs[c][sid] if kind == "syn" else fr["lightcurves"][sid]
        t, m = grp["time"][:], grp["mag"][:]
        ok = np.isfinite(t) & np.isfinite(m); t, m = t[ok], m[ok]
        preds = {}
        for mode in ("ordered", "shuffled"):
            mm = m if mode == "ordered" else m[rng.permutation(m.size)]
            hist, _, _ = features_fused(prep_fused(t, mm, fams), P, fcfg, fams, freqs, dev)
            x = _apply_ch1_power(hist[0], hist[1], power)[None]
            x = torch.from_numpy(x).to(dev)
            if chsel is not None:
                x = x[:, list(chsel)]
            o = model(x, torch.zeros(1, 512, device=dev))
            preds[mode] = float(10 ** o["period_pred"].item())
        rows.append({"set": src, "cls": c, "P": P, **{f"P_{k_}": v for k_, v in preds.items()}})
        if k % 200 == 0:
            print(k, len(jobs), flush=True)
d = pd.DataFrame(rows); d.to_parquet(out)
for s_, h in d.groupby("set"):
    for mode in ("ordered", "shuffled"):
        r = np.abs(h[f"P_{mode}"] / h.P - 1)
        print(f"{s_:6s} {mode:9s} n={len(h)} w10={np.mean(r <= .1):.3f} MAE={np.mean(np.abs(np.log10(h[f'P_{mode}'] / h.P))):.3f}")
