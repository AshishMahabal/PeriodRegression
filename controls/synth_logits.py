"""Period / class logits on the v7 synthetic test split (template-disjoint) for any trained run.

  python synth_logits.py <run_config.yaml> <best.pt> <out.npz>
"""
import sys
import h5py
import numpy as np
import torch
import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dmdt_period.data.make_dataloader import LoaderConfig, build_dataloaders
from dmdt_period.model.dmdtnet import DmdtViT, ViTConfig

cfg, ckpt, out = sys.argv[1:4]
y = yaml.safe_load(open(cfg))
lc = LoaderConfig.from_yaml(cfg); lc.num_workers = 6
_, _, test = build_dataloaders(lc)
dev = torch.device("cuda:0")
y["model"]["num_classes"] = 10
m = DmdtViT(ViTConfig(**y["model"]))
m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model_state_dict"]); m.to(dev).eval()
g, lp, pl, al, pp = [], [], [], [], []
with torch.no_grad():
    for b in test:
        kw = {"raw": (b["times_raw"].to(dev), b["mag"].to(dev), b["obs_mask"].to(dev))} if "times_raw" in b else {}
        o = m(b["histogram"].to(dev), b["ls_spectrum"].to(dev), **kw)
        g.append(b["global_id"].numpy()); lp.append(b["period"].numpy())
        pp.append(o["period_pred"].squeeze(1).float().cpu().numpy()); al.append(o["aux_logits"].float().cpu().numpy())
        if "period_logits" in o:                       # scalar-head models have no distribution
            pl.append(o["period_logits"].half().cpu().numpy())
g = np.concatenate(g)
with h5py.File(y["dataloader"]["h5_path"], "r") as f:
    gt = f["metadata/ground_truth"]
    cls = gt["waveform"].asstr()[:][g]; tid = gt["template_id"][:][g]
extra = {"period_logits": np.concatenate(pl)} if pl else {}
np.savez_compressed(out, global_id=g, true_period=10 ** np.concatenate(lp), cls=cls, template_id=tid,
                    pred_log10=np.concatenate(pp), aux_logits=np.concatenate(al), **extra)
print(out, len(g))
