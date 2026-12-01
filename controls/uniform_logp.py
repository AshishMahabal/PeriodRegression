"""
Class-blind periods: every trained model on synthetic curves whose period is drawn uniformly
in log P over the whole label range (0.02-27 d), independent of class.

Curves: s5_resynth with FP_UNIFORM_LOGP=1 (outputs_v7_uniformP/synth_uniformP.h5), same generator,
knobs and donors as synth_v7, restricted to TEST-split templates (never seen in training).
A model that reads the class and regresses to the class prior fails wherever the period lies
outside that prior; a model that reads recurrence does not.

  python uniform_logp.py features     # convert + build dm-dt/LS features once (GPU)  -> uniformP_features.npz
  python uniform_logp.py score        # score every finished run                     -> UNIFORM_LOGP.md
"""
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
HERE = Path(__file__).resolve().parent
B = HERE.parent
M9 = B.parent
FPU = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data") + "/generator/final_pipeline/outputs_v7_uniformP")
CONV = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data")) / "synth_uniformP_v7.h5"
FEAT = HERE / "uniformP_features.npz"
SYN_H5 = Path(__import__("os").environ.get("DMDT_DATA_ROOT", "reproduction_data")) / "synth_tess_v7.h5"
CLASSES = ["Cepheids", "DSCT", "EA", "EB", "EW", "GCAS", "HADS", "ROT", "RRab", "RRcd"]
PY = __import__("sys").executable


def features():
    if not CONV.exists():
        subprocess.run([PY, str(M9 / "datasets/synthetic/convert_synthv6.py"), "--synth", str(FPU / "synth_uniformP.h5"),
                        "--donors", str(FPU / "donors.h5"), "--out", str(CONV)], check=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    from dmdt_period.data.features import (
        features_fused, fused_families, load_cfg, prep_fused)
    test_tid = set(np.load(B / "v7_seed42/synth_test_logits.npz", allow_pickle=True)["template_id"].tolist())
    with h5py.File(CONV, "r") as f:
        g = f["metadata/ground_truth"]
        sid = g["sample_id"].asstr()[:]; cls = g["waveform"].asstr()[:]; P = g["period"][:]; tid = g["template_id"][:]
    sel = np.where(np.isin(tid, list(test_tid)))[0]
    print(f"{len(sel):,} of {len(sid):,} curves use test-split templates", flush=True)
    dev = torch.device("cuda:0"); cfg = load_cfg(); fams = fused_families(cfg)
    freqs = torch.as_tensor(cfg.ls.frequencies, dtype=torch.float64, device=dev)
    H = np.zeros((len(sel), 2, 64, 128), np.float16); LS = np.zeros((len(sel), 512), np.float32)
    with h5py.File(CONV, "r") as f:
        for k, i in enumerate(sel):
            grp = f[cls[i]][sid[i]]
            H[k], LS[k], _ = features_fused(prep_fused(grp["time"][:], grp["mag"][:], fams), P[i], cfg, fams, freqs, dev)
            if k % 1000 == 0:
                print(k, flush=True)
    np.savez_compressed(FEAT, hist=H, ls=LS, P=P[sel], cls=cls[sel], tid=tid[sel])


def runs():
    out = []
    for s in ("42", "00", "01"):
        if (B / f"v7_seed{s}/checkpoints/best.pt").exists():
            out.append((f"full s{s}", B / f"v7_seed{s}.yaml", B / f"v7_seed{s}/checkpoints/best.pt"))
    for ck in sorted((B / "abl").glob("v7abl_*/checkpoints/best.pt")):
        n = ck.parents[1].name
        out.append((n.replace("v7abl_", ""), B / f"abl/{n}.yaml", ck))
    return out


def score():
    from dmdt_period.model.dmdtnet import DmdtViT, ViTConfig
    d = np.load(FEAT, allow_pickle=True)
    H, LS, P, cls = d["hist"], d["ls"], d["P"], d["cls"].astype(str)
    # class training prior support: 1st-99th percentile of the class's synth_v7 labels
    with h5py.File(SYN_H5, "r") as f:
        g = f["metadata/ground_truth"]; tp = g["period"][:]; tc = g["waveform"].asstr()[:]
    sup = {c: np.percentile(tp[tc == c], [1, 99]) for c in CLASSES}
    inside = np.array([sup[c][0] <= p <= sup[c][1] for c, p in zip(cls, P)])
    prior_med = np.array([np.median(tp[tc == c]) for c in cls])
    dev = torch.device("cuda:0")
    rows, per = [], {}
    r0 = np.abs(prior_med / P - 1) <= .1
    rows.append(["class prior median (true class)", f"{r0.mean():.3f}", f"{r0[inside].mean():.3f}", f"{r0[~inside].mean():.3f}"])
    for name, yml, ck in runs():
        y = yaml.safe_load(open(yml)); y["model"]["num_classes"] = 10
        if y["model"].get("input_mode", "dmdt") == "raw":          # needs raw curves, not cached here
            continue
        power = float(y["dataloader"]["ch1_power"]); chsel = y["dataloader"].get("channel_select")
        m = DmdtViT(ViTConfig(**y["model"]))
        m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]); m.to(dev).eval()
        pred = np.empty(len(P))
        with torch.no_grad():
            for a in range(0, len(P), 256):
                h = H[a:a + 256].astype(np.float32)
                c1 = np.power(h[:, 1], power); c1 /= np.maximum(c1.sum((1, 2), keepdims=True), 1e-30)
                x = torch.from_numpy(np.stack([h[:, 0], c1], 1)).to(dev)
                if chsel is not None:
                    x = x[:, list(chsel)]
                o = m(x, torch.from_numpy(LS[a:a + 256]).to(dev))
                pred[a:a + 256] = 10 ** o["period_pred"].squeeze(1).float().cpu().numpy()
        hit = np.abs(pred / P - 1) <= .1
        rows.append([name, f"{hit.mean():.3f}", f"{hit[inside].mean():.3f}", f"{hit[~inside].mean():.3f}"])
        per[name] = {c: hit[cls == c].mean() for c in CLASSES}
        del m; torch.cuda.empty_cache()
    L = ["# Class-blind periods: uniform in log P over 0.02-27 d (uniform_logp.py)", "",
         f"{len(P):,} synthetic curves from TEST-split templates; same generator, knobs and donors as synth_v7, "
         "but the period ignores the class. 'Inside' = within the 1st-99th percentile of that class's training "
         f"periods ({inside.mean():.0%} of curves); 'outside' = a period the class never has in training.", "",
         "| model | w10 all | w10 inside class prior | w10 outside class prior |", "|---|---|---|---|"]
    L += ["| " + " | ".join(r) + " |" for r in rows]
    L += ["", "## per class, w10", "", "| class | n | " + " | ".join(per) + " |", "|---|---|" + "---|" * len(per)]
    for c in CLASSES:
        L.append(f"| {c} | {(cls == c).sum()} | " + " | ".join(f"{per[k][c]:.3f}" for k in per) + " |")
    (HERE / "UNIFORM_LOGP.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"features": features, "score": score}[sys.argv[1]]()
