"""
Train and score the Claytor et al. (2022) / Schochet et al. (2026) CNN on the TESS corpus.

As published (asas-sn-cnn/2-train-cnn, copied verbatim to model_published.py): ConvNet and the
Laplacian NLL; input = uint8 image / 255, one channel; Adam lr 1e-5; ReduceLROnPlateau(0.7,
patience 3) on validation loss; batch 100; early stop after 20 epochs without improvement;
best validation weights kept; channel widths from their run table (0..3), selected by
validation NLL.

Adapted to the task: target (log10 P - LO) / (HI - LO) with the reference model's output range
(they regress P / 30 d over 1-30 d); batches drawn in shuffled order; splits = the reference
model's template-disjoint split (stored in the binned file).

  python train_tess.py --arch 0 --out runs/c0
"""
from __future__ import annotations

import argparse, json, os, time
from copy import deepcopy

import h5py
import numpy as np
import pandas as pd
import torch

from model_published import ConvNet, Laplacian_NLL

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CHANNELS = {0: [8, 16, 32], 1: [16, 32, 64], 2: [32, 64, 128], 3: [64, 128, 256]}
LO, HI = -2.1549, 1.4728


def scale(lp):
    return (lp - LO) / (HI - LO)


def unscale(u):
    return LO + u * (HI - LO)


def metrics(pred, true):
    rel = np.abs(10.0 ** (pred - true) - 1.0)
    harm = np.min([np.abs(10.0 ** (pred - true) / r - 1.0) for r in (0.25, 1 / 3, 0.5, 1.0, 2.0, 3.0, 4.0)], axis=0)
    return dict(n=int(len(pred)), w10=float((rel < 0.10).mean()), w20=float((rel < 0.20).mean()),
                harm_w10=float((harm < 0.10).mean()), mae_log=float(np.abs(pred - true).mean()))


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    return torch.cat([model(X[i:i + bs].float().div_(255.0).unsqueeze(1)) for i in range(0, len(X), bs)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")

    with h5py.File(os.path.join(DATA, "synth_binned.h5"), "r") as f:
        lp = np.log10(f["period"][:]).astype(np.float32)
        split = f["split"][:].astype(str); gid = f["global_id"][:]; cls = f["cls"][:].astype(str)
    X = torch.as_tensor(np.load(os.path.join(HERE, "maps", "synth.npy")), device=dev)
    y = torch.as_tensor(scale(lp), device=dev).unsqueeze(1)
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    print(f"train {len(tr):,}  val {len(va):,}  test {len(te):,}", flush=True)
    tr_t, va_t = torch.as_tensor(tr, device=dev), torch.as_tensor(va, device=dev)

    model = ConvNet(CHANNELS[a.arch], 3).to(dev)
    print(f"ConvNet{CHANNELS[a.arch]}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.7, patience=3)

    def val_loss():
        model.eval(); tot = 0.0
        with torch.no_grad():
            for i in range(0, len(va_t), 4096):
                idx = va_t[i:i + 4096]
                tot += Laplacian_NLL(model(X[idx].float().div_(255.0).unsqueeze(1)), y[idx], reduction="sum").item()
        return tot / len(va_t)

    best, best_ep, bad, hist, t0 = float("inf"), 0, 0, [], time.time()
    best_w = deepcopy(model.state_dict())
    for ep in range(1, a.max_epochs + 1):
        model.train()
        perm = tr_t[torch.as_tensor(rng.permutation(len(tr)), device=dev)]
        run = 0.0
        for i in range(0, len(perm), 100):
            idx = perm[i:i + 100]
            loss = Laplacian_NLL(model(X[idx].float().div_(255.0).unsqueeze(1)), y[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run += loss.item() * len(idx)
        vl = val_loss(); sched.step(vl)
        hist.append(dict(epoch=ep, train=run / len(perm), val=vl, lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            best_w = deepcopy(model.state_dict()); torch.save(best_w, os.path.join(a.out, "best.pt"))
        else:
            bad += 1
        print(f"ep {ep:3d}  train {run / len(perm):.4f}  val {vl:.4f}  best {best:.4f}@{best_ep}  "
              f"lr {opt.param_groups[0]['lr']:.2e}  {time.time() - t0:.0f}s", flush=True)
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"))
        if bad >= a.patience:
            print(f"early stop: best epoch {best_ep}", flush=True); break
        if a.max_hours and time.time() - t0 > a.max_hours * 3600:
            print(f"wall-clock cap at epoch {ep}; best epoch {best_ep}", flush=True); break

    model.load_state_dict(best_w)
    res = dict(arch=CHANNELS[a.arch], best_epoch=best_ep, best_val_nll=best, epochs_run=len(hist))
    pt = unscale(predict(model, X[torch.as_tensor(te, device=dev)])[:, 0])
    res["synth_test"] = metrics(pt, lp[te])
    res["synth_test_by_class"] = {c: metrics(pt[cls[te] == c], lp[te][cls[te] == c])["w10"] for c in sorted(set(cls[te]))}
    pd.DataFrame(dict(global_id=gid[te], cls=cls[te], true_period=10 ** lp[te], pred_period=10 ** pt)).to_csv(
        os.path.join(a.out, "synth_test_predictions.csv"), index=False)

    with h5py.File(os.path.join(DATA, "real_binned.h5"), "r") as f:
        sid = f["sample_id"][:].astype(str); rp = f["period"][:]; ho = f["holdout"][:].astype(bool)
    Xr = torch.as_tensor(np.load(os.path.join(HERE, "maps", "real.npy")), device=dev)
    pr = unscale(predict(model, Xr)[:, 0])
    res["real_all"] = metrics(pr, np.log10(rp)); res["real_holdout"] = metrics(pr[ho], np.log10(rp[ho]))
    os.makedirs(os.path.join(a.out, "eval_69k"), exist_ok=True)
    pd.DataFrame(dict(sample_id=sid, true_period=rp, pred_period=10 ** pr)).to_csv(
        os.path.join(a.out, "eval_69k", "predictions.csv"), index=False)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
