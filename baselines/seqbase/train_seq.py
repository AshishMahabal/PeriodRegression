"""
Retrain two published learned period estimators from scratch on the TESS corpus (10-minute
binned light curves from ../build_binned.py; the reference model's template-disjoint split).

blancato  Blancato et al. (2022), theia-net: their 1-D CNN (copied verbatim,
          theia_model_published.py) on the standardised light curve plus its log standard
          deviation; MSE loss; AdamW. One of their six kernel/stride settings (--cfg 0..5);
          the best setting is chosen on validation loss, as in their select.py.
lightpred Kamai & Perets (2025), LightPred: their LSTM_DUAL (copied verbatim,
          lightpred_models_published.py) with the Astroconformer encoder built from their
          own default_config.yaml + model_config.yaml; LSTM branch reads the autocorrelation
          of the differenced light curve, Astroconformer branch the differenced light curve
          (their Detrend -> ACF -> Normalize('std') transform chain); L1 loss; AdamW.

Adapted to the task, identically for both: the target is (log10 P - LO) / (HI - LO) over the
reference model's output range (they regress P in days over 1-30 or 0-70 d, which cannot span
0.007-27 d); gaps in the binned curve are zero after standardisation. LightPred's 49-sample
Savitzky-Golay smoothing is not applied: at any cadence it removes sub-day periods, which
are a third of this task. Blancato's input is cropped to 3,882 bins (the nearest length
their architecture's integer-size checks accept).

  python train_seq.py --model blancato --cfg 0 --out runs/blancato_c0
  python train_seq.py --model lightpred --out runs/lightpred
"""
from __future__ import annotations

import argparse, io, json, os, sys, time
from copy import deepcopy

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "..", "data")
LO, HI = -2.1549, 1.4728
THEIA_CFGS = [(3, 5, 0, 1, 1, 1), (5, 8, 1, 0, 1, 2), (6, 10, 1, 0, 2, 1), (8, 12, 2, 0, 2, 1),
              (12, 16, 4, 0, 2, 1), (20, 30, 0, 1, 2, 1)]       # (k1, k2, p1, p2, s1, s2), theirs
L_BLANCATO = 3882


def metrics(pred, true):
    rel = np.abs(10.0 ** (pred - true) - 1.0)
    harm = np.min([np.abs(10.0 ** (pred - true) / r - 1.0) for r in (0.25, 1 / 3, 0.5, 1.0, 2.0, 3.0, 4.0)], axis=0)
    return dict(n=int(len(pred)), w10=float((rel < 0.10).mean()), w20=float((rel < 0.20).mean()),
                harm_w10=float((harm < 0.10).mean()), mae_log=float(np.abs(pred - true).mean()))


def load(path, dev):
    with h5py.File(path, "r") as f:
        mag = torch.as_tensor(f["mag"][:], dtype=torch.float16, device=dev)
        msk = torch.as_tensor(f["count"][:] > 0, device=dev)
        meta = {k: f[k][:] for k in f.keys() if k not in ("mag", "err", "count")}
    return mag, msk, meta


def standardise(mag, msk):
    x = mag.float() * msk
    n = msk.sum(1, keepdim=True).clamp_min(1)
    mu = x.sum(1, keepdim=True) / n
    var = (((x - mu) * msk) ** 2).sum(1, keepdim=True) / n
    sd = var.sqrt().clamp_min(1e-6)
    return ((x - mu) / sd) * msk, sd.squeeze(1)


def acf(d):
    L = d.shape[1]
    F_ = torch.fft.rfft(d, n=2 * L)
    r = torch.fft.irfft(F_.real ** 2 + F_.imag ** 2, n=2 * L)[:, :L]
    return r / r[:, :1].clamp_min(1e-12)


def chan_std(x):
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)


class Blancato(nn.Module):
    def __init__(self, cfg, dropout):
        super().__init__()
        from theia_model_published import CNN
        k1, k2, p1, p2, s1, s2 = THEIA_CFGS[cfg]
        self.net = CNN(L_BLANCATO, io.StringIO(), k1, k2, s1, s2, p1, p2, dropout)
        self.register_buffer("s_mu", torch.zeros(())); self.register_buffer("s_sd", torch.ones(()))

    def forward(self, mag, msk):
        x, sd = standardise(mag[:, :L_BLANCATO], msk[:, :L_BLANCATO])
        s = ((torch.log10(sd) - self.s_mu) / self.s_sd).unsqueeze(1)
        return self.net(x.unsqueeze(1), s)                      # softplus output, [B, 1]


class LightPred(nn.Module):
    def __init__(self, L):
        super().__init__()
        from lightpred_models_published import LSTM_DUAL
        from Astroconf.Model.models import Astroconformer
        from Astroconf.Model.utils import deepnorm_init
        from Astroconf.utils import Container
        A = os.path.join(HERE, "Astroconf")
        args = Container(**yaml.safe_load(open(os.path.join(A, "default_config.yaml"))))
        args.load_dict(yaml.safe_load(open(os.path.join(A, "model_config.yaml")))[args.model])
        conf = Astroconformer(args); deepnorm_init(conf, args)
        conf.pred_layer = nn.Identity()
        lstm = dict(in_channels=1, dropout=0.35, hidden_size=64, num_layers=5, seq_len=L, stride=4, kernel_size=4)
        self.net = LSTM_DUAL(conf, encoder_dims=args.encoder_dim, lstm_args=lstm, num_classes=1)

    def forward(self, mag, msk):
        x, _ = standardise(mag, msk)
        d = torch.cat([x[:, 1:2] - x[:, :1], x[:, 1:] - x[:, :-1]], 1)     # their Detrend (first difference)
        a = acf(d)
        return self.net(chan_std(a).unsqueeze(1), chan_std(d))           # LSTM <- ACF, Astroconformer <- LC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("blancato", "lightpred"), required=True)
    ap.add_argument("--cfg", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=800)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--max-hours", type=float, default=2.5)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    mag, msk, meta = load(os.path.join(DATA, "synth_binned.h5"), dev)
    lp = np.log10(meta["period"]); split = meta["split"].astype(str); cls = meta["cls"].astype(str)
    y = torch.as_tensor((lp - LO) / (HI - LO), dtype=torch.float32, device=dev).unsqueeze(1)
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    if a.smoke:
        tr, va, te, a.max_epochs = tr[:1024], va[:512], te[:512], 1

    if a.model == "blancato":
        lr, batch = a.lr or 1e-4, a.batch or 128
        model = Blancato(a.cfg, dropout=0.3).to(dev)
        with torch.no_grad():
            _, sd = standardise(mag[torch.as_tensor(tr[:20000], device=dev), :L_BLANCATO],
                                msk[torch.as_tensor(tr[:20000], device=dev), :L_BLANCATO])
            ls = torch.log10(sd); model.s_mu.fill_(ls.mean()); model.s_sd.fill_(ls.std())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, eps=1e-8)
        loss_fn = nn.MSELoss()
    else:
        lr, batch = a.lr or 5e-4, a.batch or 64
        model = LightPred(mag.shape[1]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        loss_fn = nn.L1Loss()
    json.dump({**vars(a), "lr": lr, "batch": batch}, open(os.path.join(a.out, "args.json"), "w"), indent=1)
    print(f"{a.model}: {sum(p.numel() for p in model.parameters()):,} parameters; train {len(tr):,} val {len(va):,} "
          f"test {len(te):,}; lr {lr} batch {batch}", flush=True)

    @torch.no_grad()
    def predict(M, K, idx, bs=512):
        model.eval(); out = []
        for i in range(0, len(idx), bs):
            j = torch.as_tensor(idx[i:i + bs], device=dev)
            out.append(model(M[j], K[j]).float())
        return torch.cat(out).squeeze(1).cpu().numpy()

    best, best_ep, bad, hist, t0 = float("inf"), 0, 0, [], time.time()
    best_w = deepcopy(model.state_dict())
    for ep in range(1, a.max_epochs + 1):
        model.train(); perm = rng.permutation(tr); run = 0.0
        for i in range(0, len(perm), batch):
            j = torch.as_tensor(perm[i:i + batch], device=dev)
            loss = loss_fn(model(mag[j], msk[j]).float(), y[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run += loss.item() * len(j)
        pv = predict(mag, msk, va)
        vl = float(loss_fn(torch.as_tensor(pv), torch.as_tensor((lp[va] - LO) / (HI - LO), dtype=torch.float32)))
        hist.append(dict(epoch=ep, train=run / len(perm), val=vl, sec=time.time() - t0))
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            best_w = deepcopy(model.state_dict()); torch.save(best_w, os.path.join(a.out, "best.pt"))
        else:
            bad += 1
        vm = metrics(LO + pv * (HI - LO), lp[va])
        print(f"ep {ep:3d}  train {run / len(perm):.4f}  val {vl:.4f} (w10 {vm['w10']:.3f})  best {best:.4f}@{best_ep}  "
              f"{time.time() - t0:.0f}s", flush=True)
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"))
        if bad >= a.patience:
            print(f"early stop: best epoch {best_ep}", flush=True); break
        if time.time() - t0 > a.max_hours * 3600:
            print(f"wall-clock cap at epoch {ep}; best epoch {best_ep}", flush=True); break

    model.load_state_dict(best_w)
    res = dict(model=a.model, cfg=a.cfg, best_epoch=best_ep, best_val=best, epochs_run=len(hist))
    pt = LO + predict(mag, msk, te) * (HI - LO)
    res["synth_test"] = metrics(pt, lp[te])
    res["synth_test_by_class"] = {c: metrics(pt[cls[te] == c], lp[te][cls[te] == c])["w10"] for c in sorted(set(cls[te]))}
    pd.DataFrame(dict(global_id=meta["global_id"][te], cls=cls[te], true_period=10 ** lp[te], pred_period=10 ** pt)).to_csv(
        os.path.join(a.out, "synth_test_predictions.csv"), index=False)
    del mag, msk; torch.cuda.empty_cache()
    rmag, rmsk, rmeta = load(os.path.join(DATA, "real_binned.h5"), dev)
    ridx = np.arange(len(rmeta["period"]))[:512 if a.smoke else None]
    pr = LO + predict(rmag, rmsk, ridx) * (HI - LO)
    rmeta = {k: v[ridx] for k, v in rmeta.items()}
    rl = np.log10(rmeta["period"]); ho = rmeta["holdout"].astype(bool)
    res["real_all"] = metrics(pr, rl); res["real_holdout"] = metrics(pr[ho], rl[ho])
    os.makedirs(os.path.join(a.out, "eval_69k"), exist_ok=True)
    pd.DataFrame(dict(sample_id=rmeta["sample_id"].astype(str), true_period=rmeta["period"], pred_period=10 ** pr)).to_csv(
        os.path.join(a.out, "eval_69k", "predictions.csv"), index=False)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
