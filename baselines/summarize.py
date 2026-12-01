"""
Collect the retrained published baselines into BASELINES.md.

Selection follows each paper's own protocol, on validation data only:
  Claytor/Schochet  the channel width (their run table 0..3) with the lowest validation NLL
  Blancato          the grid point (kernel/stride setting, learning rate) with the lowest validation MSE
  LightPred         one published configuration

The selected run of each is linked as selected/<name> so fold_arms.py --extra can score it.
Foldability is read from dmdt_runs/synthv7_runs/controls/FOLD_ARMS.md when present.

  python summarize.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLD = Path(__import__("os").environ.get("DMDT_OUTPUT_ROOT", "reproduction_outputs") + "/controls/FOLD_ARMS.md")
REF = {"name": "Ours: density-only dm-dt image (3 seeds)", "synth": "0.937", "mae": "0.0199", "real": "0.692", "hold": "0.685"}
REF2 = {"name": "Ours: two-channel reference (3 seeds)", "synth": "0.942", "mae": "0.0168", "real": "0.608", "hold": "0.605"}


def runs(glob, key):
    out = []
    for d in sorted(HERE.glob(glob)):
        m = d / "metrics.json"
        if m.exists():
            r = json.loads(m.read_text()); r["dir"] = d; r["sel"] = r.get(key)
            out.append(r)
    return out


def fold_rows():
    if not FOLD.exists():
        return {}
    rows = {}
    for l in FOLD.read_text().splitlines():
        if l.startswith("| ") and "published" in l:
            c = [x.strip() for x in l.strip("|").split("|")]
            rows.setdefault(c[0], c)        # first occurrence = main table (later ones are per-class)
    return rows


def main():
    picks = []
    cl = runs("claytor/runs/c*", "best_val_nll")
    if cl:
        picks.append(("Claytor/Schochet CNN", "claytor_sel", min(cl, key=lambda r: r["sel"]), len(cl), "widths"))
    bl = runs("seqbase/runs/blancato_*", "best_val")
    if bl:
        picks.append(("Blancato 1-D CNN", "blancato_sel", min(bl, key=lambda r: r["sel"]), len(bl), "grid points"))
    lp = runs("seqbase/runs/lightpred*", "best_val")
    if lp:
        picks.append(("LightPred", "lightpred_sel", min(lp, key=lambda r: r["sel"]), len(lp), "configuration"))
    (HERE / "selected").mkdir(exist_ok=True)
    for _, link, r, _, _ in picks:
        p = HERE / "selected" / link
        if p.is_symlink() or p.exists():
            p.unlink()
        p.symlink_to(r["dir"])
    fr = fold_rows()
    L = ["# Published learned baselines, retrained on synth_v7 (summarize.py)", "",
         "Each retrained from scratch on the reference model's training split (120,240 curves), selected on its "
         "validation split by its own criterion, scored on the 14,742-curve synthetic test split and on the real "
         "catalogue stars (agreement) exactly like our arms. One seed each.", "",
         "| model | selected from | synth w10 | synth MAE | synth harm w10 | real w10 (all 68,990) | real w10 (hold-out) | fold win (hold-out) |",
         "|---|---|---|---|---|---|---|---|"]
    for name, link, r, n, what in picks:
        s, ra, rh = r["synth_test"], r["real_all"], r["real_holdout"]
        f = next((v for k, v in fr.items() if k.startswith(name.split()[0])), None)
        L.append(f"| {name} | {n} {what} | {s['w10']:.3f} | {s['mae_log']:.4f} | {s['harm_w10']:.3f} | {ra['w10']:.3f} | "
                 f"{rh['w10']:.3f} | {f[2] if f else 'pending'} |")
    for ref in (REF, REF2):
        L.append(f"| {ref['name']} | -- | {ref['synth']} | {ref['mae']} | -- | {ref['real']} | {ref['hold']} | see FOLD_ARMS |")
    L += ["", "## Synthetic test w10 by class", ""]
    if picks:
        cls = sorted(picks[0][2]["synth_test_by_class"])
        L += ["| model | " + " | ".join(cls) + " |", "|---|" + "---|" * len(cls)]
        for name, _, r, _, _ in picks:
            L.append(f"| {name} | " + " | ".join(f"{r['synth_test_by_class'].get(c, float('nan')):.3f}" for c in cls) + " |")
    L += ["", "## Every run", "", "| run | selection value | synth w10 | real w10 |", "|---|---|---|---|"]
    for r in cl + bl + lp:
        L.append(f"| {r['dir'].relative_to(HERE)} | {r['sel']:.5f} | {r['synth_test']['w10']:.3f} | {r['real_all']['w10']:.3f} |")
    (HERE / "BASELINES.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
