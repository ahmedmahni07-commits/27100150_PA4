"""Task 2B analysis: learning curves, regime table (mean ± std over seeds), distance x load heatmaps,
train-vs-test mask control, theoretical vs measured costs."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from pa4.common import load_json, log, save_json


def analyze(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [load_json(p) for p in sorted((out / "runs").glob("*/final.json"))]
    if not runs:
        log("no runs")
        return
    by = defaultdict(list)
    for r in runs:
        by[r["name"]].append(r)
    # table at trained K
    rows = []
    for name, rs in by.items():
        K = rs[0]["train_K"]
        row = dict(model=name, kind=rs[0]["kind"], train_K=K, train_regime=rs[0]["train_regime"], seeds=len(rs),
                   params=rs[0]["params"], train_s=np.mean([r["train_seconds"] for r in rs]))
        for reg in ("near", "far", "mixed"):
            a = [r["test"][f"K{K}_{reg}"]["acc"] for r in rs]
            row[f"{reg}_acc_mean"], row[f"{reg}_acc_std"] = float(np.mean(a)), float(np.std(a, ddof=1) if len(a) > 1 else 0)
            if "test_with_W64_mask_at_test_only" in rs[0]:
                b = [r["test_with_W64_mask_at_test_only"][f"K{K}_{reg}"]["acc"] for r in rs]
                row[f"{reg}_acc_testmaskW64"] = float(np.mean(b))
        th = rs[0]["theoretical"]
        row.update({f"theory_{k}": v for k, v in th.items() if k != "note"})
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    save_json(out / "summary.json", rows)
    # learning curves
    names = list(by)
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for ax, name in zip(axs.flat, names):
        for r in by[name]:
            st = [c["step"] for c in r["curve"]]
            ax.plot(st, [c["loss"] for c in r["curve"]], lw=.7, label=f"seed {r['seed']}")
            ck = sorted(r["dev_checkpoints"], key=int)
            ax2 = ax.twinx() if r is by[name][0] else ax2
            K = r["train_K"]
            for reg, ls in (("near", "-"), ("far", ":"), ("mixed", "--")):
                ax2.plot([int(c) for c in ck], [r["dev_checkpoints"][c][f"K{K}_{reg}"]["acc"] for c in ck], ls,
                         color="k", lw=.6)
        ax.set(title=name, xlabel="update", ylabel="train loss")
        ax2.set(ylim=(0, 1.02), ylabel="dev acc (near -, far :, mixed --)")
    for ax in axs.flat[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curves.png", dpi=140)
    plt.close(fig)
    # distance x load heatmap: rows = model, cols = (K, distance bin), mixed regime
    bins = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
    cols = [(K, b) for K in (4, 8, 16) for b in bins]
    M = np.full((len(names), len(cols)), np.nan)
    for i, name in enumerate(names):
        for j, (K, b) in enumerate(cols):
            v = [r["test"][f"K{K}_mixed"]["bins"][b]["acc"] for r in by[name] if r["test"][f"K{K}_mixed"]["bins"][b]["acc"] is not None]
            if v:
                M[i, j] = np.mean(v)
    fig, ax = plt.subplots(figsize=(13, 0.45 * len(names) + 2))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"K{K} {b}" for K, b in cols], rotation=60, fontsize=7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} (trained K={by[n][0]['train_K']}, {by[n][0]['train_regime']})" for n in names], fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5, color="w")
    ax.set_title("Mixed-regime test accuracy by source–query distance bin and load K (mean over seeds; 1024 seq/cell)")
    plt.colorbar(im)
    fig.tight_layout()
    fig.savefig(out / "fig_distance_load_heatmap.png", dpi=160)
    plt.close(fig)
    log("task2B analysis written")
