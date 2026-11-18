"""
Compare MARS runs: test Rank-1 and mAP (as is) over training, with the raw-pixel floor.

Run from the project root (jepa-reid):
    python scripts/compare_mars.py outputs/runs/mars_lejepa_tiny outputs/runs/mars_temporal_tiny --labels LeJEPA "Temporal LeJEPA"
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#2b2a27", "#6f6e69", "#e6e5e0"
PIXEL_FLOOR = {"test_rank1": 8.6, "test_mAP": 3.8}  # MARS test, raw pixels, as is


def read(run):
    rows = [r for r in csv.DictReader(open(Path(run) / "log.csv")) if r["test_rank1"] and r["epoch"] != "0"]
    return [int(r["epoch"]) for r in rows], {k: [float(r[k]) * 100 for r in rows] for k in PIXEL_FLOOR}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--out", default="outputs/figures/mars_compare.png")
    p.add_argument("--title", default="MARS test set, ViT-Tiny from scratch, no identity labels")
    args = p.parse_args()
    labels = args.labels or [Path(r).name for r in args.runs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, name in zip(axes, PIXEL_FLOOR, ("Rank-1 (%)", "mAP (%)")):
        top = 0
        for i, (run, label) in enumerate(zip(args.runs, labels)):
            ep, v = read(run)
            col = COLOURS[i % len(COLOURS)]
            ax.plot(ep, v[key], color=col, linewidth=2, marker="o", markersize=4, label=label)
            ax.annotate(f"{v[key][-1]:.1f}", (ep[-1], v[key][-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            top = max(top, max(v[key]))
        ax.axhline(PIXEL_FLOOR[key], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"raw pixels {PIXEL_FLOOR[key]:.1f}%", (ep[-1], PIXEL_FLOOR[key]), xytext=(0, 5),
                    textcoords="offset points", ha="right", fontsize=8, color=MUTED)
        ax.set_ylim(0, top * 1.15)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Epoch", fontsize=9, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(args.title, fontsize=11, color=INK, x=0.06, ha="left")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
