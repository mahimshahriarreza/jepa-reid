"""
Turn a run's log.csv into the report figure: training loss (top) vs re-ID score (bottom).

Run from the project root (jepa-reid):
    python scripts/plot_run.py outputs/runs/lejepa_tiny_s0

Saves <run folder>/training_vs_reid.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#2b2a27", "#6f6e69", "#e6e5e0"
PIXEL_FLOOR = {"rank1": 8.9, "mAP": 18.0}  # EXP-001, % (10-split average)


def read_log(path):
    rows = list(csv.DictReader(open(path)))
    train = [r for r in rows if r["loss"]]
    evals = [r for r in rows if r["rank1"]]
    return train, evals


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK)
    ax.plot([x], [y], "o", color=color, markersize=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run folder containing log.csv")
    p.add_argument("--title", default=None)
    args = p.parse_args()
    run = Path(args.run)
    train, evals = read_log(run / "log.csv")

    ep = [int(r["epoch"]) for r in train]
    loss = [float(r["loss"]) for r in train]
    inv = [float(r["invariance"]) for r in train]
    eep = [int(r["epoch"]) for r in evals]
    r1 = [float(r["rank1"]) * 100 for r in evals]
    mAP = [float(r["mAP"]) * 100 for r in evals]

    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.35})

    # Top: what the model optimises
    a.plot(ep, loss, color=BLUE, linewidth=2, label="Total loss")
    a.plot(ep, inv, color=ORANGE, linewidth=2, label="Invariance (views agree)")
    end_label(a, ep[-1], loss[-1], f"Total {loss[-1]:.2f}", BLUE)
    end_label(a, ep[-1], inv[-1], f"Invariance {inv[-1]:.3f}", ORANGE)
    a.set_ylim(0, min(max(loss) * 1.05, 2.0))  # epoch-1 spike clipped so the trend is readable
    a.set_ylabel("Loss", fontsize=9, color=INK)
    a.set_title("Training task: keeps improving", fontsize=10, color=INK, loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper right")
    style(a)

    # Bottom: what we care about
    b.plot(eep, r1, color=BLUE, linewidth=2, marker="o", markersize=5, label="Rank-1")
    b.plot(eep, mAP, color=ORANGE, linewidth=2, marker="o", markersize=5, label="mAP")
    for key, val, col in (("rank1", PIXEL_FLOOR["rank1"], BLUE), ("mAP", PIXEL_FLOOR["mAP"], ORANGE)):
        b.axhline(val, color=col, linewidth=1, linestyle=(0, (4, 3)), alpha=0.7)
        b.annotate(f"pixel floor {val:.1f}%", (eep[-1], val), xytext=(6, 0),
                   textcoords="offset points", va="center", fontsize=8, color=MUTED,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1))
    best = max(range(len(r1)), key=lambda i: r1[i])
    b.annotate(f"best Rank-1 {r1[best]:.1f}% (epoch {eep[best]})", (eep[best], r1[best]),
               xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8, color=INK)
    b.set_ylim(0, max(max(mAP), PIXEL_FLOOR["mAP"]) * 1.25)
    b.set_ylabel("Score on test people (%)", fontsize=9, color=INK)
    b.set_xlabel("Epoch", fontsize=9, color=INK)
    b.set_title("Re-ID: peaks early, then declines", fontsize=10, color=INK, loc="left")
    b.legend(frameon=False, fontsize=8, loc="upper right")
    style(b)

    fig.suptitle(args.title or run.name, fontsize=11, color=INK, x=0.125, ha="left", y=0.99)
    out = run / "training_vs_reid.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
