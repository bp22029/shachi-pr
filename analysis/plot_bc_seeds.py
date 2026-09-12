#!/usr/bin/env python3
"""条件B・Cのラウンド別最適選択率（細線=各シード、太線=シードプール）。"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# 描く条件と色。A / B_prime を足したいときはここに追記する
TARGETS = [("B", "#1F77B4", "-", "s"), ("C", "#2CA02C", "--", "D")]
NAME = {"A": "A: k=1", "B": "B: k=3", "B_prime": "B': k=5", "C": "C: k∈{1..5}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=HERE / "condition_round_summary.csv")
    ap.add_argument("--out", type=Path, default=HERE / "fig_bc_seeds")
    ap.add_argument("--width", type=float, default=3.3)
    ap.add_argument("--height", type=float, default=2.5)
    args = ap.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"CSVが見つかりません: {args.csv}")
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    per = {}  # (cond, seed, round) -> rate
    pooled = defaultdict(lambda: [0, 0])  # (cond, round) -> [count, n]
    for r in rows:
        cond, seed, rd = r["condition"], int(r["seed"]), int(r["round"])
        c, n = int(r["rank1_count"]), int(r["num_agents"])
        per[(cond, seed, rd)] = c / n
        pooled[(cond, rd)][0] += c
        pooled[(cond, rd)][1] += n

    seeds = sorted({s for _, s, _ in per})
    rounds = sorted({rd for _, _, rd in per})

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(args.width, args.height))

    for cond, color, ls, mk in TARGETS:
        for seed in seeds:  # 各シード（細線・マーカーなし）
            ax.plot(
                rounds, [per[(cond, seed, rd)] for rd in rounds], color=color, linestyle=ls, linewidth=0.6, alpha=0.40
            )
        ax.plot(
            rounds,
            [pooled[(cond, rd)][0] / pooled[(cond, rd)][1] for rd in rounds],
            color=color,
            linestyle=ls,
            linewidth=1.8,
            marker=mk,
            markersize=4.5,
            mfc="white",
            label=NAME[cond],
        )

    ax.set_xlabel("Round")
    ax.set_ylabel("Optimal choice rate")
    ax.set_xticks(rounds)
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", linewidth=0.4, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", handlelength=2.2)
    fig.tight_layout(pad=0.3)

    for ext in ("pdf", "png"):
        p = args.out.with_suffix("." + ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
