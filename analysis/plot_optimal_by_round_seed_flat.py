#!/usr/bin/env python3
"""
シードごとの最適選択率を、縦幅を抑えた別々の図として書き出す。

縦を詰めるためにやっていること:
  - タイトル行をやめ、シード名を軸の内側に置く（1行ぶん節約）
  - 凡例を各図から外し、別ファイルの横長ストリップ1本にまとめる
  - x軸ラベルを最後の1枚だけに付ける（--xlabel all で全部に付く）
  - y目盛を 0 / 0.5 / 1.0 の3点に間引く

出力:
  fig_seed1.pdf / fig_seed2.pdf / fig_seed3.pdf
  fig_seed_legend.pdf   （--legend file のとき。3枚の下に1度だけ置く）

使い方:
    python plot_optimal_by_round_seed_flat.py
    python plot_optimal_by_round_seed_flat.py --height 1.2      # さらに潰す
    python plot_optimal_by_round_seed_flat.py --legend inside   # 軸内に凡例
    python plot_optimal_by_round_seed_flat.py --xlabel all
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent

CONDITIONS = [
    ("A", "A: k=1", "#4C4C4C", "-", "o"),
    ("B", "B: k=3", "#1F77B4", "--", "s"),
    ("B_prime", "B': k=5", "#D62728", "-.", "^"),
    ("C", "C: k∈{1..5}", "#2CA02C", ":", "D"),
]


def load(csv_path: Path):
    if not csv_path.exists():
        raise SystemExit(f"CSVが見つかりません: {csv_path}")
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    per = {}
    for r in rows:
        key = (r["condition"], int(r["seed"]), int(r["round"]))
        n = int(r["num_agents"])
        per[key] = int(r["rank1_count"]) / n if n else float("nan")
    seeds = sorted({s for _, s, _ in per})
    rounds = sorted({rd for _, _, rd in per})
    return per, seeds, rounds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=HERE / "condition_round_summary.csv")
    ap.add_argument("--out", type=Path, default=HERE / "fig_seed", help="拡張子なしの接頭辞。連番が付く")
    ap.add_argument("--width", type=float, default=3.3, help="片段幅。2段組A4なら 3.3 前後")
    ap.add_argument("--height", type=float, default=1.45, help="1枚あたりの高さ。1.2 まで下げても読める")
    ap.add_argument(
        "--legend",
        choices=["file", "inside", "none"],
        default="file",
        help="file=別ファイルのストリップ / inside=軸内 / none=無し",
    )
    ap.add_argument("--xlabel", choices=["last", "all", "none"], default="last")
    ap.add_argument("--ylabel", default="Optimal rate")
    ap.add_argument("--seed-label", default="Seed {}")
    args = ap.parse_args()

    per, seeds, rounds = load(args.csv)

    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.4,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    written = []

    for idx, seed in enumerate(seeds):
        fig, ax = plt.subplots(figsize=(args.width, args.height))

        for cond, name, color, ls, mk in CONDITIONS:
            ys = [per[(cond, seed, rd)] for rd in rounds]
            ax.plot(rounds, ys, label=name, color=color, linestyle=ls, marker=mk, mfc="white", mew=0.9)

        # シード名はタイトルにせず軸の内側へ（タイトル行のぶん縦が縮む）
        ax.text(
            0.015,
            0.94,
            args.seed_label.format(seed),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            fontweight="bold",
        )

        ax.set_xticks(rounds)
        ax.set_xlim(rounds[0] - 0.15, rounds[-1] + 0.15)
        ax.set_ylim(-0.05, 1.08)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_ylabel(args.ylabel, labelpad=2)
        ax.grid(axis="y", linewidth=0.35, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

        show_x = args.xlabel == "all" or (args.xlabel == "last" and idx == len(seeds) - 1)
        if show_x:
            ax.set_xlabel("Round", labelpad=1.5)

        if args.legend == "inside":
            ax.legend(
                frameon=False,
                ncol=2,
                handlelength=1.8,
                columnspacing=0.9,
                handletextpad=0.4,
                labelspacing=0.25,
                loc="lower right",
                borderaxespad=0.2,
            )

        fig.tight_layout(pad=0.15)
        for ext in ("pdf", "png"):
            p = args.out.with_name(f"{args.out.name}{seed}").with_suffix("." + ext)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.01)
            written.append(p)
        plt.close(fig)

    # 3枚で共有する凡例だけを、極薄の横長ファイルとして書き出す
    if args.legend == "file":
        fig = plt.figure(figsize=(args.width, 0.24))
        handles = [
            Line2D(
                [],
                [],
                color=c,
                linestyle=ls,
                marker=mk,
                mfc="white",
                mew=0.9,
                markersize=3.4,
                linewidth=1.2,
                label=name,
            )
            for _, name, c, ls, mk in CONDITIONS
        ]
        fig.legend(
            handles=handles, loc="center", frameon=False, ncol=4, handlelength=1.8, columnspacing=1.0, handletextpad=0.4
        )
        for ext in ("pdf", "png"):
            p = args.out.with_name(f"{args.out.name}_legend").with_suffix("." + ext)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.01)
            written.append(p)
        plt.close(fig)

    for p in written:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
