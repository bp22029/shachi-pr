#!/usr/bin/env python3
"""
条件別・ラウンド別の最適製品選択率を「シードごと」に描く。

既定は横1行3列のパネル（small multiples）。--separate でシードごとに別ファイル。

入力:  condition_round_summary.csv
出力:  optimal_by_round_seed.pdf / .png
       （--separate のときは optimal_by_round_seed1.pdf ... のように連番）

使い方:
    python plot_optimal_by_round_seed.py
    python plot_optimal_by_round_seed.py --separate
    python plot_optimal_by_round_seed.py --metric count
    python plot_optimal_by_round_seed.py --pooled-overlay   # プール平均を灰色破線で重ねる
    python plot_optimal_by_round_seed.py --japanese
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "condition_round_summary.csv"
OUT_STEM = HERE / "optimal_by_round_seed"

CONDITIONS = [
    ("A", "A: k=1 (一律)"),
    ("B", "B: k=3 (一律)"),
    ("B_prime", "B': k=5 (一律)"),
    ("C", "C: k∈{1..5} (個体別)"),
]

CONDITIONS_EN = {
    "A": "A: k=1 (fixed)",
    "B": "B: k=3 (fixed)",
    "B_prime": "B': k=5 (fixed)",
    "C": "C: k in {1..5} (per-agent)",
}

STYLE = {
    "A": dict(color="#4C4C4C", linestyle="-", marker="o", mfc="white"),
    "B": dict(color="#1F77B4", linestyle="--", marker="s", mfc="white"),
    "B_prime": dict(color="#D62728", linestyle="-.", marker="^", mfc="white"),
    "C": dict(color="#2CA02C", linestyle=":", marker="D", mfc="white"),
}

LABELS = {
    "en": dict(x="Round", y_rate="Optimal choice rate", y_count="Number of optimal choices", seed="Seed"),
    "ja": dict(x="ラウンド", y_rate="最適製品選択率", y_count="最適製品選択数", seed="シード"),
}


def setup_japanese_font() -> bool:
    from matplotlib import font_manager

    candidates = [
        "IPAexGothic",
        "IPAGothic",
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "Yu Gothic",
        "MS Gothic",
        "TakaoGothic",
        "VL Gothic",
        "Meiryo",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"CSVが見つかりません: {path.resolve()}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build(rows: list[dict]):
    """(condition, seed, round) -> (count, n) と、プール用の (condition, round) を作る。"""
    per_seed: dict[tuple[str, int, int], tuple[int, int]] = {}
    pooled = defaultdict(lambda: [0, 0])
    for r in rows:
        cond, seed, rd = r["condition"], int(r["seed"]), int(r["round"])
        count, n = int(r["rank1_count"]), int(r["num_agents"])
        per_seed[(cond, seed, rd)] = (count, n)
        pooled[(cond, rd)][0] += count
        pooled[(cond, rd)][1] += n
    return per_seed, pooled


def value(count: int, n: int, metric: str) -> float:
    return count if metric == "count" else (count / n if n else float("nan"))


def draw_axis(ax, cond_keys, per_seed, seed, rounds, metric, pooled, overlay, legend_map):
    for cond in cond_keys:
        xs, ys = [], []
        for rd in rounds:
            cell = per_seed.get((cond, seed, rd))
            if cell is None:
                continue
            xs.append(rd)
            ys.append(value(cell[0], cell[1], metric))
        ax.plot(xs, ys, label=legend_map[cond], **STYLE[cond])

        if overlay and metric == "rate":
            py = [value(*pooled[(cond, rd)], metric) for rd in rounds]
            ax.plot(
                rounds, py, color=STYLE[cond]["color"], linestyle="-", linewidth=0.7, alpha=0.30, marker=None, zorder=0
            )

    ax.set_xticks(rounds)
    if metric == "rate":
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", linewidth=0.4, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=CSV_PATH)
    ap.add_argument("--out", type=Path, default=OUT_STEM)
    ap.add_argument("--metric", choices=["rate", "count"], default="rate")
    ap.add_argument("--separate", action="store_true", help="シードごとに別ファイルを書き出す")
    ap.add_argument("--pooled-overlay", action="store_true", help="3シードをプールした値を薄い実線で重ねる")
    ap.add_argument("--japanese", action="store_true")
    ap.add_argument("--width", type=float, default=None, help="図の幅（インチ）。既定はパネル7.0 / 単独3.0")
    ap.add_argument("--height", type=float, default=None)
    args = ap.parse_args()

    lang = "en"
    if args.japanese:
        if setup_japanese_font():
            lang = "ja"
        else:
            print("[warn] 日本語フォントが見つからないため英語ラベルで描画します。")
    lab = LABELS[lang]
    legend_map = {c: n for c, n in CONDITIONS} if lang == "ja" else CONDITIONS_EN
    cond_keys = [c for c, _ in CONDITIONS]

    rows = load_rows(args.csv)
    per_seed, pooled = build(rows)
    seeds = sorted({s for _, s, _ in per_seed})
    rounds = sorted({rd for _, _, rd in per_seed})
    ylabel = lab["y_rate"] if args.metric == "rate" else lab["y_count"]

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    written = []

    if args.separate:
        w = args.width or 3.0
        h = args.height or 2.9
        for seed in seeds:
            fig, ax = plt.subplots(figsize=(w, h))
            draw_axis(ax, cond_keys, per_seed, seed, rounds, args.metric, pooled, args.pooled_overlay, legend_map)
            ax.set_xlabel(lab["x"])
            ax.set_ylabel(ylabel)
            ax.set_title(f"{lab['seed']} {seed}")
            ax.legend(
                frameon=False,
                ncol=2,
                handlelength=2.2,
                columnspacing=1.0,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.22),
            )
            fig.tight_layout(pad=0.3)
            for ext in ("pdf", "png"):
                p = args.out.with_name(f"{args.out.name}{seed}").with_suffix("." + ext)
                fig.savefig(p, dpi=300, bbox_inches="tight")
                written.append(p)
            plt.close(fig)
    else:
        w = args.width or 7.0
        h = args.height or 2.7
        fig, axes = plt.subplots(1, len(seeds), figsize=(w, h), sharex=True, sharey=True)
        axes = [axes] if len(seeds) == 1 else list(axes)
        for ax, seed in zip(axes, seeds):
            draw_axis(ax, cond_keys, per_seed, seed, rounds, args.metric, pooled, args.pooled_overlay, legend_map)
            ax.set_title(f"{lab['seed']} {seed}")
            ax.set_xlabel(lab["x"])
        axes[0].set_ylabel(ylabel)

        handles, labels_ = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels_,
            frameon=False,
            ncol=4,
            handlelength=2.2,
            columnspacing=1.4,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.04),
        )
        fig.tight_layout(pad=0.4, rect=(0, 0.06, 1, 1))
        for ext in ("pdf", "png"):
            p = args.out.with_suffix("." + ext)
            fig.savefig(p, dpi=300, bbox_inches="tight")
            written.append(p)
        plt.close(fig)

    for p in written:
        print(f"wrote {p}")

    # 描いた数値の確認表
    print()
    head = "cond".ljust(9) + "seed".rjust(5) + "".join(f"R{rd}".rjust(9) for rd in rounds)
    print(head)
    for cond in cond_keys:
        for seed in seeds:
            cells = []
            for rd in rounds:
                c, n = per_seed[(cond, seed, rd)]
                v = value(c, n, args.metric)
                cells.append((f"{v:d}" if args.metric == "count" else f"{v:.3f}").rjust(9))
            print(cond.ljust(9) + str(seed).rjust(5) + "".join(cells))


if __name__ == "__main__":
    main()
