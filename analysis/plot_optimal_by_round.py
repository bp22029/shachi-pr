#!/usr/bin/env python3
"""
条件別・ラウンド別の最適製品選択率（または選択数）の推移を折れ線で描く。

入力:  condition_round_summary.csv
出力:  optimal_by_round.pdf / optimal_by_round.png

使い方:
    python plot_optimal_by_round.py                        # 率（プール）
    python plot_optimal_by_round.py --metric count         # 3シード合計の実数
    python plot_optimal_by_round.py --show-seeds           # シード別の細線を重ねる
    python plot_optimal_by_round.py --errorbar             # シード間 min-max を帯で表示
    python plot_optimal_by_round.py --japanese             # 軸ラベルを日本語に
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- 設定
HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "condition_round_summary.csv"
OUT_STEM = HERE / "optimal_by_round"

# 凡例に出す表示名と描画順
CONDITIONS = [
    ("A", "A: k=1 (uniform)"),
    ("B", "B: k=3 (uniform)"),
    ("B_prime", "B': k=5 (uniform)"),
    ("C", "C: k~U{1..5} (hetero)"),
]

# 白黒印刷でも判別できるよう、色・線種・マーカーを全部変える
STYLE = {
    "A": dict(color="#4C4C4C", linestyle="-", marker="o", mfc="white"),
    "B": dict(color="#1F77B4", linestyle="--", marker="s", mfc="white"),
    "B_prime": dict(color="#D62728", linestyle="-.", marker="^", mfc="white"),
    "C": dict(color="#2CA02C", linestyle=":", marker="D", mfc="white"),
}

LABELS = {
    "en": dict(x="Round", y_rate="Optimal choice rate", y_count="Number of optimal choices"),
    "ja": dict(x="ラウンド", y_rate="最適製品選択率", y_count="最適製品選択数"),
}


def setup_japanese_font() -> bool:
    """日本語フォントが見つかれば設定する。見つからなければ False。"""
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
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


# ---------------------------------------------------------------- 集計


def load_rows(path: Path) -> list[dict]:
    # BOM 付きで書き出されているので utf-8-sig
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def aggregate(rows: list[dict]) -> dict:
    """(condition, round) -> {count, n, per_seed_rate} に畳む。

    最適選択数は rank1_count（= 効用順位1位を選んだ有効回答の度数）。
    シード1だけ31体、他は30体なので、率は
      sum(rank1_count) / sum(num_agents)
    のプール（件数重み付き）で出す。シード平均を単純平均すると分母が揃わない。
    """
    agg = defaultdict(lambda: {"count": 0, "n": 0, "per_seed": {}})
    for r in rows:
        key = (r["condition"], int(r["round"]))
        count = int(r["rank1_count"])
        n = int(r["num_agents"])
        a = agg[key]
        a["count"] += count
        a["n"] += n
        a["per_seed"][int(r["seed"])] = count / n if n else float("nan")
    return agg


# ---------------------------------------------------------------- 描画


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=CSV_PATH)
    ap.add_argument("--out", type=Path, default=OUT_STEM, help="拡張子なしの出力パス")
    ap.add_argument(
        "--metric", choices=["rate", "count"], default="rate", help="rate=プール選択率 / count=3シード合計の実数"
    )
    ap.add_argument("--show-seeds", action="store_true", help="シード別の率を細線で重ねる（metric=rate のとき）")
    ap.add_argument("--errorbar", action="store_true", help="シード間の min-max を帯で表示（metric=rate のとき）")
    ap.add_argument("--japanese", action="store_true", help="軸ラベルを日本語に")
    ap.add_argument("--width", type=float, default=3.4, help="図の幅（インチ）。2段組1カラム幅なら 3.4 前後")
    ap.add_argument("--height", type=float, default=2.9)
    args = ap.parse_args()

    lang = "en"
    if args.japanese:
        if setup_japanese_font():
            lang = "ja"
        else:
            print("[warn] 日本語フォントが見つからないため英語ラベルで描画します。")
    lab = LABELS[lang]

    agg = aggregate(load_rows(args.csv))
    rounds = sorted({rd for _, rd in agg})

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,  # フォントを埋め込む（Type3 を避ける）
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(args.width, args.height))

    for cond, legend in CONDITIONS:
        style = STYLE[cond]
        xs, ys, los, his = [], [], [], []
        for rd in rounds:
            a = agg.get((cond, rd))
            if a is None:
                continue
            xs.append(rd)
            if args.metric == "count":
                ys.append(a["count"])
            else:
                ys.append(a["count"] / a["n"] if a["n"] else float("nan"))
                seed_rates = list(a["per_seed"].values())
                los.append(min(seed_rates))
                his.append(max(seed_rates))

        ax.plot(xs, ys, label=legend, **style)

        if args.metric == "rate" and args.errorbar:
            ax.fill_between(xs, los, his, color=style["color"], alpha=0.12, linewidth=0)

        if args.metric == "rate" and args.show_seeds:
            for seed in sorted(agg[(cond, rounds[0])]["per_seed"]):
                sy = [agg[(cond, rd)]["per_seed"][seed] for rd in xs]
                ax.plot(xs, sy, color=style["color"], linestyle="-", linewidth=0.5, alpha=0.35, marker=None)

    ax.set_xlabel(lab["x"])
    ax.set_ylabel(lab["y_rate"] if args.metric == "rate" else lab["y_count"])
    ax.set_xticks(rounds)
    if args.metric == "rate":
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", linewidth=0.4, alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    # 折れ線が上半分を占めるので、凡例は軸の下に2列で置く
    ax.legend(
        frameon=False, ncol=2, handlelength=2.4, columnspacing=1.2, loc="upper center", bbox_to_anchor=(0.5, -0.22)
    )

    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        path = args.out.with_suffix("." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"wrote {path}")

    # 図に描いた数値をそのまま確認用に出す
    print()
    header = "cond".ljust(9) + "".join(f"R{rd}".rjust(9) for rd in rounds)
    print(header)
    for cond, _ in CONDITIONS:
        cells = []
        for rd in rounds:
            a = agg[(cond, rd)]
            v = a["count"] if args.metric == "count" else a["count"] / a["n"]
            cells.append((f"{v:d}" if args.metric == "count" else f"{v:.3f}").rjust(9))
        print(cond.ljust(9) + "".join(cells))


if __name__ == "__main__":
    main()
