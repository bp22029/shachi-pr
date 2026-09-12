#!/usr/bin/env python3
"""
主対照（B vs C）のラウンド推移を、シードを潰さずに描く。

入力:  ../condition_round_summary.csv （condition_round_summary.csv の B/C 行だけ）
出力:  このスクリプトと同じディレクトリ
       - fig_bc_gini_cumulative.{png,pdf}   累積取得情報量の Gini
       - fig_bc_entropy_bits.{png,pdf}      選択エントロピー
       - fig_bc_gini_entropy.{png,pdf}      上の2つを縦に並べたスライド用1枚
       - bc_gini_entropy_values.csv         図に描いた値そのもの

図の作り：
    条件を色、シードをパネル（小分割）で分ける。1パネルに2本しか
    引かないので「B と C のどちらが上か」が一目で決まる。シードを同じパネルに
    6本重ねる案は捨てた。同系色の濃淡は通常視でも見分けがつかない
    （dataviz の validate_palette.js で normal-vision ΔE が閾値割れ）。
    色は他に線種とマーカーでも冗長に符号化してあるので、白黒印刷と色覚多様性の
    どちらでも読める。既定の配色は他の採用実験用の図と同じ。

使い方:
    python plot_bc_gini_entropy.py            # 図とCSVを書く
    python plot_bc_gini_entropy.py --english  # ラベルを英語に
    python plot_bc_gini_entropy.py --palette dataviz  # 単独図用の青/橙に切り替え
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def find_csv() -> Path:
    """同じディレクトリ → 一つ上 の順に condition_round_summary.csv を探す。

    集計 CSV とスクリプトを同じディレクトリに置く場合と、CSV をひとつ上に
    置く場合の両方を扱う。
    """
    for candidate in (HERE / "condition_round_summary.csv", HERE.parent / "condition_round_summary.csv"):
        if candidate.exists():
            return candidate
    raise SystemExit("condition_round_summary.csv が見つかりません")


CONDITIONS = ["B", "C"]
SEEDS = [1, 2, 3]
ROUNDS = [1, 2, 3, 4]

# 配色は2系統。既定の "plan5" は他の採用実験用の図と同じ色・線種・
# マーカーで、図をまたいでも条件の見え方が変わらない。"dataviz" は
# この図だけを単独で出すときの代替。
# どちらも validate_palette.js --mode light --pairs all を通る
# （plan5: normal ΔE 25.2 / deutan 23.5、dataviz: normal ΔE 33.6 / protan 24.7）。
PALETTES = {
    "plan5": {
        "B": dict(color="#1F77B4", linestyle="--", marker="s"),
        "C": dict(color="#2CA02C", linestyle=":", marker="D"),
    },
    "dataviz": {
        "B": dict(color="#2a78d6", linestyle="-", marker="o"),
        "C": dict(color="#eb6834", linestyle="--", marker="D"),
    },
}
STYLE = dict(PALETTES["plan5"])  # main() で --palette に差し替える
LEGEND = {
    "B": "B: k=3",
    "C": "C: k∈{1..5}",
}
LEGEND_EN = LEGEND

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"

METRICS = {
    "gini_cells_cumulative": dict(
        ja="累積取得情報量の Gini 係数",
        en="Gini of cumulative cells",
        ylim=(0.0, 0.46),
        yticks=[0.0, 0.1, 0.2, 0.3, 0.4],
        fmt="{:.3f}",
    ),
    "entropy_bits": dict(
        ja="選択エントロピー（bit）",
        en="Choice entropy (bits)",
        ylim=(-0.08, 1.95),
        yticks=[0.0, 0.5, 1.0, 1.5],
        fmt="{:.3f}",
    ),
}


def setup_japanese_font() -> bool:
    from matplotlib import font_manager

    candidates = [
        "Yu Gothic",
        "Meiryo",
        "BIZ UDGothic",
        "MS Gothic",
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAexGothic",
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def load(path: Path) -> dict:
    """(metric, condition, seed, round) -> float に畳む。B と C だけ残す。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data: dict = {}
    for r in rows:
        if r["condition"] not in CONDITIONS:
            continue
        for metric in METRICS:
            raw = r[metric]
            # -0.000000 が入っている行があるので 0 に寄せる（エントロピー0のシード）
            value = float(raw) + 0.0 if raw != "" else float("nan")
            data[(metric, r["condition"], int(r["seed"]), int(r["round"]))] = value
    return data


def series(data: dict, metric: str, cond: str, seed: int | None) -> list[float]:
    """seed=None なら3シードの単純平均。"""
    if seed is not None:
        return [data[(metric, cond, seed, rd)] for rd in ROUNDS]
    return [sum(data[(metric, cond, s, rd)] for s in SEEDS) / len(SEEDS) for rd in ROUNDS]


def draw_panel(ax, data: dict, metric: str, seed: int | None, spec: dict, lang: str, show_ylabel: bool) -> None:
    legend = LEGEND if lang == "ja" else LEGEND_EN
    for cond in CONDITIONS:
        ys = series(data, metric, cond, seed)
        st = STYLE[cond]
        ax.plot(
            ROUNDS,
            ys,
            label=legend[cond],
            linewidth=2.0,
            markersize=8,
            markerfacecolor="white",
            markeredgewidth=1.8,
            clip_on=False,
            zorder=3,
            **st,
        )
        # 始点（R1）と終点（R4）に直接ラベルを付ける。凡例を追わずに条件が判別でき、
        # 「どこから始まってどこへ行ったか」がその場で読める。中間の R2/R3 は
        # 折れ線の形で足りるので数字を置かない
        for idx, (dx, ha) in ((0, (-7, "right")), (-1, (7, "left"))):
            ax.annotate(
                spec["fmt"].format(ys[idx]),
                xy=(ROUNDS[idx], ys[idx]),
                xytext=(dx, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=9,
                color=INK,
                zorder=4,
            )

    if seed is None:
        title = "3シード平均" if lang == "ja" else "mean of 3 seeds"
    else:
        title = f"seed {seed}"
    ax.set_title(title, fontsize=11, color=INK, pad=6)

    ax.set_xlim(0.42, 5.05)
    ax.set_xticks(ROUNDS)
    ax.set_xticklabels([f"R{rd}" for rd in ROUNDS])
    ax.set_ylim(*spec["ylim"])
    ax.set_yticks(spec["yticks"])
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=3)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(MUTED)
    if show_ylabel:
        ax.set_ylabel(spec["ja"] if lang == "ja" else spec["en"], fontsize=11, color=INK)
    else:
        ax.tick_params(labelleft=False)


def figure_for(data: dict, metrics: list[str], lang: str, out_stem: Path) -> None:
    ncols = len(SEEDS) + 1  # シード3枚 + 平均1枚
    nrows = len(metrics)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.0 * ncols, 3.0 * nrows + 0.6),
        sharey="row",
        squeeze=False,
    )
    for i, metric in enumerate(metrics):
        spec = METRICS[metric]
        for j, seed in enumerate([*SEEDS, None]):
            draw_panel(axes[i][j], data, metric, seed, spec, lang, show_ylabel=(j == 0))
        # 平均パネルは個別シードと性質が違うので、うっすら地を敷いて区別する
        axes[i][-1].set_facecolor("#f4f4f1")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.6,
        columnspacing=2.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93 if nrows == 1 else 0.955))

    for ext in ("png", "pdf"):
        path = out_stem.with_suffix("." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"wrote {path}")
    plt.close(fig)


def write_values_csv(data: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "condition", "seed", "round", "value"])
        for metric in METRICS:
            for cond in CONDITIONS:
                for seed in SEEDS:
                    for rd in ROUNDS:
                        w.writerow([metric, cond, seed, rd, f"{data[(metric, cond, seed, rd)]:.6f}"])
                for rd, v in zip(ROUNDS, series(data, metric, cond, None)):
                    w.writerow([metric, cond, "mean", rd, f"{v:.6f}"])
    print(f"wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--english", action="store_true", help="ラベルを英語にする")
    ap.add_argument(
        "--palette", choices=sorted(PALETTES), default="plan5", help="plan5=既存スライドと同じ色味 / dataviz=単独図用"
    )
    args = ap.parse_args()

    lang = "en"
    if not args.english:
        if setup_japanese_font():
            lang = "ja"
        else:
            print("[warn] 日本語フォントが無いので英語ラベルで描きます。")

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    STYLE.clear()
    STYLE.update(PALETTES[args.palette])

    data = load(args.csv or find_csv())
    args.outdir.mkdir(parents=True, exist_ok=True)

    figure_for(data, ["gini_cells_cumulative"], lang, args.outdir / "fig_bc_gini_cumulative")
    figure_for(data, ["entropy_bits"], lang, args.outdir / "fig_bc_entropy_bits")
    figure_for(data, list(METRICS), lang, args.outdir / "fig_bc_gini_entropy")
    write_values_csv(data, args.outdir / "bc_gini_entropy_values.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
