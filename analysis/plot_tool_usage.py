#!/usr/bin/env python3
"""道具の使われ方を、発表用の1枚にまとめる。

入力（どちらも既存の後段集計。LLM は呼ばない）:
    condition_round_summary.csv — 情報源の割合（成功した呼び出しのみで按分済み）
    agent_round_metrics.csv     — エージェントラウンドごとの探索スタイル

出力:
    fig_tool_usage.{png,pdf}      図1と図2を並べたスライド1枚ぶん
    fig_source_shares.{png,pdf}   図1だけ（B/C × R1〜R4 の情報源配分）
    fig_search_style.{png,pdf}    図2だけ（B/B'/C の探索スタイル）
    tool_usage_figure_values.csv  図に描いた値と、シード間の最小・最大

集計の決め:

* **シードは等しい重みで平均する。** シードごとに割合を出してから 3 つを単純平均
  する。呼び出し件数でプールすると、呼び出しの多いシードが割合を決めてしまう。
* **図1の分母は成功した呼び出しだけ。** `condition_round_summary.csv` の
  `*_share` 列がすでにその定義（`summarize_run` は `CallStatus.OK` 以外を捨てる）。
  試行と成功の差は `tool_usage_by_condition_round.csv` 側で見る。
* **図2は条件 A を外す。** A は k=1 なので同時呼び出しが起こりえず、定義上ほぼ必ず
  `sequential` になる。「逐次的に探索した」と読めてしまうため主図に混ぜない。
* シード間の幅は、積み上げの**境界**の最小〜最大を細い縦棒（横棒）で重ねてある。
  平均だけ見て「シードによらずこの配分だ」と読まないため。

使い方:
    python plot_tool_usage.py
    python plot_tool_usage.py --english
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent

SEEDS = [1, 2, 3]
ROUNDS = [1, 2, 3, 4]

# 図1：情報源。dataviz リファレンス配色の categorical 1・2・3。
SOURCES = ["private", "local_social", "macro"]
SOURCE_COLOR = {"private": "#2a78d6", "local_social": "#eb6834", "macro": "#1baf7a"}
SOURCE_LABEL_JA = {
    "private": "private（盤面を自分で見る）",
    "local_social": "local_social（近所の選択）",
    "macro": "macro（全体の採用率）",
}
SOURCE_LABEL_EN = {
    "private": "private (own board reads)",
    "local_social": "local_social (neighbour choice)",
    "macro": "macro (adoption share)",
}

# 図2：探索スタイル。図1と同じ色を別の意味に使わないよう、配色順の別の位置から取る。
# no_call だけは「呼ばなかった」の不在を表すので無彩色にしてある。
STYLES = ["sequential", "batch", "mixed", "no_call"]
STYLE_COLOR = {
    "sequential": "#4a3aa7",
    "batch": "#eda100",
    "mixed": "#e87ba4",
    "no_call": "#c3c2b7",
}
STYLE_LABEL_JA = {
    "sequential": "sequential（毎ターン1回）",
    "batch": "batch（1ターンでまとめて）",
    "mixed": "mixed（両方が混じる）",
    "no_call": "no_call（一度も呼ばない）",
}
STYLE_LABEL_EN = {
    "sequential": "sequential",
    "batch": "batch",
    "mixed": "mixed",
    "no_call": "no_call",
}

CONDITION_LABEL = {
    "B": "B: k=3",
    "B_prime": "B': k=5",
    "C": "C: k∈{1..5}",
}

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"


def setup_japanese_font() -> bool:
    from matplotlib import font_manager

    for name in ("Yu Gothic", "Meiryo", "BIZ UDGothic", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def read_csv(name: str) -> list[dict]:
    for path in (HERE / name, HERE.parent / name):
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))
    raise SystemExit(f"{name} が見つかりません")


def mean_and_range(values: list[float]) -> tuple[float, float, float]:
    return sum(values) / len(values), min(values), max(values)


def source_shares() -> dict:
    """(condition, round) -> {source: (mean, min, max)}。シードは等しい重み。"""
    rows = read_csv("condition_round_summary.csv")
    per_seed: dict = defaultdict(dict)
    for r in rows:
        key = (r["condition"], int(r["round"]))
        per_seed[key][int(r["seed"])] = {s: float(r[f"{s}_share"]) for s in SOURCES}
    out: dict = {}
    for key, seeds in per_seed.items():
        if len(seeds) != len(SEEDS):
            raise SystemExit(f"{key} のシードが {sorted(seeds)} しかありません")
        out[key] = {s: mean_and_range([seeds[i][s] for i in SEEDS]) for s in SOURCES}
    return out


def style_shares() -> dict:
    """condition -> {style: (mean, min, max)}。シードごとに割合を出してから平均。"""
    rows = read_csv("agent_round_metrics.csv")
    counts: dict = defaultdict(lambda: defaultdict(int))
    totals: dict = defaultdict(int)
    for r in rows:
        key = (r["condition"], int(r["seed"]))
        counts[key][r["search_style"]] += 1
        totals[key] += 1
    out: dict = {}
    for condition in {c for c, _ in counts}:
        out[condition] = {
            style: mean_and_range([counts[(condition, i)][style] / totals[(condition, i)] for i in SEEDS])
            for style in STYLES
        }
    return out


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=3)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(MUTED)


def draw_boundary_range(ax, at: float, lo: float, hi: float, horizontal: bool) -> None:
    """積み上げ境界のシード間の幅。平均だけに見えないようにするための細い棒。"""
    if hi - lo < 0.004:
        return
    kw = dict(color="#52514e", linewidth=1.0, zorder=5, solid_capstyle="butt")
    if horizontal:
        ax.plot([lo, hi], [at, at], **kw)
        for x in (lo, hi):
            ax.plot([x, x], [at - 0.09, at + 0.09], **kw)
    else:
        ax.plot([at, at], [lo, hi], **kw)
        for y in (lo, hi):
            ax.plot([at - 0.16, at + 0.16], [y, y], **kw)


def label_segment(ax, x: float, lo: float, hi: float, horizontal: bool) -> None:
    """小さすぎる帯には数字を置かない。置くと重なって読めなくなる。"""
    if hi - lo < 0.07:
        return
    text = f"{(hi - lo) * 100:.0f}%"
    pos = (lo + hi) / 2
    if horizontal:
        ax.text(pos, x, text, ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=6)
    else:
        ax.text(x, pos, text, ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=6)


def draw_source_panel(ax, data: dict, condition: str, lang: str, show_ylabel: bool) -> None:
    for rd in ROUNDS:
        bottom = 0.0
        cells = data[(condition, rd)]
        for i, source in enumerate(SOURCES):
            mean, _, _ = cells[source]
            ax.bar(
                rd,
                mean,
                bottom=bottom,
                width=0.62,
                color=SOURCE_COLOR[source],
                edgecolor="white",
                linewidth=1.5,
                zorder=2,
            )
            label_segment(ax, rd, bottom, bottom + mean, horizontal=False)
            bottom += mean
            if i < len(SOURCES) - 1:  # 最上段の境界は 1.0 で動かないので引かない
                los = sum(cells[s][1] for s in SOURCES[: i + 1])
                his = sum(cells[s][2] for s in SOURCES[: i + 1])
                draw_boundary_range(ax, rd, los, his, horizontal=False)

    ax.set_title(CONDITION_LABEL[condition], fontsize=11, color=INK, pad=6)
    ax.set_xticks(ROUNDS)
    ax.set_xticklabels([f"R{rd}" for rd in ROUNDS])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if not show_ylabel:
        ax.tick_params(labelleft=False)
    style_axes(ax)


def draw_style_panel(ax, data: dict, lang: str) -> None:
    conditions = ["B", "B_prime", "C"]
    ypos = list(range(len(conditions)))[::-1]
    for y, condition in zip(ypos, conditions):
        left = 0.0
        cells = data[condition]
        for i, style in enumerate(STYLES):
            mean, _, _ = cells[style]
            ax.barh(
                y, mean, left=left, height=0.55, color=STYLE_COLOR[style], edgecolor="white", linewidth=1.5, zorder=2
            )
            label_segment(ax, y, left, left + mean, horizontal=True)
            left += mean
            if i < len(STYLES) - 1:
                los = sum(cells[s][1] for s in STYLES[: i + 1])
                his = sum(cells[s][2] for s in STYLES[: i + 1])
                draw_boundary_range(ax, y, los, his, horizontal=True)

    ax.set_yticks(ypos)
    ax.set_yticklabels([CONDITION_LABEL[c] for c in conditions], color=INK, fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    style_axes(ax)
    ax.tick_params(axis="y", length=0)


def legend_handles(mapping: dict, colors: dict, keys: list[str]) -> list[Patch]:
    return [Patch(facecolor=colors[k], edgecolor="white", label=mapping[k]) for k in keys]


def make_figures(sources: dict, styles: dict, lang: str, outdir: Path) -> None:
    src_label = SOURCE_LABEL_JA if lang == "ja" else SOURCE_LABEL_EN
    sty_label = STYLE_LABEL_JA if lang == "ja" else STYLE_LABEL_EN
    t1 = (
        "図1　情報源の配分（成功した呼び出しのみ、3シード平均）"
        if lang == "ja"
        else "Fig 1  Information source mix (successful calls, mean of 3 seeds)"
    )
    t2 = (
        "図2　探索スタイルの内訳（エージェントラウンド単位、3シード平均）"
        if lang == "ja"
        else "Fig 2  Search style mix (agent-rounds, mean of 3 seeds)"
    )

    # --- 図1 単独 ---
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
    for j, condition in enumerate(["B", "C"]):
        draw_source_panel(axes[j], sources, condition, lang, show_ylabel=(j == 0))
    fig.legend(
        handles=legend_handles(src_label, SOURCE_COLOR, SOURCES),
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(t1, fontsize=11, color=INK, y=1.06, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, outdir / "fig_source_shares")

    # --- 図2 単独 ---
    fig, ax = plt.subplots(figsize=(8.4, 2.5))
    draw_style_panel(ax, styles, lang)
    fig.legend(
        handles=legend_handles(sty_label, STYLE_COLOR, STYLES),
        loc="upper center",
        ncol=2 if lang == "ja" else 4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(t2, fontsize=11, color=INK, y=1.16, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.78 if lang == "ja" else 0.86))
    save(fig, outdir / "fig_search_style")

    # --- スライド1枚（図1 + 図2）---
    fig = plt.figure(figsize=(9.6, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.78, wspace=0.08)
    ax_b = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1], sharey=ax_b)
    draw_source_panel(ax_b, sources, "B", lang, show_ylabel=True)
    draw_source_panel(ax_c, sources, "C", lang, show_ylabel=False)
    ax_b.annotate(
        t1,
        xy=(0, 1),
        xytext=(-46, 68),
        xycoords="axes fraction",
        textcoords="offset points",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )
    ax_b.legend(
        handles=legend_handles(src_label, SOURCE_COLOR, SOURCES),
        loc="lower left",
        bbox_to_anchor=(-0.13, 1.15),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        handlelength=1.4,
        columnspacing=1.0,
    )

    ax_s = fig.add_subplot(gs[1, :])
    draw_style_panel(ax_s, styles, lang)
    ax_s.annotate(
        t2,
        xy=(0, 1),
        xytext=(-46, 58),
        xycoords="axes fraction",
        textcoords="offset points",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )
    ax_s.legend(
        handles=legend_handles(sty_label, STYLE_COLOR, STYLES),
        loc="lower left",
        bbox_to_anchor=(-0.13, 1.02),
        ncol=4,
        frameon=False,
        fontsize=9.5,
        handlelength=1.4,
        columnspacing=1.0,
    )
    save(fig, outdir / "fig_tool_usage")


def save(fig, stem: Path) -> None:
    for ext in ("png", "pdf"):
        path = stem.with_suffix("." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"wrote {path}")
    plt.close(fig)


def write_values(sources: dict, styles: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "condition", "round", "category", "seed_mean", "seed_min", "seed_max"])
        for condition in ("B", "C"):
            for rd in ROUNDS:
                for source in SOURCES:
                    mean, lo, hi = sources[(condition, rd)][source]
                    w.writerow(["fig1_source_share", condition, rd, source, f"{mean:.6f}", f"{lo:.6f}", f"{hi:.6f}"])
        for condition in ("B", "B_prime", "C"):
            for style in STYLES:
                mean, lo, hi = styles[condition][style]
                w.writerow(["fig2_search_style", condition, "all", style, f"{mean:.6f}", f"{lo:.6f}", f"{hi:.6f}"])
    print(f"wrote {path}")


def report(sources: dict, styles: dict) -> None:
    print("\n図1 情報源の配分（3シード平均、括弧はシード間の最小〜最大）")
    for condition in ("B", "C"):
        print(f"  条件 {condition}")
        for rd in ROUNDS:
            cells = sources[(condition, rd)]
            parts = " ".join(f"{s}={cells[s][0]:.3f}({cells[s][1]:.3f}-{cells[s][2]:.3f})" for s in SOURCES)
            print(f"    R{rd} {parts}")
    print("\n図2 探索スタイル（3シード平均、括弧はシード間の最小〜最大）")
    for condition in ("B", "B_prime", "C"):
        cells = styles[condition]
        parts = " ".join(f"{s}={cells[s][0]:.3f}({cells[s][1]:.3f}-{cells[s][2]:.3f})" for s in STYLES)
        print(f"  {condition:8} {parts}")
    print("\n（参考）条件 A は k=1 のため構造的に sequential。図2 からは外してある:")
    cells = styles["A"]
    print("  A        " + " ".join(f"{s}={cells[s][0]:.3f}" for s in STYLES))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--english", action="store_true")
    args = ap.parse_args()

    lang = "en"
    if not args.english and setup_japanese_font():
        lang = "ja"

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    sources = source_shares()
    styles = style_shares()
    args.outdir.mkdir(parents=True, exist_ok=True)
    make_figures(sources, styles, lang, args.outdir)
    write_values(sources, styles, args.outdir / "tool_usage_figure_values.csv")
    report(sources, styles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
