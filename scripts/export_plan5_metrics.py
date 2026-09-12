"""採用実験のトレースから、指標を比べるための CSV を書き出す。

    python scripts/export_plan5_metrics.py <出力先>/*/runs.jsonl \
        --thinking <出力先>/*/thinking.jsonl --out <保存先>

指標を**選ぶため**の作業台であって、選んだ結果ではない。優劣の判定も仮説の
支持・不支持の判断もここではしない。全条件・全シード・全ラウンドの値を同じ形
で並べるところまでを行い、どれを採るかは人が決める。

LLM は一度も呼ばない。`analyze_adoption.py` と同じく、保存済みのトレースだけ
から計算する。

**指標の意味は変えない。** `adoption_metrics.py` と `choice_distribution.py`
の定義をそのまま import して使い、それらのファイルには触れない。ここで新しく
計算するのは、既存の値ベクトルから導ける派生量（標準偏差・最小・最大、順位の
平均、拒否率、探索スタイル、無効の原因）だけである。

書き出すもの:

* ``condition_round_summary.csv`` — 1行 = 条件 x シード x ラウンド
* ``agent_round_metrics.csv``     — 1行 = 1エージェント x 1ラウンド
* ``seed_dispersion.csv``         — 1行 = 条件（最終ラウンド基準）
* ``invalid_answers.csv``         — 1行 = 無効回答1件
* ``README_metrics.md``           — 上4本の列定義と計算式

出力後に、行数と有効・無効回答数の内部整合性を検証する。未発表の参照値との
照合はこの公開スクリプトには含めない。
"""

import argparse
import csv
import math
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_adoption import load_runs  # noqa: E402
from choice_distribution import RANKS, condition_key  # noqa: E402

from shachi.env.infoboard.adoption_env import RunResult  # noqa: E402
from shachi.env.infoboard.adoption_metrics import (  # noqa: E402
    RoundSummary,
    _opened_cells,
    cumulative_cells,
    sample_variance,
    seed_dispersion,
    summarize_run,
    utility_ranks,
)
from shachi.env.infoboard.board import LAYOUTS, ProductBoard  # noqa: E402
from shachi.env.infoboard.thinking import ThinkingRecord  # noqa: E402
from shachi.env.infoboard.trace import CallStatus, TrialTrace  # noqa: E402

#: 無効回答の原因。
CAUSE_EMPTY = "empty_content"
CAUSE_MULTIPLE = "unreadable_multiple"
CAUSE_NONE = "unreadable_none"
CAUSE_LIMIT = "generation_limit"

#: 本文の抜粋をこの長さで切る。全文は thinking.jsonl 側にある。
EXCERPT_CHARS = 300


# -- 小さな統計量（既存の sample_variance / gini を土台にする） --------------


def sd(values: Sequence[float]) -> float | None:
    """標本標準偏差（ddof=1）。2点未満は定義できないので None を返す。

    ``sample_variance`` は2点未満で 0.0 を返すが、ここでは 0 と欠測を区別する。
    「ばらつきが無い」と「測れていない」を同じ列に混ぜないため。
    """
    if len(values) < 2:
        return None
    return math.sqrt(sample_variance(values))


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def fmt(value: float | int | str | bool | None, digits: int = 6) -> str:
    """CSV の1セル。None は空欄にする（0 で埋めない）。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


# -- トレースから引く派生量 -------------------------------------------------


def refused_calls(trace: TrialTrace) -> int:
    """予算を使い切った後に harness が断った呼び出しの数。

    判定には ``over_budget`` フラグではなく ``CallStatus.REFUSED`` を使う。
    フラグは「予算超過で発せられた」ことを表すだけで、実際に断られたかとは別。
    """
    return sum(1 for call in trace.tool_calls if call.status is CallStatus.REFUSED)


def source_calls(trace: TrialTrace) -> Counter[str]:
    """情報源ごとの呼び出し数。成功した呼び出しだけを数える。

    ``adoption_metrics.summarize_round`` の按分と同じ扱いにしてある。
    """
    counts: Counter[str] = Counter()
    for call in trace.tool_calls:
        if call.status is not CallStatus.OK:
            continue
        if call.information_source is not None:
            counts[call.information_source] += 1
    return counts


def search_style(trace: TrialTrace) -> str:
    """1ターンにいくつ道具を並べたかで、逐次・一括・混合を分ける。

    「結果を見てから次を決めたか、先にまとめて呼んだか」の操作化である。
    判定材料は ``TurnRecord.num_tool_calls`` しかない。呼び出しのあったターン
    （``num_tool_calls > 0``）だけを見て、次のように分ける。

    * ``no_call``    — 呼び出しのあったターンが無い
    * ``sequential`` — 呼び出しのあったターンが全て 1 件ずつ（例 [1, 1, 1]）
    * ``batch``      — 呼び出しのあったターンがちょうど 1 つで、2 件以上（例 [3]）
    * ``mixed``      — 呼び出しのあったターンが複数あり、2 件以上のターンが 1 つ
      以上ある（例 [2, 1] や [2, 2]）

    一括で呼んだ後にもう一度呼んでいるなら、結果を見て次を決めた回が混じって
    いる。``batch`` は「まとめて呼んで、それで終わり」に限る。

    **k=1 は定義上ほぼ必ず sequential になる**（1回しか呼べないので同時呼び出し
    が起こりえない）。条件 A の値を「逐次的に探索した」と読んではいけない。
    """
    turns = [turn for turn in trace.turns if turn.num_tool_calls > 0]
    if not turns:
        return "no_call"
    if all(turn.num_tool_calls == 1 for turn in turns):
        return "sequential"
    if len(turns) == 1:
        return "batch"
    return "mixed"


def final_turn(trace: TrialTrace):  # type: ignore[no-untyped-def]
    """最終回答の呼び出しに対応するターン。無ければ None。"""
    finals = [turn for turn in trace.turns if turn.is_final_answer]
    return finals[-1] if finals else None


def invalid_cause(trace: TrialTrace, labels: Sequence[str]) -> str:
    """無効回答の原因を、finish_reason と本文から決める。

    環境側の ``_read_choice`` は「本文に現れた製品名がちょうど1つ」を有効とする。
    したがって本文がありながら無効なのは、0個か2個以上のどちらかである。
    """
    turn = final_turn(trace)
    reason = turn.finish_reason if turn is not None else None
    raw = trace.raw_final_answer
    if reason == "length":
        return CAUSE_LIMIT
    if not raw:
        return CAUSE_EMPTY
    mentioned = sum(1 for label in labels if label.lower() in raw.lower())
    return CAUSE_MULTIPLE if mentioned >= 2 else CAUSE_NONE


def excerpt(text: str | None) -> str:
    if not text:
        return ""
    flattened = " ".join(text.split())
    return flattened[:EXCERPT_CHARS]


# -- 本文ログの読み込み -----------------------------------------------------


def load_thinking(paths: Sequence[Path]) -> dict[tuple[str, int], ThinkingRecord]:
    """thinking.jsonl を (trial_id, turn_index) で引ける形にする。

    書く言葉が一つも無かったターンは記録されないので、引けないことは異常ではない。
    """
    records: dict[tuple[str, int], ThinkingRecord] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = ThinkingRecord.model_validate_json(line)
                records[(record.trial_id, record.turn_index)] = record
    return records


# -- 1. condition_round_summary.csv ----------------------------------------

SUMMARY_COLUMNS = [
    "condition",
    "seed",
    "round",
    "num_agents",
    "valid_n",
    "invalid_n",
    *[f"rank{i}_count" for i in range(1, 6)],
    *[f"rank{i}_rate" for i in range(1, 6)],
    "modal_share",
    "entropy_bits",
    "entropy_normalized",
    "optimal_rate",
    "mean_utility_rank",
    "sd_utility_rank",
    "modal_product_rank",
    "mean_cells_round",
    "sd_cells_round",
    "min_cells_round",
    "max_cells_round",
    "gini_cells_round",
    "mean_cells_cumulative",
    "sd_cells_cumulative",
    "min_cells_cumulative",
    "max_cells_cumulative",
    "gini_cells_cumulative",
    "mean_budget_k",
    "mean_calls",
    "compliance_rate",
    "no_call_rate",
    "refused_call_rate",
    "over_budget_agent_round_rate",
    "private_share",
    "local_social_share",
    "macro_share",
    "morans_i_optimal",
    "morans_i_rank",
    "morans_i_expected",
]


@dataclass(frozen=True)
class SummaryRow:
    """1行ぶんの値。検証で読み直すので dict ではなく型を付けてある。"""

    values: dict[str, float | int | str | None]


def summary_rows(run: RunResult, summaries: Sequence[RoundSummary]) -> list[SummaryRow]:
    """1ランを、ラウンドごとの1行に落とす。

    順位への貼り替えはシードごとに行う。**生の製品ラベルはシードをまたいで
    合算できない**ので、rank1〜rank5 に直してから数える。
    """
    ranks = utility_ranks(run.seed, run.layout)
    cumulative = cumulative_cells(run.agent_rounds)
    by_round = {summary.round_number: summary for summary in summaries}

    rows: list[SummaryRow] = []
    for round_number in sorted(by_round):
        summary = by_round[round_number]
        items = [item for item in run.agent_rounds if item.round_number == round_number]
        total = len(items)

        chosen = [item.chosen_product for item in items]
        valid = [product for product in chosen if product is not None]
        rank_values = [float(ranks[product]) for product in valid if product in ranks]
        rank_counts = Counter(f"rank{ranks[product]}" for product in valid if product in ranks)

        cells_round = [float(len(_opened_cells(item))) for item in items]
        cells_cum = [float(len(cumulative[(item.agent_index, round_number)])) for item in items]

        attempted = sum(len(item.trace.tool_calls) for item in items)
        refused = sum(refused_calls(item.trace) for item in items)
        over_budget_rounds = sum(1 for item in items if refused_calls(item.trace) > 0)

        values: dict[str, float | int | str | None] = {
            "condition": run.condition,
            "seed": run.seed,
            "round": round_number,
            "num_agents": total,
            "valid_n": len(valid),
            "invalid_n": total - len(valid),
            "modal_share": summary.modal_share,
            "entropy_bits": summary.entropy_bits,
            "entropy_normalized": summary.entropy_normalized,
            "optimal_rate": summary.optimal_rate,
            "mean_utility_rank": mean(rank_values),
            "sd_utility_rank": sd(rank_values),
            "modal_product_rank": summary.modal_product_rank,
            "mean_cells_round": summary.mean_cells_round,
            "sd_cells_round": sd(cells_round),
            "min_cells_round": min(cells_round) if cells_round else None,
            "max_cells_round": max(cells_round) if cells_round else None,
            "gini_cells_round": summary.gini_cells_round,
            "mean_cells_cumulative": summary.mean_cells_cumulative,
            "sd_cells_cumulative": sd(cells_cum),
            "min_cells_cumulative": min(cells_cum) if cells_cum else None,
            "max_cells_cumulative": max(cells_cum) if cells_cum else None,
            "gini_cells_cumulative": summary.gini_cells_cumulative,
            "mean_budget_k": summary.mean_budget_k,
            "mean_calls": summary.mean_calls,
            "compliance_rate": summary.compliance_rate,
            "no_call_rate": summary.no_call_rate,
            # 分母は「記録された全試行」。断られた呼び出しも引数エラーも含む。
            # 一度も呼ばなかったラウンドでは分母が 0 になるので欠測にする。
            "refused_call_rate": (refused / attempted) if attempted else None,
            "over_budget_agent_round_rate": (over_budget_rounds / total) if total else None,
            "private_share": summary.source_shares_pooled["private"],
            "local_social_share": summary.source_shares_pooled["local_social"],
            "macro_share": summary.source_shares_pooled["macro"],
            # 分散が 0 で測れないラウンドは None のまま。0 で埋めると
            # 「空間構造が無い」と読めてしまう。
            "morans_i_optimal": summary.morans_i_optimal,
            "morans_i_rank": summary.morans_i_rank,
            "morans_i_expected": summary.morans_i_expected,
        }
        for index, name in enumerate(RANKS, start=1):
            count = rank_counts[name]
            values[f"rank{index}_count"] = count
            # 分母は無効を含むそのラウンドの全エージェント。
            # choice_distribution.by_rank と optimal_rate に合わせてある。
            values[f"rank{index}_rate"] = (count / total) if total else None
        rows.append(SummaryRow(values))
    return rows


# -- 2. agent_round_metrics.csv --------------------------------------------

AGENT_COLUMNS = [
    "condition",
    "seed",
    "round",
    "agent_index",
    "person_id",
    "budget_k",
    "valid_answer",
    "chosen_product",
    "utility_rank",
    "is_optimal",
    "tool_calls",
    "refused_calls",
    "attempted_over_budget",
    "unique_cells_round",
    "unique_cells_cumulative",
    "private_calls",
    "local_social_calls",
    "macro_calls",
    "search_style",
]


def agent_rows(run: RunResult) -> list[dict[str, float | int | str | bool | None]]:
    ranks = utility_ranks(run.seed, run.layout)
    cumulative = cumulative_cells(run.agent_rounds)

    rows = []
    for item in sorted(run.agent_rounds, key=lambda a: (a.round_number, a.agent_index)):
        product = item.chosen_product
        sources = source_calls(item.trace)
        refused = refused_calls(item.trace)
        rows.append(
            {
                "condition": run.condition,
                "seed": run.seed,
                "round": item.round_number,
                "agent_index": item.agent_index,
                "person_id": item.person_id,
                "budget_k": item.budget_k,
                "valid_answer": product is not None,
                "chosen_product": product,
                "utility_rank": ranks.get(product) if product is not None else None,
                "is_optimal": (product == run.optimal_product) if product is not None else None,
                # 試行数。malformed な呼び出しも予算を消費したので数に入れる。
                "tool_calls": len(item.trace.tool_calls),
                "refused_calls": refused,
                "attempted_over_budget": refused > 0,
                "unique_cells_round": len(_opened_cells(item)),
                "unique_cells_cumulative": len(cumulative[(item.agent_index, item.round_number)]),
                "private_calls": sources["private"],
                "local_social_calls": sources["local_social"],
                "macro_calls": sources["macro"],
                "search_style": search_style(item.trace),
            }
        )
    return rows


# -- 3. seed_dispersion.csv ------------------------------------------------

DISPERSION_COLUMNS = [
    "condition",
    "num_seeds",
    "modal_ranks",
    "modal_rank_variance",
    "mean_pairwise_js",
    "optimal_rates",
    "optimal_rate_variance",
    "entropy_bits",
]


def join_list(values: Iterable[float | int | None], digits: int = 6) -> str:
    """シード昇順のリスト列。測れなかった要素は空にする。"""
    return ";".join("" if value is None else fmt(value, digits) for value in values)


# -- 4. invalid_answers.csv ------------------------------------------------

INVALID_COLUMNS = [
    "condition",
    "seed",
    "round",
    "agent_index",
    "budget_k",
    "cause",
    "raw_final_answer",
    "finish_reason",
    "thinking_field",
    "thinking_excerpt",
]


def invalid_rows(
    run: RunResult,
    thinking: dict[tuple[str, int], ThinkingRecord],
) -> list[dict[str, float | int | str | None]]:
    """無効回答を1件1行で並べる。

    ``raw_final_answer`` は runs.jsonl の値をそのまま出す。無効の大半はそこが
    空で、モデルが書いた文字は thinking.jsonl 側にしかない。**両者を同じ列に
    混ぜない**ように、拾ってきた本文は別の列に置き、どの欄から取ったかを添える。
    """
    board: ProductBoard = ProductBoard.from_seed(run.seed, LAYOUTS[run.layout])
    labels = list(board.product_labels)

    rows = []
    for item in sorted(run.agent_rounds, key=lambda a: (a.round_number, a.agent_index)):
        if item.chosen_product is not None:
            continue
        trace = item.trace
        turn = final_turn(trace)
        record = thinking.get((trace.trial_id, turn.turn_index)) if turn is not None else None

        field = ""
        text = ""
        if record is not None:
            if record.content:
                field, text = "content", record.content
            elif record.reasoning_content:
                field, text = "reasoning_content", record.reasoning_content

        rows.append(
            {
                "condition": run.condition,
                "seed": run.seed,
                "round": item.round_number,
                "agent_index": item.agent_index,
                "budget_k": item.budget_k,
                "cause": invalid_cause(trace, labels),
                "raw_final_answer": excerpt(trace.raw_final_answer),
                "finish_reason": turn.finish_reason if turn is not None else None,
                "thinking_field": field,
                "thinking_excerpt": excerpt(text),
            }
        )
    return rows


# -- 書き出し --------------------------------------------------------------


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([fmt(row.get(column)) for column in columns])  # type: ignore[arg-type]


# -- 検証 ------------------------------------------------------------------


def validate_consistency(
    summary: Sequence[dict[str, object]],
    invalid: Sequence[dict[str, object]],
) -> list[str]:
    """出力テーブル内の整合性を検証し、問題点をすべて返す。"""
    problems: list[str] = []

    # 一貫性：有効回答数と無効回答数の合計は必ず分母に一致する。
    for row in summary:
        if int(row["valid_n"]) + int(row["invalid_n"]) != int(row["num_agents"]):  # type: ignore[call-overload]
            problems.append(f"valid_n + invalid_n ≠ num_agents（{row['condition']} seed{row['seed']} R{row['round']}）")
    if sum(int(row["invalid_n"]) for row in summary) != len(invalid):  # type: ignore[call-overload]
        problems.append("invalid_n の合計が invalid_answers.csv の行数と合わない")

    return problems


# -- README ----------------------------------------------------------------

README = """# 採用実験 指標CSV の列定義

`scripts/export_plan5_metrics.py` が書き出した4本の CSV の列定義。**指標を選ぶための
作業台であって、選定の結果ではない。** どの指標を採るかは人が決める。

対象は採用実験の条件・シード・ラウンド。LLM は呼んでいない。保存済みの
`runs.jsonl` と `thinking.jsonl` からの後段計算のみ。

計算はすべて `src/shachi/env/infoboard/adoption_metrics.py` と
`scripts/choice_distribution.py` の既存定義を import して行っており、それらの意味は
変えていない。以下で「新規」と書いた列だけが今回追加した派生量である。

## 読む前に知っておくこと

- **生の製品ラベルはシードをまたいで合算できない。** 盤面はシードから決まるので
  （`ProductBoard.from_seed`）、`Product A` の効用はシードごとに違う。比較には
  `utility_ranks()` で貼り替えた効用順位（1 が最適）を使っている。
- **ラウンド内一意マス数と累積一意マス数は別物。** トレースはラウンドごとに作り
  直されるので、1トレースの一意マス数は「そのラウンドで新しく見た量」である。
  「その時点で何を知っているか」は `cumulative_cells()` で累積したほう。
- **分母が2種類ある。** `rank*_rate` と `optimal_rate` は無効回答を含む
  `num_agents` が分母。`modal_share` は有効回答数 `valid_n` が分母（既存定義）。
  同じ行の中で分母が違うので、足し合わせるときは注意すること。
- **Moran's I の空欄は 0 ではない。** 分散が 0 で計算できないラウンドは空欄にして
  ある。「空間構造が無い」のではなく「測れていない」。無相関のときの期待値も 0 では
  なく −1/(n−1) で、`morans_i_expected` 列に入れてある。
- 条件やシードでエージェント数が異なる可能性がある。件数をそのまま足す前に
  `num_agents` を確認する。
- 数値の空欄はすべて欠測であり、0 で埋めていない。

## 1. `condition_round_summary.csv`（48行 = 4条件 × 3シード × 4ラウンド）

識別

- `condition`, `seed`, `round` — 条件・シード・ラウンド番号。
- `num_agents` — そのラウンドのエージェントラウンド数。多くの率の分母になる。
- `valid_n` / `invalid_n` — `chosen_product` が読めた件数 / 読めなかった件数。
  合計は必ず `num_agents` に一致する。（新規）

選択分布

- `rank1_count`〜`rank5_count` — 効用順位別の選択度数。1 が最適。有効回答のみ。
  `choice_distribution.by_rank` と同じ計算をシード別の粒度で行ったもの。（新規）
- `rank1_rate`〜`rank5_rate` — `rankN_count / num_agents`。**分母は無効込み**なので、
  無効があると合計は 1 に満たない。（新規）
- `modal_share` — 最頻製品を選んだ割合。**分母は `valid_n`**。
  既存 `RoundSummary.modal_share`。
- `entropy_bits` — 選択分布のシャノンエントロピー（bit）。既存 `shannon_entropy`。
- `entropy_normalized` — `entropy_bits / log2(製品数)`。既存 `normalized_entropy`。

選択の質

- `optimal_rate` — 最適製品を選んだ割合。分母は `num_agents`。（既存）
- `mean_utility_rank` / `sd_utility_rank` — 有効回答の効用順位の平均 / 標本標準偏差
  （ddof=1）。有効2件未満は空欄。（新規）
- `modal_product_rank` — 最頻製品の効用順位。有効回答が無ければ空欄。（既存）

取得情報量

- `mean/sd/min/max/gini_cells_round` — そのラウンドで新しく開いたマス数の平均・
  標本標準偏差・最小・最大・Gini。`mean` と `gini` は既存、`sd`/`min`/`max` は
  同じベクトルから計算した新規列。
- `mean/sd/min/max/gini_cells_cumulative` — 同上。そのラウンド終了時点までに
  開いたマス数の累積について。

探索量

- `mean_budget_k` — 割り当てた探索予算 k の平均。（既存）
- `mean_calls` — 1エージェントあたりの試行呼び出し数。malformed も断られた分も含む。（既存）
- `compliance_rate` — 呼び出し数がちょうど k だったエージェントの割合。（既存）
- `no_call_rate` — 一度も呼ばなかったエージェントの割合。（既存）
- `refused_call_rate` — `CallStatus.REFUSED` の件数 ÷ `trace.tool_calls` の全試行件数。
  分母には成功・引数エラー・未知ツール・REFUSED をすべて含む。
  **分母が 0 なら空欄。**（新規）
- `over_budget_agent_round_rate` — REFUSED を1件以上含むエージェントラウンド数 ÷
  `num_agents`。判定は `over_budget` フラグではなく `CallStatus.REFUSED`。（新規）

情報源

- `private_share`, `local_social_share`, `macro_share` — 情報源別の呼び出し割合。
  既存 `RoundSummary.source_shares_pooled`（呼び出し数で按分）。成功した呼び出しのみが対象。

空間

- `morans_i_optimal` — 最適製品を選んだか（0/1）の空間的自己相関。測れなければ空欄。（既存）
- `morans_i_rank` — 効用順位（符号反転して「大きいほど良い」に揃えたもの）の
  空間的自己相関。測れなければ空欄。（既存）
- `morans_i_expected` — 無相関のときの期待値 −1/(n−1)。（既存）

## 2. `agent_round_metrics.csv`（1行 = 1エージェント × 1ラウンド）

| 列 | 定義 |
| --- | --- |
| `condition`, `seed`, `round`, `agent_index`, `person_id` | 識別子。`person_id` は合成人口の行 |
| `budget_k` | そのラウンドに割り当てられた探索予算 |
| `valid_answer` | 回答から製品を1つ読み取れたか |
| `chosen_product` | 生の製品ラベル。**シードをまたいで数えないこと** |
| `utility_rank` | その製品の効用順位（1 が最適）。無効なら空欄 |
| `is_optimal` | 最適製品だったか。無効なら空欄 |
| `tool_calls` | 試行した呼び出し数（`len(trace.tool_calls)`）。malformed も断られた分も含む |
| `refused_calls` | そのエージェントラウンドの `CallStatus.REFUSED` 件数（新規） |
| `attempted_over_budget` | `refused_calls > 0` なら true（新規） |
| `unique_cells_round` | そのラウンドで新しく開いた一意マス数（成功した呼び出しのみ） |
| `unique_cells_cumulative` | そのラウンド終了時点までに開いた一意マス数の累積 |
| `private_calls`, `local_social_calls`, `macro_calls` | 情報源別の成功呼び出し数 |
| `search_style` | `no_call` / `sequential` / `batch` / `mixed`（新規。下記） |

`search_style` は `TurnRecord.num_tool_calls` だけで判定する。呼び出しのあった
ターン（`num_tool_calls > 0`）だけを見る：

    turns = [t for t in trace.turns if t.num_tool_calls > 0]
    turns が空                          -> "no_call"
    すべて num_tool_calls == 1          -> "sequential"
    turns がちょうど1つで、その値 >= 2  -> "batch"
    turns が複数で、2 以上が1つ以上ある -> "mixed"

例: `[1, 1, 1]` は sequential、`[3]` は batch、`[2, 1]` と `[2, 2]` は mixed、
`[]` は no_call。まとめて呼んだ後にもう一度呼んでいるなら、結果を見てから次を
決めた回が混じっているので `batch` ではなく `mixed` になる。

**k=1 は定義上ほぼ必ず `sequential` になる**（1回しか呼べないので同時呼び出しが
起こりえない）。条件 A の値を「逐次的に探索した」と読んではいけない。なお既存
コードで「探索スタイル」と呼ばれているのは `view_product`（行）と `compare_on`
（列）の使い分けで、この列とは別の話である。

## 3. `seed_dispersion.csv`（1行 = 条件）

**最終ラウンド（R4）だけの値**である。既存 `adoption_metrics.seed_dispersion()`
の出力をそのまま列にした。リスト列はシード昇順の `;` 区切り。

| 列 | 定義 |
| --- | --- |
| `condition` | 条件 |
| `num_seeds` | 集計に入ったシード数 |
| `modal_ranks` | 各シードの最頻製品の効用順位。測れなければ空要素 |
| `modal_rank_variance` | 上の標本分散（ddof=1） |
| `mean_pairwise_js` | シード対ごとの Jensen–Shannon 距離の平均。分布は効用順位に貼り替えてから比べている |
| `optimal_rates` | 各シードの最適製品選択率 |
| `optimal_rate_variance` | 上の標本分散（ddof=1） |
| `entropy_bits` | 各シードの選択エントロピー |

`optimal_rate_variance`、`modal_ranks`、`mean_pairwise_js` は分布の異なる側面を表すため、
目的に応じて使い分ける。

## 4. `invalid_answers.csv`（1行 = 無効回答1件）

| 列 | 定義 |
| --- | --- |
| `condition`, `seed`, `round`, `agent_index`, `budget_k` | 識別子 |
| `cause` | 下表のいずれか（新規） |
| `raw_final_answer` | `trace.raw_final_answer` をそのまま（300字で切る） |
| `finish_reason` | 最終回答ターンの `finish_reason` |
| `thinking_field` | 抜粋の出所。`content` か `reasoning_content` か、無ければ空 |
| `thinking_excerpt` | `thinking.jsonl` から `trial_id` + `turn_index` で引いた本文の先頭300字 |

`raw_final_answer` と `thinking_excerpt` を分けてあるのは、**どちらの記録に何が
あったかを崩さない**ため。前者は環境が回答として読もうとした文字列、後者はモデルが
書いた文字列で、無効回答の大半は前者が空で後者にだけ中身がある。

| `cause` | 判定 |
| --- | --- |
| `empty_content` | `raw_final_answer` が空、かつ `finish_reason != "length"` |
| `unreadable_multiple` | 本文はあるが製品名を2つ以上含む |
| `unreadable_none` | 本文はあるが製品名を含まない |
| `generation_limit` | `finish_reason == "length"`（生成上限に当たった） |

環境の `_read_choice` は「本文に現れた製品名がちょうど1つ」を有効とするので、本文が
ありながら無効なのは 0 個か 2 個以上のどちらかになる。

## 検証

書き出し後、有効回答数と無効回答数の合計、および無効回答テーブルの行数について
内部整合性を検証する。未発表の参照値との照合は含めない。
"""


# -- 入口 ------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="採用実験が書いた runs.jsonl / rounds.jsonl")
    parser.add_argument("--thinking", action="append", type=Path, default=[], help="thinking.jsonl（複数可）")
    parser.add_argument("--out", type=Path, required=True, help="CSV の保存先ディレクトリ")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("ランが1件も読めませんでした")
    runs = sorted(runs, key=lambda run: (condition_key(run.condition), run.seed))
    thinking = load_thinking(args.thinking)

    summaries_by_run: dict[tuple[str, int], list[RoundSummary]] = {}
    all_summaries: list[RoundSummary] = []
    for run in runs:
        summaries = summarize_run(run)
        summaries_by_run[(run.condition, run.seed)] = summaries
        all_summaries.extend(summaries)

    summary_table: list[dict[str, object]] = []
    agent_table: list[dict[str, object]] = []
    invalid_table: list[dict[str, object]] = []
    for run in runs:
        summary_table.extend(row.values for row in summary_rows(run, summaries_by_run[(run.condition, run.seed)]))
        agent_table.extend(agent_rows(run))
        invalid_table.extend(invalid_rows(run, thinking))

    dispersion_table: list[dict[str, object]] = []
    for item in sorted(seed_dispersion(all_summaries, runs), key=lambda d: condition_key(d.condition)):
        dispersion_table.append(
            {
                "condition": item.condition,
                "num_seeds": item.num_seeds,
                "modal_ranks": join_list(item.modal_ranks, 0),
                "modal_rank_variance": item.modal_rank_variance,
                "mean_pairwise_js": item.mean_pairwise_js,
                "optimal_rates": join_list(item.optimal_rates),
                "optimal_rate_variance": item.optimal_rate_variance,
                "entropy_bits": join_list(item.entropy_bits),
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "condition_round_summary.csv", SUMMARY_COLUMNS, summary_table)
    write_csv(args.out / "agent_round_metrics.csv", AGENT_COLUMNS, agent_table)
    write_csv(args.out / "seed_dispersion.csv", DISPERSION_COLUMNS, dispersion_table)
    write_csv(args.out / "invalid_answers.csv", INVALID_COLUMNS, invalid_table)
    (args.out / "README_metrics.md").write_text(README, encoding="utf-8")

    print(f"{len(runs)} ラン / {len(agent_table)} エージェントラウンド -> {args.out}")
    print(f"  condition_round_summary.csv : {len(summary_table)} 行")
    print(f"  agent_round_metrics.csv     : {len(agent_table)} 行")
    print(f"  seed_dispersion.csv         : {len(dispersion_table)} 行")
    print(f"  invalid_answers.csv         : {len(invalid_table)} 行")
    print("  README_metrics.md")

    problems = validate_consistency(summary_table, invalid_table)
    if problems:
        print("\n出力テーブル内で整合しない点:")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
