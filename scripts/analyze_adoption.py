"""採用実験の runs.jsonl から指標を計算して表に出す。

    python scripts/analyze_adoption.py outputs/hydra/main_adoption/*/runs.jsonl

掃引が途中で止まったときは rounds.jsonl も渡せる。完走しなかったランを
終わったラウンドまで復元して、同じ表に載せる。

    python scripts/analyze_adoption.py <出力先>/runs.jsonl <出力先>/rounds.jsonl

LLM は一度も呼ばない。計算はすべて
`shachi.env.infoboard.adoption_metrics` 側にあり、ここは表示だけを行う。

`--json` を付けると、集計前の1ラン・1ラウンド単位の値をそのまま出す。図を
描くときや、ここにない切り口で見たいときはそちらを使うこと。
"""

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from shachi.env.infoboard.adoption_env import RoundCheckpoint, RunResult, runs_from_checkpoints
from shachi.env.infoboard.adoption_metrics import (
    SOURCE_KINDS,
    ConditionRound,
    RoundSummary,
    SeedDispersion,
    aggregate_by_condition_round,
    morans_i_expectation,
    seed_dispersion,
    summarize_run,
)

CONDITION_ORDER = ("A", "B", "B_prime", "C")


def load_runs(paths: Sequence[Path]) -> list[RunResult]:
    """runs.jsonl と rounds.jsonl のどちらでも読む。

    行の形で見分ける。ラウンドのチェックポイントだけが最上位に round_number を
    持つ。完走したランを優先し、同じ (条件, シード) がチェックポイント側にも
    あれば捨てる。掃引ディレクトリを丸ごと渡しても二重に数えないため。
    """
    runs: list[RunResult] = []
    checkpoints: list[RoundCheckpoint] = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                if "trial_id" in payload:
                    raise SystemExit(f"{path} は本文のログです。runs.jsonl か rounds.jsonl を渡してください")
                if "round_number" in payload:
                    checkpoints.append(RoundCheckpoint.model_validate(payload))
                else:
                    runs.append(RunResult.model_validate(payload))

    complete = {(run.condition, run.seed) for run in runs}
    partial = [run for run in runs_from_checkpoints(checkpoints) if (run.condition, run.seed) not in complete]
    if partial:
        print(f"※ 未完のラン {len(partial)} 件をチェックポイントから復元しました", flush=True)
    return runs + partial


def condition_key(condition: str) -> tuple[int, str]:
    """A -> B -> B' -> C の順に並べる。未知の条件は末尾へ。"""
    return (CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER), condition)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i]) for i in range(len(headers))
    ]
    lines = [" | ".join(header.ljust(width) for header, width in zip(headers, widths))]
    lines.append("-|-".join("-" * width for width in widths))
    for row in rows:
        lines.append(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    return "\n".join(lines)


def mean_or_dash(values: Sequence[float]) -> str:
    if not values:
        return "-"
    return f"{sum(values) / len(values):+.3f}"


def print_main(aggregated: Sequence[ConditionRound]) -> None:
    print("【主指標①】ラン内の選択エントロピー / 収束（シード平均）")
    rows = [
        [
            item.condition,
            str(item.round_number),
            f"{item.entropy_bits:.3f}",
            f"{item.entropy_normalized:.3f}",
            f"{item.modal_share:.3f}",
            f"{item.optimal_rate:.3f}",
        ]
        for item in sorted(aggregated, key=lambda item: (condition_key(item.condition), item.round_number))
    ]
    print(render_table(["cond", "R", "entropy", "norm", "modal", "optimal"], rows))


def print_information(aggregated: Sequence[ConditionRound]) -> None:
    print("【副指標】保有情報量とその Gini（round = そのラウンドで新しく見た量, cum = 累積）")
    rows = [
        [
            item.condition,
            str(item.round_number),
            f"{item.mean_calls:.2f}",
            f"{item.compliance_rate:.2f}",
            f"{item.mean_cells_round:.2f}",
            f"{item.gini_cells_round:.3f}",
            f"{item.mean_cells_cumulative:.2f}",
            f"{item.gini_cells_cumulative:.3f}",
        ]
        for item in sorted(aggregated, key=lambda item: (condition_key(item.condition), item.round_number))
    ]
    print(render_table(["cond", "R", "calls", "comply", "cells", "gini", "cum", "gini_cum"], rows))


def print_sources(aggregated: Sequence[ConditionRound]) -> None:
    print("【副指標】情報源の配分（pooled = 呼び出し数で按分, macro = エージェントラウンド平均）")
    rows = []
    for item in sorted(aggregated, key=lambda item: (condition_key(item.condition), item.round_number)):
        row = [item.condition, str(item.round_number)]
        row += [f"{item.source_shares_pooled[kind]:.3f}" for kind in SOURCE_KINDS]
        row += [f"{item.source_shares_macro[kind]:.3f}" for kind in SOURCE_KINDS]
        rows.append(row)
    headers = ["cond", "R"] + [f"p_{kind}" for kind in SOURCE_KINDS] + [f"m_{kind}" for kind in SOURCE_KINDS]
    print(render_table(headers, rows))


def print_tools(aggregated: Sequence[ConditionRound]) -> None:
    print("【副指標】道具の選択＝探索スタイル（1エージェントあたりの呼び出し回数）")
    tools = sorted({tool for item in aggregated for tool in item.tool_calls_per_agent})
    rows = []
    for item in sorted(aggregated, key=lambda item: (condition_key(item.condition), item.round_number)):
        counts = [f"{item.tool_calls_per_agent.get(tool, 0.0):.2f}" for tool in tools]
        rows.append([item.condition, str(item.round_number)] + counts)
    print(render_table(["cond", "R"] + tools, rows))


def print_morans(aggregated: Sequence[ConditionRound], num_agents: int) -> None:
    expectation = morans_i_expectation(num_agents)
    print(f"【主指標③】Moran's I（無相関の期待値 {expectation:+.4f}、n/k = 測れたシード数/全シード数）")
    rows = []
    for item in sorted(aggregated, key=lambda item: (condition_key(item.condition), item.round_number)):
        rows.append(
            [
                item.condition,
                str(item.round_number),
                mean_or_dash(item.morans_i_optimal),
                f"{len(item.morans_i_optimal)}/{item.num_seeds}",
                mean_or_dash(item.morans_i_rank),
                f"{len(item.morans_i_rank)}/{item.num_seeds}",
            ]
        )
    print(render_table(["cond", "R", "I_optimal", "n/k", "I_rank", "n/k"], rows))
    print("  '-' は分散が 0 で計算できないラウンド。空間構造がないのではなく、測れていない。")


def print_dispersion(dispersions: Sequence[SeedDispersion]) -> None:
    print("【主指標②】シード間分散（最終ラウンド。順位は 1 が最適）")
    rows = []
    for item in sorted(dispersions, key=lambda item: condition_key(item.condition)):
        rows.append(
            [
                item.condition,
                str(item.num_seeds),
                ",".join("-" if rank is None else str(rank) for rank in item.modal_ranks),
                f"{item.modal_rank_variance:.3f}",
                f"{item.mean_pairwise_js:.3f}",
                ",".join(f"{rate:.2f}" for rate in item.optimal_rates),
                f"{item.optimal_rate_variance:.3f}",
            ]
        )
    headers = ["cond", "seeds", "modal_rank", "var_rank", "mean_JS", "optimal_rate", "var_opt"]
    print(render_table(headers, rows))
    print("  単一の分散指標だけでなく、modal_rank と mean_JS も併せて解釈する。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="採用実験が書いた runs.jsonl / rounds.jsonl")
    parser.add_argument("--json", action="store_true", help="集計前の1ラン・1ラウンド単位の値を JSON で出す")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("ランが1件も読めませんでした")

    summaries: list[RoundSummary] = []
    for run in runs:
        summaries.extend(summarize_run(run))

    if args.json:
        print(json.dumps([dataclasses.asdict(summary) for summary in summaries], ensure_ascii=False, indent=2))
        return

    agent_rounds = sum(len(run.agent_rounds) for run in runs)
    num_agents = max(run.num_agents for run in runs)
    print(f"{len(runs)} ラン / {agent_rounds} エージェントラウンド / 条件 {sorted({run.condition for run in runs})}")
    print(f"シード {sorted({run.seed for run in runs})} / 盤面 {sorted({run.layout for run in runs})}")
    print()

    aggregated = aggregate_by_condition_round(summaries)
    for section in (print_main, print_information, print_sources, print_tools):
        section(aggregated)
        print()
    print_morans(aggregated, num_agents)
    print()
    print_dispersion(seed_dispersion(summaries, runs))


if __name__ == "__main__":
    main()
