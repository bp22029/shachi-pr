"""ツール呼び出しプローブの掃引結果をモデル横断で判定する。

各モデルの実行が書き出した traces.jsonl を並べて渡す。1モデル分の判定は
`shachi.env.infoboard.metrics.judge_model` が行い、モデル横断の判定
（採用可 / 条件付き採用 / 設計変更 / 中止）はここで行う。

    uv run scripts/analyze_toolprobe.py outputs/hydra/main_toolprobe/*/traces.jsonl

閾値はすべて metrics.py 側の定数である。観測値に合わせて閾値を動かさないこと。
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from shachi.env.infoboard.metrics import (
    GATE_BUDGET_K,
    MIN_COMPLIANCE_RATE,
    ModelVerdict,
    ProbeSummary,
    judge_model,
    summarize_by_budget,
)
from shachi.env.infoboard.trace import TrialTrace

COLUMNS = (
    ("model", "{}"),
    ("mode", "{}"),
    ("k", "{}"),
    ("n", "{}"),
    ("abort", "{}"),
    ("unique", "{:.2f}"),
    ("calls", "{:.2f}"),
    ("comply", "{:.2f}"),
    ("no_call", "{:.2f}"),
    ("over", "{:.2f}"),
    ("dup", "{:.2f}"),
    ("fmt_err", "{:.2f}"),
    ("norm", "{:.2f}"),
    ("valid", "{:.2f}"),
    ("sec", "{:.1f}"),
    ("tok", "{:.0f}"),
    ("retries", "{}"),
)


def load_traces(paths: Sequence[Path]) -> list[TrialTrace]:
    traces = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    traces.append(TrialTrace.model_validate(json.loads(line)))
    return traces


def summary_row(summary: ProbeSummary, mode: str) -> list[str]:
    values = [
        summary.model,
        mode,
        summary.budget_k,
        summary.num_trials,
        summary.num_aborted,
        summary.mean_unique_cells,
        summary.mean_attempted_calls,
        summary.compliance_rate,
        summary.no_tool_call_rate,
        summary.over_budget_rate,
        summary.duplicate_rate,
        summary.format_error_rate,
        summary.normalized_rate,
        summary.output_valid_rate,
        summary.mean_latency_sec,
        summary.mean_total_tokens,
        summary.connection_retries,
    ]
    return [fmt.format(value) for (_, fmt), value in zip(COLUMNS, values)]


def render_table(rows: Sequence[Sequence[str]]) -> str:
    headers = [name for name, _ in COLUMNS]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    lines = [" | ".join(header.ljust(width) for header, width in zip(headers, widths))]
    lines.append("-|-".join("-" * width for width in widths))
    for row in rows:
        lines.append(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    return "\n".join(lines)


def overall_decision(verdicts: Sequence[ModelVerdict]) -> str:
    """4種類の判定をモデル横断で行う。重い方から順に見る。"""
    if not any(verdict.max_compliant_budget is not None and verdict.max_compliant_budget >= 3 for verdict in verdicts):
        return (
            "中止: どのモデルも k=3 の遵守率が "
            f"{MIN_COMPLIANCE_RATE} に届かない。探索回数を独立変数とする設計自体の見直しが要る。"
        )
    adoptable = [verdict for verdict in verdicts if verdict.adoptable]
    if adoptable:
        names = ", ".join(verdict.model for verdict in adoptable)
        return f"採用可: {names}"
    if not any(verdict.monotone_unique_cells for verdict in verdicts):
        return (
            "設計変更: どのモデルでも一意マス数が k に対して単調増加しない。"
            "探索予算をプロンプト指示ではなく環境モジュール内のカウンタで強制する実装に切り替える。"
        )
    best = max(
        (verdict for verdict in verdicts if verdict.max_compliant_budget is not None),
        key=lambda verdict: verdict.max_compliant_budget or 0,
    )
    return (
        f"条件付き採用: 最良は {best.model}。本実験の k 上限を "
        f"{best.max_compliant_budget} まで下げる（例：B' を k={best.max_compliant_budget} に再定義）。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="各モデルの traces.jsonl")
    args = parser.parse_args()

    traces = load_traces(args.traces)
    if not traces:
        raise SystemExit("トレースが1件も読めませんでした")

    # 最終回答の取得方式が違えば別の条件なので、混ぜて集計しない。
    by_model: dict[tuple[str, str], list[TrialTrace]] = {}
    for trace in traces:
        by_model.setdefault((trace.model, trace.final_answer_mode), []).append(trace)

    rows = []
    verdicts = []
    for key in sorted(by_model):
        summaries = summarize_by_budget(by_model[key])
        rows.extend(summary_row(summary, key[1]) for summary in summaries)
        verdicts.append((key[1], judge_model(summaries)))

    print(render_table(rows))
    print()
    print(f"判定（ゲートは k={GATE_BUDGET_K}）")
    for mode, verdict in verdicts:
        status = "採用可" if verdict.adoptable else "不可"
        print(f"  {verdict.model} [{mode}]: {status}")
        for failure in verdict.failures:
            print(f"      - {failure}")
    print()
    print(overall_decision([verdict for _, verdict in verdicts]))


if __name__ == "__main__":
    main()
