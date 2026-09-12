"""保存済み思考ログの探索的な語彙集計を表に出す。

    python scripts/analyze_thinking.py <出力先>/runs.jsonl --thinking <出力先>/thinking.jsonl

runs.jsonl は分母（全エージェントラウンド）を、thinking.jsonl は本文を与える。
掃引が複数のディレクトリに分かれているときは、どちらも複数渡してよい。

LLM は呼ばない。計算は `shachi.env.infoboard.thinking_metrics` 側にあり、
ここは表示だけを行う。

判定は語彙ベースの操作化であり、意味分類ではない。語彙は thinking_metrics の
先頭にまとまっているため、基準を変更して再計算できる。
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from shachi.env.infoboard.thinking_metrics import ThinkingRate, load_thinking, summarize_thinking

CONDITION_ORDER = ("A", "B", "B_prime", "C")


def condition_key(condition: str) -> tuple[int, str]:
    return (CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER), condition)


def load_trial_ids(paths: Sequence[Path]) -> list[str]:
    """runs.jsonl / rounds.jsonl から全エージェントラウンドの trial_id を集める。"""
    seen: dict[str, None] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                for agent_round in payload.get("agent_rounds", []):
                    seen[agent_round["trace"]["trial_id"]] = None
    return list(seen)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i]) for i in range(len(headers))
    ]
    lines = [" | ".join(header.ljust(width) for header, width in zip(headers, widths))]
    lines.append("-|-".join("-" * width for width in widths))
    for row in rows:
        lines.append(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    return "\n".join(lines)


def print_rates(rates: Sequence[ThinkingRate]) -> None:
    print("【思考ログの分析】エージェントラウンド単位の探索的な語彙出現率")
    rows = [
        [
            rate.condition,
            str(rate.round_number),
            f"{rate.insufficient:.3f}",
            f"{rate.majority:.3f}",
            f"{rate.persona_strict:.3f}",
            f"{rate.persona_loose:.3f}",
            f"{rate.persona_linked:.3f}",
            f"{rate.num_with_text}/{rate.num_agent_rounds}",
        ]
        for rate in sorted(rates, key=lambda r: (condition_key(r.condition), r.round_number))
    ]
    headers = ["cond", "R", "情報不足", "多数派", "ペルソナ厳", "ペルソナ緩", "ペルソナ判断", "本文あり/全体"]
    print(render_table(headers, rows))
    print("  ペルソナ厳 = 一人称の文脈を伴う場合のみ。緩 = 語が出れば数える。")
    print("  分母は runs.jsonl の全エージェントラウンド。本文のない体は分子に入らない。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="runs.jsonl（分母）")
    parser.add_argument("--thinking", nargs="+", type=Path, required=True, help="thinking.jsonl（本文）")
    parser.add_argument("--json", action="store_true", help="集計値を JSON で出す")
    args = parser.parse_args()

    trial_ids = load_trial_ids(args.runs)
    if not trial_ids:
        raise SystemExit("エージェントラウンドが1件も読めませんでした")
    texts = load_thinking(args.thinking)
    rates = summarize_thinking(trial_ids, texts)

    if args.json:
        print(json.dumps([rate.__dict__ for rate in rates], ensure_ascii=False, indent=2))
        return

    print(f"{len(trial_ids)} エージェントラウンド / 本文のあるもの {len(texts)} 件")
    print()
    print_rates(rates)


if __name__ == "__main__":
    main()
