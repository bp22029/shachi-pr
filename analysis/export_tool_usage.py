#!/usr/bin/env python3
"""runs.jsonl から、道具別の呼び出し回数を後段集計する。

    python analysis/export_tool_usage.py <runs.jsonl> ...

**LLM は呼ばない。** 保存済みトレースの数え直しだけである。

書き出すもの: ``tool_usage_by_condition_round.csv``
（1行 = 条件 × シード × ラウンド × 道具）

**試行と成功を分けて数える。** `trace.tool_calls` には引数エラー・未知の道具・
予算超過で断られた呼び出しも入っている。割合の分母に入れてよいのは
``CallStatus.OK`` だけで、これは既存の `adoption_metrics.summarize_run` が
情報源割合を出すときの扱いと同じ。

入力するランの条件・シード・モデルが比較可能かは、対応する Hydra config を
利用者が確認する。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from analyze_adoption import load_runs  # noqa: E402

from shachi.env.infoboard.trace import CallStatus  # noqa: E402

#: 集計対象の道具と、それが買う情報源。情報源は環境が付けた
#: `information_source` と同じ対応で、ここで決め直しているわけではない。
TOOLS: dict[str, str] = {
    "view_product": "private",
    "compare_on": "private",
    "get_neighbour_choice": "local_social",
    "get_adoption_share": "macro",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="集計する runs.jsonl のパス（複数可）")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "tool_usage_by_condition_round.csv")
    args = ap.parse_args()

    paths = args.runs
    for path in paths:
        if not path.exists():
            raise SystemExit(f"{path} が見つかりません")

    runs = load_runs(paths)

    # 条件 x シード x ラウンド x 道具 -> 試行数 / 成功数
    attempted: Counter[tuple[str, int, int, str]] = Counter()
    succeeded: Counter[tuple[str, int, int, str]] = Counter()
    agent_rounds: Counter[tuple[str, int, int]] = Counter()
    #: 対象外の道具名が出たら黙って落とさず、最後に報告する
    other_names: Counter[str] = Counter()
    #: どの道具にも解決しなかった試行。CSV では tool="(unparsed)" の行にする
    unparsed: Counter[tuple[str, int, int]] = Counter()
    for run in runs:
        for item in run.agent_rounds:
            key3 = (run.condition, run.seed, item.round_number)
            agent_rounds[key3] += 1
            for call in item.trace.tool_calls:
                name = call.tool_name
                if name not in TOOLS:
                    other_names[name] += 1
                    unparsed[key3] += 1
                    continue
                attempted[(*key3, name)] += 1
                if call.status is CallStatus.OK:
                    succeeded[(*key3, name)] += 1

    keys3 = sorted(agent_rounds)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "condition",
                "seed",
                "round",
                "tool",
                "information_source",
                "attempted_calls",
                "success_calls",
                "failed_calls",
                "success_rate",
                "success_share",
                "success_calls_per_agent",
                "num_agents",
            ]
        )
        for condition, seed, round_number in keys3:
            n = agent_rounds[(condition, seed, round_number)]
            total_ok = sum(succeeded[(condition, seed, round_number, tool)] for tool in TOOLS)
            for tool, source in TOOLS.items():  # noqa: B007
                key = (condition, seed, round_number, tool)
                tried, ok = attempted[key], succeeded[key]
                w.writerow(
                    [
                        condition,
                        seed,
                        round_number,
                        tool,
                        source,
                        tried,
                        ok,
                        tried - ok,
                        f"{ok / tried:.6f}" if tried else "",
                        f"{ok / total_ok:.6f}" if total_ok else "",
                        f"{ok / n:.6f}" if n else "",
                        n,
                    ]
                )
            # 道具名として解決しなかった試行。成功は定義上 0 なので割合の分母には入らないが、
            # 「試行したのに数えられていない呼び出し」を消さないために行として残す
            tried = unparsed[(condition, seed, round_number)]
            if tried:
                w.writerow(
                    [
                        condition,
                        seed,
                        round_number,
                        "(unparsed)",
                        "",
                        tried,
                        0,
                        tried,
                        "0.000000",
                        "0.000000",
                        "0.000000",
                        n,
                    ]
                )
    print(f"wrote {args.out}")

    total_tried = sum(attempted.values())
    total_ok = sum(succeeded.values())
    print(
        f"\n対象4道具の呼び出し: 試行 {total_tried} 件 / 成功 {total_ok} 件"
        f"（失敗 {total_tried - total_ok} 件、成功率 {total_ok / total_tried:.3f}）"
    )
    if other_names:
        print("対象外の道具名（集計から外した）:")
        for name, count in other_names.most_common():
            print(f"  {name!r}: {count} 件")
    else:
        print("対象外の道具名は現れなかった。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
