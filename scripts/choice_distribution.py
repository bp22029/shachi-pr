"""各ラウンド終了時の製品選択の度数分布を出す。論文の記述統計用。

    python scripts/choice_distribution.py <出力先>/runs.jsonl [...] [--csv]

`analyze_adoption.py` はエントロピーや最頻シェアといった要約統計を出すが、
**生の度数**は出さない。論文に載せる記述統計としてはそちらが要るので分けた。

2つの表を出す。

* **効用順位別**（rank1 が最適）。盤面はシードごとに製品ラベルの割り当てが
  変わるので、**生ラベルはシードをまたいで足せない**。順位に貼り替えて初めて
  条件×ラウンドで合算できる。
* **生ラベル別**（ラン単位）。実際に観測された分布そのもの。付録向け。

どちらも**無効回答を隠さない**。分母はそのラウンドのエージェント数であり、
選択の度数を足しても分母には届かない。
"""

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from shachi.env.infoboard.adoption_env import RunResult
from shachi.env.infoboard.adoption_metrics import utility_ranks

CONDITION_ORDER = ("A", "B", "B_prime", "C")
RANKS = ("rank1", "rank2", "rank3", "rank4", "rank5")


def condition_key(condition: str) -> tuple[int, str]:
    index = CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER)
    return (index, condition)


def load_runs(paths: Sequence[Path]) -> list[RunResult]:
    runs: list[RunResult] = []
    seen: set[tuple[str, int]] = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                payload = json.loads(line)
                if "round_number" in payload or "trial_id" in payload:
                    continue
                run = RunResult.model_validate(payload)
                if (run.condition, run.seed) in seen:
                    continue
                seen.add((run.condition, run.seed))
                runs.append(run)
    return runs


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i]) for i in range(len(headers))
    ]
    lines = [" | ".join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append("-|-".join("-" * w for w in widths))
    for row in rows:
        lines.append(" | ".join(c.ljust(w) for c, w in zip(row, widths)))
    return "\n".join(lines)


def by_rank(runs: Sequence[RunResult]) -> list[list[str]]:
    """条件 × ラウンドで、3シードを合算した効用順位別の度数。"""
    counts: dict[tuple[str, int], Counter[str]] = {}
    totals: Counter[tuple[str, int]] = Counter()
    for run in runs:
        ranks = utility_ranks(run.seed, run.layout)
        for agent_round in run.agent_rounds:
            key = (run.condition, agent_round.round_number)
            counts.setdefault(key, Counter())
            totals[key] += 1
            product = agent_round.chosen_product
            counts[key][f"rank{ranks[product]}" if product else "無効"] += 1

    rows = []
    for key in sorted(counts, key=lambda k: (condition_key(k[0]), k[1])):
        total = totals[key]
        row = [key[0], str(key[1])]
        row += [f"{counts[key][r]}" for r in RANKS]
        row.append(str(counts[key]["無効"]))
        row.append(str(total))
        row.append(f"{counts[key]['rank1'] / total:.3f}")
        rows.append(row)
    return rows


def by_label(runs: Sequence[RunResult]) -> list[list[str]]:
    """ラン × ラウンドで、実際の製品ラベル別の度数。"""
    rows = []
    for run in sorted(runs, key=lambda r: (condition_key(r.condition), r.seed)):
        labels = sorted({a.chosen_product for a in run.agent_rounds if a.chosen_product})
        labels = sorted(set(labels) | {f"Product {c}" for c in "ABCDE"})
        ranks = utility_ranks(run.seed, run.layout)
        for round_number in sorted({a.round_number for a in run.agent_rounds}):
            picked = [a.chosen_product for a in run.agent_rounds if a.round_number == round_number]
            counts = Counter(p for p in picked if p)
            row = [run.condition, str(run.seed), str(round_number)]
            row += [str(counts[label]) for label in labels]
            row.append(str(sum(1 for p in picked if not p)))
            row.append(str(len(picked)))
            # 順位対応を毎行に出す。ラベルの効用がシードごとに違うので、
            # この列がないと生の度数を読み違える。
            row.append(" ".join(f"{label[-1]}={ranks[label]}" for label in labels))
            rows.append(row)
    header = ["cond", "seed", "R"] + labels + ["無効", "n", "順位（1が最適）"]
    return [header] + rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="runs.jsonl（複数可）")
    parser.add_argument("--csv", action="store_true", help="生ラベル表を CSV で標準出力に出す")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("ランが1件も読めませんでした")

    label_rows = by_label(runs)
    if args.csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerows(label_rows)
        return

    print(f"{len(runs)} ラン / 条件 {sorted({r.condition for r in runs})} / シード {sorted({r.seed for r in runs})}")
    print()
    print("【効用順位別】3シード合算。rank1 が最適。無効回答は隠さない")
    headers = ["cond", "R"] + list(RANKS) + ["無効", "n", "rank1率"]
    print(render_table(headers, by_rank(runs)))
    print()
    print("【生ラベル別】ラン単位。**シードをまたいで足さないこと**（ラベルの効用が違う）")
    print(render_table(label_rows[0], label_rows[1:]))


if __name__ == "__main__":
    main()
