"""情報ボード採用実験の runs.jsonl から指標を計算する。

指標は保存済みトレースから後で導き、環境側には集計状態を持たせない。ここには
LLM を呼ばずに `RunResult` だけから計算できるものを集めている。

主な指標との対応：

* 主指標① ラン内の選択エントロピー -> :func:`shannon_entropy`
* 主指標② シード間分散 -> :func:`seed_dispersion`
* 主指標③ Moran's I -> :func:`morans_i`
* 副指標  最適製品の選択率・保有情報量の Gini・情報源の配分・道具の選択
  -> :class:`RoundSummary`

盤面はランのシードから決まるので（``ProductBoard.from_seed``）、製品ラベルは
シードごとに別の効用を指す。**シードをまたいで生ラベルを比べてはいけない。**
比較には効用順位（1 が最適）に貼り替えたラベルを使う。これが
:func:`utility_ranks` の役目である。

保有情報量には2つの意味があり、混同すると誤読する。トレースはラウンドごとに
作り直されるので、1トレースの一意マス数は「そのラウンドで新しく見た量」である。
「その時点で何を知っているか」は :func:`cumulative_cells` でラウンドをまたいで
累積する必要がある。両方を出す。
"""

import itertools
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from shachi.env.infoboard.adoption_env import AgentRound, RunResult
from shachi.env.infoboard.board import LAYOUTS, ProductBoard
from shachi.env.infoboard.trace import CallStatus

#: 情報源の種別。トレースの ``information_source`` が取る値と揃えてある。
SOURCE_KINDS: tuple[str, ...] = ("private", "local_social", "macro")

#: 盤面のマスを開く道具。行と列の使い分けを探索スタイルとして観測する。
BOARD_TOOLS: tuple[str, ...] = ("view_product", "compare_on")


# -- 汎用の統計量 ----------------------------------------------------------


def shannon_entropy(counts: Iterable[int]) -> float:
    """度数分布のシャノンエントロピー（bit）。

    空の分布と、1点に集中した分布は、どちらも 0.0 を返す。
    """
    values = [count for count in counts if count > 0]
    total = sum(values)
    if total == 0:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in values)


def normalized_entropy(counts: Iterable[int], num_categories: int) -> float:
    """エントロピーを取りうる最大値で割った値（0〜1）。

    製品数が違う盤面（layout）の間で比べられるようにするためのもの。
    """
    if num_categories < 2:
        return 0.0
    return shannon_entropy(counts) / math.log2(num_categories)


def gini(values: Sequence[float]) -> float:
    """Gini 係数。全員が同じ値なら 0.0、独占なら 1 に近づく。

    合計が 0 のとき（誰も何も見ていないラウンド）は 0.0 を返す。不平等が
    ないのではなく定義できないのだが、「全員が等しく何も持たない」を 0 と
    読むのは無理がないので、欠測にはしない。
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    total = sum(ordered)
    if total <= 0:
        return 0.0
    weighted = sum((index + 1) * value for index, value in enumerate(ordered))
    return (2 * weighted) / (n * total) - (n + 1) / n


def jensen_shannon_distance(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """2つの分布の Jensen-Shannon 距離（bit の平方根、0〜1）。

    シード間分散を「収束先がどれだけ違うか」として測るのに使う。分散と違い、
    カテゴリカルな結果に対して定義でき、値域が有界である。
    """
    keys = set(left) | set(right)
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total <= 0 or right_total <= 0:
        return 0.0

    divergence = 0.0
    for key in keys:
        p = left.get(key, 0.0) / left_total
        q = right.get(key, 0.0) / right_total
        m = (p + q) / 2
        if p > 0:
            divergence += p * math.log2(p / m) / 2
        if q > 0:
            divergence += q * math.log2(q / m) / 2
    return math.sqrt(max(divergence, 0.0))


def sample_variance(values: Sequence[float]) -> float:
    """標本分散（ddof=1）。2点未満では定義できないので 0.0 を返す。"""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def morans_i(values: Mapping[int, float], neighbours: Mapping[int, Sequence[int]]) -> float | None:
    """行標準化した重みでの Moran's I。

    重みは近隣関係そのもの（世帯座標の距離順 m 人）を使う。この関係は
    非対称でよく、行ごとに和が 1 になるよう標準化する。

    分散が 0 のとき、つまり全員が同じ値のときは ``None`` を返す。**床効果が
    起きているランではこれが常態である。** 0.0 を返すと「空間構造がない」と
    読めてしまうが、実際には測れていないので、区別できるようにしてある。

    値の解釈には期待値 :func:`morans_i_expectation` を併せて見ること。
    無相関のときの期待値は 0 ではなく -1/(n-1) である。
    """
    indices = [index for index in values if index in neighbours]
    n = len(indices)
    if n < 2:
        return None

    mean = sum(values[index] for index in indices) / n
    deviations = {index: values[index] - mean for index in indices}
    denominator = sum(deviation**2 for deviation in deviations.values())
    if denominator <= 0:
        return None

    numerator = 0.0
    weight_total = 0.0
    for index in indices:
        others = [other for other in neighbours[index] if other in deviations]
        if not others:
            continue
        weight = 1.0 / len(others)
        for other in others:
            numerator += weight * deviations[index] * deviations[other]
            weight_total += weight
    if weight_total <= 0:
        return None
    return (n / weight_total) * (numerator / denominator)


def morans_i_expectation(num_units: int) -> float:
    """空間的自己相関がないときの Moran's I の期待値 -1/(n-1)。"""
    if num_units < 2:
        return 0.0
    return -1.0 / (num_units - 1)


# -- 盤面まわり ------------------------------------------------------------


def utility_ranks(seed: int, layout: str) -> dict[str, int]:
    """製品ラベルを効用順位に対応づける。1 が最適、同点は index 順。

    盤面はシードから決まるので、順位に貼り替えて初めてシード間の比較ができる。
    """
    board: ProductBoard = ProductBoard.from_seed(seed, LAYOUTS[layout])
    ordered = sorted(board.product_labels, key=lambda label: (-board.total_score(label), label))
    return {label: rank for rank, label in enumerate(ordered, start=1)}


# -- 1ラウンド分の要約 -----------------------------------------------------


@dataclass(frozen=True)
class RoundSummary:
    """1ラン・1ラウンドぶんの指標。"""

    condition: str
    seed: int
    round_number: int
    num_agents: int

    # 主指標①：集団内の多様性
    entropy_bits: float
    entropy_normalized: float
    modal_share: float

    # 副指標：収束の原因側
    optimal_rate: float
    modal_product_rank: int | None

    # 副指標：保有情報量
    mean_cells_round: float
    mean_cells_cumulative: float
    gini_cells_round: float
    gini_cells_cumulative: float

    # 主指標③：空間的自己相関（測れないときは None）
    morans_i_optimal: float | None
    morans_i_rank: float | None
    morans_i_expected: float

    # 副指標：探索の配分と道具の選択
    source_shares_pooled: dict[str, float]
    source_shares_macro: dict[str, float]
    tool_calls_per_agent: dict[str, float]

    # トレースの健全性確認
    mean_budget_k: float
    mean_calls: float
    compliance_rate: float
    no_call_rate: float


def _opened_cells(agent_round: AgentRound) -> set[tuple[str, str]]:
    """そのラウンドで実際に開いたマス。失敗した呼び出しは数えない。"""
    cells: set[tuple[str, str]] = set()
    for call in agent_round.trace.tool_calls:
        if call.status is not CallStatus.OK:
            continue
        for cell in call.revealed_cells:
            cells.add((cell[0], cell[1]))
    return cells


def cumulative_cells(rounds: Sequence[AgentRound]) -> dict[tuple[int, int], set[tuple[str, str]]]:
    """(agent_index, round_number) -> そのラウンド終了時点で開き終えたマスの和集合。

    トレースはラウンドごとに作り直されるので、「知っている量」を見たいときは
    こちらを使う。1トレースの一意マス数は「そのラウンドで新しく見た量」である。
    """
    ordered = sorted(rounds, key=lambda item: (item.agent_index, item.round_number))
    accumulated: dict[int, set[tuple[str, str]]] = {}
    result: dict[tuple[int, int], set[tuple[str, str]]] = {}
    for agent_round in ordered:
        seen = accumulated.setdefault(agent_round.agent_index, set())
        seen |= _opened_cells(agent_round)
        result[(agent_round.agent_index, agent_round.round_number)] = set(seen)
    return result


def summarize_round(
    run: RunResult,
    round_number: int,
    ranks: Mapping[str, int],
    cumulative: Mapping[tuple[int, int], set[tuple[str, str]]],
) -> RoundSummary:
    """1ラウンド分の指標を計算する。"""
    rounds = [item for item in run.agent_rounds if item.round_number == round_number]
    num_agents = len(rounds)
    num_products = len(ranks)

    choices = {item.agent_index: item.chosen_product for item in rounds}
    counts = Counter(product for product in choices.values() if product is not None)
    decided = sum(counts.values())
    modal_product, modal_count = counts.most_common(1)[0] if counts else (None, 0)

    optimal_hits = sum(1 for product in choices.values() if product == run.optimal_product)

    cells_round = [len(_opened_cells(item)) for item in rounds]
    cells_cumulative = [len(cumulative[(item.agent_index, round_number)]) for item in rounds]

    neighbours = {int(key): value for key, value in run.neighbours.items()}
    optimal_indicator = {
        index: 1.0 if product == run.optimal_product else 0.0
        for index, product in choices.items()
        if product is not None
    }
    # 順位は小さいほど良い。符号を反転して「大きいほど良い」に揃えてある。
    rank_value = {
        index: float(-ranks[product]) for index, product in choices.items() if product is not None and product in ranks
    }

    pooled: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    macro_shares: dict[str, list[float]] = {kind: [] for kind in SOURCE_KINDS}
    compliant = 0
    no_call = 0
    total_calls = 0
    for item in rounds:
        calls = item.trace.tool_calls
        total_calls += len(calls)
        if len(calls) == item.budget_k:
            compliant += 1
        if not calls:
            no_call += 1
        own: Counter[str] = Counter()
        for call in calls:
            if call.status is not CallStatus.OK:
                continue
            tools[call.tool_name] += 1
            if call.information_source is not None:
                pooled[call.information_source] += 1
                own[call.information_source] += 1
        own_total = sum(own.values())
        if own_total > 0:
            for kind in SOURCE_KINDS:
                macro_shares[kind].append(own[kind] / own_total)

    pooled_total = sum(pooled.values())
    return RoundSummary(
        condition=run.condition,
        seed=run.seed,
        round_number=round_number,
        num_agents=num_agents,
        entropy_bits=shannon_entropy(counts.values()),
        entropy_normalized=normalized_entropy(counts.values(), num_products),
        modal_share=modal_count / decided if decided else 0.0,
        optimal_rate=optimal_hits / num_agents if num_agents else 0.0,
        modal_product_rank=ranks.get(modal_product) if modal_product is not None else None,
        mean_cells_round=sum(cells_round) / num_agents if num_agents else 0.0,
        mean_cells_cumulative=sum(cells_cumulative) / num_agents if num_agents else 0.0,
        gini_cells_round=gini(cells_round),
        gini_cells_cumulative=gini(cells_cumulative),
        morans_i_optimal=morans_i(optimal_indicator, neighbours),
        morans_i_rank=morans_i(rank_value, neighbours),
        morans_i_expected=morans_i_expectation(num_agents),
        source_shares_pooled={kind: (pooled[kind] / pooled_total if pooled_total else 0.0) for kind in SOURCE_KINDS},
        source_shares_macro={
            kind: (sum(values) / len(values) if values else 0.0) for kind, values in macro_shares.items()
        },
        tool_calls_per_agent={tool: (tools[tool] / num_agents if num_agents else 0.0) for tool in sorted(tools)},
        mean_budget_k=sum(item.budget_k for item in rounds) / num_agents if num_agents else 0.0,
        mean_calls=total_calls / num_agents if num_agents else 0.0,
        compliance_rate=compliant / num_agents if num_agents else 0.0,
        no_call_rate=no_call / num_agents if num_agents else 0.0,
    )


def summarize_run(run: RunResult) -> list[RoundSummary]:
    """1ラン分を全ラウンドについて要約する。"""
    ranks = utility_ranks(run.seed, run.layout)
    cumulative = cumulative_cells(run.agent_rounds)
    rounds = sorted({item.round_number for item in run.agent_rounds})
    return [summarize_round(run, number, ranks, cumulative) for number in rounds]


# -- シード間分散（主指標②） ----------------------------------------------


@dataclass(frozen=True)
class SeedDispersion:
    """1条件ぶんの、最終ラウンドにおけるシード間のばらつき。

    ラン内のエントロピーが同程度でも、シードごとの収束先が異なる場合がある。
    その違いを、最頻製品の効用順位、順位分布間の Jensen--Shannon 距離、最適
    選択率の分散という相補的な指標で記録する。
    """

    condition: str
    num_seeds: int
    modal_ranks: list[int | None]
    modal_rank_variance: float
    mean_pairwise_js: float
    optimal_rates: list[float]
    optimal_rate_variance: float
    entropy_bits: list[float]


def seed_dispersion(summaries: Sequence[RoundSummary], runs: Sequence[RunResult]) -> list[SeedDispersion]:
    """条件ごとに、最終ラウンドのシード間分散を計算する。

    製品ラベルはシードごとに別の効用を指すので、分布の比較には効用順位に
    貼り替えたラベルを使う。
    """
    by_condition: dict[str, list[RunResult]] = {}
    for run in runs:
        by_condition.setdefault(run.condition, []).append(run)

    final_by_key = {
        (summary.condition, summary.seed): summary for summary in sorted(summaries, key=lambda item: item.round_number)
    }

    result = []
    for condition in sorted(by_condition):
        condition_runs = sorted(by_condition[condition], key=lambda run: run.seed)
        finals = [final_by_key[(condition, run.seed)] for run in condition_runs]

        distributions = []
        for run in condition_runs:
            ranks = utility_ranks(run.seed, run.layout)
            last = max(item.round_number for item in run.agent_rounds)
            counts: Counter[str] = Counter()
            for item in run.agent_rounds:
                if item.round_number == last and item.chosen_product is not None:
                    counts[f"rank{ranks[item.chosen_product]}"] += 1
            distributions.append({key: float(value) for key, value in counts.items()})

        pairs = list(itertools.combinations(distributions, 2))
        mean_js = sum(jensen_shannon_distance(left, right) for left, right in pairs) / len(pairs) if pairs else 0.0

        modal_ranks = [summary.modal_product_rank for summary in finals]
        known_ranks = [float(rank) for rank in modal_ranks if rank is not None]
        optimal_rates = [summary.optimal_rate for summary in finals]

        result.append(
            SeedDispersion(
                condition=condition,
                num_seeds=len(condition_runs),
                modal_ranks=modal_ranks,
                modal_rank_variance=sample_variance(known_ranks),
                mean_pairwise_js=mean_js,
                optimal_rates=optimal_rates,
                optimal_rate_variance=sample_variance(optimal_rates),
                entropy_bits=[summary.entropy_bits for summary in finals],
            )
        )
    return result


# -- 条件 x ラウンドへの集約 -----------------------------------------------


@dataclass
class ConditionRound:
    """条件 x ラウンドで、シードを平均した値。"""

    condition: str
    round_number: int
    num_seeds: int = 0
    entropy_bits: float = 0.0
    entropy_normalized: float = 0.0
    modal_share: float = 0.0
    optimal_rate: float = 0.0
    mean_cells_round: float = 0.0
    mean_cells_cumulative: float = 0.0
    gini_cells_round: float = 0.0
    gini_cells_cumulative: float = 0.0
    compliance_rate: float = 0.0
    mean_calls: float = 0.0
    morans_i_optimal: list[float] = field(default_factory=list)
    morans_i_rank: list[float] = field(default_factory=list)
    source_shares_pooled: dict[str, float] = field(default_factory=dict)
    source_shares_macro: dict[str, float] = field(default_factory=dict)
    tool_calls_per_agent: dict[str, float] = field(default_factory=dict)


def aggregate_by_condition_round(summaries: Sequence[RoundSummary]) -> list[ConditionRound]:
    """シードを平均する。Moran's I は測れたシードだけを集める。"""
    grouped: dict[tuple[str, int], list[RoundSummary]] = {}
    for summary in summaries:
        grouped.setdefault((summary.condition, summary.round_number), []).append(summary)

    result = []
    for (condition, round_number), items in sorted(grouped.items()):
        n = len(items)
        tools = sorted({tool for item in items for tool in item.tool_calls_per_agent})
        result.append(
            ConditionRound(
                condition=condition,
                round_number=round_number,
                num_seeds=n,
                entropy_bits=sum(item.entropy_bits for item in items) / n,
                entropy_normalized=sum(item.entropy_normalized for item in items) / n,
                modal_share=sum(item.modal_share for item in items) / n,
                optimal_rate=sum(item.optimal_rate for item in items) / n,
                mean_cells_round=sum(item.mean_cells_round for item in items) / n,
                mean_cells_cumulative=sum(item.mean_cells_cumulative for item in items) / n,
                gini_cells_round=sum(item.gini_cells_round for item in items) / n,
                gini_cells_cumulative=sum(item.gini_cells_cumulative for item in items) / n,
                compliance_rate=sum(item.compliance_rate for item in items) / n,
                mean_calls=sum(item.mean_calls for item in items) / n,
                morans_i_optimal=[item.morans_i_optimal for item in items if item.morans_i_optimal is not None],
                morans_i_rank=[item.morans_i_rank for item in items if item.morans_i_rank is not None],
                source_shares_pooled={
                    kind: sum(item.source_shares_pooled[kind] for item in items) / n for kind in SOURCE_KINDS
                },
                source_shares_macro={
                    kind: sum(item.source_shares_macro[kind] for item in items) / n for kind in SOURCE_KINDS
                },
                tool_calls_per_agent={
                    tool: sum(item.tool_calls_per_agent.get(tool, 0.0) for item in items) / n for tool in tools
                },
            )
        )
    return result
