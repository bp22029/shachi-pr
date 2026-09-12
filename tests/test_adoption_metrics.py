"""情報ボード採用実験の指標計算に対する単体テスト。

手で答えの出せる小さな入力だけを使う。実際の runs.jsonl は使わない。
"""

import math

import pytest

from shachi.env.infoboard.adoption_env import AgentRound
from shachi.env.infoboard.adoption_metrics import (
    cumulative_cells,
    gini,
    jensen_shannon_distance,
    morans_i,
    morans_i_expectation,
    normalized_entropy,
    sample_variance,
    shannon_entropy,
    utility_ranks,
)
from shachi.env.infoboard.trace import CallStatus, ToolCallRecord, TrialTrace


def test_entropy_of_a_single_category_is_zero() -> None:
    assert shannon_entropy([7]) == 0.0
    assert shannon_entropy([]) == 0.0
    assert shannon_entropy([0, 0]) == 0.0


def test_entropy_of_a_uniform_distribution_is_log2_of_its_size() -> None:
    assert shannon_entropy([1, 1]) == pytest.approx(1.0)
    assert shannon_entropy([3, 3, 3, 3]) == pytest.approx(2.0)


def test_normalized_entropy_reaches_one_only_when_uniform() -> None:
    assert normalized_entropy([1, 1, 1, 1], 4) == pytest.approx(1.0)
    assert normalized_entropy([4, 0, 0, 0], 4) == 0.0
    # カテゴリが1つしかなければ多様性は定義できない。
    assert normalized_entropy([5], 1) == 0.0


def test_gini_is_zero_when_everyone_holds_the_same() -> None:
    assert gini([3.0, 3.0, 3.0]) == pytest.approx(0.0)
    assert gini([]) == 0.0
    # 誰も何も見ていないラウンド。欠測にはせず 0 とする。
    assert gini([0.0, 0.0, 0.0]) == 0.0


def test_gini_of_a_single_holder_approaches_one() -> None:
    assert gini([0.0, 0.0, 0.0, 1.0]) == pytest.approx(0.75)
    assert gini([0.0, 1.0]) == pytest.approx(0.5)


def test_jensen_shannon_distance_bounds() -> None:
    left = {"rank1": 10.0, "rank2": 10.0}
    assert jensen_shannon_distance(left, dict(left)) == pytest.approx(0.0)
    # 台が重ならなければ最大の 1.0。
    assert jensen_shannon_distance({"rank1": 5.0}, {"rank2": 5.0}) == pytest.approx(1.0)
    assert jensen_shannon_distance({}, {"rank1": 1.0}) == 0.0


def test_sample_variance_uses_ddof_one() -> None:
    assert sample_variance([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert sample_variance([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    assert sample_variance([1.0]) == 0.0


def test_morans_i_is_one_when_neighbours_always_match() -> None:
    neighbours = {0: [1], 1: [0], 2: [3], 3: [2]}
    values = {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0}
    assert morans_i(values, neighbours) == pytest.approx(1.0)


def test_morans_i_is_minus_one_when_neighbours_always_differ() -> None:
    neighbours = {0: [1], 1: [0], 2: [3], 3: [2]}
    values = {0: 1.0, 1: 0.0, 2: 1.0, 3: 0.0}
    assert morans_i(values, neighbours) == pytest.approx(-1.0)


def test_morans_i_is_none_when_there_is_no_variance() -> None:
    """床効果が起きたランではこれが常態。0.0 と区別できないと誤読される。"""
    neighbours = {0: [1], 1: [0], 2: [3], 3: [2]}
    assert morans_i({index: 1.0 for index in range(4)}, neighbours) is None
    assert morans_i({0: 1.0}, neighbours) is None


def test_morans_i_expectation_is_not_zero() -> None:
    assert morans_i_expectation(31) == pytest.approx(-1.0 / 30)
    assert morans_i_expectation(1) == 0.0


def test_utility_ranks_agree_with_the_boards_own_optimum() -> None:
    """盤面はシードから決まる。順位1が盤面自身の最適製品と一致すること。"""
    from shachi.env.infoboard.board import LAYOUTS, ProductBoard

    for seed in range(1, 8):
        ranks = utility_ranks(seed, "default")
        board = ProductBoard.from_seed(seed, LAYOUTS["default"])
        best = min(ranks, key=lambda label: ranks[label])
        assert best == board.optimal_product()
        assert sorted(ranks.values()) == list(range(1, len(board.product_labels) + 1))


def test_utility_ranks_differ_between_seeds() -> None:
    """シードをまたいで生ラベルを比べてはいけないことの根拠。"""
    assert utility_ranks(1, "default") != utility_ranks(2, "default")


def _agent_round(round_number: int, agent_index: int, cells: list[tuple[str, str]]) -> AgentRound:
    trace = TrialTrace(trial_id=f"t-r{round_number}-a{agent_index}", model="test", budget_k=1, seed=1)
    trace.tool_calls.append(
        ToolCallRecord(
            turn_index=0,
            call_index=0,
            tool_name="compare_on",
            raw_arguments="{}",
            status=CallStatus.OK,
            revealed_cells=[list(cell) for cell in cells],
        )
    )
    return AgentRound(
        round_number=round_number,
        agent_index=agent_index,
        person_id=str(agent_index),
        budget_k=1,
        trace=trace,
    )


def test_cumulative_cells_accumulates_across_rounds() -> None:
    """トレースはラウンドごとに作り直されるので、保有情報量は累積しないと出ない。"""
    rounds = [
        _agent_round(1, 0, [("Product A", "price")]),
        _agent_round(2, 0, [("Product B", "price")]),
        _agent_round(3, 0, [("Product A", "price")]),  # 再取得は増えない
    ]
    cumulative = cumulative_cells(rounds)
    assert len(cumulative[(0, 1)]) == 1
    assert len(cumulative[(0, 2)]) == 2
    assert len(cumulative[(0, 3)]) == 2


def test_cumulative_cells_keeps_agents_apart() -> None:
    rounds = [
        _agent_round(1, 0, [("Product A", "price")]),
        _agent_round(1, 1, [("Product B", "weight")]),
        _agent_round(2, 0, [("Product C", "warranty")]),
    ]
    cumulative = cumulative_cells(rounds)
    assert len(cumulative[(0, 2)]) == 2
    assert len(cumulative[(1, 1)]) == 1


def test_failed_calls_do_not_count_as_information() -> None:
    trace = TrialTrace(trial_id="t", model="test", budget_k=1, seed=1)
    trace.tool_calls.append(
        ToolCallRecord(
            turn_index=0,
            call_index=0,
            tool_name="compare_on",
            raw_arguments="{}",
            status=CallStatus.UNKNOWN_ATTRIBUTE,
            revealed_cells=[["Product A", "price"]],
        )
    )
    agent_round = AgentRound(round_number=1, agent_index=0, person_id="0", budget_k=1, trace=trace)
    assert cumulative_cells([agent_round])[(0, 1)] == set()


def test_entropy_and_gini_agree_on_the_degenerate_case() -> None:
    """全員が同じものを選び、全員が同じだけ見たラン。どちらの指標も底になる。"""
    assert shannon_entropy([31]) == 0.0
    assert gini([20.0] * 31) == pytest.approx(0.0)
    assert math.isclose(normalized_entropy([31, 0, 0, 0, 0], 5), 0.0)
