"""Tests for what an adoption sweep leaves behind when interrupted.

No LLM and no population file. The agents here are stubs that answer, hang or
raise on command, which is the whole point: every one of these behaviours was
observed against the real server and none of them can be reproduced by talking
to it.

The failure modes covered here are silent client stalls and sustained network
loss during an unattended sweep.
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from shachi.env.infoboard.adoption_env import AdoptionEnv, ProductChoice, RoundCheckpoint, runs_from_checkpoints
from shachi.env.infoboard.population import Person
from shachi.env.infoboard.sweep import (
    FailureTracker,
    StalledDecision,
    SweepAborted,
    checkpoint_round,
    run_round,
)
from shachi.env.infoboard.thinking import ThinkingLog, ThinkingRecord
from shachi.env.infoboard.trace import TrialTrace


@pytest.fixture
def anyio_backend() -> str:
    """Pin these tests to asyncio.

    anyio parametrises over trio as well by default, but the entrypoint runs on
    ``asyncio.run`` and the ceiling under test is ``asyncio.wait_for``, so the
    trio half would be measuring a combination that never occurs.
    """
    return "asyncio"


def make_people(count: int, per_household: int = 2) -> list[Person]:
    """A line of households, one step apart, as in test_adoption_env."""
    people = []
    for index in range(count):
        household = index // per_household
        people.append(
            Person(
                person_id=f"p{index:03d}",
                household_id=f"h{household:03d}",
                latitude=float(household),
                longitude=0.0,
                age=30 + index,
                gender="男性" if index % 2 else "女性",
                family_type="夫婦のみ世帯",
                big_five={
                    "extraversion": 0.5,
                    "agreeableness": 0.5,
                    "conscientiousness": 0.5,
                    "neuroticism": 0.5,
                    "openness": 0.5,
                },
            )
        )
    return people


class APIConnectionError(Exception):
    """A transport failure.

    ``is_transient_error`` matches on the class name rather than the class, so
    importing litellm's exceptions here would buy nothing: the name is the whole
    contract, and this stands in for whichever of them the server produces.
    """


class _StubAgent:
    """Stands in for ToolLoopAgent: answers, hangs or raises.

    ``run_round`` assigns ``trace`` and ``budget_k`` onto the agent before each
    decision, so those attributes have to exist.
    """

    def __init__(self, behaviour: str = "answer", product: str = "", delay: float = 0.0) -> None:
        self.behaviour = behaviour
        self.product = product
        self.delay = delay
        self.trace: TrialTrace | None = None
        self.budget_k = 0
        self.calls = 0

    async def step(self, observation: Any) -> ProductChoice:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.behaviour == "transport":
            raise APIConnectionError("connection reset")
        if self.behaviour == "bad":
            raise ValueError("the model said something unparseable")
        return ProductChoice(product=self.product, reason="stub")


# --------------------------------------------------------------------------
# FailureTracker
# --------------------------------------------------------------------------


def test_transport_failures_in_a_row_abort_the_sweep():
    tracker = FailureTracker(limit=3)
    tracker.failed(APIConnectionError("x"))
    tracker.failed(APIConnectionError("x"))
    assert tracker.consecutive == 2
    with pytest.raises(SweepAborted):
        tracker.failed(APIConnectionError("x"))


def test_a_stalled_decision_counts_as_a_transport_failure():
    """The 2 h stall raised nothing at all, so StalledDecision is the only signal."""
    tracker = FailureTracker(limit=2)
    tracker.failed(StalledDecision("no answer within 900 s"))
    with pytest.raises(SweepAborted):
        tracker.failed(StalledDecision("no answer within 900 s"))


def test_one_answer_resets_the_run_of_failures():
    tracker = FailureTracker(limit=3)
    tracker.failed(APIConnectionError("x"))
    tracker.failed(APIConnectionError("x"))
    tracker.succeeded()
    tracker.failed(APIConnectionError("x"))
    tracker.failed(APIConnectionError("x"))
    assert tracker.consecutive == 2
    assert tracker.total == 4


def test_a_model_answering_badly_never_aborts_the_sweep():
    """A bad answer is data. Only the transport stopping is a reason to stop."""
    tracker = FailureTracker(limit=2)
    for _ in range(50):
        tracker.failed(ValueError("unparseable"))
    assert tracker.consecutive == 0
    assert tracker.total == 50


def test_a_bad_answer_between_two_dropouts_still_resets_the_count():
    tracker = FailureTracker(limit=2)
    tracker.failed(APIConnectionError("x"))
    tracker.failed(ValueError("unparseable"))
    tracker.failed(APIConnectionError("x"))
    assert tracker.consecutive == 1


def test_limit_zero_disables_aborting():
    tracker = FailureTracker(limit=0)
    for _ in range(100):
        tracker.failed(APIConnectionError("x"))
    assert tracker.total == 100


# --------------------------------------------------------------------------
# run_round: the wall-clock ceiling on one decision
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_a_hanging_agent_is_cut_off_and_counted():
    """litellm does not honour request_timeout, so run_round bounds it itself."""
    env = AdoptionEnv(people=make_people(2), condition="A", seed=1, num_rounds=1)
    observations = await env.reset()
    product = env.board.product_labels[0]
    agents = {
        0: _StubAgent("answer", product=product),
        1: _StubAgent("answer", product=product, delay=10.0),
    }
    failures = FailureTracker(limit=5)

    await run_round(env, agents, observations, failures, decision_timeout=0.05)

    result = env.get_result()
    stalled = [record for record in result.agent_rounds if record.agent_index == 1][0]
    assert stalled.chosen_product is None
    assert stalled.trace.error is not None
    assert "StalledDecision" in stalled.trace.error
    assert failures.total == 1
    # The agent that did answer is untouched, and reset the counter afterwards.
    answered = [record for record in result.agent_rounds if record.agent_index == 0][0]
    assert answered.chosen_product == product


@pytest.mark.anyio
async def test_a_zero_ceiling_means_no_ceiling():
    env = AdoptionEnv(people=make_people(1), condition="A", seed=1, num_rounds=1)
    observations = await env.reset()
    product = env.board.product_labels[0]
    agents = {0: _StubAgent("answer", product=product, delay=0.05)}

    await run_round(env, agents, observations, FailureTracker(limit=5), decision_timeout=0.0)

    assert env.get_result().agent_rounds[0].chosen_product == product


@pytest.mark.anyio
async def test_one_dead_agent_does_not_stop_the_round():
    env = AdoptionEnv(people=make_people(3), condition="A", seed=1, num_rounds=1)
    observations = await env.reset()
    product = env.board.product_labels[0]
    agents = {
        0: _StubAgent("answer", product=product),
        1: _StubAgent("transport"),
        2: _StubAgent("answer", product=product),
    }

    await run_round(env, agents, observations, FailureTracker(limit=5), decision_timeout=0.0)

    # Every agent was asked, including the one after the failure.
    assert all(agent.calls == 1 for agent in agents.values())
    chosen = {record.agent_index: record.chosen_product for record in env.get_result().agent_rounds}
    assert chosen == {0: product, 1: None, 2: product}


@pytest.mark.anyio
async def test_the_round_in_progress_is_discarded_when_the_sweep_aborts():
    """A half-finished round would bias that round towards whoever answered."""
    env = AdoptionEnv(people=make_people(4), condition="A", seed=1, num_rounds=2)
    observations = await env.reset()
    agents = {index: _StubAgent("transport") for index in range(4)}

    with pytest.raises(SweepAborted):
        await run_round(env, agents, observations, FailureTracker(limit=2), decision_timeout=0.0)

    # step() was never reached, so nothing about this round is recorded.
    assert env.get_result().agent_rounds == []
    assert env.last_round_checkpoint() is None


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_no_checkpoint_before_the_first_round_ends():
    env = AdoptionEnv(people=make_people(2), condition="B", seed=1, num_rounds=2)
    await env.reset()
    assert env.last_round_checkpoint() is None


@pytest.mark.anyio
async def test_each_checkpoint_holds_exactly_the_round_that_just_ended():
    env = AdoptionEnv(people=make_people(3), condition="B", seed=2, num_rounds=3)
    observations = await env.reset()
    product = env.board.product_labels[0]

    seen = []
    while not env.done():
        observations = await env.step({index: ProductChoice(product=product, reason="r") for index in observations})
        checkpoint = env.last_round_checkpoint()
        assert checkpoint is not None
        seen.append(checkpoint)
        assert len(checkpoint.agent_rounds) == 3
        assert {record.round_number for record in checkpoint.agent_rounds} == {checkpoint.round_number}

    assert [checkpoint.round_number for checkpoint in seen] == [1, 2, 3]


@pytest.mark.anyio
async def test_a_completed_run_rebuilds_from_its_checkpoints_unchanged():
    """The recovery path must not be a second, subtly different record."""
    env = AdoptionEnv(people=make_people(4), condition="C", seed=3, num_rounds=2, tools=["view_product", "compare_on"])
    observations = await env.reset()
    product = env.board.product_labels[1]

    checkpoints = []
    while not env.done():
        observations = await env.step({index: ProductChoice(product=product, reason="r") for index in observations})
        checkpoint = env.last_round_checkpoint()
        assert checkpoint is not None
        # Through JSON, because that is how the recovery actually happens.
        checkpoints.append(RoundCheckpoint.model_validate_json(checkpoint.model_dump_json()))

    rebuilt = runs_from_checkpoints(checkpoints)
    assert len(rebuilt) == 1
    assert rebuilt[0].model_dump() == env.get_result().model_dump()


@pytest.mark.anyio
async def test_an_interrupted_run_keeps_its_finished_rounds_and_its_planned_length():
    env = AdoptionEnv(people=make_people(2), condition="B", seed=1, num_rounds=4)
    observations = await env.reset()
    product = env.board.product_labels[0]

    checkpoints = []
    for _ in range(2):  # the sweep dies after two of the four rounds
        observations = await env.step({index: ProductChoice(product=product, reason="r") for index in observations})
        checkpoint = env.last_round_checkpoint()
        assert checkpoint is not None
        checkpoints.append(checkpoint)

    rebuilt = runs_from_checkpoints(checkpoints)[0]
    assert {record.round_number for record in rebuilt.agent_rounds} == {1, 2}
    assert len(rebuilt.agent_rounds) == 4
    # num_rounds stays what the run was configured for: a truncated run must not
    # be able to pass itself off as a complete one.
    assert rebuilt.num_rounds == 4
    # The spatial fields are needed by Moran's I, so they must survive too.
    assert len(rebuilt.coordinates) == 2
    assert len(rebuilt.neighbours) == 2


def test_checkpoints_of_different_runs_do_not_bleed_into_each_other():
    def checkpoint(condition: str, seed: int, round_number: int) -> RoundCheckpoint:
        return RoundCheckpoint(
            condition=condition,
            seed=seed,
            round_number=round_number,
            num_agents=1,
            num_rounds=2,
            layout="default",
            optimal_product="P1",
            agent_rounds=[],
        )

    rebuilt = runs_from_checkpoints(
        [
            checkpoint("A", 1, 2),
            checkpoint("B", 1, 1),
            checkpoint("A", 1, 1),
            checkpoint("A", 2, 1),
        ]
    )
    assert sorted((run.condition, run.seed) for run in rebuilt) == [("A", 1), ("A", 2), ("B", 1)]


@pytest.mark.anyio
async def test_checkpoint_round_writes_the_round_and_drains_the_prose(tmp_path):
    env = AdoptionEnv(people=make_people(2), condition="A", seed=1, num_rounds=2)
    observations = await env.reset()
    product = env.board.product_labels[0]
    thinking = ThinkingLog()
    thinking.add(ThinkingRecord(trial_id="A-s1-r1-a000", turn_index=0, content="first round"))

    rounds_path = tmp_path / "rounds.jsonl"
    thinking_path = tmp_path / "thinking.jsonl"
    with (
        open(rounds_path, "w", encoding="utf-8") as rounds_file,
        open(thinking_path, "w", encoding="utf-8") as thinking_file,
    ):
        await env.step({index: ProductChoice(product=product, reason="r") for index in observations})
        assert checkpoint_round(env, rounds_file, thinking, thinking_file) == 1
        # Written and flushed as the round ends, not held until the run finishes.
        assert len(rounds_path.read_text(encoding="utf-8").splitlines()) == 1
        assert thinking.records == []

    checkpoint = RoundCheckpoint.model_validate_json(rounds_path.read_text(encoding="utf-8"))
    assert checkpoint.round_number == 1
    assert len(checkpoint.agent_rounds) == 2


# --------------------------------------------------------------------------
# reading the two files back
# --------------------------------------------------------------------------


def _analyze_module() -> Any:
    """Import scripts/analyze_adoption.py, which is not part of the package."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "analyze_adoption.py"
    spec = importlib.util.spec_from_file_location("analyze_adoption", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["analyze_adoption"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.anyio
async def test_load_runs_prefers_the_completed_run_over_its_checkpoints(tmp_path):
    """A whole sweep directory can be passed without counting a run twice."""
    env = AdoptionEnv(people=make_people(2), condition="B", seed=1, num_rounds=2)
    observations = await env.reset()
    product = env.board.product_labels[0]
    checkpoints = []
    while not env.done():
        observations = await env.step({index: ProductChoice(product=product, reason="r") for index in observations})
        checkpoint = env.last_round_checkpoint()
        assert checkpoint is not None
        checkpoints.append(checkpoint)

    runs_path = tmp_path / "runs.jsonl"
    runs_path.write_text(env.get_result().model_dump_json() + "\n", encoding="utf-8")
    rounds_path = tmp_path / "rounds.jsonl"
    rounds_path.write_text("".join(checkpoint.model_dump_json() + "\n" for checkpoint in checkpoints), encoding="utf-8")

    loaded = _analyze_module().load_runs([runs_path, rounds_path])
    assert len(loaded) == 1
    assert len(loaded[0].agent_rounds) == 4


def test_load_runs_recovers_a_run_that_never_completed(tmp_path):
    checkpoint = RoundCheckpoint(
        condition="A",
        seed=1,
        round_number=1,
        num_agents=1,
        num_rounds=4,
        layout="default",
        optimal_product="P1",
        agent_rounds=[],
    )
    rounds_path = tmp_path / "rounds.jsonl"
    rounds_path.write_text(checkpoint.model_dump_json() + "\n", encoding="utf-8")
    empty = tmp_path / "runs.jsonl"
    empty.write_text("", encoding="utf-8")

    loaded = _analyze_module().load_runs([empty, rounds_path])
    assert [(run.condition, run.seed) for run in loaded] == [("A", 1)]


def test_load_runs_refuses_the_prose_log(tmp_path):
    """thinking.jsonl sits in the same directory and a glob picks it up."""
    path = tmp_path / "thinking.jsonl"
    path.write_text(json.dumps({"trial_id": "A-s1-r1-a000", "turn_index": 0}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _analyze_module().load_runs([path])
