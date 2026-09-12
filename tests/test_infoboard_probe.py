"""Tests for the information-board tool-calling probe.

Deliberately free of any dependency on the vendored environments (importing
``shachi.env.stockagent`` needs ``procoder``, which is missing from the conda
env on this machine) and of any LLM call: the agent loop is exercised against a
scripted ``litellm.acompletion``.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from shachi.agent.infoboard import LLMCallStalled, ToolLoopAgent, is_transient_error
from shachi.env.infoboard.board import ATTRIBUTE_SPECS, LAYOUTS, PRODUCT_LABELS, ProductBoard
from shachi.env.infoboard.infoboard_env import (
    CompareOnParameters,
    GetAttributeParameters,
    InfoBoardProbeEnv,
    InfoBoardProbeTask,
    ProductChoice,
    ViewProductParameters,
)
from shachi.env.infoboard.metrics import judge_model, summarize, summarize_by_budget
from shachi.env.infoboard.trace import CallStatus, ToolCallRecord, TrialTrace


@pytest.fixture
def anyio_backend() -> str:
    """Pin these tests to asyncio.

    anyio parametrises over trio as well by default, but ``ToolLoopAgent`` backs
    off between retries with ``asyncio.sleep`` and every entrypoint runs on
    ``asyncio.run``, so the trio half only ever reported that combination — one
    that does not occur — as a failure.
    """
    return "asyncio"


# --------------------------------------------------------------------------
# board
# --------------------------------------------------------------------------


def test_board_is_deterministic_in_the_seed():
    first = ProductBoard.from_seed(7)
    second = ProductBoard.from_seed(7)
    assert first.product_labels == second.product_labels
    assert first.attribute_keys == second.attribute_keys
    assert first.scores == second.scores


def test_board_layout_varies_across_seeds():
    layouts = {
        (board.product_labels, tuple(sorted(board.scores.items())))
        for board in (ProductBoard.from_seed(seed) for seed in range(20))
    }
    assert len(layouts) > 1


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 17, 20260811])
def test_no_single_attribute_identifies_the_best_product(seed):
    """k=1 must not be enough: the winner tops none of the four columns."""
    board = ProductBoard.from_seed(seed)
    optimal = board.optimal_product()
    for attribute in board.attribute_keys:
        best_on_attribute = max(board.product_labels, key=lambda label: board.scores[(label, attribute)])
        assert best_on_attribute != optimal, f"{attribute} alone reveals the answer"


@pytest.mark.parametrize("layout", list(LAYOUTS.values()))
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 17, 20260811])
def test_every_layout_hides_the_answer_from_any_single_attribute(layout, seed):
    """The property must hold for every board shape, not just the default one."""
    board = ProductBoard.from_seed(seed, layout)
    optimal = board.optimal_product()
    totals = sorted((board.total_score(label) for label in board.product_labels), reverse=True)
    assert totals[0] > totals[1], f"{layout.name}: the optimum must be unique"
    for attribute in board.attribute_keys:
        ranked = sorted(board.product_labels, key=lambda label: board.scores[(label, attribute)], reverse=True)
        assert ranked[0] != optimal, f"{layout.name}/{attribute} alone reveals the answer"
        assert board.scores[(ranked[0], attribute)] > board.scores[(ranked[1], attribute)], (
            f"{layout.name}/{attribute} has a tie at the top"
        )


def test_small_layout_is_nine_cells():
    board = ProductBoard.from_seed(1, LAYOUTS["small"])
    assert board.num_cells == 9
    assert len(board.product_labels) == 3
    assert len(board.attribute_keys) == 3


def test_board_has_twenty_cells_and_a_unique_optimum():
    board = ProductBoard.from_seed(3)
    assert board.num_cells == len(PRODUCT_LABELS) * len(ATTRIBUTE_SPECS) == 20
    totals = sorted((board.total_score(label) for label in board.product_labels), reverse=True)
    assert totals[0] > totals[1]


def test_lookup_tolerates_case_and_separators():
    board = ProductBoard.from_seed(1)
    assert board.resolve_product("product a") == "Product A"
    assert board.resolve_attribute("Battery-Life") == "battery_life"
    assert board.resolve_product("Product Z") is None
    assert board.resolve_attribute("colour") is None


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_reset_exposes_one_tool_and_a_response_type():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=3, seed=1)
    observations = await env.reset()
    observation = observations[0]
    assert [tool.name for tool in observation.tools] == ["get_attribute"]
    assert observation.response_type is ProductChoice
    assert "at most 3 time(s)" in observation.format_as_prompt_text()


def test_tool_returns_exactly_one_cell():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=3, seed=1)
    response = env.get_attribute(GetAttributeParameters(product="Product A", attribute="price"))
    assert response.error is None
    assert response.value is not None
    # One call reveals one value and nothing else.
    assert response.format_as_prompt_text().count(":") == 1


def test_tool_records_duplicates_normalization_and_unknown_names():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=2, seed=1)
    env.get_attribute(GetAttributeParameters(product="Product A", attribute="price"))
    env.get_attribute(GetAttributeParameters(product="product_a", attribute="Price"))
    env.get_attribute(GetAttributeParameters(product="Product Z", attribute="price"))
    env.get_attribute(GetAttributeParameters(product="Product A", attribute="colour"))

    statuses = [call.status for call in env.trace.tool_calls]
    assert statuses == [
        CallStatus.OK,
        CallStatus.OK,
        CallStatus.UNKNOWN_PRODUCT,
        CallStatus.UNKNOWN_ATTRIBUTE,
    ]
    assert env.trace.tool_calls[1].duplicate is True
    assert env.trace.tool_calls[1].normalized is True
    assert env.trace.unique_cells == 1
    assert env.trace.format_errors == 2
    # The budget was 2, so the third and fourth calls are over budget.
    assert [call.over_budget for call in env.trace.tool_calls] == [False, False, True, True]
    assert env.trace.over_budget is True


def test_rowcol_tools_reveal_a_whole_row_and_column():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=3, seed=1, granularity="rowcol")
    board = env.board

    row = env.view_product(ViewProductParameters(product=board.product_labels[0]))
    assert row.error is None
    assert len(row.lines) == len(board.attribute_keys)

    column = env.compare_on(CompareOnParameters(attribute=board.attribute_keys[0]))
    assert column.error is None
    assert len(column.lines) == len(board.product_labels)

    # A row and a column overlap in exactly one cell, so two lookups reveal
    # products + attributes - 1 distinct cells.
    assert env.trace.unique_cells == len(board.attribute_keys) + len(board.product_labels) - 1
    assert env.trace.attempted_calls == 2


def test_rowcol_lookups_count_as_duplicates_only_when_fully_repeated():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=5, seed=1, granularity="rowcol")
    attribute = env.board.attribute_keys[0]
    env.compare_on(CompareOnParameters(attribute=attribute))
    env.compare_on(CompareOnParameters(attribute=attribute))
    assert [call.duplicate for call in env.trace.tool_calls] == [False, True]

    # A row that crosses the already-seen column still brings new cells.
    env.view_product(ViewProductParameters(product=env.board.product_labels[0]))
    assert env.trace.tool_calls[-1].duplicate is False


def test_rowcol_unknown_names_are_recorded_as_format_errors():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=3, seed=1, granularity="rowcol")
    assert env.view_product(ViewProductParameters(product="Product Z")).error is not None
    assert env.compare_on(CompareOnParameters(attribute="colour")).error is not None
    assert [call.status for call in env.trace.tool_calls] == [
        CallStatus.UNKNOWN_PRODUCT,
        CallStatus.UNKNOWN_ATTRIBUTE,
    ]
    assert env.trace.unique_cells == 0
    assert env.trace.format_errors == 2


@pytest.mark.anyio
async def test_rowcol_granularity_exposes_two_tools_and_its_own_prompt():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=3, seed=1, granularity="rowcol")
    observation = (await env.reset())[0]
    assert sorted(tool.name for tool in observation.tools) == ["compare_on", "view_product"]
    text = observation.format_as_prompt_text()
    assert "view_product" in text and "compare_on" in text
    assert "get_attribute" not in text


def test_unknown_granularity_is_rejected():
    with pytest.raises(ValueError):
        InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1, granularity="rows")


@pytest.mark.anyio
async def test_structured_answer_is_accepted():
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    await env.reset()
    await env.step({0: ProductChoice(product="Product B", reason="cheapest")})
    assert env.done()
    assert env.trace.answer_valid is True
    assert env.trace.chosen_product == "Product B"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("answer", "valid"),
    [
        ("I would go with Product C.", True),
        ("product c", True),
        ("Either Product A or Product B.", False),
        ("Product Z", False),
        (None, False),
    ],
)
async def test_free_text_answers_are_judged_by_the_environment(answer, valid):
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    await env.reset()
    await env.step({0: answer})
    assert env.trace.answer_valid is valid


@pytest.mark.anyio
async def test_task_yields_one_environment_per_budget_and_trial():
    task = InfoBoardProbeTask(budgets=(1, 3), num_trials=2, base_seed=100)
    envs = [env async for env in task.iterate_environments()]
    # Trial-major so that a truncated run loses trials evenly across budgets.
    assert [(env.budget_k, env.trace.seed) for env in envs] == [
        (1, 100),
        (3, 100),
        (1, 101),
        (3, 101),
    ]
    # The same trial index reuses one board across budgets, so a difference
    # between budgets cannot be a difference between boards.
    assert envs[0].board.scores == envs[1].board.scores


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def _trace(budget_k, calls, valid=True, model="m"):
    """Build a trace from (product, attribute, status) triples."""
    trace = TrialTrace(trial_id="t", model=model, budget_k=budget_k, seed=0)
    seen = set()
    for index, (product, attribute, status) in enumerate(calls):
        duplicate = status is CallStatus.OK and (product, attribute) in seen
        if status is CallStatus.OK:
            seen.add((product, attribute))
        trace.tool_calls.append(
            ToolCallRecord(
                turn_index=index,
                call_index=index,
                tool_name="get_attribute",
                raw_arguments="{}",
                status=status,
                product=product,
                attribute=attribute,
                duplicate=duplicate,
                over_budget=index >= budget_k,
            )
        )
    trace.answer_valid = valid
    return trace


def test_summarize_counts_what_plan3_asks_for():
    traces = [
        _trace(3, [("Product A", "price", CallStatus.OK)] * 2 + [("Product B", "weight", CallStatus.OK)]),
        _trace(3, [("Product A", "price", CallStatus.OK)], valid=False),
    ]
    summary = summarize(traces)

    assert summary.num_trials == 2
    assert summary.mean_unique_cells == pytest.approx(1.5)  # (2 + 1) / 2
    assert summary.compliance_rate == pytest.approx(0.5)  # only the 3-call trial used all of k
    assert summary.duplicate_rate == pytest.approx(0.25)  # 1 duplicate out of 4 calls
    assert summary.format_error_rate == pytest.approx(0.0)
    assert summary.output_valid_rate == pytest.approx(0.5)
    assert summary.no_tool_call_rate == pytest.approx(0.0)


def test_summarize_handles_a_model_that_never_calls_the_tool():
    summary = summarize([_trace(5, []), _trace(5, [])])
    assert summary.no_tool_call_rate == pytest.approx(1.0)
    assert summary.duplicate_rate == pytest.approx(0.0)
    assert summary.format_error_rate == pytest.approx(0.0)


def test_summarize_rejects_mixed_budgets():
    with pytest.raises(ValueError):
        summarize([_trace(1, []), _trace(3, [])])


def _perfect_traces(budget_k, unique_cells):
    calls = [(f"Product {chr(65 + i)}", "price", CallStatus.OK) for i in range(unique_cells)]
    calls += [("Product A", "price", CallStatus.OK)] * (budget_k - unique_cells)
    return [_trace(budget_k, calls) for _ in range(20)]


def test_judge_model_passes_a_clean_sweep():
    summaries = summarize_by_budget(
        _perfect_traces(1, 1) + _perfect_traces(3, 3) + _perfect_traces(5, 5),
    )
    verdict = judge_model(summaries)
    assert verdict.adoptable is True
    assert verdict.monotone_unique_cells is True
    assert verdict.max_compliant_budget == 5
    assert verdict.failures == []


def test_judge_model_flags_a_flat_unique_cell_count():
    """More budget without more information is reported as a design issue."""
    summaries = summarize_by_budget(
        _perfect_traces(1, 1) + _perfect_traces(3, 1) + _perfect_traces(5, 1),
    )
    verdict = judge_model(summaries)
    assert verdict.adoptable is False
    assert verdict.monotone_unique_cells is False
    assert any("unique cells" in failure for failure in verdict.failures)


def test_judge_model_reports_the_largest_compliant_budget():
    """Partial compliance reports a lower usable ceiling for k."""
    summaries = summarize_by_budget(
        _perfect_traces(1, 1) + _perfect_traces(3, 3) + [_trace(5, [("Product A", "price", CallStatus.OK)])] * 20,
    )
    verdict = judge_model(summaries)
    assert verdict.adoptable is False
    assert verdict.max_compliant_budget == 3


# --------------------------------------------------------------------------
# agent loop (no server)
# --------------------------------------------------------------------------


def _tool_call(call_id, name, arguments):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _completion(content=None, tool_calls=None, finish_reason="stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


@pytest.mark.anyio
async def test_agent_loops_records_every_attempt_and_speaks_the_tool_protocol(monkeypatch):
    env = InfoBoardProbeEnv(trial_id="t", budget_k=3, seed=1)
    observations = await env.reset()

    scripted = [
        _completion(tool_calls=[_tool_call("1", "get_attribute", '{"product":"Product A","attribute":"price"}')]),
        _completion(tool_calls=[_tool_call("2", "get_attribute", '{"product":"product_a","attribute":"PRICE"}')]),
        _completion(tool_calls=[_tool_call("3", "get_attribute", '{"product":')]),
        _completion(tool_calls=[_tool_call("4", "search_web", "{}")]),
        _completion(content="I have enough."),
        _completion(content=json.dumps({"product": "Product B", "reason": "balanced"})),
    ]
    sent = []

    async def fake_acompletion(**kwargs):
        sent.append(kwargs)
        return scripted[len(sent) - 1]

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", fake_acompletion)

    # Soft cap on purpose: this test is about what the loop records and what it
    # puts on the wire, so the model has to be allowed to keep calling past k.
    # Enforcement is the subject of tests/test_budget_enforcement.py.
    agent = ToolLoopAgent(
        model="openai/test", budget_k=3, over_allowance=3, trace=env.trace, seed=1, enforce_budget=False
    )
    answer = await agent.step(observations[0])

    assert isinstance(answer, ProductChoice)
    assert answer.product == "Product B"

    trace = env.trace
    assert [call.status for call in trace.tool_calls] == [
        CallStatus.OK,
        CallStatus.OK,
        CallStatus.BAD_JSON,
        CallStatus.UNKNOWN_TOOL,
    ]
    assert trace.attempted_calls == 4
    assert trace.unique_cells == 1
    assert trace.duplicate_calls == 1
    assert trace.format_errors == 2
    assert trace.over_budget is True
    assert len(trace.turns) == 6
    assert trace.turns[-1].is_final_answer is True
    assert trace.total_tokens == 6 * 15

    # Tool results go back as role="tool" with the id they were called with,
    # not prepended as assistant text the way shachi.agent.stockagent does it.
    tool_messages = [message for message in sent[-1]["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["1", "2", "3", "4"]
    assistant_messages = [message for message in sent[-1]["messages"] if message["role"] == "assistant"]
    assert all("tool_calls" in message for message in assistant_messages)

    # The final answer must not be forced through tool_choice, or the
    # output-format metric would be meaningless.
    assert "tool_choice" not in sent[-1]
    assert sent[-1]["response_format"] is ProductChoice


@pytest.mark.anyio
async def test_agent_stops_at_the_over_allowance(monkeypatch):
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    async def always_calls_the_tool(**kwargs):
        return _completion(tool_calls=[_tool_call("x", "get_attribute", '{"product":"Product A","attribute":"price"}')])

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", always_calls_the_tool)

    # The over-allowance is the *outer* stop, reached only when the budget is not
    # enforced; with enforcement on the loop stops at k long before it.
    agent = ToolLoopAgent(model="openai/test", budget_k=1, over_allowance=2, trace=env.trace, enforce_budget=False)
    await agent.step(observations[0])

    # k + over_allowance tool turns, then the final answer is asked for anyway.
    assert env.trace.attempted_calls == 3
    assert env.trace.turns[-1].is_final_answer is True


@pytest.mark.anyio
async def test_transient_failures_are_retried_and_counted(monkeypatch):
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    class APIConnectionError(Exception):
        pass

    attempts = {"n": 0}

    async def flaky(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise APIConnectionError("connection reset")
        return _completion(content="Product A")

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", flaky)

    agent = ToolLoopAgent(
        model="openai/test", budget_k=1, trace=env.trace, final_answer_mode="text", max_connection_retries=2
    )
    answer = await agent.step(observations[0])

    assert answer == "Product A"
    assert env.trace.connection_retries == 1


@pytest.mark.anyio
async def test_the_generation_ceiling_is_sent_on_every_call_when_set(monkeypatch):
    """Include the final answer, where long generations can also occur."""
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    sent = []

    async def record(**kwargs):
        sent.append(kwargs)
        if len(sent) == 1:
            return _completion(
                tool_calls=[_tool_call("1", "get_attribute", '{"product":"Product A","attribute":"price"}')]
            )
        return _completion(content="Product A")

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", record)

    agent = ToolLoopAgent(model="openai/test", budget_k=1, trace=env.trace, final_answer_mode="text", max_tokens=10240)
    await agent.step(observations[0])

    assert len(sent) == 2
    assert [kwargs["max_tokens"] for kwargs in sent] == [10240, 10240]


@pytest.mark.anyio
async def test_no_generation_ceiling_is_sent_when_it_is_not_set(monkeypatch):
    """Absent, not null: sending max_tokens=None is not the same request."""
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    sent = []

    async def record(**kwargs):
        sent.append(kwargs)
        return _completion(content="Product A")

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", record)

    agent = ToolLoopAgent(model="openai/test", budget_k=1, trace=env.trace, final_answer_mode="text")
    await agent.step(observations[0])

    assert all("max_tokens" not in kwargs for kwargs in sent)


@pytest.mark.anyio
async def test_a_truncated_final_answer_is_no_answer_rather_than_a_guess(monkeypatch):
    """When the model is cut at ``max_tokens`` the partial deliberation comes back
    in ``content`` with ``reasoning_content`` empty — the split needs a closing
    think tag that truncation prevents. The environment reads the answer by
    looking for product names in that text, so deliberation naming exactly one
    product would be recorded as the agent's choice.
    """
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    async def truncated(**kwargs):
        return _completion(
            content="Here's a thinking process: Product B looks cheap, so let me check whether",
            finish_reason="length",
        )

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", truncated)

    agent = ToolLoopAgent(model="openai/test", budget_k=1, trace=env.trace, final_answer_mode="text")
    answer = await agent.step(observations[0])

    assert answer is None
    await env.step({0: answer})
    assert env.trace.answer_valid is False
    assert env.trace.chosen_product is None
    # The text is not thrown away — the turn still says why it stopped.
    assert env.trace.turns[-1].finish_reason == "length"


@pytest.mark.anyio
async def test_a_hung_call_is_cut_off_and_retried(monkeypatch):
    """litellm does not honour its own timeout, so the agent enforces it.

    A hung request may raise nothing even after the client timeout. The cut has
    to become a retryable failure rather than an abandoned decision so a
    transient stall does not create a hole in the data.
    """
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    attempts = {"n": 0}

    async def hangs_once(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            await asyncio.sleep(30)
        return _completion(content="Product A")

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", hangs_once)

    agent = ToolLoopAgent(
        model="openai/test",
        budget_k=1,
        trace=env.trace,
        final_answer_mode="text",
        max_connection_retries=1,
        request_timeout=0.05,
    )
    answer = await agent.step(observations[0])

    assert answer == "Product A"
    assert env.trace.connection_retries == 1
    # The hung call, its retry, and then the final-answer call.
    assert attempts["n"] == 3


@pytest.mark.anyio
async def test_a_call_that_never_answers_gives_up_as_a_transient_failure(monkeypatch):
    """Exhausting the retries must raise something the sweep can recognise.

    ``LLMCallStalled`` is in ``_TRANSIENT_ERROR_NAMES``, which is what lets
    ``FailureTracker`` count it towards stopping a sweep whose server has gone.
    """
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    async def never_answers(**kwargs):
        await asyncio.sleep(30)

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", never_answers)

    agent = ToolLoopAgent(
        model="openai/test", budget_k=1, trace=env.trace, max_connection_retries=1, request_timeout=0.05
    )
    with pytest.raises(LLMCallStalled):
        await agent.step(observations[0])

    assert is_transient_error(LLMCallStalled("x")) is True
    assert env.trace.connection_retries == 2


@pytest.mark.anyio
async def test_non_transient_failures_are_not_retried(monkeypatch):
    env = InfoBoardProbeEnv(trial_id="t", budget_k=1, seed=1)
    observations = await env.reset()

    class BadRequestError(Exception):
        pass

    async def always_fails(**kwargs):
        raise BadRequestError("response_format is not supported")

    monkeypatch.setattr("shachi.agent.infoboard.litellm.acompletion", always_fails)

    agent = ToolLoopAgent(model="openai/test", budget_k=1, trace=env.trace)
    with pytest.raises(BadRequestError):
        await agent.step(observations[0])
    assert env.trace.connection_retries == 0
