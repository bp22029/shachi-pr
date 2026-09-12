"""探索予算の上限強制のテスト。

サーバーには触れない。`ToolLoopAgent._dispatch` は litellm のツール呼び出しの形
だけを見るので、偽物を渡せば経路全体を確かめられる。
"""

import pydantic
import pytest

from shachi import Tool, ToolResponse
from shachi.agent.infoboard import ToolLoopAgent
from shachi.env.infoboard.trace import CallStatus, ToolCallRecord, TrialTrace


class _Parameters(pydantic.BaseModel):
    attribute: str


class _Response(ToolResponse):
    text: str

    def format_as_prompt_text(self) -> str:
        return self.text


class _Function:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name: str = "compare_on", arguments: str = '{"attribute": "price"}') -> None:
        self.function = _Function(name, arguments)


def _tools(trace: TrialTrace) -> dict[str, Tool]:
    """本物の環境と同じく、成功した呼び出しは道具の側でトレースに記録する。

    `ToolLoopAgent._dispatch` が自分で記録するのは失敗した呼び出しだけで、
    成功したものは盤面を知っている環境が書く（adoption_env の4つの道具はすべて
    `_record` を呼ぶ）。予算の消化数はその記録を数えているので、偽の道具が
    黙っていると上限が働かない。
    """

    def run(parameters: _Parameters) -> _Response:
        trace.tool_calls.append(
            ToolCallRecord(
                turn_index=0,
                call_index=len(trace.tool_calls),
                tool_name="compare_on",
                raw_arguments=parameters.model_dump_json(),
                status=CallStatus.OK,
                attribute=parameters.attribute,
                revealed_cells=[["Product A", parameters.attribute]],
            )
        )
        return _Response(text=f"opened {parameters.attribute}")

    tool = Tool(name="compare_on", description="", parameters_type=_Parameters, fun=run)
    return {"compare_on": tool}


def _agent(budget_k: int, enforce_budget: bool) -> ToolLoopAgent:
    trace = TrialTrace(trial_id="t", model="test", budget_k=budget_k, seed=1)
    return ToolLoopAgent(model="test", budget_k=budget_k, trace=trace, enforce_budget=enforce_budget)


def test_calls_within_the_budget_run_normally() -> None:
    agent = _agent(budget_k=2, enforce_budget=True)
    tools = _tools(agent.trace)
    assert "opened" in agent._dispatch(_Call(), tools, turn_index=0)
    assert "opened" in agent._dispatch(_Call(), tools, turn_index=0)
    assert agent.trace is not None
    assert [call.status for call in agent.trace.tool_calls] == [CallStatus.OK, CallStatus.OK]


def test_the_call_after_the_budget_is_refused() -> None:
    agent = _agent(budget_k=1, enforce_budget=True)
    tools = _tools(agent.trace)
    agent._dispatch(_Call(), tools, turn_index=0)
    message = agent._dispatch(_Call(), tools, turn_index=1)

    assert "used up" in message
    assert agent.trace is not None
    assert agent.trace.tool_calls[1].status is CallStatus.REFUSED
    # 拒否した呼び出しは道具に届かないので、盤面は開かない。
    assert agent.trace.tool_calls[1].revealed_cells == []
    assert agent.trace.unique_cells == 1  # 1件目だけが盤面を開いている


def test_a_refused_call_is_recorded_not_dropped() -> None:
    """モデルが上限をどれだけ押したかは、記録が残らないと分からない。"""
    agent = _agent(budget_k=1, enforce_budget=True)
    tools = _tools(agent.trace)
    for _ in range(4):
        agent._dispatch(_Call(), tools, turn_index=0)

    assert agent.trace is not None
    assert agent.trace.attempted_calls == 4
    assert agent.trace.executed_calls == 1
    assert agent.trace.refused_calls == 3


def test_a_refused_call_is_not_a_format_error() -> None:
    """引数は正しい。断ったのはこちらの都合であって、モデルの書式の誤りではない。"""
    assert CallStatus.REFUSED.is_format_error is False
    assert CallStatus.OK.is_format_error is False
    assert CallStatus.BAD_JSON.is_format_error is True
    assert CallStatus.UNKNOWN_TOOL.is_format_error is True

    agent = _agent(budget_k=1, enforce_budget=True)
    tools = _tools(agent.trace)
    agent._dispatch(_Call(), tools, turn_index=0)
    agent._dispatch(_Call(), tools, turn_index=0)
    assert agent.trace is not None
    assert agent.trace.format_errors == 0


def test_without_enforcement_the_old_soft_behaviour_returns() -> None:
    """プロンプトだけで予算を伝える soft-cap 挙動へ戻せること。"""
    agent = _agent(budget_k=1, enforce_budget=False)
    tools = _tools(agent.trace)
    agent._dispatch(_Call(), tools, turn_index=0)
    agent._dispatch(_Call(), tools, turn_index=1)

    assert agent.trace is not None
    assert agent.trace.executed_calls == 2
    assert agent.trace.refused_calls == 0
    assert agent.trace.over_budget is True


def test_malformed_calls_still_consume_the_budget() -> None:
    """壊れた呼び出しも、予算上は1回の試行として数える。"""
    agent = _agent(budget_k=1, enforce_budget=True)
    tools = _tools(agent.trace)
    agent._dispatch(_Call(arguments="not json"), tools, turn_index=0)
    message = agent._dispatch(_Call(), tools, turn_index=1)

    assert agent.trace is not None
    assert agent.trace.tool_calls[0].status is CallStatus.BAD_JSON
    assert "used up" in message
    assert agent.trace.executed_calls == 0


def test_enforcement_is_a_no_op_when_the_model_never_exceeds() -> None:
    """予算内の呼び出しだけなら、上限を付けても挙動が変わらないこと。"""
    strict = _agent(budget_k=3, enforce_budget=True)
    soft = _agent(budget_k=3, enforce_budget=False)
    for agent in (strict, soft):
        tools = _tools(agent.trace)
        for _ in range(3):
            agent._dispatch(_Call(), tools, turn_index=0)

    assert strict.trace is not None and soft.trace is not None
    assert strict.trace.executed_calls == soft.trace.executed_calls == 3
    assert strict.trace.refused_calls == 0


def test_an_agent_without_a_trace_does_not_crash() -> None:
    """トレースを持たない使い方でも落ちないこと（_spent が 0 を返す）。"""
    agent = ToolLoopAgent(model="test", budget_k=1, trace=None, enforce_budget=True)
    assert "opened" in agent._dispatch(
        _Call(), _tools(agent.trace or TrialTrace(trial_id="t", model="m", budget_k=1, seed=1)), turn_index=0
    )


@pytest.mark.parametrize("budget_k", [1, 3, 5])
def test_exactly_k_calls_get_through_whatever_the_model_emits(budget_k: int) -> None:
    agent = _agent(budget_k=budget_k, enforce_budget=True)
    tools = _tools(agent.trace)
    for _ in range(budget_k + 5):
        agent._dispatch(_Call(), tools, turn_index=0)

    assert agent.trace is not None
    assert agent.trace.executed_calls == budget_k
