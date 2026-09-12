"""Multi-turn function-calling agent used by the information-board tasks.

The agents shipped with Shachi issue a single tool-calling completion and then
move on (see ``shachi.agent.stockagent``), so a search budget larger than one
cannot be exercised, let alone measured.  This agent differs in four ways that
matter for the probe:

* it loops, so k=3 and k=5 are reachable at all;
* it returns tool results as ``role="tool"`` messages carrying ``tool_call_id``,
  as the OpenAI protocol expects, instead of prepending them as assistant text;
* it does **not** force the final answer through ``tool_choice``, because a
  forced answer would make the output-format metric identically 1.0;
* it records every turn and every attempted call, including the malformed ones
  that never reach the tool.

The budget is announced in the prompt *and* enforced here (``enforce_budget``,
on by default). Since k is the independent variable, prompt compliance cannot
be allowed to change the assigned condition. Calls emitted past the cap are
recorded with ``CallStatus.REFUSED`` rather than dropped, so attempted overuse
remains observable. Pass ``enforce_budget=False`` to use soft-cap behaviour.
"""

import asyncio
import json
import logging
import time
from typing import Any

import litellm
import pydantic

from shachi import Agent, Observation, Tool
from shachi.env.infoboard.thinking import ThinkingLog
from shachi.env.infoboard.trace import CallStatus, ToolCallRecord, TrialTrace, TurnRecord

logger = logging.getLogger(__name__)

FINAL_ANSWER_INSTRUCTION = (
    "Based on what you learned, name exactly one product from the list. Answer with the product name only."
)


class LLMCallStalled(Exception):
    """One completion exceeded its hard ceiling and was cancelled.

    Raised in place of the ``asyncio.TimeoutError`` from :func:`asyncio.wait_for`
    so that the reason is named in the trace and in the log, rather than arriving
    as a bare timeout that could have come from anywhere.
    """


# Exceptions worth retrying are transport-level: the connection dropped, the
# server was busy, the request was never answered, or a local model server
# returned a body that is not valid JSON.  A malformed *tool call* is data, not
# an error, and is never retried.
_TRANSIENT_ERROR_NAMES = frozenset(
    {
        "APIConnectionError",
        "APIError",
        "InternalServerError",
        "JSONDecodeError",
        "LLMCallStalled",
        "RateLimitError",
        "ServiceUnavailableError",
        "Timeout",
        "APITimeoutError",
    }
)


def is_transient_error(error: Exception) -> bool:
    """Whether an exception is a transport failure rather than a result.

    Public because the entrypoints need the same judgement: a sweep that keeps
    meeting transport failures should stop, while a model that answers badly is
    data and must not stop anything.
    """
    return type(error).__name__ in _TRANSIENT_ERROR_NAMES


def _tool_schema(tool: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters_type.model_json_schema(),
        },
    }


class ToolLoopAgent(Agent):
    """An agent that may call tools several times before answering."""

    def __init__(
        self,
        model: str,
        temperature: float = 1.0,
        budget_k: int = 1,
        over_allowance: int = 3,
        trace: TrialTrace | None = None,
        seed: int | None = None,
        final_answer_mode: str = "structured",
        max_connection_retries: int = 3,
        request_timeout: float = 300.0,
        max_tokens: int | None = None,
        thinking: ThinkingLog | None = None,
        enforce_budget: bool = True,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.budget_k = budget_k
        self.over_allowance = over_allowance
        self.trace = trace
        self.seed = seed
        self.final_answer_mode = final_answer_mode
        self.max_connection_retries = max_connection_retries
        self.request_timeout = request_timeout
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.enforce_budget = enforce_budget

    async def step(self, observation: Observation) -> str | pydantic.BaseModel | None:
        tools = {tool.name: tool for tool in observation.tools}
        messages: list[dict[str, Any]] = [{"role": "user", "content": observation.format_as_prompt_text()}]

        max_turns = self.budget_k + self.over_allowance
        for _ in range(max_turns):
            completion, turn = await self._completion(
                messages=messages,
                tools=[_tool_schema(tool) for tool in observation.tools] or None,
            )
            message = completion.choices[0].message
            tool_calls = list(getattr(message, "tool_calls", None) or [])
            turn.num_tool_calls = len(tool_calls)
            self._record_thinking(message, turn)

            if not tool_calls:
                self._record_turn(turn)
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.function.name, "arguments": call.function.arguments},
                        }
                        for call in tool_calls
                    ],
                }
            )
            for call in tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": self._dispatch(call, tools, turn_index=turn.turn_index),
                    }
                )
            self._record_turn(turn)
            if self.enforce_budget and self._spent() >= self.budget_k:
                break

        return await self._final_answer(messages, observation.response_type)

    # -- LLM plumbing -------------------------------------------------------

    async def _completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: type[pydantic.BaseModel] | None = None,
        is_final_answer: bool = False,
    ) -> tuple[Any, TurnRecord]:
        """Call the model once, retrying only transport failures and counting them."""
        turn = TurnRecord(
            turn_index=len(self.trace.turns) if self.trace is not None else 0,
            is_final_answer=is_final_answer,
        )
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            # Bound the wait, and keep the client from retrying behind our back:
            # a hidden retry makes an unstable server look stable and costs
            # multiples of the timeout. Retries belong to the counted loop below.
            "timeout": self.request_timeout,
            "max_retries": 0,
        }
        if tools is not None:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format is not None:
            kwargs["response_format"] = response_format
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.max_tokens is not None:
            # A ceiling on generation, not on time. A wall-clock cut returns no
            # partial response, while a token cut returns
            # ``finish_reason="length"`` with the content produced so far.
            kwargs["max_tokens"] = self.max_tokens

        started = time.monotonic()
        completion: Any = None
        last_error: Exception | None = None
        for attempt in range(self.max_connection_retries + 1):
            try:
                completion = await self._bounded_completion(kwargs)
                last_error = None
                break
            except Exception as error:
                if not is_transient_error(error):
                    raise
                last_error = error
                turn.connection_retries += 1
                logger.warning(
                    "transient LLM failure (%d/%d) on %s: %s",
                    attempt + 1,
                    self.max_connection_retries + 1,
                    self.model,
                    f"{type(error).__name__}: {error}"[:200],
                )
                await asyncio.sleep(min(2**attempt, 20))
        if last_error is not None:
            # Record the turn before giving up, or the retries spent on it are
            # lost: `_record_turn` is otherwise only reached on the success path,
            # so the trace would report zero retries for exactly the decisions
            # that spent the most. The turn carries no finish_reason or token
            # counts because the call never returned any.
            turn.latency_sec = time.monotonic() - started
            self._record_turn(turn)
            raise last_error

        turn.latency_sec = time.monotonic() - started
        turn.finish_reason = getattr(completion.choices[0], "finish_reason", None)
        usage = getattr(completion, "usage", None)
        if usage is not None:
            turn.prompt_tokens = getattr(usage, "prompt_tokens", None)
            turn.completion_tokens = getattr(usage, "completion_tokens", None)
        return completion, turn

    async def _bounded_completion(self, kwargs: dict[str, Any]) -> Any:
        """One call to the model, with the timeout actually enforced.

        ``timeout`` is already in ``kwargs`` and litellm is asked to honour it,
        but client-level timeouts are not always enforced. ``asyncio.wait_for``
        provides the wall-clock bound needed by the sweep.

        The cancelled call is raised as a transient failure on purpose, so the
        retry loop above tries again rather than abandoning the decision. The
        retry may succeed and preserve the agent-round, whereas an abandoned
        decision would leave a hole in the data.
        """
        try:
            return await asyncio.wait_for(litellm.acompletion(**kwargs), timeout=self.request_timeout)
        except asyncio.TimeoutError as error:
            raise LLMCallStalled(f"no response within {self.request_timeout:.0f} s") from error

    def _record_thinking(self, message: Any, turn: TurnRecord) -> None:
        """モデルが書いた本文を別ファイル用のログへ回す。

        runs.jsonl には入れない。指標計算のたびに読むファイルを本文で太らせない
        ためで、突き合わせは trial_id と turn_index で行う。
        """
        if self.thinking is None or self.trace is None:
            return
        self.thinking.add_message(
            message,
            trial_id=self.trace.trial_id,
            turn_index=turn.turn_index,
            is_final_answer=turn.is_final_answer,
            finish_reason=turn.finish_reason,
            completion_tokens=turn.completion_tokens,
        )

    def _record_turn(self, turn: TurnRecord) -> None:
        # Appended after the tool calls of this turn have been dispatched, so
        # that len(trace.turns) equals the current turn index while the
        # environment is recording its own side of those calls.
        if self.trace is not None:
            self.trace.turns.append(turn)

    async def _final_answer(
        self,
        messages: list[dict[str, Any]],
        response_type: type[pydantic.BaseModel] | None,
    ) -> str | pydantic.BaseModel | None:
        """Ask for the decision without forcing a tool call."""
        prompt = messages + [{"role": "user", "content": FINAL_ANSWER_INSTRUCTION}]
        structured = self.final_answer_mode == "structured" and response_type is not None

        completion, turn = await self._completion(
            messages=prompt,
            response_format=response_type if structured else None,
            is_final_answer=True,
        )
        self._record_thinking(completion.choices[0].message, turn)
        self._record_turn(turn)

        if turn.finish_reason == "length":
            # A response cut off mid-generation is not a decision and must not
            # be scored as one. Partial deliberation can arrive in ``content``;
            # if it happens to name one product, parsing it as a final answer
            # would create a false valid choice. The partial text and finish
            # reason remain available in the thinking and turn records.
            logger.warning("final answer hit the generation ceiling; recording no answer")
            return None

        content = completion.choices[0].message.content
        if content is None:
            return None
        if not structured or response_type is None:
            return str(content)
        try:
            return response_type.model_validate_json(content)
        except pydantic.ValidationError:
            # A response that does not parse is a result, not a failure to
            # retry: the environment judges the raw text instead.
            logger.info("final answer did not parse as %s; passing raw text through", response_type.__name__)
            return str(content)

    # -- tool dispatch ------------------------------------------------------

    def _spent(self) -> int:
        """Calls the model has emitted so far. Refused ones still count as attempts."""
        return len(self.trace.tool_calls) if self.trace is not None else 0

    def _dispatch(self, call: Any, tools: dict[str, Tool], turn_index: int) -> str:
        """Execute one tool call, recording the failures that never reach the tool."""
        name = call.function.name
        raw_arguments = call.function.arguments or ""

        # The budget is the independent variable, so it is enforced here rather
        # than merely announced in the prompt. The call is recorded, not dropped,
        # so attempted overuse remains available for diagnostics.
        if self.enforce_budget and self._spent() >= self.budget_k:
            self._record_failed_call(turn_index, name, raw_arguments, CallStatus.REFUSED)
            return f"Error: your budget of {self.budget_k} lookup(s) is used up. Answer now."

        tool = tools.get(name)
        if tool is None:
            self._record_failed_call(turn_index, name, raw_arguments, CallStatus.UNKNOWN_TOOL)
            return f"Error: no such tool {name!r}. Available: {', '.join(sorted(tools))}."

        try:
            payload = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        except (json.JSONDecodeError, TypeError):
            self._record_failed_call(turn_index, name, raw_arguments, CallStatus.BAD_JSON)
            return "Error: arguments were not valid JSON."

        try:
            parameters = tool.parameters_type.model_validate(payload)
        except pydantic.ValidationError as error:
            self._record_failed_call(turn_index, name, raw_arguments, CallStatus.SCHEMA_ERROR)
            return f"Error: arguments did not match the schema: {error.errors()[:2]}"

        # From here the environment owns the record: it knows the board.
        return tool.fun(parameters).format_as_prompt_text()

    def _record_failed_call(self, turn_index: int, name: str, raw_arguments: str, status: CallStatus) -> None:
        if self.trace is None:
            return
        self.trace.tool_calls.append(
            ToolCallRecord(
                turn_index=turn_index,
                call_index=len(self.trace.tool_calls),
                tool_name=name,
                raw_arguments=raw_arguments,
                status=status,
                over_budget=len(self.trace.tool_calls) >= self.budget_k,
            )
        )


def create_agents_toolloop(
    num_agents: int,
    model: str,
    temperature: float = 1.0,
    budget_k: int = 1,
    over_allowance: int = 3,
    trace: TrialTrace | None = None,
    seed: int | None = None,
    final_answer_mode: str = "structured",
    max_connection_retries: int = 3,
    request_timeout: float = 300.0,
    max_tokens: int | None = None,
    thinking: ThinkingLog | None = None,
    enforce_budget: bool = True,
) -> list[ToolLoopAgent]:
    """Hydra factory. One trial has one agent, but the signature follows the framework."""
    return [
        ToolLoopAgent(
            model=model,
            temperature=temperature,
            budget_k=budget_k,
            over_allowance=over_allowance,
            trace=trace,
            seed=seed,
            final_answer_mode=final_answer_mode,
            max_connection_retries=max_connection_retries,
            request_timeout=request_timeout,
            max_tokens=max_tokens,
            thinking=thinking,
            enforce_budget=enforce_budget,
        )
        for _ in range(num_agents)
    ]
