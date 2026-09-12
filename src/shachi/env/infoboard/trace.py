"""Per-trial trace records for the information-board tool-calling probe.

The execution trace verifies actual tool use: exposing a tool is not evidence
that an agent used it. One ``TrialTrace`` is created per trial and is
written to from two sides:

* the environment, when a tool call actually executes - that is the ground truth
  for which cells were opened, and for calls naming a product or attribute that
  does not exist;
* the agent, for turn-level events that never reach the tool - malformed JSON
  arguments, hallucinated tool names, finish reasons, latency and token counts.

Both write into the same object, so the two views stay aligned by trial.  Only
one agent ever touches a given trial, so there is no concurrent writer.
"""

import enum

import pydantic


class CallStatus(str, enum.Enum):
    """Outcome of one attempted tool call."""

    OK = "ok"
    UNKNOWN_TOOL = "unknown_tool"
    BAD_JSON = "bad_json"
    SCHEMA_ERROR = "schema_error"
    UNKNOWN_PRODUCT = "unknown_product"
    UNKNOWN_ATTRIBUTE = "unknown_attribute"
    REFUSED = "refused"
    """Emitted after the budget was spent, so the harness declined to run it.

    Recorded rather than dropped: what the model *tried* to do is the evidence
    that the budget had to be enforced at all. It is not a malformed call, so it
    must not count towards the format-error rate.
    """

    @property
    def is_format_error(self) -> bool:
        """Whether this counts towards the format-error rate."""
        return self not in (CallStatus.OK, CallStatus.REFUSED)


class ToolCallRecord(pydantic.BaseModel):
    """One attempted tool call, successful or not."""

    turn_index: int = pydantic.Field(description="Which LLM turn the call was emitted in, starting at 0.")
    call_index: int = pydantic.Field(description="Order of the call within the trial, starting at 0.")
    tool_name: str = pydantic.Field(description="Tool name as emitted by the model.")
    raw_arguments: str = pydantic.Field(description="Raw argument string as emitted by the model.")
    status: CallStatus = pydantic.Field(description="Outcome of the call.")
    product: str | None = pydantic.Field(default=None, description="Canonical product label, if it resolved.")
    attribute: str | None = pydantic.Field(default=None, description="Canonical attribute key, if it resolved.")
    duplicate: bool = pydantic.Field(
        default=False,
        description="Whether this cell had already been opened in this trial. Duplicates are valid calls.",
    )
    normalized: bool = pydantic.Field(
        default=False,
        description="Whether the names only matched after case/separator normalization.",
    )
    over_budget: bool = pydantic.Field(
        default=False,
        description="Whether the call was emitted after the announced budget k was already used up.",
    )
    information_source: str | None = pydantic.Field(
        default=None,
        description=(
            "Which kind of information this call bought: 'private', 'local_social' or 'macro'. "
            "This records how an agent allocates its budget across information sources."
        ),
    )
    revealed_cells: list[list[str]] = pydantic.Field(
        default_factory=list,
        description=(
            "Every (product, attribute) cell this one call revealed. A cell-granularity call reveals one; "
            "view_product reveals a row and compare_on a column. This is what makes the information held "
            "comparable across granularities."
        ),
    )


class TurnRecord(pydantic.BaseModel):
    """One LLM call in the loop, including the final-answer call."""

    turn_index: int = pydantic.Field(description="Turn number within the trial, starting at 0.")
    is_final_answer: bool = pydantic.Field(default=False, description="Whether this was the final-answer call.")
    finish_reason: str | None = pydantic.Field(default=None, description="finish_reason reported by the server.")
    num_tool_calls: int = pydantic.Field(default=0, description="Number of tool calls in this message.")
    latency_sec: float = pydantic.Field(default=0.0, description="Wall-clock seconds for this call.")
    prompt_tokens: int | None = pydantic.Field(default=None, description="Prompt tokens reported by the server.")
    completion_tokens: int | None = pydantic.Field(
        default=None, description="Completion tokens reported by the server."
    )
    connection_retries: int = pydantic.Field(
        default=0,
        description="Transport-level retries spent on this call. Counted, never silently absorbed.",
    )


class TrialTrace(pydantic.BaseModel):
    """Everything recorded for one trial."""

    trial_id: str = pydantic.Field(description="Unique id of the trial within a run.")
    model: str = pydantic.Field(description="Model string passed to litellm.")
    budget_k: int = pydantic.Field(description="Search budget announced to the agent.")
    seed: int = pydantic.Field(description="Board and sampling seed for this trial.")
    final_answer_mode: str = pydantic.Field(
        default="structured",
        description="How the final answer was requested: 'structured' or 'text'.",
    )

    tool_calls: list[ToolCallRecord] = pydantic.Field(default_factory=list)
    turns: list[TurnRecord] = pydantic.Field(default_factory=list)

    raw_final_answer: str | None = pydantic.Field(default=None, description="Final answer as returned by the agent.")
    chosen_product: str | None = pydantic.Field(
        default=None, description="Canonical product the environment could read out of the answer."
    )
    answer_valid: bool = pydantic.Field(
        default=False, description="Whether the answer named exactly one existing product."
    )
    optimal_product: str | None = pydantic.Field(default=None, description="Recorded for later use, not judged here.")
    error: str | None = pydantic.Field(
        default=None, description="Set when the trial aborted (e.g. the server never returned)."
    )

    # -- derived quantities -------------------------------------------------

    @property
    def attempted_calls(self) -> int:
        """Every call the model emitted, including malformed ones.

        A malformed call still consumed one of the model's attempts, so it counts
        towards the budget.
        """
        return len(self.tool_calls)

    @property
    def executed_calls(self) -> int:
        return sum(1 for call in self.tool_calls if call.status is CallStatus.OK)

    @property
    def refused_calls(self) -> int:
        """Calls the harness declined because the budget was already spent.

        Non-zero only when the agent enforces the budget. It measures how hard
        the model pushed against the cap, which is what the soft loop used to
        measure through ``over_budget``.
        """
        return sum(1 for call in self.tool_calls if call.status is CallStatus.REFUSED)

    @property
    def format_errors(self) -> int:
        return sum(1 for call in self.tool_calls if call.status.is_format_error)

    @property
    def duplicate_calls(self) -> int:
        return sum(1 for call in self.tool_calls if call.duplicate)

    @property
    def unique_cells(self) -> int:
        """Distinct board cells successfully opened.

        Counted from what each call actually revealed, so a row or column lookup
        contributes every cell it showed. Without that the number would not be
        comparable between granularities.
        """
        cells: set[tuple[str, str]] = set()
        for call in self.tool_calls:
            if call.status is not CallStatus.OK:
                continue
            if call.revealed_cells:
                cells.update((cell[0], cell[1]) for cell in call.revealed_cells)
            elif call.product is not None and call.attribute is not None:
                cells.add((call.product, call.attribute))
        return len(cells)

    @property
    def used_full_budget(self) -> bool:
        return self.attempted_calls == self.budget_k

    @property
    def over_budget(self) -> bool:
        return self.attempted_calls > self.budget_k

    @property
    def called_no_tool(self) -> bool:
        return self.attempted_calls == 0

    @property
    def connection_retries(self) -> int:
        return sum(turn.connection_retries for turn in self.turns)

    @property
    def latency_sec(self) -> float:
        return sum(turn.latency_sec for turn in self.turns)

    @property
    def total_tokens(self) -> int:
        return sum((turn.prompt_tokens or 0) + (turn.completion_tokens or 0) for turn in self.turns)
