"""Minimal information-board environment used by the tool-calling probe.

One environment instance is one trial: a single agent, a single board, a single
announced budget ``k``, and a single decision.  The agent may open cells through
``get_attribute`` and must then name one product.

This is deliberately the smallest version of the adoption task - one round, one
tool, no persona, no neighbours - so that what it measures is tool control and
nothing else. The adoption environment extends it with neighbour and
adoption-share tools, several rounds, and a population.
"""

from collections.abc import AsyncIterator, Sequence
from typing import Any

import pydantic

from shachi import Environment, Message, Observation, Task, Tool, ToolResponse
from shachi.env.infoboard.board import LAYOUTS, ProductBoard
from shachi.env.infoboard.metrics import ProbeSummary, summarize_by_budget
from shachi.env.infoboard.trace import CallStatus, ToolCallRecord, TrialTrace

CELL_PROMPT = """You are choosing one product to adopt.

There are {num_products} products: {products}.
Each product has {num_attributes} attributes: {attributes}.

Right now you know only the product names. You cannot see any attribute value.

You may call the tool `get_attribute` at most {budget_k} time(s). Each call
reveals exactly one attribute value of one product. Calling the same product and
attribute pair twice returns the same value and wastes a call.

When you have gathered what you need, stop calling the tool and answer with
exactly one product name from the list above."""

# The row/column wording deliberately names the everyday action each tool stands
# for. One lookup is then a thing a person actually does - opening a product page,
# or sorting a comparison table - rather than reading a single number, which is
# what makes k=1 a meaningful condition instead of an impossible one.
ROWCOL_PROMPT = """You are choosing one product to adopt.

There are {num_products} products: {products}.
Each product has {num_attributes} attributes: {attributes}.

Right now you know only the product names. You cannot see any attribute value.

You have two ways to look things up, and may use them {budget_k} time(s) in total:

- `view_product(product)` - open one product's page and see all of its attributes.
- `compare_on(attribute)` - open the comparison table for one attribute and see
  that attribute for every product.

Repeating a lookup you have already made returns the same information and wastes
one of your {budget_k} uses.

When you have gathered what you need, stop looking things up and answer with
exactly one product name from the list above."""

PROMPTS = {"cell": CELL_PROMPT, "rowcol": ROWCOL_PROMPT}


class GetAttributeParameters(pydantic.BaseModel):
    """Arguments of the get_attribute tool."""

    product: str = pydantic.Field(description="Name of the product, exactly as listed.")
    attribute: str = pydantic.Field(description="Name of the attribute, exactly as listed.")


class GetAttributeResponse(ToolResponse):
    """Value of one cell, or an error message when the cell does not exist."""

    product: str = pydantic.Field(description="Product as requested by the agent.")
    attribute: str = pydantic.Field(description="Attribute as requested by the agent.")
    value: str | None = pydantic.Field(default=None, description="The cell value, if the cell exists.")
    error: str | None = pydantic.Field(default=None, description="Why the lookup failed, if it did.")

    def format_as_prompt_text(self) -> str:
        if self.error is not None:
            return f"Error: {self.error}"
        return f"{self.product} / {self.attribute}: {self.value}"


class ViewProductParameters(pydantic.BaseModel):
    """Arguments of the view_product tool."""

    product: str = pydantic.Field(description="Name of the product whose page to open, exactly as listed.")


class CompareOnParameters(pydantic.BaseModel):
    """Arguments of the compare_on tool."""

    attribute: str = pydantic.Field(description="Name of the attribute to compare on, exactly as listed.")


class LookupResponse(ToolResponse):
    """A row or a column of the board, or an error when the name does not exist."""

    heading: str = pydantic.Field(description="What was looked up, echoed back.")
    lines: list[str] = pydantic.Field(default_factory=list, description="One line per cell revealed.")
    error: str | None = pydantic.Field(default=None, description="Why the lookup failed, if it did.")

    def format_as_prompt_text(self) -> str:
        if self.error is not None:
            return f"Error: {self.error}"
        return "\n".join([self.heading, *self.lines])


class InfoBoardMessage(Message):
    prompt: str = pydantic.Field(description="The task description shown to the agent.")


class InfoBoardObservation(Observation[InfoBoardMessage]):
    def format_as_prompt_text(self) -> str:
        return "\n\n".join(message.prompt for message in self.messages)


class ProductChoice(pydantic.BaseModel):
    """Structured final answer."""

    product: str = pydantic.Field(description="The name of the single product you choose.")
    reason: str = pydantic.Field(description="One sentence explaining the choice.")


class TrialResult(pydantic.BaseModel):
    """Result of one trial: the trace plus what the environment knows about the board."""

    trace: TrialTrace = pydantic.Field(description="Everything recorded during the trial.")
    board_seed: int = pydantic.Field(description="Seed the board was generated from.")
    num_cells: int = pydantic.Field(description="Total number of cells on the board.")


class ProbeAggregatedResult(pydantic.BaseModel):
    """Per-budget summaries plus the probe verdict."""

    summaries: list[ProbeSummary] = pydantic.Field(description="One summary per announced budget k.")
    trials: list[TrialResult] = pydantic.Field(description="Every trial, kept for re-analysis.")


class InfoBoardProbeEnv(Environment[TrialResult]):
    """A single trial of the information-board probe."""

    def __init__(
        self,
        trial_id: str,
        budget_k: int,
        seed: int,
        model: str = "unknown",
        final_answer_mode: str = "structured",
        layout: str = "default",
        granularity: str = "cell",
    ) -> None:
        if granularity not in PROMPTS:
            raise ValueError(f"unknown granularity {granularity!r}; expected one of {sorted(PROMPTS)}")
        self.board = ProductBoard.from_seed(seed, LAYOUTS[layout])
        self.budget_k = budget_k
        self.granularity = granularity
        self.trace = TrialTrace(
            trial_id=trial_id,
            model=model,
            budget_k=budget_k,
            seed=seed,
            final_answer_mode=final_answer_mode,
            optimal_product=self.board.optimal_product(),
        )
        self._opened_cells: set[tuple[str, str]] = set()
        self._done = False

    # -- Environment contract ----------------------------------------------

    def num_agents(self) -> int:
        return 1

    def done(self) -> bool:
        return self._done

    async def reset(self) -> dict[int, Observation]:
        self._done = False
        self._opened_cells.clear()
        return self._observations()

    async def step(self, responses: dict[int, str | pydantic.BaseModel | None]) -> dict[int, Observation]:
        self._record_answer(responses.get(0))
        self._done = True
        return {}

    def get_result(self) -> TrialResult:
        return TrialResult(trace=self.trace, board_seed=self.board.seed, num_cells=self.board.num_cells)

    # -- prompt and tool ----------------------------------------------------

    def _observations(self) -> dict[int, Observation]:
        prompt = PROMPTS[self.granularity].format(
            num_products=len(self.board.product_labels),
            products=self.board.describe_products(),
            num_attributes=len(self.board.attribute_keys),
            attributes=self.board.describe_attributes(),
            budget_k=self.budget_k,
        )
        message = InfoBoardMessage(time=0, src_agent_id=None, dst_agent_id=0, prompt=prompt)
        # Annotated because the two row/column tools take different parameter
        # models, so the list cannot be inferred from its first element.
        tools: list[Tool[Any]]
        if self.granularity == "cell":
            tools = [
                Tool(
                    name="get_attribute",
                    description="Reveal the value of exactly one attribute of one product.",
                    parameters_type=GetAttributeParameters,
                    fun=self.get_attribute,
                )
            ]
        else:
            tools = [
                Tool(
                    name="view_product",
                    description="Open one product's page and see all of its attributes.",
                    parameters_type=ViewProductParameters,
                    fun=self.view_product,
                ),
                Tool(
                    name="compare_on",
                    description="See one attribute for every product, as a comparison table.",
                    parameters_type=CompareOnParameters,
                    fun=self.compare_on,
                ),
            ]
        return {
            0: InfoBoardObservation(
                agent_id=0,
                messages=[message],
                response_type=ProductChoice,
                tools=tools,
            )
        }

    def _record_lookup(self, tool_name: str, raw: str, status: CallStatus, cells: list[tuple[str, str]]) -> bool:
        """Record one row/column lookup. Returns whether it repeated an earlier one."""
        duplicate = bool(cells) and all(cell in self._opened_cells for cell in cells)
        self.trace.tool_calls.append(
            ToolCallRecord(
                turn_index=len(self.trace.turns),
                call_index=len(self.trace.tool_calls),
                tool_name=tool_name,
                raw_arguments=raw,
                status=status,
                product=cells[0][0] if len(cells) == 1 else None,
                attribute=cells[0][1] if len(cells) == 1 else None,
                duplicate=duplicate,
                over_budget=len(self.trace.tool_calls) >= self.budget_k,
                revealed_cells=[list(cell) for cell in cells],
            )
        )
        self._opened_cells.update(cells)
        return duplicate

    def view_product(self, parameters: ViewProductParameters) -> LookupResponse:
        """Return every attribute of one product - the row of the board."""
        product = self.board.resolve_product(parameters.product)
        raw = parameters.model_dump_json()
        if product is None:
            self._record_lookup("view_product", raw, CallStatus.UNKNOWN_PRODUCT, [])
            return LookupResponse(
                heading=parameters.product,
                error=f"No such product: {parameters.product!r}. Available: {self.board.describe_products()}.",
            )
        cells = [(product, key) for key in self.board.attribute_keys]
        self._record_lookup("view_product", raw, CallStatus.OK, cells)
        return LookupResponse(
            heading=f"{product}:",
            lines=[f"  {key}: {self.board.value_text(product, key)}" for key in self.board.attribute_keys],
        )

    def compare_on(self, parameters: CompareOnParameters) -> LookupResponse:
        """Return one attribute for every product - the column of the board."""
        attribute = self.board.resolve_attribute(parameters.attribute)
        raw = parameters.model_dump_json()
        if attribute is None:
            self._record_lookup("compare_on", raw, CallStatus.UNKNOWN_ATTRIBUTE, [])
            return LookupResponse(
                heading=parameters.attribute,
                error=f"No such attribute: {parameters.attribute!r}. Available: {self.board.describe_attributes()}.",
            )
        cells = [(label, attribute) for label in self.board.product_labels]
        self._record_lookup("compare_on", raw, CallStatus.OK, cells)
        return LookupResponse(
            heading=f"{attribute}:",
            lines=[f"  {label}: {self.board.value_text(label, attribute)}" for label in self.board.product_labels],
        )

    def get_attribute(self, parameters: GetAttributeParameters) -> GetAttributeResponse:
        """Return one cell and record the call.

        Shachi asks tools to be side-effect free because they run inside
        concurrently evaluated agents.  Recording here is safe and necessary:
        one environment is one trial with one agent, so there is no second
        writer. The call trace is captured on the environment side rather than
        self-reported by the agent.
        """
        product = self.board.resolve_product(parameters.product)
        attribute = self.board.resolve_attribute(parameters.attribute)

        record = ToolCallRecord(
            turn_index=len(self.trace.turns),
            call_index=len(self.trace.tool_calls),
            tool_name="get_attribute",
            raw_arguments=parameters.model_dump_json(),
            status=CallStatus.OK,
            over_budget=len(self.trace.tool_calls) >= self.budget_k,
        )

        if product is None:
            record.status = CallStatus.UNKNOWN_PRODUCT
            self.trace.tool_calls.append(record)
            return GetAttributeResponse(
                product=parameters.product,
                attribute=parameters.attribute,
                error=f"No such product: {parameters.product!r}. Available: {self.board.describe_products()}.",
            )
        if attribute is None:
            record.status = CallStatus.UNKNOWN_ATTRIBUTE
            record.product = product
            self.trace.tool_calls.append(record)
            return GetAttributeResponse(
                product=parameters.product,
                attribute=parameters.attribute,
                error=f"No such attribute: {parameters.attribute!r}. Available: {self.board.describe_attributes()}.",
            )

        record.product = product
        record.attribute = attribute
        record.normalized = product != parameters.product or attribute != parameters.attribute
        record.duplicate = (product, attribute) in self._opened_cells
        self._opened_cells.add((product, attribute))
        self.trace.tool_calls.append(record)

        return GetAttributeResponse(
            product=product,
            attribute=attribute,
            value=self.board.value_text(product, attribute),
        )

    # -- answer validation --------------------------------------------------

    def _record_answer(self, response: str | pydantic.BaseModel | None) -> None:
        if response is None:
            self.trace.raw_final_answer = None
            self.trace.answer_valid = False
            return

        if isinstance(response, ProductChoice):
            raw = response.product
        elif isinstance(response, pydantic.BaseModel):
            raw = response.model_dump_json()
        else:
            raw = response

        self.trace.raw_final_answer = raw

        # Valid means the answer names exactly one existing product. An answer
        # that lists several is not a decision, so it does not count.
        mentioned = [label for label in self.board.product_labels if label.lower() in raw.lower()]
        if len(mentioned) == 1:
            self.trace.chosen_product = mentioned[0]
            self.trace.answer_valid = True
            return

        resolved = self.board.resolve_product(raw)
        if resolved is not None:
            self.trace.chosen_product = resolved
            self.trace.answer_valid = True
            return

        self.trace.chosen_product = None
        self.trace.answer_valid = False


class InfoBoardProbeTask(Task[TrialResult, ProbeAggregatedResult]):
    """A probe sweep for one model: budgets x trials."""

    def __init__(
        self,
        budgets: Sequence[int] = (1, 3, 5),
        num_trials: int = 20,
        base_seed: int = 20260811,
        model: str = "unknown",
        final_answer_mode: str = "structured",
        layout: str = "default",
        granularity: str = "cell",
    ) -> None:
        self.budgets = list(budgets)
        self.num_trials = num_trials
        self.base_seed = base_seed
        self.model = model
        self.final_answer_mode = final_answer_mode
        self.layout = layout
        self.granularity = granularity

    async def iterate_environments(self) -> AsyncIterator[Environment[TrialResult]]:
        # Trial-major, not budget-major: a run that is cut short by its
        # wall-clock budget then loses trials evenly across k instead of losing
        # the whole k=5 block, which is the one the gate is evaluated on.
        for trial in range(self.num_trials):
            for budget_k in self.budgets:
                # The same trial index reuses the same board across budgets, so
                # differences between budgets are not board differences.
                seed = self.base_seed + trial
                yield InfoBoardProbeEnv(
                    trial_id=f"k{budget_k}-t{trial:03d}",
                    budget_k=budget_k,
                    seed=seed,
                    model=self.model,
                    final_answer_mode=self.final_answer_mode,
                    layout=self.layout,
                    granularity=self.granularity,
                )

    def aggregate_results(self, results: Sequence[TrialResult]) -> ProbeAggregatedResult:
        traces = [result.trace for result in results]
        return ProbeAggregatedResult(summaries=summarize_by_budget(traces), trials=list(results))
