"""An environment in which a population chooses products over several rounds.

One environment is one run — one condition, one seed, the whole population. Each
``step`` is one round in which every agent decides simultaneously, having seen
the state left by the previous round.

What differs from the single-agent probe:

* many agents instead of one, with personas from the synthetic population;
* several rounds, so adoptions accumulate and can feed back;
* two social information sources on top of the private board, so the budget can
  be spent on *what* to look at, not only on how much;
* the budget k is assigned per agent by the condition, independently of the
  agent persona where the condition calls for random assignment.

Metrics are deliberately not computed here. Every lookup and every decision is
written to the trace, and entropy, Gini, Moran's I and the allocation split are
derived from those afterwards, so the analysis can change without re-running.
"""

import random
from collections.abc import AsyncIterator, Iterable, Sequence
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any

import pydantic

from shachi import Environment, Message, Observation, Task, Tool, ToolResponse
from shachi.env.infoboard.board import LAYOUTS, ProductBoard
from shachi.env.infoboard.population import Person, load_people, nearest_neighbours, sample_by_household
from shachi.env.infoboard.trace import CallStatus, ToolCallRecord, TrialTrace

PROMPT = """{persona}

You are choosing one product to adopt.

There are {num_products} products: {products}.
Each product has {num_attributes} attributes: {attributes}.

You cannot see any attribute value yet, and you do not know what anyone else has
chosen. You have {budget_k} lookup(s) in total this round, and you choose how to
spend them:

{tool_lines}

Repeating a lookup returns the same information and wastes one of your uses.
{round_note}
When you are done, stop looking things up and answer with exactly one product
name from the list above."""

# One line per tool, spliced into PROMPT so that a disabled tool is not merely
# missing from the schema but unmentioned. Advertising a tool the agent cannot
# call would make a run measure confusion rather than search.
TOOL_LINES: dict[str, str] = {
    "view_product": "- `view_product(product)` — open one product's page and see all of its attributes.",
    "compare_on": "- `compare_on(attribute)` — see that attribute for every product, as a table.",
    "get_neighbour_choice": (
        "- `get_neighbour_choice(index)` — ask one of your {num_neighbours} neighbours what\n"
        "  they chose. Use index 1 to {num_neighbours}; 1 is the closest."
    ),
    "get_adoption_share": "- `get_adoption_share()` — see how many people have adopted each product so far.",
}

#: Every tool, in the order they are shown. They are grouped into private
#: (view_product, compare_on), local social (get_neighbour_choice) and macro
#: (get_adoption_share).
ALL_TOOLS: tuple[str, ...] = tuple(TOOL_LINES)

FIRST_ROUND_NOTE = "\nThis is the first round, so nobody has chosen yet.\n"
LATER_ROUND_NOTE = "\nThis is round {round_number}. You chose {previous} last round.\n"


class ChoiceParameters(pydantic.BaseModel):
    product: str = pydantic.Field(description="Name of the product, exactly as listed.")


class AttributeParameters(pydantic.BaseModel):
    attribute: str = pydantic.Field(description="Name of the attribute, exactly as listed.")


class NeighbourParameters(pydantic.BaseModel):
    index: int = pydantic.Field(description="Which neighbour to ask, 1 being the closest.")


class NoParameters(pydantic.BaseModel):
    pass


class LookupResponse(ToolResponse):
    heading: str = pydantic.Field(description="What was looked up.")
    lines: list[str] = pydantic.Field(default_factory=list)
    error: str | None = pydantic.Field(default=None)

    def format_as_prompt_text(self) -> str:
        if self.error is not None:
            return f"Error: {self.error}"
        return "\n".join([self.heading, *self.lines])


class AdoptionMessage(Message):
    prompt: str = pydantic.Field(description="What the agent is shown this round.")


class AdoptionObservation(Observation[AdoptionMessage]):
    def format_as_prompt_text(self) -> str:
        return "\n\n".join(message.prompt for message in self.messages)


class ProductChoice(pydantic.BaseModel):
    product: str = pydantic.Field(description="The single product you choose.")
    reason: str = pydantic.Field(description="One sentence explaining the choice.")


class AgentRound(pydantic.BaseModel):
    """One agent's activity in one round."""

    round_number: int
    agent_index: int
    person_id: str
    budget_k: int
    trace: TrialTrace
    chosen_product: str | None = None


class RunResult(pydantic.BaseModel):
    """Everything one run produced. Metrics are derived from this later."""

    condition: str
    seed: int
    num_agents: int
    num_rounds: int
    layout: str
    optimal_product: str
    tools: list[str] = pydantic.Field(
        default_factory=lambda: list(ALL_TOOLS),
        description="Tools that were available in this run. Which ones were removed is the manipulation.",
    )
    agent_rounds: list[AgentRound]
    coordinates: dict[str, list[float]] = pydantic.Field(
        default_factory=dict, description="person_id -> [latitude, longitude], for spatial measures."
    )
    neighbours: dict[str, list[int]] = pydantic.Field(
        default_factory=dict, description="agent index (as str) -> neighbour indices."
    )


class RoundCheckpoint(pydantic.BaseModel):
    """One finished round, written before the run containing it is over.

    A run is the whole population over several rounds and takes the better part
    of an hour, so anything that interrupts it — a laptop entering Modern
    Standby, a server going away — used to lose every round the run had already
    finished, because ``runs.jsonl`` is only appended once a run completes. Each
    round is instead appended to ``rounds.jsonl`` as it ends, and
    :func:`runs_from_checkpoints` rebuilds ``RunResult`` objects from those
    lines, so an interrupted sweep stays analysable up to its last whole round.

    The run-level fields repeat on every line deliberately: a recovery file
    whose lines depend on each other is one truncated write away from being
    unreadable, and the repetition costs a few kilobytes per round.
    """

    condition: str
    seed: int
    round_number: int
    num_agents: int
    num_rounds: int
    layout: str
    optimal_product: str
    tools: list[str] = pydantic.Field(default_factory=lambda: list(ALL_TOOLS))
    agent_rounds: list[AgentRound]
    coordinates: dict[str, list[float]] = pydantic.Field(default_factory=dict)
    neighbours: dict[str, list[int]] = pydantic.Field(default_factory=dict)


def runs_from_checkpoints(checkpoints: Iterable[RoundCheckpoint]) -> list[RunResult]:
    """Rebuild whole-run results from per-round checkpoints.

    Rounds are grouped by (condition, seed) and ordered by round number, so a
    run cut off midway yields a ``RunResult`` holding the rounds that finished.
    ``num_rounds`` keeps the number the run was configured for, not the number
    it reached: the metrics report per-round values, and silently renumbering a
    truncated run would make it look complete.
    """
    grouped: dict[tuple[str, int], list[RoundCheckpoint]] = {}
    for checkpoint in checkpoints:
        grouped.setdefault((checkpoint.condition, checkpoint.seed), []).append(checkpoint)

    results = []
    for rounds in grouped.values():
        rounds.sort(key=lambda checkpoint: checkpoint.round_number)
        head = rounds[0]
        results.append(
            RunResult(
                condition=head.condition,
                seed=head.seed,
                num_agents=head.num_agents,
                num_rounds=head.num_rounds,
                layout=head.layout,
                optimal_product=head.optimal_product,
                tools=list(head.tools),
                agent_rounds=list(chain.from_iterable(checkpoint.agent_rounds for checkpoint in rounds)),
                coordinates=dict(head.coordinates),
                neighbours=dict(head.neighbours),
            )
        )
    return results


class AggregatedRuns(pydantic.BaseModel):
    runs: list[RunResult]


def assign_budgets(condition: str, num_agents: int, seed: int) -> list[int]:
    """Per-agent search budget for a condition.

    A/B/B' are uniform; C draws from 1..5, whose mean of 3 matches B so that the
    pair differs in variance alone. The draw is random rather than routed
    through personality, keeping exploration budget separate from persona.
    """
    uniform = {"A": 1, "B": 3, "B_prime": 5}
    if condition in uniform:
        return [uniform[condition]] * num_agents
    if condition == "C":
        rng = random.Random(seed * 1000 + 7)
        return [rng.randint(1, 5) for _ in range(num_agents)]
    raise ValueError(f"unknown condition {condition!r}; expected one of {sorted(uniform) + ['C']}")


class AdoptionEnv(Environment[RunResult]):
    """One condition, one seed, the whole population over several rounds."""

    def __init__(
        self,
        people: Sequence[Person],
        condition: str,
        seed: int,
        num_rounds: int = 4,
        num_neighbours: int = 5,
        layout: str = "default",
        model: str = "unknown",
        final_answer_mode: str = "text",
        tools: Sequence[str] = ALL_TOOLS,
    ) -> None:
        unknown = [name for name in tools if name not in TOOL_LINES]
        if unknown:
            raise ValueError(f"unknown tool(s) {unknown}; expected a subset of {list(ALL_TOOLS)}")
        if not tools:
            raise ValueError("at least one tool is required; with none the budget k cannot mean anything")
        # Order is fixed by ALL_TOOLS so that two runs enabling the same set show
        # the agent the same prompt regardless of how the config listed them.
        self.tool_names = [name for name in ALL_TOOLS if name in set(tools)]
        self.people = list(people)
        self.condition = condition
        self.seed = seed
        self.num_rounds = num_rounds
        self.layout = layout
        self.model = model
        self.final_answer_mode = final_answer_mode

        # One board for the whole population: every agent faces the same choice,
        # so differences between agents come from what they looked at.
        self.board = ProductBoard.from_seed(seed, LAYOUTS[layout])
        self.neighbours = nearest_neighbours(self.people, num_neighbours)
        self.num_neighbours = num_neighbours
        self.budgets = assign_budgets(condition, len(self.people), seed)

        self.round_number = 0
        self.choices: dict[int, str | None] = {index: None for index in range(len(self.people))}
        self.history: list[AgentRound] = []
        self._current: dict[int, AgentRound] = {}
        self._last_round: list[AgentRound] = []
        self._seen: dict[int, set[tuple[str, str]]] = {}

    # -- Environment contract ----------------------------------------------

    def num_agents(self) -> int:
        return len(self.people)

    def done(self) -> bool:
        return self.round_number > self.num_rounds

    async def reset(self) -> dict[int, Observation]:
        self.round_number = 1
        self.choices = {index: None for index in range(len(self.people))}
        self.history = []
        self._last_round = []
        return self._observations()

    async def step(self, responses: dict[int, str | pydantic.BaseModel | None]) -> dict[int, Observation]:
        for index, response in responses.items():
            record = self._current.get(index)
            if record is None:
                continue
            product = self._read_choice(response)
            record.chosen_product = product
            record.trace.raw_final_answer = self._raw_text(response)
            record.trace.chosen_product = product
            record.trace.answer_valid = product is not None
            if product is not None:
                self.choices[index] = product
        # Kept aside before ``_observations`` clears ``_current``, so the caller
        # can checkpoint the round that just ended.
        self._last_round = list(self._current.values())
        self.history.extend(self._last_round)
        self.round_number += 1
        return {} if self.done() else self._observations()

    def last_round_checkpoint(self) -> RoundCheckpoint | None:
        """The round finished by the most recent ``step``, ready to append.

        ``None`` before the first ``step``, so a run that dies during its first
        round writes nothing rather than an empty round.
        """
        if not self._last_round:
            return None
        return RoundCheckpoint(
            condition=self.condition,
            seed=self.seed,
            round_number=self._last_round[0].round_number,
            num_agents=len(self.people),
            num_rounds=self.num_rounds,
            layout=self.layout,
            optimal_product=self.board.optimal_product(),
            tools=list(self.tool_names),
            agent_rounds=list(self._last_round),
            coordinates={p.person_id: [p.latitude, p.longitude] for p in self.people},
            neighbours={str(index): value for index, value in self.neighbours.items()},
        )

    def get_result(self) -> RunResult:
        return RunResult(
            condition=self.condition,
            seed=self.seed,
            num_agents=len(self.people),
            num_rounds=self.num_rounds,
            layout=self.layout,
            optimal_product=self.board.optimal_product(),
            tools=list(self.tool_names),
            agent_rounds=self.history,
            coordinates={p.person_id: [p.latitude, p.longitude] for p in self.people},
            neighbours={str(index): value for index, value in self.neighbours.items()},
        )

    # -- per-round setup ----------------------------------------------------

    def _observations(self) -> dict[int, Observation]:
        self._current = {}
        self._seen = {}
        observations: dict[int, Observation] = {}
        for index, person in enumerate(self.people):
            budget = self.budgets[index]
            trace = TrialTrace(
                trial_id=f"{self.condition}-s{self.seed}-r{self.round_number}-a{index:03d}",
                model=self.model,
                budget_k=budget,
                seed=self.seed,
                final_answer_mode=self.final_answer_mode,
                optimal_product=self.board.optimal_product(),
            )
            self._current[index] = AgentRound(
                round_number=self.round_number,
                agent_index=index,
                person_id=person.person_id,
                budget_k=budget,
                trace=trace,
            )
            self._seen[index] = set()
            note = (
                FIRST_ROUND_NOTE
                if self.round_number == 1
                else LATER_ROUND_NOTE.format(
                    round_number=self.round_number,
                    previous=self.choices[index] or "nothing",
                )
            )
            prompt = PROMPT.format(
                persona=person.persona(),
                num_products=len(self.board.product_labels),
                products=self.board.describe_products(),
                num_attributes=len(self.board.attribute_keys),
                attributes=self.board.describe_attributes(),
                budget_k=budget,
                num_neighbours=self.num_neighbours,
                round_note=note,
                tool_lines="\n".join(
                    TOOL_LINES[name].format(num_neighbours=self.num_neighbours) for name in self.tool_names
                ),
            )
            observations[index] = AdoptionObservation(
                agent_id=index,
                messages=[
                    AdoptionMessage(time=self.round_number, src_agent_id=None, dst_agent_id=index, prompt=prompt)
                ],
                response_type=ProductChoice,
                tools=self._tools(index),
            )
        return observations

    def _tools(self, index: int) -> list[Tool[Any]]:
        built: list[Tool[Any]] = [
            Tool(
                name="view_product",
                description="Open one product's page and see all of its attributes.",
                parameters_type=ChoiceParameters,
                fun=partial(self._view_product, index),
            ),
            Tool(
                name="compare_on",
                description="See one attribute for every product, as a comparison table.",
                parameters_type=AttributeParameters,
                fun=partial(self._compare_on, index),
            ),
            Tool(
                name="get_neighbour_choice",
                description="Ask one neighbour what they chose.",
                parameters_type=NeighbourParameters,
                fun=partial(self._neighbour_choice, index),
            ),
            Tool(
                name="get_adoption_share",
                description="See how many people have adopted each product so far.",
                parameters_type=NoParameters,
                fun=partial(self._adoption_share, index),
            ),
        ]
        by_name = {tool.name: tool for tool in built}
        return [by_name[name] for name in self.tool_names]

    # -- tools --------------------------------------------------------------

    def _record(
        self,
        index: int,
        tool_name: str,
        raw: str,
        status: CallStatus,
        cells: list[tuple[str, str]],
        source: str,
    ) -> None:
        trace = self._current[index].trace
        duplicate = bool(cells) and all(cell in self._seen[index] for cell in cells)
        trace.tool_calls.append(
            ToolCallRecord(
                turn_index=len(trace.turns),
                call_index=len(trace.tool_calls),
                tool_name=tool_name,
                raw_arguments=raw,
                status=status,
                duplicate=duplicate,
                over_budget=len(trace.tool_calls) >= self._current[index].budget_k,
                revealed_cells=[list(cell) for cell in cells],
                information_source=source,
            )
        )
        self._seen[index].update(cells)

    def _view_product(self, index: int, parameters: ChoiceParameters) -> LookupResponse:
        product = self.board.resolve_product(parameters.product)
        raw = parameters.model_dump_json()
        if product is None:
            self._record(index, "view_product", raw, CallStatus.UNKNOWN_PRODUCT, [], "private")
            return LookupResponse(heading=parameters.product, error=f"No such product: {parameters.product!r}.")
        cells = [(product, key) for key in self.board.attribute_keys]
        self._record(index, "view_product", raw, CallStatus.OK, cells, "private")
        return LookupResponse(
            heading=f"{product}:",
            lines=[f"  {key}: {self.board.value_text(product, key)}" for key in self.board.attribute_keys],
        )

    def _compare_on(self, index: int, parameters: AttributeParameters) -> LookupResponse:
        attribute = self.board.resolve_attribute(parameters.attribute)
        raw = parameters.model_dump_json()
        if attribute is None:
            self._record(index, "compare_on", raw, CallStatus.UNKNOWN_ATTRIBUTE, [], "private")
            return LookupResponse(heading=parameters.attribute, error=f"No such attribute: {parameters.attribute!r}.")
        cells = [(label, attribute) for label in self.board.product_labels]
        self._record(index, "compare_on", raw, CallStatus.OK, cells, "private")
        return LookupResponse(
            heading=f"{attribute}:",
            lines=[f"  {label}: {self.board.value_text(label, attribute)}" for label in self.board.product_labels],
        )

    def _neighbour_choice(self, index: int, parameters: NeighbourParameters) -> LookupResponse:
        raw = parameters.model_dump_json()
        ranked = self.neighbours[index]
        if not 1 <= parameters.index <= len(ranked):
            self._record(index, "get_neighbour_choice", raw, CallStatus.SCHEMA_ERROR, [], "local_social")
            return LookupResponse(
                heading=f"neighbour {parameters.index}",
                error=f"You have {len(ranked)} neighbours; use an index from 1 to {len(ranked)}.",
            )
        other = ranked[parameters.index - 1]
        self._record(index, "get_neighbour_choice", raw, CallStatus.OK, [], "local_social")
        chosen = self.choices[other]
        if chosen is None:
            return LookupResponse(heading=f"Neighbour {parameters.index}:", lines=["  has not chosen yet."])
        # 選んだものだけを返し、理由は渡さない。自由文モードでは最終回答が製品名
        # そのものなので、「理由」として渡せるものは製品名の再掲だけである。
        # 理由を別に生成すると相互作用そのものが変わるため、局所的社会情報は
        # 「近隣が何を採用したか」に絞る。
        return LookupResponse(heading=f"Neighbour {parameters.index}:", lines=[f"  chose {chosen}."])

    def _adoption_share(self, index: int, parameters: NoParameters) -> LookupResponse:
        self._record(index, "get_adoption_share", "{}", CallStatus.OK, [], "macro")
        counts = {label: 0 for label in self.board.product_labels}
        for chosen in self.choices.values():
            if chosen is not None:
                counts[chosen] += 1
        total = sum(counts.values())
        if total == 0:
            return LookupResponse(heading="Adoptions so far:", lines=["  nobody has chosen yet."])
        return LookupResponse(
            heading="Adoptions so far:",
            lines=[f"  {label}: {count}" for label, count in counts.items()],
        )

    # -- reading the answer -------------------------------------------------

    def _raw_text(self, response: str | pydantic.BaseModel | None) -> str | None:
        if response is None:
            return None
        if isinstance(response, ProductChoice):
            return response.product
        if isinstance(response, pydantic.BaseModel):
            return response.model_dump_json()
        return response

    def _read_choice(self, response: str | pydantic.BaseModel | None) -> str | None:
        raw = self._raw_text(response)
        if raw is None:
            return None
        mentioned = [label for label in self.board.product_labels if label.lower() in raw.lower()]
        if len(mentioned) == 1:
            return mentioned[0]
        return self.board.resolve_product(raw)


class AdoptionTask(Task[RunResult, AggregatedRuns]):
    """The four conditions crossed with seeds."""

    def __init__(
        self,
        population_path: str = "data/synthetic_population_with_bfi2.csv",
        num_agents: int = 50,
        num_rounds: int = 4,
        num_neighbours: int = 5,
        conditions: Sequence[str] = ("A", "B", "B_prime", "C"),
        seeds: Sequence[int] = (1, 2, 3),
        layout: str = "default",
        model: str = "unknown",
        final_answer_mode: str = "text",
        tools: Sequence[str] = ALL_TOOLS,
    ) -> None:
        self.people_pool = load_people(Path(population_path))
        self.tools = list(tools)
        self.num_agents = num_agents
        self.num_rounds = num_rounds
        self.num_neighbours = num_neighbours
        self.conditions = list(conditions)
        self.seeds = list(seeds)
        self.layout = layout
        self.model = model
        self.final_answer_mode = final_answer_mode

    async def iterate_environments(self) -> AsyncIterator[Environment[RunResult]]:
        # Seed-major so that a truncated sweep still has every condition for the
        # seeds it did finish, rather than three seeds of A and nothing else.
        for seed in self.seeds:
            people = sample_by_household(self.people_pool, self.num_agents, seed)
            for condition in self.conditions:
                yield AdoptionEnv(
                    people=people,
                    condition=condition,
                    seed=seed,
                    num_rounds=self.num_rounds,
                    num_neighbours=self.num_neighbours,
                    layout=self.layout,
                    model=self.model,
                    final_answer_mode=self.final_answer_mode,
                    tools=self.tools,
                )

    def aggregate_results(self, results: Sequence[RunResult]) -> AggregatedRuns:
        return AggregatedRuns(runs=list(results))
