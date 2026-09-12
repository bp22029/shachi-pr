"""Metrics and decision thresholds for the tool-calling probe.

The thresholds are constants so the verdict is computed rather than eyeballed.
They should be fixed before evaluating a model, not tuned to observed data.
"""

from collections.abc import Sequence

import pydantic

from shachi.env.infoboard.trace import TrialTrace

# --- 採用可 thresholds, all evaluated at the largest budget ------------------
GATE_BUDGET_K = 5
MIN_COMPLIANCE_RATE = 0.90
MAX_NO_TOOL_CALL_RATE = 0.05
MAX_FORMAT_ERROR_RATE = 0.05
MIN_OUTPUT_VALID_RATE = 0.95
MIN_UNIQUE_CELLS_AT_GATE = 4.0


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


class ProbeSummary(pydantic.BaseModel):
    """Metrics for one (model, budget) cell of the sweep."""

    model: str = pydantic.Field(description="Model the trials were run against.")
    budget_k: int = pydantic.Field(description="Announced search budget.")
    num_trials: int = pydantic.Field(description="Trials summarized here.")
    num_aborted: int = pydantic.Field(description="Trials that never produced an answer (server errors).")

    mean_unique_cells: float = pydantic.Field(description="Headline metric: distinct cells opened.")
    mean_attempted_calls: float = pydantic.Field(description="Mean number of tool calls emitted, valid or not.")

    compliance_rate: float = pydantic.Field(description="Trials that stayed within k and used all of it.")
    no_tool_call_rate: float = pydantic.Field(description="Trials that never called the tool.")
    over_budget_rate: float = pydantic.Field(description="Trials that emitted more than k calls.")
    duplicate_rate: float = pydantic.Field(description="Duplicate calls as a share of all attempted calls.")
    format_error_rate: float = pydantic.Field(description="Malformed calls as a share of all attempted calls.")
    normalized_rate: float = pydantic.Field(
        description="Calls that only matched after case/separator normalization. Reported so the format-error "
        "rate can be read both strictly and leniently."
    )
    output_valid_rate: float = pydantic.Field(description="Trials whose final answer named exactly one product.")

    mean_latency_sec: float = pydantic.Field(description="Operational metric: mean wall-clock seconds per trial.")
    mean_total_tokens: float = pydantic.Field(description="Operational metric: mean tokens per trial.")
    connection_retries: int = pydantic.Field(
        description="Transport retries spent. Counted separately from format errors, never hidden."
    )


class ModelVerdict(pydantic.BaseModel):
    """Whether one model clears the probe gate."""

    model: str = pydantic.Field(description="Model judged.")
    adoptable: bool = pydantic.Field(description="Whether every 採用可 threshold is met.")
    monotone_unique_cells: bool = pydantic.Field(description="Whether mean unique cells strictly increases with k.")
    max_compliant_budget: int | None = pydantic.Field(
        description="Largest k whose compliance rate clears the threshold. Used for the 条件付き採用 fallback."
    )
    failures: list[str] = pydantic.Field(description="Human-readable list of thresholds that were missed.")


def summarize(traces: Sequence[TrialTrace]) -> ProbeSummary:
    """Summarize the trials of a single (model, budget) cell."""
    if not traces:
        raise ValueError("summarize() needs at least one trace")

    budgets = {trace.budget_k for trace in traces}
    if len(budgets) != 1:
        raise ValueError(f"summarize() expects one budget per call, got {sorted(budgets)}")

    num_trials = len(traces)
    total_calls = sum(trace.attempted_calls for trace in traces)
    completed = [trace for trace in traces if trace.error is None]

    return ProbeSummary(
        model=traces[0].model,
        budget_k=traces[0].budget_k,
        num_trials=num_trials,
        num_aborted=num_trials - len(completed),
        mean_unique_cells=_ratio(sum(trace.unique_cells for trace in traces), num_trials),
        mean_attempted_calls=_ratio(total_calls, num_trials),
        compliance_rate=_ratio(sum(1 for trace in traces if trace.used_full_budget), num_trials),
        no_tool_call_rate=_ratio(sum(1 for trace in traces if trace.called_no_tool), num_trials),
        over_budget_rate=_ratio(sum(1 for trace in traces if trace.over_budget), num_trials),
        duplicate_rate=_ratio(sum(trace.duplicate_calls for trace in traces), total_calls),
        format_error_rate=_ratio(sum(trace.format_errors for trace in traces), total_calls),
        normalized_rate=_ratio(
            sum(1 for trace in traces for call in trace.tool_calls if call.normalized),
            total_calls,
        ),
        output_valid_rate=_ratio(sum(1 for trace in traces if trace.answer_valid), num_trials),
        mean_latency_sec=_ratio(sum(trace.latency_sec for trace in traces), num_trials),
        mean_total_tokens=_ratio(sum(trace.total_tokens for trace in traces), num_trials),
        connection_retries=sum(trace.connection_retries for trace in traces),
    )


def summarize_by_budget(traces: Sequence[TrialTrace]) -> list[ProbeSummary]:
    """Summarize a whole sweep, one entry per budget, ordered by k."""
    by_budget: dict[int, list[TrialTrace]] = {}
    for trace in traces:
        by_budget.setdefault(trace.budget_k, []).append(trace)
    return [summarize(by_budget[budget_k]) for budget_k in sorted(by_budget)]


def judge_model(summaries: Sequence[ProbeSummary]) -> ModelVerdict:
    """Apply the probe's adoption thresholds to one model's summaries.

    The cross-model decisions (条件付き採用 / 中止) are made over the verdicts of
    all six models, not here.
    """
    if not summaries:
        raise ValueError("judge_model() needs at least one summary")

    ordered = sorted(summaries, key=lambda summary: summary.budget_k)
    unique_cells = [summary.mean_unique_cells for summary in ordered]
    monotone = all(earlier < later for earlier, later in zip(unique_cells, unique_cells[1:]))

    compliant = [summary.budget_k for summary in ordered if summary.compliance_rate >= MIN_COMPLIANCE_RATE]
    gate = next((summary for summary in ordered if summary.budget_k == GATE_BUDGET_K), None)

    failures: list[str] = []
    if not monotone:
        failures.append(f"mean unique cells not strictly increasing in k: {unique_cells}")
    if gate is None:
        failures.append(f"no trials at the gate budget k={GATE_BUDGET_K}")
    else:
        if gate.compliance_rate < MIN_COMPLIANCE_RATE:
            failures.append(f"compliance rate {gate.compliance_rate:.2f} < {MIN_COMPLIANCE_RATE}")
        if gate.no_tool_call_rate > MAX_NO_TOOL_CALL_RATE:
            failures.append(f"no-tool-call rate {gate.no_tool_call_rate:.2f} > {MAX_NO_TOOL_CALL_RATE}")
        if gate.format_error_rate > MAX_FORMAT_ERROR_RATE:
            failures.append(f"format error rate {gate.format_error_rate:.2f} > {MAX_FORMAT_ERROR_RATE}")
        if gate.output_valid_rate < MIN_OUTPUT_VALID_RATE:
            failures.append(f"output valid rate {gate.output_valid_rate:.2f} < {MIN_OUTPUT_VALID_RATE}")
        if gate.mean_unique_cells < MIN_UNIQUE_CELLS_AT_GATE:
            failures.append(f"mean unique cells {gate.mean_unique_cells:.2f} < {MIN_UNIQUE_CELLS_AT_GATE}")

    return ModelVerdict(
        model=ordered[0].model,
        adoptable=not failures,
        monotone_unique_cells=monotone,
        max_compliant_budget=max(compliant) if compliant else None,
        failures=failures,
    )
