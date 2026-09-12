"""Drive an adoption sweep while preserving completed rounds on interruption.

A sweep is (conditions × seeds) runs, each run a whole population over several
rounds, and it is left running unattended for hours. Three things went wrong for
real while running it, and this module is what each of them left behind:

* a run only reaches ``runs.jsonl`` once it completes, so an interruption threw
  away every round it had already finished — :func:`checkpoint_round` appends
  each finished round to ``rounds.jsonl`` instead;
* one failed agent is recorded and stepped over, which is right for an
  occasional timeout and wrong when the server has gone — :class:`FailureTracker`
  stops the sweep once failures stop looking occasional;
* litellm does not reliably honour ``request_timeout``, so a stalled call raises
  nothing and cannot even be counted as a failure — :func:`run_round` bounds each
  decision itself.

The entrypoint (``scripts/main_adoption.py``) is left holding configuration and
file handling only. Everything here is exercised by
``tests/test_adoption_resilience.py`` without a server.
"""

import asyncio
import logging
from typing import Any, TextIO

from shachi.agent.infoboard import is_transient_error
from shachi.env.infoboard.adoption_env import AdoptionEnv
from shachi.env.infoboard.thinking import ThinkingLog

logger = logging.getLogger(__name__)


class SweepAborted(RuntimeError):
    """Stop the whole sweep: the server has stopped answering."""


class StalledDecision(RuntimeError):
    """One agent decision exceeded its wall-clock ceiling and was cancelled."""


class FailureTracker:
    """Counts agent decisions that failed in a row for transport reasons.

    One dead agent is recorded and stepped over, which is right when a model
    occasionally times out: the sweep is long and a single missing decision is
    a hole in the data, not a reason to throw away the rest. It is wrong when
    the network has gone: continuing would produce a run that looks complete
    but contains only failed decisions. Past ``limit`` failures in a row the
    sweep stops.

    Only transport failures and stalls count. A model that answers badly, or
    not at all, is data, and resets the counter like any other answer.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.consecutive = 0
        self.total = 0

    def succeeded(self) -> None:
        self.consecutive = 0

    def failed(self, error: BaseException) -> None:
        self.total += 1
        transport = isinstance(error, StalledDecision) or (isinstance(error, Exception) and is_transient_error(error))
        if not transport:
            self.consecutive = 0
            return
        self.consecutive += 1
        if self.limit > 0 and self.consecutive >= self.limit:
            raise SweepAborted(
                f"{self.consecutive} agent decisions failed in a row "
                f"({type(error).__name__}: {error}); treating the server as unreachable"
            )


async def run_round(
    env: AdoptionEnv,
    agents: dict[int, Any],
    observations: dict[int, Any],
    failures: FailureTracker,
    decision_timeout: float,
) -> dict[int, Any]:
    """1ラウンド。全エージェントを順に動かす。

    サーバー側で推論が直列化されるため、ここでも素直に逐次で回す。
    1体が落ちても記録して先へ進むが、続けて落ち続けるなら ``failures`` が
    掃引全体を止める。

    ``decision_timeout`` は1体の判断にかける実時間の上限。クライアント側の
    ``request_timeout`` が守られない場合も、ここで切って失敗として数える。
    """
    responses: dict[int, Any] = {}
    for agent_id, observation in observations.items():
        agent = agents[agent_id]
        agent.trace = env._current[agent_id].trace
        agent.budget_k = env._current[agent_id].budget_k

        failure: BaseException | None = None
        try:
            if decision_timeout > 0:
                responses[agent_id] = await asyncio.wait_for(agent.step(observation), timeout=decision_timeout)
            else:
                responses[agent_id] = await agent.step(observation)
        except asyncio.TimeoutError:
            failure = StalledDecision(f"no answer within {decision_timeout:.0f} s")
        except Exception as error:  # noqa: BLE001 - 記録して次のエージェントへ
            failure = error

        if failure is None:
            failures.succeeded()
            continue
        agent.trace.error = f"{type(failure).__name__}: {failure}"[:300]
        logger.warning("agent %d aborted: %s", agent_id, agent.trace.error)
        responses[agent_id] = None
        # 連続失敗の上限を超えていれば SweepAborted が上がり、掃引を抜ける。
        # 進行中のラウンドは捨てる。半分だけのラウンドを書くと、そのラウンドの
        # 統計が「棄権しなかった側」に寄るため。
        failures.failed(failure)
    return await env.step(responses)


def checkpoint_round(
    env: AdoptionEnv,
    rounds_file: TextIO,
    thinking: ThinkingLog,
    thinking_file: TextIO,
) -> int:
    """終わったラウンドと、その間に書かれた本文を書き出す。本文の行数を返す。"""
    checkpoint = env.last_round_checkpoint()
    if checkpoint is None:
        return 0
    rounds_file.write(checkpoint.model_dump_json() + "\n")
    rounds_file.flush()
    return thinking.drain_to(thinking_file)
