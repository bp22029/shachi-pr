"""複数条件・複数シードの採用実験を実行するエントリポイント。

1回の実行で（条件 × シード）の掃引を回す。1つの環境が1ランで、その中で
集団全員が同時に判断するラウンドが繰り返される。

    python scripts/main_adoption.py --config-name config_adoption \
        llm_server=1 agent.model=MODEL_ID

指標は計算しない。全ラウンド・全エージェントの trace を runs.jsonl に書き出し、
エントロピー・Gini・Moran's I・情報源の配分は後から計算する。分析を変えるたびに
LLM を回し直すのは現実的でないため。

長時間かつ無人で回すので、途中で壊れたときに何が残るかを二段構えにしてある。
runs.jsonl はランが完走して初めて1行増えるが、rounds.jsonl はラウンドが終わる
たびに1行増える。どちらも analyze_adoption.py が読めるので、掃引が途中で
止まっても最後に終わったラウンドまでは分析できる。
さらに、通信起因の失敗が続くときは掃引自体を止める（max_consecutive_failures）。
1体の失敗を飛ばして進む設計のままサーバーが落ちると、全員が棄権したランが
「完走」として残ってしまうため。

その二段構えの実装は `shachi.env.infoboard.sweep` にある。ここは設定の読み取りと
ファイルの開け閉めだけを持つ。

scripts/main_toolprobe.py と同じ理由で、litellm のバックグラウンドスレッドが
残ってプロセスが終了しないので、書き出し後に強制終了する。
"""

import asyncio
import json
import logging
import os
import sys
import time
from typing import Any
from urllib.parse import urlparse

import hydra
import litellm
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig

from shachi.env.infoboard.adoption_env import RunResult
from shachi.env.infoboard.sweep import FailureTracker, SweepAborted, checkpoint_round, run_round
from shachi.env.infoboard.thinking import ThinkingLog

logger = logging.getLogger(__name__)


def select_server(index: int) -> tuple[str, str, str | None]:
    suffix = "" if index == 1 else f"_{index}"
    base_url = os.environ.get(f"LLM_BASE_URL{suffix}")
    api_key = os.environ.get(f"LLM_API_KEY{suffix}")
    model = os.environ.get(f"LLM_MODEL{suffix}")
    if not base_url or not api_key:
        raise RuntimeError(f"LLM_BASE_URL{suffix} / LLM_API_KEY{suffix} が .env にありません")
    os.environ["OPENAI_API_BASE"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key
    return base_url, api_key, model


def qualify_model(name: str) -> str:
    return name if "/" in name else f"openai/{name}"


@hydra.main(version_base=None, config_path="../configs", config_name="config_adoption")
def main(cfg: Any) -> None:
    load_dotenv()
    base_url, _, env_model = select_server(int(cfg.llm_server))
    litellm.request_timeout = float(cfg.request_timeout)
    litellm.num_retries = 0

    model_name = cfg.agent.model or env_model
    if not model_name:
        raise RuntimeError("モデル名が決まりません。agent.model か .env の LLM_MODEL[_n] を設定してください")
    model = qualify_model(str(model_name))

    async def run() -> None:
        task = hydra.utils.instantiate(cfg.task, model=model, final_answer_mode=cfg.agent.final_answer_mode)
        factory = hydra.utils.get_method(cfg.agent._target_)
        run_dir = HydraConfig.get().run.dir
        runs_path = os.path.join(run_dir, "runs.jsonl")
        runs_file = open(runs_path, "w", encoding="utf-8")
        # ラウンドが終わるたびに1行足す。runs.jsonl はランが終わって初めて書かれる
        # ので、途中で止まるとそのランの済んだラウンドまで消えていた。
        # analyze_adoption.py はこちらも読める。
        rounds_file = open(os.path.join(run_dir, "rounds.jsonl"), "w", encoding="utf-8")
        # 本文は runs.jsonl に混ぜない。指標計算のたびに読むファイルなので太らせない。
        # 突き合わせは trial_id と turn_index で行う。
        thinking = ThinkingLog()
        thinking_file = open(os.path.join(run_dir, "thinking.jsonl"), "w", encoding="utf-8")

        budget_min = float(cfg.max_runtime_min)
        deadline = time.monotonic() + budget_min * 60 if budget_min > 0 else None
        failures = FailureTracker(int(cfg.max_consecutive_failures))
        decision_timeout = float(cfg.max_decision_sec)
        results: list[RunResult] = []
        skipped = 0
        rounds_written = 0
        aborted: str | None = None

        environments = [env async for env in task.iterate_environments()]
        logger.info(
            "%d runs (%d agents x %d rounds each) against %s, wall-clock budget %.0f min",
            len(environments),
            environments[0].num_agents() if environments else 0,
            environments[0].num_rounds if environments else 0,
            model,
            budget_min,
        )

        for env in environments:
            if deadline is not None and time.monotonic() > deadline:
                skipped += 1
                continue
            if aborted is not None:
                skipped += 1
                continue
            started = time.monotonic()
            agents = {
                index: factory(
                    num_agents=1,
                    model=model,
                    temperature=cfg.agent.temperature,
                    budget_k=env.budgets[index],
                    over_allowance=cfg.agent.over_allowance,
                    final_answer_mode=cfg.agent.final_answer_mode,
                    max_connection_retries=cfg.agent.max_connection_retries,
                    request_timeout=float(cfg.request_timeout),
                    max_tokens=None if cfg.agent.max_tokens is None else int(cfg.agent.max_tokens),
                    thinking=thinking,
                    enforce_budget=cfg.agent.enforce_budget,
                )[0]
                for index in range(env.num_agents())
            }
            observations = await env.reset()
            thinking_lines = 0
            try:
                while not env.done():
                    observations = await run_round(env, agents, observations, failures, decision_timeout)
                    thinking_lines += checkpoint_round(env, rounds_file, thinking, thinking_file)
                    rounds_written += 1
            except SweepAborted as error:
                aborted = str(error)
                logger.error(
                    "sweep aborted during %s seed=%d: %s. %d whole runs and %d rounds are on disk",
                    env.condition,
                    env.seed,
                    aborted,
                    len(results),
                    rounds_written,
                )
                continue
            result = env.get_result()
            results.append(result)
            # 1ランごとに書き出す。打ち切られても済んだ分は残る。
            runs_file.write(result.model_dump_json() + "\n")
            runs_file.flush()
            logger.info(
                "%s seed=%d done in %.0f s (%d agent-rounds, %d thinking lines)",
                env.condition,
                env.seed,
                time.monotonic() - started,
                len(result.agent_rounds),
                thinking_lines,
            )

        runs_file.close()
        rounds_file.close()
        thinking_file.close()
        if skipped:
            reason = "the sweep was aborted" if aborted else f"the {budget_min:.0f} min budget ran out"
            logger.warning("%d runs skipped: %s", skipped, reason)
        if not results:
            # 環境の記録だけは必ず残す。ランが1本も完走しなくても rounds.jsonl に
            # ラウンドが残っている場合があり、何を回していたかが分からないと読めない。
            logger.error("no run completed; %d rounds are in rounds.jsonl", rounds_written)

        environment = {
            "model": model,
            "server_host": urlparse(base_url).netloc,
            "temperature": float(cfg.agent.temperature),
            "num_agents": int(cfg.task.num_agents),
            "num_rounds": int(cfg.task.num_rounds),
            "num_neighbours": int(cfg.task.num_neighbours),
            "conditions": list(cfg.task.conditions),
            "seeds": list(cfg.task.seeds),
            "layout": str(cfg.task.layout),
            "tools": list(cfg.task.tools),
            "population": str(cfg.task.population_path),
            "runs_completed": len(results),
            "runs_skipped": skipped,
            "rounds_checkpointed": rounds_written,
            "agent_failures": failures.total,
            "aborted": aborted,
            "request_timeout": float(cfg.request_timeout),
            "max_decision_sec": decision_timeout,
            "max_consecutive_failures": failures.limit,
            "max_tokens": None if cfg.agent.max_tokens is None else int(cfg.agent.max_tokens),
            "final_answer_mode": str(cfg.agent.final_answer_mode),
            "quantization": "unknown",
            "inference_engine": "unknown",
            "gpu_configuration": "unknown",
        }
        with open(os.path.join(run_dir, "run_environment.json"), "w", encoding="utf-8") as f:
            json.dump(environment, f, ensure_ascii=False, indent=2)
        logger.info("results in %s", run_dir)

        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    asyncio.run(run())


if __name__ == "__main__":
    main()
