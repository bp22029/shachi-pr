"""マルチターン function calling の能力を測るプローブのエントリポイント。

マルチターン function calling の安定性を測る。
1回の実行 = 1モデル × 1サーバー。比較する条件は同一環境で連続実行する。

    uv run scripts/main_toolprobe.py --config-name config_toolprobe \
        llm_server=1 agent.model=MODEL_ID

`scripts/main.py` を触らずに別ファイルにしてあるのは、あちらが upstream 由来
ファイルで、変更すると NOTICE への追記が要るため。.env の読み込みだけは
main.py と同じ処理を持つ必要があるので複製している。

意図的に main.py と違えている点：litellm.acompletion を 8 回リトライする
ラッパーで包まない。安定性そのものが測定対象なので、リトライは
ToolLoopAgent 側で「接続エラーに限り、回数を記録した上で」行う。
"""

import asyncio
import json
import logging
import os
import pickle
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse

import hydra
import litellm
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig

from shachi.env.infoboard.infoboard_env import InfoBoardProbeEnv, TrialResult
from shachi.env.infoboard.metrics import judge_model
from shachi.env.infoboard.thinking import ThinkingLog

logger = logging.getLogger(__name__)


def select_server(index: int) -> tuple[str, str, str | None]:
    """.env の n 番目の接続情報を返し、litellm が読む標準名にマップする。"""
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
    """OpenAI 互換エンドポイント向けに openai/ を前置する。"""
    return name if "/" in name else f"openai/{name}"


def git_commit() -> str:
    """実験ログに記録するコミットハッシュ。取得できなければ unknown。"""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10)
    except (subprocess.SubprocessError, OSError):
        return "unknown"
    return result.stdout.strip()


async def run_trial(env: InfoBoardProbeEnv, agent: Any) -> TrialResult:
    """1試行。エージェントが落ちても試行を失敗として記録し、掃引は止めない。"""
    observations = await env.reset()
    while not env.done():
        responses: dict[int, Any] = {}
        for agent_id, observation in observations.items():
            try:
                responses[agent_id] = await agent.step(observation)
            except Exception as error:  # noqa: BLE001 - 記録して次の試行へ進む
                env.trace.error = f"{type(error).__name__}: {error}"[:300]
                logger.warning("trial %s aborted: %s", env.trace.trial_id, env.trace.error)
                responses[agent_id] = None
        observations = await env.step(responses)
    return env.get_result()


@hydra.main(version_base=None, config_path="../configs", config_name="config_toolprobe")
def main(cfg: Any) -> None:
    load_dotenv()
    base_url, _, env_model = select_server(int(cfg.llm_server))

    # 応答が返らない要求を有限時間で打ち切る。既定のままだと 600 秒待ったうえに
    # OpenAI SDK が内部でさらに2回再試行するため、1回の詰まりで30分持っていかれる。
    # しかもその再試行はこちらの計上を通らないので、安定性の測定として穴になる。
    # リトライは ToolLoopAgent の計上付き経路だけに一本化する（打ち切り時間と
    # クライアント側の再試行停止はエージェントが呼び出しごとに指定する）。
    litellm.request_timeout = float(cfg.request_timeout)
    litellm.num_retries = 0

    model_name = cfg.agent.model or env_model
    if not model_name:
        raise RuntimeError("モデル名が決まりません。agent.model で指定するか .env の LLM_MODEL[_n] を設定してください")
    model = qualify_model(str(model_name))

    async def run() -> None:
        task = hydra.utils.instantiate(cfg.task, model=model, final_answer_mode=cfg.agent.final_answer_mode)
        factory = hydra.utils.get_method(cfg.agent._target_)
        semaphore = asyncio.Semaphore(int(cfg.concurrency))

        run_dir = HydraConfig.get().run.dir
        traces_path = os.path.join(run_dir, "traces.jsonl")
        # 1試行ごとに追記する。最後にまとめて書くと、途中で打ち切ったモデルの
        # データが丸ごと消える。研究室サーバーは断続的に固まるので、打ち切りは
        # 例外ではなく想定される終わり方である。
        traces_file = open(traces_path, "w", encoding="utf-8")
        # 本文は traces.jsonl に混ぜない。突き合わせは trial_id と turn_index で行う。
        thinking = ThinkingLog()
        thinking_file = open(os.path.join(run_dir, "thinking.jsonl"), "w", encoding="utf-8")

        budget_min = float(cfg.max_runtime_min)
        deadline = time.monotonic() + budget_min * 60 if budget_min > 0 else None
        skipped = 0

        async def run_one(env: InfoBoardProbeEnv) -> TrialResult | None:
            nonlocal skipped
            # 締切はセマフォを取ってから見る。gather に渡した時点で全コルーチンが
            # 一斉に走り出すので、待ち行列に入る前に判定すると全試行が開始0分で
            # 判定を通過し、上限が一度も発火しない。
            async with semaphore:
                if deadline is not None and time.monotonic() > deadline:
                    skipped += 1
                    return None
                result = await run_trial(env, _make_agent(env))
            traces_file.write(result.trace.model_dump_json() + "\n")
            traces_file.flush()
            thinking.drain_to(thinking_file)
            return result

        def _make_agent(env: InfoBoardProbeEnv) -> Any:
            return factory(
                num_agents=1,
                model=model,
                temperature=cfg.agent.temperature,
                budget_k=env.budget_k,
                over_allowance=cfg.agent.over_allowance,
                trace=env.trace,
                seed=env.trace.seed,
                final_answer_mode=cfg.agent.final_answer_mode,
                max_connection_retries=cfg.agent.max_connection_retries,
                request_timeout=float(cfg.request_timeout),
                thinking=thinking,
                enforce_budget=cfg.agent.enforce_budget,
            )[0]

        coroutines = [run_one(env) async for env in task.iterate_environments()]
        logger.info("%d trials against %s (wall-clock budget %.0f min)", len(coroutines), model, budget_min)
        results = [result for result in await asyncio.gather(*coroutines) if result is not None]
        traces_file.close()
        thinking_file.close()
        if skipped:
            logger.warning("%d trials skipped: the %.0f min budget ran out", skipped, budget_min)
        if not results:
            logger.error("no trial completed for %s", model)
            return
        aggregated = task.aggregate_results(results)

        with open(os.path.join(run_dir, "aggregated_results.pkl"), "wb") as f:
            pickle.dump(aggregated, f)

        # 再現性のため実行環境を記録する。取得できない項目は推測せず
        # unknown のままにする。
        environment = {
            "model": model,
            "server_host": urlparse(base_url).netloc,
            "llm_server": int(cfg.llm_server),
            "temperature": float(cfg.agent.temperature),
            "base_seed": int(cfg.task.base_seed),
            "layout": str(cfg.task.layout),
            "granularity": str(cfg.task.granularity),
            "budgets": list(cfg.task.budgets),
            "num_trials": int(cfg.task.num_trials),
            "concurrency": int(cfg.concurrency),
            "max_runtime_min": float(cfg.max_runtime_min),
            "trials_skipped_over_budget": skipped,
            "request_timeout": float(cfg.request_timeout),
            "max_connection_retries": int(cfg.agent.max_connection_retries),
            "client_side_retries": 0,
            "final_answer_mode": str(cfg.agent.final_answer_mode),
            "commit": git_commit(),
            "quantization": "unknown",
            "inference_engine": "unknown",
            "tensor_parallel": "unknown",
            "gpu_configuration": "unknown",
        }
        with open(os.path.join(run_dir, "run_environment.json"), "w", encoding="utf-8") as f:
            json.dump(environment, f, ensure_ascii=False, indent=2)

        verdict = judge_model(aggregated.summaries)
        for summary in aggregated.summaries:
            logger.info(
                "k=%d  unique=%.2f  compliance=%.2f  no_call=%.2f  over=%.2f  "
                "dup=%.2f  fmt_err=%.2f  valid=%.2f  %.1fs/%.0ftok",
                summary.budget_k,
                summary.mean_unique_cells,
                summary.compliance_rate,
                summary.no_tool_call_rate,
                summary.over_budget_rate,
                summary.duplicate_rate,
                summary.format_error_rate,
                summary.output_valid_rate,
                summary.mean_latency_sec,
                summary.mean_total_tokens,
            )
        logger.info(
            "adoptable=%s  monotone=%s  failures=%s",
            verdict.adoptable,
            verdict.monotone_unique_cells,
            verdict.failures,
        )
        logger.info("results in %s", run_dir)

        # litellm が残す非同期タスクとバックグラウンドスレッドのせいで、結果を
        # 書き終えてもプロセスが終了しないことがある。止まる場所は asyncio.run の
        # 終了処理なので、その手前であるここで抜ける必要がある。
        # プロセスの終了を完了判定に使うスクリプトは、これがないと掃引を順番に
        # 回せなくなる。書き込みはすべて済ませてあるので、流し切って強制終了する。
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    asyncio.run(run())


if __name__ == "__main__":
    main()
