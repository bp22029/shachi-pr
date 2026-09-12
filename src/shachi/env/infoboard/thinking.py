"""LLM が書いた本文を、runs.jsonl とは別のファイルに貯めるための入れ物。

runs.jsonl は指標を計算するたびにまるごと読むファイルなので、本文を混ぜると
読み込む量が分析のたびに増える。本文は別ファイル（thinking.jsonl）に出し、
``trial_id`` と ``turn_index`` で突き合わせられるようにしてある。``trial_id`` は
``{condition}-s{seed}-r{round}-a{index:03d}`` で、runs.jsonl 側の
``agent_rounds[].trace.trial_id`` と同じ値である。

**何が入り、何が入らないか。** モデルや API によって、推論は
``reasoning_content``、``thinking_blocks``、または ``content`` に入る。一方、
ツールを呼ぶターンでは本文が None のこともある。このファイルは API が返した
フィールドを保存するだけで、欠けている推論を復元するものではない。

本文を書かせたいならプロンプトを変える必要があるが、それは探索行動そのものを
変えうるので実験条件の変更にあたる。ここでは既に出ているものを捨てないだけで、
モデルへの要求は何も変えていない。

``reasoning_content`` の欄は、推論を本文と別に返すモデルにも対応するために用意する。
"""

import json
from typing import Any, TextIO

import pydantic


class ThinkingRecord(pydantic.BaseModel):
    """1回の LLM 呼び出しが返した本文。"""

    trial_id: str = pydantic.Field(description="runs.jsonl の trace.trial_id と同じ値。突き合わせの鍵。")
    turn_index: int = pydantic.Field(description="trial 内でのターン番号。trace.turns の同じ番号に対応する。")
    is_final_answer: bool = pydantic.Field(default=False, description="最終回答の呼び出しだったか。")
    finish_reason: str | None = pydantic.Field(default=None, description="サーバーが返した finish_reason。")
    content: str | None = pydantic.Field(default=None, description="本文。ツールを呼ぶターンでは None になる。")
    reasoning_content: str | None = pydantic.Field(
        default=None,
        description="推論を本文と別枠で返すモデル用。",
    )
    tool_calls: list[dict[str, str]] = pydantic.Field(
        default_factory=list,
        description="このターンで呼んだ道具の名前と引数。runs.jsonl 側と重複するが、本文だけを読むときの文脈になる。",
    )
    completion_tokens: int | None = pydantic.Field(default=None, description="このターンの出力トークン数。")


class ThinkingLog:
    """本文を溜めて、1ランごとに書き出す。

    trace と同じく、メモリに持ってから1ランずつ書き出す。掃引が途中で止まっても
    済んだ分は残り、エージェントが同時に走ってもファイルへの書き込みが競合しない。
    """

    def __init__(self) -> None:
        self.records: list[ThinkingRecord] = []

    def add(self, record: ThinkingRecord) -> None:
        self.records.append(record)

    def add_message(
        self,
        message: Any,
        trial_id: str,
        turn_index: int,
        is_final_answer: bool,
        finish_reason: str | None,
        completion_tokens: int | None,
    ) -> None:
        """litellm のメッセージから1件作る。本文も推論もなければ何も残さない。

        ツールを呼ぶだけのターンは content が None で、引数は runs.jsonl 側に
        既にある。それを再掲するだけの行でファイルを埋めても読みにくくなるので、
        書く言葉が一つもないターンは捨てる。突き合わせは turn_index で行うので、
        行が飛んでいても支障はない。
        """
        content = getattr(message, "content", None)
        reasoning = getattr(message, "reasoning_content", None)
        if not content and not reasoning:
            return
        calls = getattr(message, "tool_calls", None) or []
        self.add(
            ThinkingRecord(
                trial_id=trial_id,
                turn_index=turn_index,
                is_final_answer=is_final_answer,
                finish_reason=finish_reason,
                content=content,
                reasoning_content=reasoning,
                tool_calls=[{"name": call.function.name, "arguments": call.function.arguments or ""} for call in calls],
                completion_tokens=completion_tokens,
            )
        )

    def drain_to(self, file: TextIO) -> int:
        """溜まった分を書き出して空にする。書いた行数を返す。"""
        written = 0
        for record in self.records:
            file.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
            written += 1
        file.flush()
        self.records.clear()
        return written
