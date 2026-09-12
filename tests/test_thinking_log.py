"""思考ログの単体テスト。

サーバーには触れない。litellm のメッセージの形だけを真似た偽物を渡す。
"""

import io
import json
from typing import Any

from shachi.env.infoboard.thinking import ThinkingLog, ThinkingRecord


class _Function:
    def __init__(self, name: str, arguments: str | None) -> None:
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name: str, arguments: str | None) -> None:
        self.function = _Function(name, arguments)


class _Message:
    """litellm が返すメッセージのうち、ここで読む属性だけを持つ。"""

    def __init__(
        self,
        content: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: list[_Call] | None = None,
    ) -> None:
        self.content = content
        self.reasoning_content = reasoning_content
        self.tool_calls = tool_calls


def _add(log: ThinkingLog, message: Any, turn_index: int = 0, is_final_answer: bool = False) -> None:
    log.add_message(
        message,
        trial_id="C-s1-r1-a000",
        turn_index=turn_index,
        is_final_answer=is_final_answer,
        finish_reason="stop",
        completion_tokens=6,
    )


def test_a_turn_with_no_words_is_not_recorded() -> None:
    """ツールを呼ぶだけのターンは content が None。引数は runs.jsonl 側にある。"""
    log = ThinkingLog()
    _add(log, _Message(content=None, tool_calls=[_Call("compare_on", '{"attribute": "price"}')]))
    assert log.records == []


def test_empty_content_is_not_recorded() -> None:
    log = ThinkingLog()
    _add(log, _Message(content=""))
    assert log.records == []


def test_content_is_recorded_with_its_join_keys() -> None:
    log = ThinkingLog()
    _add(log, _Message(content="Product D"), turn_index=2, is_final_answer=True)
    assert len(log.records) == 1
    record = log.records[0]
    assert record.trial_id == "C-s1-r1-a000"
    assert record.turn_index == 2
    assert record.is_final_answer is True
    assert record.content == "Product D"
    assert record.completion_tokens == 6


def test_reasoning_content_alone_is_enough_to_record() -> None:
    """別枠で推論を返すモデルの内容も記録できること。"""
    log = ThinkingLog()
    _add(log, _Message(content=None, reasoning_content="let me check price first"))
    assert len(log.records) == 1
    assert log.records[0].reasoning_content == "let me check price first"
    assert log.records[0].content is None


def test_tool_calls_are_kept_as_context_when_there_is_also_content() -> None:
    log = ThinkingLog()
    _add(log, _Message(content="checking price", tool_calls=[_Call("compare_on", '{"attribute": "price"}')]))
    assert log.records[0].tool_calls == [{"name": "compare_on", "arguments": '{"attribute": "price"}'}]


def test_missing_arguments_become_an_empty_string() -> None:
    log = ThinkingLog()
    _add(log, _Message(content="hm", tool_calls=[_Call("get_adoption_share", None)]))
    assert log.records[0].tool_calls == [{"name": "get_adoption_share", "arguments": ""}]


def test_a_message_without_the_optional_attributes_does_not_crash() -> None:
    """litellm のバージョンによっては reasoning_content が生えていない。"""

    class _Bare:
        content = "Product B"

    log = ThinkingLog()
    _add(log, _Bare())
    assert log.records[0].content == "Product B"
    assert log.records[0].reasoning_content is None


def test_drain_writes_one_json_line_per_record_and_empties_the_log() -> None:
    log = ThinkingLog()
    _add(log, _Message(content="Product D"), turn_index=1)
    _add(log, _Message(content="Product B"), turn_index=2)
    buffer = io.StringIO()

    assert log.drain_to(buffer) == 2
    assert log.records == []

    lines = buffer.getvalue().strip().split("\n")
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["trial_id"] == "C-s1-r1-a000"
    assert first["content"] == "Product D"

    # 2度目の drain は何も書かない。1ランごとに呼ばれるので、前のランを重複させない。
    assert log.drain_to(buffer) == 0
    assert len(buffer.getvalue().strip().split("\n")) == 2


def test_japanese_is_not_escaped() -> None:
    log = ThinkingLog()
    log.add(ThinkingRecord(trial_id="t", turn_index=0, content="価格を先に見る"))
    buffer = io.StringIO()
    log.drain_to(buffer)
    assert "価格を先に見る" in buffer.getvalue()
