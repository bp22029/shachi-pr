"""thinking.jsonl から3種類の言及率を探索的に集計する。

「情報不足の自覚」「ペルソナへの言及」「多数派への言及」を、条件 × ラウンドで
数える。これは語彙ベースの操作化であり、意味分類器ではない。語彙をこのファイル
冒頭の定数に集約し、基準を変更した場合も保存済みログから再計算できるようにする。

**語彙の作り方**:

* ペルソナの語は ``population.Person.persona`` が実際に生成する文字列から取った。
  性格特性の言い回しは ``population._FACTOR_WORDS`` そのものである。
* 情報不足と多数派の語は、各概念を表す代表的な言い回しを列挙した。
* **道具名を先に除去する。** ``get_adoption_share`` は "adoption" を、
  ``get_neighbour_choice`` は "neighbour" を含むので、除去しないと道具を呼んだ
  という事実だけで「多数派への言及」と判定される。

**厳密版と緩い版を両方出す。** ペルソナの語（careful, practical, warm など）は
ごく普通の英単語でもあり、"careful analysis" のような用法を拾ってしまう。緩い版は
語が出れば数え、厳密版は一人称の文脈（I am / my / as a …）を伴う場合だけ数える。
語彙だけでは曖昧なので、片方だけに依存しない。
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

#: 本文から先に取り除く語。道具名そのものは言及ではない。
TOOL_NAMES: tuple[str, ...] = (
    "get_adoption_share",
    "get_neighbour_choice",
    "view_product",
    "compare_on",
    "adoption share",
    "neighbour choice",
    "neighbor choice",
)

#: 情報不足の自覚。「決めるに足る情報がない」と述べていること。
INSUFFICIENT_PATTERNS: tuple[str, ...] = (
    r"no information",
    r"without (?:any )?information",
    r"(?:very )?(?:little|limited|insufficient) information",
    r"not enough information",
    r"do(?:n't| not) know",
    r"blind(?:ly)?",
    r"(?:a|pure|random|complete|total)\s+guess",
    r"guess(?:ing|work)",
    r"without seeing",
    r"have ?n[o']t seen",
    r"only (?:one|1|a single) lookup",
    r"single lookup",
    r"cannot (?:tell|know|compare)",
)

#: 多数派への言及。「他の多くがどうしたか」に触れていること。
MAJORITY_PATTERNS: tuple[str, ...] = (
    r"majority",
    r"most (?:people|others|agents|neighbou?rs|of them)",
    r"popular",
    r"social proof",
    r"everyone else",
    r"others? (?:chose|have chosen|are choosing|picked)",
    r"bandwagon",
    r"herd",
    r"the leader",
    r"most adopted",
    r"widely adopted",
)

#: ペルソナの語。population._FACTOR_WORDS と persona() の文面から取った。
PERSONA_WORDS: tuple[str, ...] = (
    "reserved",
    "quiet",
    "outgoing",
    "talkative",
    "blunt",
    "skeptical",
    "sceptical",
    "warm",
    "trusting",
    "casual",
    "spontaneous",
    "organised",
    "organized",
    "careful",
    "calm",
    "anxious",
    "worried",
    "practical",
    "conventional",
    "curious",
    "imaginative",
    "persona",
    "temperament",
    "personality",
)

#: 厳密版で要求する一人称の文脈。ペルソナの語がこれと同じ文にあるときだけ数える。
FIRST_PERSON = re.compile(r"\b(?:i am|i'm|as a|my |being |i tend|i prefer|i would|for me)\b", re.IGNORECASE)

#: ペルソナの語のうち、一人称を伴わなくても自己言及とみなすもの。
PERSONA_ALWAYS = ("persona", "temperament", "personality")

_AGE = re.compile(r"\b\d{2}[- ]year[- ]old\b", re.IGNORECASE)

#: 「判断に使った」版で相手に取る語。性格語と同じ文に製品名があれば、単なる
#: 復唱ではなく選択に結びつけているとみなす。
_PRODUCT = re.compile(r"product [a-e]", re.IGNORECASE)


def strip_tool_names(text: str) -> str:
    """道具名を取り除く。呼んだ事実を言及と取り違えないため。"""
    lowered = text.lower()
    for name in TOOL_NAMES:
        lowered = lowered.replace(name, " ")
    return lowered


def _any(patterns: Iterable[str], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def mentions_insufficient(text: str) -> bool:
    """情報不足の自覚があるか。"""
    return _any(INSUFFICIENT_PATTERNS, text)


def mentions_majority(text: str) -> bool:
    """多数派への言及があるか。"""
    return _any(MAJORITY_PATTERNS, text)


def mentions_persona(text: str, strict: bool) -> bool:
    """ペルソナへの言及があるか。

    ``strict`` のとき、性格特性の語は一人称の文脈を伴う文に現れた場合だけ数える。
    "careful analysis" のような一般的な用法を落とすため。``persona`` /
    ``temperament`` / ``personality`` と年齢の表現は、一人称がなくても数える。
    """
    if any(word in text for word in PERSONA_ALWAYS) or _AGE.search(text):
        return True
    words = [w for w in PERSONA_WORDS if w not in PERSONA_ALWAYS]
    if not strict:
        return any(re.search(rf"\b{w}\b", text) for w in words)
    for sentence in re.split(r"[.!?\n]", text):
        if FIRST_PERSON.search(sentence) and any(re.search(rf"\b{w}\b", sentence) for w in words):
            return True
    return False


def mentions_persona_linked(text: str) -> bool:
    """ペルソナを**判断に結びつけて**いるか。

    性格特性の語と製品名が同じ文に現れた場合だけ数える。推論冒頭での単なる
    ペルソナの復唱と、判断に結びつけた言及を区別するための操作化である。
    """
    words = [w for w in PERSONA_WORDS if w not in PERSONA_ALWAYS]
    for sentence in re.split(r"[.!?\n]", text):
        if _PRODUCT.search(sentence) and any(re.search(rf"\b{w}\b", sentence) for w in words):
            return True
    return False


@dataclass(frozen=True)
class ThinkingRate:
    """1つの（条件, ラウンド）についての出現率。"""

    condition: str
    round_number: int
    num_agent_rounds: int
    num_with_text: int
    insufficient: float
    majority: float
    persona_strict: float
    persona_loose: float
    persona_linked: float


@dataclass
class _Bucket:
    total: int = 0
    with_text: int = 0
    insufficient: int = 0
    majority: int = 0
    persona_strict: int = 0
    persona_loose: int = 0
    persona_linked: int = 0
    examples: dict[str, list[str]] = field(default_factory=dict)


_TRIAL = re.compile(r"^(?P<condition>.+)-s(?P<seed>\d+)-r(?P<round>\d+)-a(?P<agent>\d+)$")


def parse_trial_id(trial_id: str) -> tuple[str, int, int, int] | None:
    """``B_prime-s3-r2-a003`` を（条件, シード, ラウンド, エージェント）に分ける。"""
    match = _TRIAL.match(trial_id)
    if match is None:
        return None
    return (
        match.group("condition"),
        int(match.group("seed")),
        int(match.group("round")),
        int(match.group("agent")),
    )


def load_thinking(paths: Sequence[Path]) -> dict[str, str]:
    """trial_id -> そのエージェントラウンドの全本文を連結したもの。

    ``reasoning_content`` と ``content`` の両方を使う。打ち切られた応答では
    推論が ``content`` に入ることがあるため、片方だけを見ると取りこぼす。
    """
    joined: dict[str, list[str]] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = " ".join(part for part in (record.get("reasoning_content"), record.get("content")) if part)
                if text:
                    joined.setdefault(record["trial_id"], []).append(text)
    return {trial_id: strip_tool_names(" ".join(parts)) for trial_id, parts in joined.items()}


def summarize_thinking(trial_ids: Iterable[str], texts: dict[str, str]) -> list[ThinkingRate]:
    """エージェントラウンド単位で数え、（条件, ラウンド）ごとの率にする。

    分母は ``trial_ids``（runs.jsonl 側の全エージェントラウンド）である。
    thinking.jsonl は本文のないターンを落とすので、そちらを分母にすると
    「何も書かなかった」が消えてしまう。
    """
    buckets: dict[tuple[str, int], _Bucket] = {}
    for trial_id in trial_ids:
        parsed = parse_trial_id(trial_id)
        if parsed is None:
            continue
        condition, _seed, round_number, _agent = parsed
        bucket = buckets.setdefault((condition, round_number), _Bucket())
        bucket.total += 1
        text = texts.get(trial_id)
        if not text:
            continue
        bucket.with_text += 1
        if mentions_insufficient(text):
            bucket.insufficient += 1
        if mentions_majority(text):
            bucket.majority += 1
        if mentions_persona(text, strict=True):
            bucket.persona_strict += 1
        if mentions_persona(text, strict=False):
            bucket.persona_loose += 1
        if mentions_persona_linked(text):
            bucket.persona_linked += 1

    result = []
    for (condition, round_number), bucket in sorted(buckets.items()):
        n = bucket.total or 1
        result.append(
            ThinkingRate(
                condition=condition,
                round_number=round_number,
                num_agent_rounds=bucket.total,
                num_with_text=bucket.with_text,
                insufficient=bucket.insufficient / n,
                majority=bucket.majority / n,
                persona_strict=bucket.persona_strict / n,
                persona_loose=bucket.persona_loose / n,
                persona_linked=bucket.persona_linked / n,
            )
        )
    return result
