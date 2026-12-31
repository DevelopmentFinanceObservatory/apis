"""Give every candidate of a part a dataset and a sentence no other candidate shares.

A reader chooses between candidates by their sentences, so every candidate needs a sentence
that no other candidate has. `distinct_sentences` collapses candidates that name one
dataset, and re-renders candidates whose sentences are equal with the facts that tell them
apart in words: the entity's kind for a name ("Georgia (country)"), the value or the
breakdown that differs for a measure ("by sex"). Only readings with no such words take the
dataset id, which is unique once equal ids are collapsed. It always returns a result.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dfo_apis.search.models.response import DefinitePart, ResolveResponse


@dataclass(frozen=True, slots=True)
class Mark:
    """One fact a reading's sentence can be told apart by. `text` is a token's text in the sentence
    (empty when the sentence does not state it), `node` is the node it reads, and `qualifier`
    names it for a reader."""

    text: str
    node: str
    qualifier: str | None = None


@dataclass(frozen=True, slots=True)
class Reading:
    """One candidate of a part, its v2 form in `candidate` (with `dataset` and `sentence`),
    the marks that can tell its sentence apart from another reading's, whether its place
    check did not settle (`ResolvedScope.unsettled`), and the words of `sentence` before its
    source, which a mark the sentence does not state follows."""

    candidate: dict[str, Any]
    marks: tuple[Mark, ...] = field(default=())
    unsettled: bool = False
    heading: str = ""

    @property
    def dataset_id(self) -> str:
        return self.candidate["dataset"]["id"]


@dataclass(frozen=True, slots=True)
class PartReadings:
    """The readings of one part's ambiguous names, run as separate questions.

    `definite` lists the readings that answered, in resolver order. `total` is the number of
    readings the names have, run or not, and `partial` is true when the deadline or a
    failed run left a reading unread.
    """

    definite: tuple[DefinitePart, ...]
    total: int
    partial: bool = False


@dataclass(frozen=True, slots=True)
class Expanded:
    """An engine answer with the readings of its ambiguous parts, keyed by part index."""

    response: ResolveResponse
    readings: Mapping[int, PartReadings] = field(default_factory=dict)


def distinct_sentences(readings: Sequence[Reading]) -> list[dict[str, Any]]:
    """The candidates of `readings`, in order, one per dataset id, no two with one sentence."""
    kept: list[Reading] = []
    seen: set[str] = set()
    for reading in readings:
        if reading.dataset_id not in seen:
            seen.add(reading.dataset_id)
            kept.append(reading)
    sentences = [r.candidate.get("sentence") for r in kept]
    for group in _equal(sentences):
        telling = _telling([kept[i].marks for i in group])
        for count in range(1, max(map(len, telling)) + 1):
            for alike in _equal([sentences[i] for i in group]):
                for j in alike:
                    sentences[group[j]] = _qualified(kept[group[j]], telling[j][:count])
    for group in _equal(sentences):
        for i in group:
            sentences[i] = _bracketed(sentences[i] or "", [kept[i].dataset_id])
    out = []
    for reading, sentence in zip(kept, sentences, strict=True):
        candidate = dict(reading.candidate)
        if sentence is not None:
            candidate["sentence"] = sentence
        out.append(candidate)
    return out


def _equal(sentences: Sequence[str | None]) -> list[list[int]]:
    """The positions of every sentence two or more readings share."""
    positions: dict[str, list[int]] = defaultdict(list)
    for i, sentence in enumerate(sentences):
        if sentence is not None:
            positions[sentence].append(i)
    return [group for group in positions.values() if len(group) > 1]


def _telling(marks: Sequence[Sequence[Mark]]) -> list[list[Mark]]:
    """Of each reading's `marks`, those whose words and node some other reading lacks."""
    nodes = set.intersection(*({m.node for m in own} for own in marks))
    words = set.intersection(*({m.qualifier for m in own} for own in marks))
    return [
        [m for m in own if m.qualifier and m.node not in nodes and m.qualifier not in words]
        for own in marks
    ]


def _qualified(reading: Reading, marks: Sequence[Mark]) -> str:
    """The sentence of `reading` with `marks` named in it: each after its words where the
    sentence states them as whole words, else at the end of its heading."""
    sentence: str = reading.candidate["sentence"]
    stated: dict[str, list[str]] = defaultdict(list)
    for mark in marks:
        text = mark.text if mark.text and _whole_word(mark.text).search(sentence) else ""
        stated[text].append(mark.qualifier or "")
    if unstated := stated.pop("", None):
        end = len(reading.heading) if sentence.startswith(reading.heading) else 0
        end = end or len(sentence)
        sentence = f"{_bracketed(sentence[:end], unstated)}{sentence[end:]}"
    for text, words in stated.items():
        if word := _whole_word(text).search(sentence):
            sentence = f"{_bracketed(sentence[: word.end()], words)}{sentence[word.end() :]}"
    return sentence


def _whole_word(text: str) -> re.Pattern[str]:
    """`text` where no letter or digit adjoins it on either side."""
    return re.compile(rf"(?<!\w){re.escape(text)}(?!\w)")


def _bracketed(sentence: str, words: Sequence[str]) -> str:
    """`sentence` with `words` in brackets before its closing full stop."""
    stop = "." if sentence.endswith(".") else ""
    return f"{sentence.removesuffix('.')} ({', '.join(words)}){stop}"
