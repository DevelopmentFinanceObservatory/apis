"""Give every candidate of a part a dataset and a sentence no other candidate shares.

A reader chooses between candidates by their sentences, so every candidate needs a sentence
that no other candidate has. `distinct_sentences` collapses candidates that name one
dataset, and re-renders candidates whose sentences are equal with the token that tells them
apart qualified. The qualifier is the entity's kind for a name ("Georgia (country)") and
the label of the differing value for a measure. Where that leaves two equal
sentences, it appends the differing node's id, and last the dataset id, which is unique
once equal ids are collapsed. It always returns a result.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dfo_apis.search.models.doors.response import DefinitePart, ResolveResponse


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
    the marks that can tell its sentence apart from another reading's, and whether its place
    check did not settle (`ResolvedScope.unsettled`)."""

    candidate: dict[str, Any]
    marks: tuple[Mark, ...] = field(default=())
    unsettled: bool = False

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
        shared = set.intersection(*({m.node for m in kept[i].marks} for i in group))
        for i in group:
            differing = [m for m in kept[i].marks if m.node not in shared]
            sentences[i] = _qualified(sentences[i], differing)
        for later in _equal([sentences[i] for i in group]):
            for j in later:
                i = group[j]
                differing = [m for m in kept[i].marks if m.node not in shared]
                if differing:
                    sentences[i] = _appended(sentences[i], differing[0].node)
    for group in _equal(sentences):
        for i in group:
            sentences[i] = _appended(sentences[i], kept[i].dataset_id)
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


def _qualified(sentence: str | None, differing: Sequence[Mark]) -> str | None:
    """`sentence` with the first differing mark that has a qualifier named in it: after the
    mark's words where the sentence states them as whole words, else before its full stop."""
    if sentence is None:
        return None
    for mark in differing:
        if not mark.qualifier:
            continue
        if mark.text and (word := _whole_word(mark.text).search(sentence)):
            end = word.end()
            return f"{sentence[:end]} ({mark.qualifier}){sentence[end:]}"
        return _appended(sentence, mark.qualifier)
    return sentence


def _whole_word(text: str) -> re.Pattern[str]:
    """`text` where no letter or digit adjoins it on either side."""
    return re.compile(rf"(?<!\w){re.escape(text)}(?!\w)")


def _appended(sentence: str | None, words: str) -> str | None:
    """`sentence` with `words` in brackets before its closing full stop."""
    if sentence is None:
        return None
    body = sentence.removesuffix(".")
    stop = "." if sentence.endswith(".") else ""
    return f"{body} ({words}){stop}"
