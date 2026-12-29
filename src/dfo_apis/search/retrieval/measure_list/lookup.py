"""Look a phrase up in a measure list by meaning.

A measure's score is the mean of two likenesses to the phrase: that of its nearest name, and
that of its nearest everyday phrase. No language model runs."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from dfo_apis.search.retrieval.measure_list.catalogue import (
    LARGEST_VALUE,
    MODEL_DIRECTORY,
    Catalogue,
    Kind,
    MeasureListError,
    open_catalogue,
    spoken_name,
    to_whole_numbers,
)
from dfo_apis.search.retrieval.measure_list.encoder import Encoder, SentenceEncoder
from dfo_apis.search.retrieval.measure_list.match import MeasureLookup, MeasureMatch
from dfo_apis.search.retrieval.measure_list.qualifiers import is_of_other_ages, qualifiers_of
from dfo_apis.search.retrieval.measure_list.spelling import correct_spelling
from dfo_apis.search.retrieval.measure_list.variables import dcids_of, is_aid
from dfo_apis.search.retrieval.measure_list.words import (
    WORD_LISTS,
    groups_asked,
    groups_in,
    subject_words,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX

_SURROGATE: Final = re.compile("[\ud800-\udfff]")

_CLOSE_ENOUGH: Final = 0.80
"""The score below which a measure is neither an answer nor a choice."""
_CLEAR_LEAD: Final = 0.04
"""How far the best measure leads the next when it is the only answer."""
_ALIKE: Final = 0.70
"""How alike two names are when both are readings of one thing."""
_NEAR_COPY: Final = 0.93
"""How alike two names are when they are one measure published twice."""
_OTHER_GROUP: Final = 0.75
"""How alike the names of one measure for two opposite groups are."""
_NOT_ABOUT_AID: Final = -0.02
"""A phrase is not about aid when "aid for" moves the aid measures away from it by this."""

_MOST_CANDIDATES: Final = 80
_MOST_NAMES: Final = 200
_MOST_FINDS: Final = 12
_MOST_MATCHES: Final = 3
_SAME_MODEL: Final = 0.9
"""How alike two vectors of one text are when one model made both, at different precisions."""


@dataclass(frozen=True, slots=True)
class _Find:
    measure: int
    score: float


def load_measure_list(
    directory: Path, *, open_encoder: Callable[[Path], Encoder] = SentenceEncoder
) -> MeasureLookup:
    """Open the measure list in `directory`. The lookup may be called from several threads.

    Args:
        directory: A directory that `build.write_measure_list` wrote.
        open_encoder: Opens the sentence model from the list's model directory.

    Raises:
        MeasureListError: A file is missing, or the files do not belong together.
    """
    catalogue = open_catalogue(directory)
    encoder = open_encoder(directory / MODEL_DIRECTORY)
    lookup = _Lookup(catalogue, encoder)
    if not lookup.has_vectors_of_its_model():
        raise MeasureListError(f"{directory}: the vectors were made with another model")
    return lookup


class _Lookup:
    """The `MeasureLookup` over an open list. A measure is its position in the list."""

    def __init__(self, catalogue: Catalogue, encoder: Encoder) -> None:
        self._catalogue = catalogue
        self._encoder = encoder
        self._aid = np.array([is_aid(measure) for measure in catalogue.measures])
        # The rules below read the same few hundred measures again and again.
        self._subject = lru_cache(maxsize=4096)(lambda measure: subject_words(self._name(measure)))
        self._groups = lru_cache(maxsize=4096)(lambda measure: groups_in(self._name(measure)))

    def has_vectors_of_its_model(self) -> bool:
        """Whether the encoder puts the first measure's name where the list has it."""
        name = spoken_name(self._catalogue.measures[0], self._name(0))
        vector = to_whole_numbers(self._encoder.vector(name))
        return self._catalogue.names.likeness(vector, rows=1)[0] >= _SAME_MODEL

    def __call__(self, phrase: str, *, places: Collection[str]) -> tuple[MeasureMatch, ...]:
        """The measures `phrase` means, best first (`MeasureLookup`)."""
        # The tokenizer refuses half of a surrogate pair, and a phrase with no letters names
        # nothing.
        if _SURROGATE.search(phrase) or not any(character.isalpha() for character in phrase):
            return ()
        phrase = correct_spelling(
            phrase,
            vocabulary=self._catalogue.vocabulary,
            names=self._catalogue.name_words,
            is_word=self._encoder.knows,
        )
        finds = self._look_up(phrase, places=frozenset(places))
        return tuple(self._match(phrase, find) for find in finds)

    def _look_up(self, phrase: str, *, places: frozenset[str]) -> list[_Find]:
        """The clear answer to `phrase`, the choices between readings of it, or nothing."""
        vector = to_whole_numbers(self._encoder.vector(phrase))
        by_name = self._catalogue.names.best_by_measure(vector, measures=self._count)
        finds = [
            find
            for find in self._finds(phrase, vector, by_name, places=places)
            if find.score >= _CLOSE_ENOUGH
        ]
        if not finds:
            return []
        chosen = self._chosen(phrase, finds)
        if (
            chosen
            and all(self._kind(find) == "flow" for find in chosen)
            and self._is_not_about_aid(vector, by_name)
        ):
            facts = [f for f in finds if self._kind(f) == "fact"]
            chosen = [*chosen[: _MOST_MATCHES - 1], facts[0]] if facts else chosen
        return chosen

    def _finds(
        self,
        phrase: str,
        vector: NDArray[np.int8],
        by_name: NDArray[np.float32],
        *,
        places: frozenset[str],
    ) -> list[_Find]:
        """The measures nearest `phrase`, best first, and one of any that are the same. Empty
        when a measure of a country outside `places` is nearer than all of them."""
        by_phrase = self._catalogue.phrases.best_by_measure(vector, measures=self._count)
        scores = 0.5 * by_name + 0.5 * by_phrase
        asked = groups_asked(phrase)
        elsewhere = 0.0
        candidates: dict[int, None] = {}
        for nearest in np.argsort(-scores, kind="stable")[:_MOST_CANDIDATES].tolist():
            named = self._catalogue.measures[nearest].places
            if places and named and not named & places:
                elsewhere = max(elsewhere, float(scores[nearest]))
                continue
            measure = self._without_unasked_groups(nearest, asked)
            if not (
                self._is_one_of_two_groups(measure, asked)
                or is_of_other_ages(phrase, name=self._name(measure))
            ):
                candidates[measure] = None
        finds: list[_Find] = []
        for measure in candidates:
            score = float(scores[measure])
            if all(self._is_another_measure(measure, find.measure) for find in finds):
                finds.append(_Find(measure, score))
            if len(finds) == _MOST_FINDS:
                break
        finds.sort(key=lambda find: -find.score)
        if finds and elsewhere >= finds[0].score + _CLEAR_LEAD:
            return []
        return finds

    def _without_unasked_groups(self, measure: int, asked: frozenset[str]) -> int:
        """The same measure for everybody, when `measure` is of a group not `asked` for and the
        list has it. Otherwise `measure`."""
        if self._groups(measure) <= asked:
            return measure
        nearest = np.argsort(-self._likeness_to(measure), kind="stable")[:_MOST_CANDIDATES]
        for other in nearest.tolist():
            if self._subject(other) == self._subject(measure) and self._groups(other) <= asked:
                return other
        return measure

    def _is_one_of_two_groups(self, measure: int, asked: frozenset[str]) -> bool:
        """Whether `measure` is of a group not `asked` for, and the list has it for the
        opposite group too. A measure with no such twin, such as anaemia in women, stands."""
        unasked = self._groups(measure) - asked
        if not unasked:
            return False
        opposite = {WORD_LISTS.opposite_groups[group] for group in unasked}
        alike = np.flatnonzero(self._likeness_to(measure) >= _OTHER_GROUP)
        return any(
            self._groups(other) & opposite and not self._groups(other) & unasked
            for other in alike.tolist()
        )

    def _is_another_measure(self, measure: int, other: int) -> bool:
        return self._likeness(measure, other) < _NEAR_COPY and self._subject(
            measure
        ) != self._subject(other)

    def _chosen(self, phrase: str, finds: list[_Find]) -> list[_Find]:
        """The clear answer, or up to three readings of one thing. Empty when the nearest
        measures are of different things."""
        best = finds[0]
        if len(finds) == 1 or best.score - finds[1].score >= _CLEAR_LEAD:
            return [best]
        choices = finds[:_MOST_MATCHES]
        alike = [f for f in choices if self._likeness(f.measure, best.measure) >= _ALIKE]
        if len(alike) == 1:
            return []
        # A measure of a group the phrase does not name comes last.
        asked = groups_asked(phrase)
        return sorted(alike, key=lambda find: not self._groups(find.measure) <= asked)

    def _is_not_about_aid(self, vector: NDArray[np.int8], by_name: NDArray[np.float32]) -> bool:
        """Whether the phrase names a subject alone. "aid for" in front of the names of the
        nearest aid measures then takes them further from it."""
        nearest = np.argsort(-by_name, kind="stable")[:_MOST_NAMES]
        aid = nearest[self._aid[nearest]][:3]
        if not len(aid):
            return True
        bare = self._catalogue.aid_names.best_by_measure(vector, measures=self._count)
        return float(np.mean(by_name[aid] - bare[aid])) < _NOT_ABOUT_AID

    def _match(self, phrase: str, find: _Find) -> MeasureMatch:
        measure = self._catalogue.measures[find.measure]
        dcids = dcids_of(self._catalogue, find.measure)
        return MeasureMatch(
            name=measure.name,
            qualifiers=qualifiers_of(phrase, name=measure.name, kind=measure.kind),
            dcids=dcids,
            pool="un_system" if dcids[0].startswith(UN_ID_PREFIX) else "ours",
            score=find.score,
        )

    @property
    def _count(self) -> int:
        return len(self._catalogue.measures)

    def _name(self, measure: int) -> str:
        return self._catalogue.measures[measure].name

    def _kind(self, find: _Find) -> Kind:
        return self._catalogue.measures[find.measure].kind

    def _likeness_to(self, measure: int) -> NDArray[np.float32]:
        """How like the name of `measure` every measure's name is."""
        names = self._catalogue.names
        return names.likeness(names.rows[measure], rows=self._count)

    def _likeness(self, measure: int, other: int) -> float:
        rows = self._catalogue.names.rows
        product = rows[measure].astype(np.int32) @ rows[other].astype(np.int32)
        return float(product) / LARGEST_VALUE**2
