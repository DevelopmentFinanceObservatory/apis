"""The word lists people wrote for the lookup (`words.json`), and the reading of a text by them."""

from __future__ import annotations

import re
from collections.abc import Mapping
from importlib import resources
from typing import Final

from pydantic import BaseModel, ConfigDict

_WORD = re.compile(r"[^\W_]+(?:'t)?")


def words_of(text: str) -> list[str]:
    """The words and numbers of `text`, in lower case."""
    return _WORD.findall(text.lower())


class WordLists(BaseModel):
    """The contents of `words.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    aid_properties: frozenset[str]
    """The properties whose values are measures of aid or debt."""
    groups: Mapping[str, frozenset[str]]
    """The words that name each group of people."""
    opposite_groups: Mapping[str, str]
    life_stages: Mapping[str, frozenset[str]]
    """The words that name each stage of life."""
    balances: Mapping[str, frozenset[str]]
    """The words that say whether an amount is before or after what is taken off."""
    money_forms: Mapping[str, frozenset[str]]
    """The words that say which part of a money flow is meant, such as its loans."""
    number_words: dict[str, int]
    """The numbers people write as words, and decades by their first year. "One" is left out,
    because it is more often a pronoun."""
    number_scales: dict[str, int]
    """The numbers written as words that count the people or things a rate is for."""
    each_person_words: frozenset[str]
    """The words that can follow "per" when a figure is for each person."""
    share_words: frozenset[str]
    """The words that can come before "of" in a share of something."""
    short_forms: dict[str, str]
    """The initials that stand for a longer name."""
    whole_population_words: frozenset[str]
    """Words that can be in a measure's name without narrowing it."""

    def words(self) -> frozenset[str]:
        """Every word of every list."""
        by_meaning = (self.groups, self.life_stages, self.balances, self.money_forms)
        return frozenset().union(
            *(words for meanings in by_meaning for words in meanings.values()),
            self.number_words,
            self.number_scales,
            self.each_person_words,
            self.share_words,
            self.whole_population_words,
            *(words_of(f"{name} {initials}") for name, initials in self.short_forms.items()),
        )


def _load() -> WordLists:
    text = (resources.files(__package__) / "words.json").read_text(encoding="utf-8")
    return WordLists.model_validate_json(text)


WORD_LISTS: Final = _load()
LISTED_WORDS: Final = WORD_LISTS.words()
_GROUP_OF: Final = {word: group for group, words in WORD_LISTS.groups.items() for word in words}


def groups_in(text: str) -> frozenset[str]:
    """Every group of people `text` mentions."""
    return frozenset(_GROUP_OF[word] for word in words_of(text) if word in _GROUP_OF)


def groups_asked(phrase: str) -> frozenset[str]:
    """The groups `phrase` asks for. Naming both sexes asks for everybody."""
    groups = groups_in(phrase)
    both = {"female", "male"}
    return groups - both if both <= groups else groups


def subject_words(name: str) -> frozenset[str]:
    """The words of a measure's name without its groups, ages and words for everybody."""
    return frozenset(
        word
        for word in words_of(name)
        if word not in _GROUP_OF
        and word not in WORD_LISTS.whole_population_words
        and not word.isdigit()
    )
