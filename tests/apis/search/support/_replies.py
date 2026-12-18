"""The stated-words read's answer for LLM doubles that script only the bind call, and a
double for tests that stop before bind."""

from __future__ import annotations

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput

# A stated-words read that rates no word, with no usage: what a double returns for
# `StatedWordsOutput` when its test reads every word as stated.
NO_RATING: tuple[StatedWordsOutput, None] = (StatedWordsOutput(words=[]), None)


class NoCallLLM:
    """A double for tests that run the stages before bind, which call no model: it fails
    any call."""

    async def generate_structured(self, *, prompt, system, schema):
        raise AssertionError(f"unexpected schema {schema.__name__!r}")
