from __future__ import annotations

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput

NO_RATING: tuple[StatedWordsOutput, None] = (StatedWordsOutput(words=[]), None)


class NoCallLLM:
    async def generate_structured(self, *, prompt, system, schema):
        raise AssertionError(f"unexpected schema {schema.__name__!r}")
