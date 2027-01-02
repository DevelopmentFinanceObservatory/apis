"""Which corrections changed the reading of a search's question, for its log line. A name says
nothing of the question, so it is safe to log. A nested block adds to its set alone, so a thrown
away reading's corrections stay out of the search's.
"""

from __future__ import annotations

import contextvars
from collections.abc import Generator
from contextlib import contextmanager

_made: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar("corrections", default=None)


@contextmanager
def tallying_corrections() -> Generator[set[str]]:
    made = set[str]()
    token = _made.set(made)
    try:
        yield made
    finally:
        _made.reset(token)


def note_corrected(name: str) -> None:
    made = _made.get()
    if made is not None:
        made.add(name)
