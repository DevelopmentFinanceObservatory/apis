"""Note which corrections changed the reading of one search's question, for its log line.

A caller binds a set with `tallying_corrections`. Each correction that changes a reading, or what
the answer says of it, adds its name (`note_corrected`): a step of `corrections.CORRECTIONS`, or
one made outside that table with the question's places or sources at hand. A name says nothing of
the question, so a log line can list it. Every task and thread the caller's context was copied to
adds to the same set. A block bound inside another adds to its set alone, so
`parser_read.read_query` keeps what it corrected of a reading that is thrown away out of the
search's set.
"""

from __future__ import annotations

import contextvars
from collections.abc import Generator
from contextlib import contextmanager

_made: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar("corrections", default=None)


@contextmanager
def tallying_corrections() -> Generator[set[str]]:
    """Bind a fresh set for the block and every task and thread its context reaches."""
    made = set[str]()
    token = _made.set(made)
    try:
        yield made
    finally:
        _made.reset(token)


def note_corrected(name: str) -> None:
    """Add the correction `name` to the bound set, if one is bound."""
    made = _made.get()
    if made is not None:
        made.add(name)
