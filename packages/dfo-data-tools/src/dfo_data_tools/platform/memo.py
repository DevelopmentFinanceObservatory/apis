"""Production switch for the shared Search memo."""

import unicodedata
from collections.abc import Callable
from contextvars import ContextVar
from datetime import date

from pydantic_settings import BaseSettings, SettingsConfigDict

# Shared membership readers can depend on the precise day even if no date
# appears in the question. The calling resolve records that dependency.
membership_day: ContextVar[Callable[[], date] | None] = ContextVar("membership_day", default=None)

# Absolute monotonic limit shared by the publishing task, child writes and DB workers.
memo_deadline: ContextVar[float] = ContextVar("memo_deadline", default=float("inf"))


class _Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")
    v2_answer_memo: bool = False


def memo_enabled() -> bool:
    return _Settings().v2_answer_memo


def normalise_query(query: str) -> str:
    """NFKC-normalise, strip, and collapse whitespace while preserving case.

    Layer 1 preserves case because extraction can depend on it. Layer 2 can
    still share results when case variants produce the same extraction.
    """
    return " ".join(unicodedata.normalize("NFKC", query).split())
