"""Production switch for the shared Search memo."""

import unicodedata

from pydantic_settings import BaseSettings, SettingsConfigDict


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
