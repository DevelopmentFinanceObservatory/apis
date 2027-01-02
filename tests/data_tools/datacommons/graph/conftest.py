from __future__ import annotations

from pathlib import Path

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def read_fixture_text(name: str) -> str:
    """Line endings are not normalised."""
    return (FIXTURES_DIR / name).read_bytes().decode("utf-8")
