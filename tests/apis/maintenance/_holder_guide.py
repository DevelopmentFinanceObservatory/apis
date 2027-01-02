from __future__ import annotations

import re
from pathlib import Path

_README = Path(__file__).parents[3] / "deploy" / "README.md"
_SECTION = re.compile(r"^#### Find a holder from its digest$.*?^```sql$(.*?)^```$", re.M | re.S)


def holder_queries(*, digest: str, slot: int = 1) -> dict[str, str]:
    section = _SECTION.search(_README.read_text())
    assert section is not None
    queries = [text.strip() for text in section[1].split(";\n") if text.strip()]
    return {
        re.findall(r"\bFROM (\w+\.\w+)", query)[0]: re.sub(r"\bN\b", str(slot), query).replace(
            "DIGEST", digest
        )
        for query in queries
    }
