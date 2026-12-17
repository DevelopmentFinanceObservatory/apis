"""The pin migration and the cited frames backfill keep a v1 pair by staging it in the working
bucket, storing it unkept with its map row (`keeping.store_in_place`) and keeping it
(`keeping.keep`), so every pending keep is a live `hold` the `recover` task finishes or ends.
No source names the in-place claim that path replaced: a row only a rerun could finish."""

from __future__ import annotations

import re
from pathlib import Path

import dfo_apis

_REMOVED = (
    "KeptInPlace",
    "claim_in_place",
    "keep_in_place",
    "end_claim",
    "release_claims",
    "_hold_ids",
    "VersionStoredOtherwise",
    "_CLAIMED",
    "claim_unkept",
    "is_claimed",
    "claimed_pairs",
    "release_holds",
    "_end_vanished_claims",
    "claims_ended",
    "_keep_in_place",
)


def test_no_source_names_the_in_place_claim():
    pattern = re.compile(rf"\b({'|'.join(map(re.escape, _REMOVED))})\b")
    root = Path(dfo_apis.__file__).parent
    found = [
        f"{path.relative_to(root)}:{number}: {match.group(1)}"
        for path in sorted(root.rglob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if (match := pattern.search(line))
    ]

    assert found == []
