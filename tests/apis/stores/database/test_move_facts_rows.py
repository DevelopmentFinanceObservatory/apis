"""Test the refusals of `snapshot.move_facts_rows`."""

from __future__ import annotations

from typing import Any, cast

import pytest

from dfo_apis.stores.dataset_records import snapshot


def test_a_move_facts_read_refuses_a_stamp_that_names_no_rows() -> None:
    """A move facts read names a stamp, `EVERY_FACTS_ROW` or `NO_FACTS`. `None`, which once
    read every row, refuses before any statement runs."""

    class _NoStatements:
        def fetch_all(self, *_args: object) -> list[object]:
            raise AssertionError("a refused read ran a statement")

    with pytest.raises(TypeError, match="EVERY_FACTS_ROW"):
        snapshot.move_facts_rows(
            cast(Any, _NoStatements()),
            subject_id="spec_a",
            content_version="cv1",
            stamp=cast(Any, None),
        )
