"""Which rows the daily second read of the capped place lists renews, leaves and deletes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import count
from typing import Any, cast

import pytest

from dfo_apis.maintenance import capped_place_lists
from dfo_apis.maintenance.capped_place_lists import (
    FAILED_IN_A_ROW,
    PASS_SECONDS,
    Rechecked,
    recheck_place_lists,
)
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError, SdmxHttpError
from dfo_data_tools.materialise.reads.place_scope import SeriesList

_OURS, _UN = "ours", "un"


class _Reader:
    """Answers by the name of the series: `long…` passes the cap, `short…` fits, `down…` answers
    HTTP 500, `slow…` runs out of time and `refused…` answers HTTP 403."""

    def availability_values(self, *, variables: list[str], **_: object) -> list[str]:
        [name] = variables
        if name.startswith("long"):
            raise SdmxCapExceededError("long", cap_kind="values", cap=1, observed=2)
        if name.startswith("down"):
            raise SdmxHttpError("down", upstream_status=500)
        if name.startswith("refused"):
            raise SdmxHttpError("refused", upstream_status=403)
        if name.startswith("slow"):
            raise TimeoutError
        return ["country/KEN"]


class _Rows:
    def __init__(self, *due: SeriesList) -> None:
        self.due = list(due)
        self.renewed: list[str] = []
        self.deleted: list[str] = []

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield None


def _recheck(monkeypatch: pytest.MonkeyPatch, rows: _Rows, **options: Any) -> Rechecked:
    def delete(_tx: object, series: list[SeriesList], **_: object) -> int:
        rows.deleted += [item.stat_var for item in series]
        return len(series)

    monkeypatch.setattr(capped_place_lists, "due_series", lambda tx, **_: rows.due)
    monkeypatch.setattr(
        capped_place_lists,
        "record_passed_cap",
        lambda tx, series: rows.renewed.append(series.stat_var),
    )
    monkeypatch.setattr(capped_place_lists, "delete_series", delete)
    readers = cast(Any, {_OURS: _Reader(), _UN: _Reader()})
    return recheck_place_lists(store=cast(Any, rows), readers=readers, **options)


def _ours(*names: str) -> list[SeriesList]:
    return [SeriesList(name, _OURS) for name in names]


@pytest.mark.parametrize(
    ("due", "renewed", "deleted", "stopped"),
    [
        pytest.param(
            _ours("short", "down", "slow", "long", "refused"),
            ["long"],
            ["short"],
            None,
            id="a-shrunk-list-leaves-and-a-failed-read-stays",
        ),
        pytest.param(_ours("short_1", "short_2"), [], [], None, id="no-list-passed-the-cap"),
        pytest.param(
            [SeriesList("short", _OURS), SeriesList("long", _UN)],
            ["long"],
            [],
            None,
            id="another-backend-proves-nothing",
        ),
        pytest.param(
            _ours("long", "short", *(f"down_{n}" for n in range(FAILED_IN_A_ROW)), "long_unread"),
            ["long"],
            [],
            "failed_reads",
            id="failed-reads-in-a-row-stop-the-pass",
        ),
        pytest.param(
            _ours("down_1", "down_2", "short", "down_3", "down_4", "long"),
            ["long"],
            ["short"],
            None,
            id="a-read-between-failures-starts-the-count-again",
        ),
    ],
)
def test_a_pass_renews_and_deletes(monkeypatch, due, renewed, deleted, stopped) -> None:
    rows = _Rows(*due)

    done = _recheck(monkeypatch, rows)

    assert (rows.renewed, rows.deleted, done.stopped) == (renewed, deleted, stopped)


def test_a_pass_out_of_time_deletes_nothing(monkeypatch) -> None:
    rows = _Rows(*_ours("long", "short", "long_unread"))
    # The clock reads the start, then once before each read.
    ticks = count(0.0, PASS_SECONDS / 3)

    done = _recheck(monkeypatch, rows, clock=lambda: next(ticks))

    assert (rows.renewed, rows.deleted, done.stopped) == (["long"], [], "time")
