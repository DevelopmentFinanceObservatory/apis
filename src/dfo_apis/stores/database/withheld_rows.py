"""Rows of `datasets.withheld_rows` (`1040_v2_withheld_rows.sql`): the source rows that no build may
read while the version they were taken down with is blocked.

A block refuses the builds of one dataset and of its content. The same wrong source row is in every
other dataset that covers its place and year, so an operator also names the row
(`admin takedown --rows`), and each build compares the rows it read with those named here
(`datasets.frames.withheld`). They count while a block of their version stands, and for a
build that began reading before the lift, the rule of `dataset_blocks.refusing_block`.

Every function runs inside a caller's `Transaction`."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from dfo_apis.stores.database.store import Transaction

_PERIOD = re.compile(r"[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?")


@dataclass(frozen=True)
class WithheldRows:
    """The rows of the variable `stat_var`, a bare dcid, that have every one of `nodes` in their role
    columns, in the periods from `first_period` to `last_period`, read from `source`. `version_id`
    is the version taken down that showed them. An empty `nodes` or a `None` leaves that open."""

    version_id: str
    stat_var: str
    source: str | None = None
    nodes: frozenset[str] = frozenset()
    first_period: str | None = None
    last_period: str | None = None

    @classmethod
    def of(cls, stored: Mapping[str, Any]) -> WithheldRows:
        """The rows of a table row or of a `document`."""
        fields: dict[str, Any] = {**stored, "nodes": frozenset(stored["nodes"])}
        return cls(**fields)

    @property
    def document(self) -> dict[str, object]:
        """These rows as JSON holds them."""
        return {**asdict(self), "nodes": sorted(self.nodes)}

    def __post_init__(self) -> None:
        for period in (self.first_period, self.last_period):
            if period is not None and _PERIOD.fullmatch(period) is None:
                raise ValueError(f"{period!r} is not a year, a month or a day, such as 2021-03")
        first, last = self.first_period, self.last_period
        if first is not None and last is not None and first[: len(last)] > last[: len(first)]:
            raise ValueError(f"{first} is after {last}")

    def covers(self, period: object) -> bool:
        """Whether a figure for `period`, a date or a span of two joined by `/`, can be one of
        these. A year covers its months, and a month its year, since a figure for the year is made
        from it."""
        if period is None:
            return True
        start, _, end = str(period).partition("/")
        end = end or start
        first, last = self.first_period, self.last_period
        return (first is None or end[: len(first)] >= first[: len(end)]) and (
            last is None or start[: len(last)] <= last[: len(start)]
        )


@dataclass(frozen=True)
class RowsChecked:
    """What a build compared: the `entries` it knew, and the `variables` of the rows it read, `None`
    where it cannot tell. Publication compares the entries set since (`set_since`)."""

    entries: frozenset[WithheldRows] = frozenset()
    variables: frozenset[str] | None = None


NOT_CHECKED = RowsChecked()
"""Of a build that compared nothing, which any entry refuses."""


def refusing(tx: Transaction, *, read_at: datetime | None) -> frozenset[WithheldRows]:
    """The rows that a build which began reading at `read_at` may not have read."""
    return _read(
        tx,
        "EXISTS (SELECT 1 FROM datasets.dataset_block b WHERE b.version_id = w.version_id "
        "AND (b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz))",
        read_at,
    )


def standing(tx: Transaction) -> frozenset[WithheldRows]:
    """The rows that no answer may show, those of a block that stands, and none in a database
    without the table."""
    table = tx.fetch_one("SELECT to_regclass('datasets.withheld_rows') IS NOT NULL AS present")
    if table is None or not table["present"]:
        return frozenset()
    return refusing(tx, read_at=None)


def set_since(
    tx: Transaction, checked: RowsChecked, *, read_at: datetime | None
) -> WithheldRows | None:
    """Rows named since a build made `checked` that it can have read, `None` where there are none.
    Its own rows are freed by then, so one of the same variable counts, and the next build compares
    them. A publication calls it under the retention lock (`v2_versions.lock_retention`)."""
    since = refusing(tx, read_at=read_at) - checked.entries
    return next(
        (
            each
            for each in sorted(since, key=lambda each: (each.version_id, each.stat_var))
            if checked.variables is None or each.stat_var in checked.variables
        ),
        None,
    )


def of_version(tx: Transaction, version_id: str) -> frozenset[WithheldRows]:
    """The rows named for `version_id`, whether or not its block stands."""
    return _read(tx, "w.version_id = %s", version_id)


def replace_rows(
    tx: Transaction, version_id: str, rows: Collection[WithheldRows], *, set_by: str
) -> None:
    """Make `rows` those named for `version_id`, in place of any named before. The caller holds the
    retention lock exclusive, so a build publishes before it or reads them."""
    if any(each.version_id != version_id for each in rows):
        raise ValueError(f"every entry has to name {version_id}")
    tx.execute("DELETE FROM datasets.withheld_rows WHERE version_id = %s", (version_id,))
    for each in set(rows):
        tx.execute(
            "INSERT INTO datasets.withheld_rows "
            "(version_id, stat_var, source, nodes, first_period, last_period, set_by) "
            "VALUES (%s, %s, %s, %s::text[], %s, %s, %s)",
            (
                version_id,
                each.stat_var,
                each.source,
                sorted(each.nodes),
                each.first_period,
                each.last_period,
                set_by,
            ),
        )


def _read(tx: Transaction, where: str, param: object) -> frozenset[WithheldRows]:
    rows = tx.fetch_all(
        "SELECT w.version_id, w.stat_var, w.source, w.nodes, w.first_period, w.last_period "
        f"FROM datasets.withheld_rows w WHERE {where}",
        (param,),
    )
    return frozenset(WithheldRows.of(row) for row in rows)


__all__ = [
    "NOT_CHECKED",
    "RowsChecked",
    "WithheldRows",
    "of_version",
    "refusing",
    "replace_rows",
    "set_since",
    "standing",
]
