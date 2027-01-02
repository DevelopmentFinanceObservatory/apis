"""Source rows that no build may read while the version they were taken down with is blocked.

A block covers one dataset, but the same wrong row is in every dataset covering its place and year.
"""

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
    """An empty `nodes` or a None period leaves that open."""

    version_id: str
    stat_var: str
    source: str | None = None
    nodes: frozenset[str] = frozenset()
    first_period: str | None = None
    last_period: str | None = None

    @classmethod
    def of(cls, stored: Mapping[str, Any]) -> WithheldRows:
        fields: dict[str, Any] = {**stored, "nodes": frozenset(stored["nodes"])}
        return cls(**fields)

    @property
    def document(self) -> dict[str, object]:
        return {**asdict(self), "nodes": sorted(self.nodes)}

    def __post_init__(self) -> None:
        for period in (self.first_period, self.last_period):
            if period is not None and _PERIOD.fullmatch(period) is None:
                raise ValueError(f"{period!r} is not a year, a month or a day, such as 2021-03")
        first, last = self.first_period, self.last_period
        if first is not None and last is not None and first[: len(last)] > last[: len(first)]:
            raise ValueError(f"{first} is after {last}")

    def covers(self, period: object) -> bool:
        """A year covers its months and a month its year, since a year's figure is made from them."""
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
    """What a build compared. `variables` is None where it cannot tell."""

    entries: frozenset[WithheldRows] = frozenset()
    variables: frozenset[str] | None = None


NOT_CHECKED = RowsChecked()
"""Any entry refuses a build that compared nothing."""


def refusing(tx: Transaction, *, read_at: datetime | None) -> frozenset[WithheldRows]:
    return _read(
        tx,
        "EXISTS (SELECT 1 FROM datasets.dataset_block b WHERE b.version_id = w.version_id "
        "AND (b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz))",
        read_at,
    )


def standing(tx: Transaction) -> frozenset[WithheldRows]:
    """Rows of standing blocks, none in a database without the table."""
    table = tx.fetch_one("SELECT to_regclass('datasets.withheld_rows') IS NOT NULL AS present")
    if table is None or not table["present"]:
        return frozenset()
    return refusing(tx, read_at=None)


def set_since(
    tx: Transaction, checked: RowsChecked, *, read_at: datetime | None
) -> WithheldRows | None:
    """Rows named since a build checked that it can have read.

    A publication calls it under the retention lock.
    """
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
    return _read(tx, "w.version_id = %s", version_id)


def replace_rows(
    tx: Transaction, version_id: str, rows: Collection[WithheldRows], *, set_by: str
) -> None:
    """Replace the rows named for the version. The caller has the exclusive retention lock."""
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
