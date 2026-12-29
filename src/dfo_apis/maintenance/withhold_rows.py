"""`admin withhold-rows`: name the source rows that a version taken down showed, so that no build
of any dataset reads them while a block of that version stands (`stores.database.withheld_rows`)."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.stores.database import dataset_blocks, v2_versions, withheld_rows
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.platform.publication.jobs import emit

FIELDS = ("variable", "nodes", "periods", "source")


@dataclass(frozen=True)
class NamedRows:
    """One `--rows` value, before the version it is for is known."""

    stat_var: str
    source: str | None = None
    nodes: frozenset[str] = frozenset()
    first_period: str | None = None
    last_period: str | None = None

    def of(self, version_id: str) -> WithheldRows:
        return WithheldRows(
            version_id=version_id,
            stat_var=self.stat_var,
            source=self.source,
            nodes=self.nodes,
            first_period=self.first_period,
            last_period=self.last_period,
        )


def named_rows(value: str) -> NamedRows:
    """A `--rows` value, `variable=ID;nodes=ID+ID;periods=FIRST..LAST;source=ID`, of which only the
    variable is required. One period stands for itself, and `2019..` or `..2020` leaves an end open."""
    given: dict[str, str] = {}
    for part in value.split(";"):
        name, separator, content = part.strip().partition("=")
        if not separator or not content.strip() or name not in FIELDS or name in given:
            raise argparse.ArgumentTypeError(
                f"{part!r} is not one of {', '.join(f'{each}=...' for each in FIELDS)}, each once"
            )
        given[name] = content.strip()
    if "variable" not in given:
        raise argparse.ArgumentTypeError(f"{value!r} names no variable")
    nodes = [bare_dcid(each.strip()) for each in given.get("nodes", "").split("+")]
    if "nodes" in given and not all(nodes):
        raise argparse.ArgumentTypeError(f"{given['nodes']!r} has an empty node")
    first, ranged, last = given.get("periods", "").partition("..")
    rows = NamedRows(
        stat_var=bare_dcid(given["variable"]),
        source=bare_dcid(given["source"]) if "source" in given else None,
        nodes=frozenset(filter(None, nodes)),
        first_period=first or None,
        last_period=(last if ranged else first) or None,
    )
    if "periods" in given and rows.first_period is rows.last_period is None:
        raise argparse.ArgumentTypeError("periods=.. leaves both ends open")
    try:
        rows.of("")
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{given['periods']!r} is not a year, month or day such as 2021-03, or a range of them"
        ) from None
    return rows


def withhold_rows_command(
    *, version: str, rows: Sequence[NamedRows], clear: bool, by: str, apply: bool = False
) -> int:
    """Make `rows` those named for `version`, in place of any named before, or none with `clear`.
    Writes one `datasets_rows_withheld` line, or without `apply` `datasets_rows_withhold_planned`
    and nothing to the store: `rows`, `replaces`, those named before, and `variables_not_read` and
    `sources_not_read`, which `rows` name and no recorded trace of the version does, with a
    `WARNING`. A version with no block that stands writes one `datasets_maintenance_failed` line and
    exits 1, since its rows would refuse nothing."""
    named = {each.of(version) for each in rows}
    store = LiveDatasetStore(connections=shared_pool())
    try:
        with store.transaction() as tx:
            v2_versions.lock_retention(tx, exclusive=apply)
            block = dataset_blocks.block_of_version(tx, version)
            standing = block is not None and block.lifted_at is None
            before = withheld_rows.of_version(tx, version)
            pairs = [] if block is None else [(block.dataset_id, version)]
            traces = [trace for _, trace in v2_versions.recorded_traces(tx, pairs)]
            if apply and (standing or clear):
                withheld_rows.replace_rows(tx, version, named, set_by=by)
    finally:
        close_shared_pool()
    if not standing and not clear:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="withhold-rows",
            version=version,
            error=f"no block of {version} stands, so no build would be refused for its rows",
        )
        return 1
    variables = {
        bare_dcid(each["ref"])
        for trace in traces
        for each in cast("Sequence[Mapping[str, str]]", trace.get("resolved_stat_vars") or ())
    }
    sources = {each for trace in traces for each in source_refs_of(trace)}
    not_read = {
        "variables_not_read": sorted({each.stat_var for each in named} - variables)
        if variables
        else None,
        "sources_not_read": sorted({each.source for each in named if each.source} - sources)
        if sources
        else None,
    }
    emit(
        "datasets_rows_withheld" if apply else "datasets_rows_withhold_planned",
        severity="WARNING" if any(not_read.values()) else "INFO",
        version=version,
        dry_run=not apply,
        rows=_stated(named),
        replaces=_stated(before),
        **not_read,
    )
    return 0


def _stated(rows: Collection[WithheldRows]) -> list[dict[str, object]]:
    return [
        {
            "variable": each.stat_var,
            "nodes": sorted(each.nodes),
            "periods": [each.first_period, each.last_period],
            "source": each.source,
        }
        for each in sorted(rows, key=lambda each: (each.stat_var, sorted(each.nodes)))
    ]


__all__ = ["FIELDS", "NamedRows", "named_rows", "withhold_rows_command"]
