"""`admin withhold-rows`: name the source rows that a version taken down showed, so that no build
of any dataset reads them while a block of that version stands (`stores.database.withheld_rows`)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.builds.takedown import (
    TAKEDOWN_TIME_LIMIT,
    TakedownLockTimeout,
    limited_transaction,
)
from dfo_apis.maintenance.upkeep import emit_lock_timeout, stated_rows
from dfo_apis.stores.database import dataset_blocks, v2_versions, withheld_rows
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.composites import can_be_from
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text
from dfo_data_tools.release.serving.service import get_release_service

FIELDS = ("variable", "nodes", "periods", "source")


def named_rows(value: str) -> WithheldRows:
    """A `--rows` value, `variable=ID;nodes=ID+ID;periods=FIRST..LAST;source=ID`, of which only the
    variable is required. One period stands for itself, and `2019..` or `..2020` leaves an end open.
    Its `version_id` is empty, since the value names no version."""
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
    if given.get("periods") == "..":
        raise argparse.ArgumentTypeError("periods=.. leaves both ends open")
    try:
        return WithheldRows(
            version_id="",
            stat_var=bare_dcid(given["variable"]),
            source=bare_dcid(given["source"]) if "source" in given else None,
            nodes=frozenset(filter(None, nodes)),
            first_period=first or None,
            last_period=(last if ranged else first) or None,
        )
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{given['periods']!r} is not a year, month or day such as 2021-03, or a range of them"
        ) from None


def withhold_rows_command(
    *, version: str, rows: Sequence[WithheldRows], clear: bool, by: str, apply: bool = False
) -> int:
    """Make `rows` those named for `version`, in place of any named before, or none with `clear`.
    Writes one `datasets_rows_withheld` line, or without `apply` `datasets_rows_withhold_planned`
    and nothing to the store: `rows`, `replaces`, those named before, and `variables_not_read` and
    `sources_not_read`, which `rows` name and no recorded trace of the version does
    (`composites.can_be_from`), with a `WARNING`. The graph release that serves tells which
    tables a declared dataset is made of; `release_unread` has the error when it cannot be read.
    A version with no block that stands writes one `datasets_maintenance_failed` line and
    exits 1, since its rows would refuse nothing. So does a run whose transaction takes longer than
    `takedown.TAKEDOWN_TIME_LIMIT`, its wait for the retention lock included, with the lock in
    `waited_on` (`takedown.limited_transaction`)."""
    named = {replace(each, version_id=version) for each in rows}
    store = LiveDatasetStore(connections=shared_pool())
    try:
        with limited_transaction(
            store,
            ["the retention lock"],
            run=f"naming the rows of {version}",
            time_limit=TAKEDOWN_TIME_LIMIT,
        ) as tx:
            v2_versions.lock_retention(tx, exclusive=apply)
            block = dataset_blocks.block_of_version(tx, version)
            standing = block is not None and block.lifted_at is None
            before = withheld_rows.of_version(tx, version)
            pairs = [] if block is None else [(block.dataset_id, version)]
            traces = [trace for _, trace in v2_versions.recorded_traces(tx, pairs)]
            if apply and (standing or clear):
                withheld_rows.replace_rows(tx, version, named, set_by=by)
    except TakedownLockTimeout as exc:
        emit_lock_timeout(exc, task="withhold-rows", version=version)
        return 1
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
    fields: dict[str, object] = {}
    index: CodeIndex | None = None
    try:
        index = get_release_service().snapshot().views.code_index
    except Exception as exc:
        fields["release_unread"] = failure_text(exc)
    not_read = {
        "variables_not_read": sorted({each.stat_var for each in named} - variables)
        if variables
        else None,
        "sources_not_read": sorted(
            {
                each.source
                for each in named
                if each.source and not can_be_from(each.source, sources, index=index)
            }
        )
        if sources
        else None,
    }
    emit(
        "datasets_rows_withheld" if apply else "datasets_rows_withhold_planned",
        severity="WARNING" if any(not_read.values()) else "INFO",
        version=version,
        dry_run=not apply,
        rows=stated_rows(named),
        replaces=stated_rows(before),
        **not_read,
        **fields,
    )
    return 0


__all__ = ["FIELDS", "named_rows", "withhold_rows_command"]
