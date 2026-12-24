"""The stored versions of `/v2` and `/api` that have rows of a series the origin registry
excludes: `datasets-maintenance admin list-excluded-versions`.

An exclusion stops a version from being its dataset's current answer and leaves it readable by its
id (`excluded_series`). This lists the versions to take down. It judges each stored version, not
the newest alone, by the pairs its trace records (`excluded_series.excluded_pairs`), and a version
with inputs by the traces of the versions it was computed from, at any depth.

The run writes to no store and reads no graph and no bucket. It holds one page of versions at a
time, with the records their inputs lead to, each page read in a read-only transaction of its own.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from dfo_apis.datasets.versions.manifests.excluded_series import excluded_pairs
from dfo_apis.stores.database.pinned_map import (
    VersionReference,
    get_pinned_mapping,
    withdrawn_references,
)
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import get_lineages, live_holds
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

PAGE_VERSIONS = 100
"""The versions one page reads."""

type Api = Literal["/v2", "/api"]
type Pair = tuple[str, str | None]
"""A variable the registry excludes and the provenance it is excluded under, `None` when the
trace records no provenance."""
type Unjudged = Literal["no_trace", "no_variables", "unreadable_trace", "input_not_stored"]
"""Why a version is not judged: it stores no trace, its trace names no variable, its trace has
another shape than a trace, or a version it was computed from has no row."""

_PAGES: Mapping[Api, str] = {
    "/v2": "SELECT v.dataset_id AS dataset, v.id AS version, v.manifest -> 'trace' AS trace, "
    "ARRAY(SELECT jsonb_each_text.value FROM jsonb_each_text(v.inputs)) AS inputs, "
    "v.id IS NOT DISTINCT FROM d.latest_version AS newest "
    "FROM datasets.v2_version v JOIN datasets.v2_dataset d ON d.dataset_id = v.dataset_id "
    "WHERE (v.dataset_id, v.id) > (%s, %s) ORDER BY v.dataset_id, v.id LIMIT %s",
    "/api": "SELECT r.subject_id AS dataset, r.content_version AS version, r.trace, "
    "r.input_content_versions AS inputs, "
    "r.content_version IS NOT DISTINCT FROM h.content_version AS newest "
    "FROM datasets.version_record r LEFT JOIN datasets.subject_head h USING (subject_id) "
    "WHERE (r.subject_id, r.content_version) > (%s, %s) "
    "ORDER BY r.subject_id, r.content_version LIMIT %s",
}


@dataclass(frozen=True)
class _Record:
    """What a version row states of its rows: its trace, and the ids of the versions it was
    computed from."""

    trace: object
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class _Stored:
    dataset: str
    version: str
    newest: bool
    record: _Record


@dataclass(frozen=True)
class _Judgement:
    pairs: frozenset[Pair] = frozenset()
    unjudged: frozenset[Unjudged] = frozenset()


@dataclass
class ListedVersions:
    """What one run read. `excluded` versions have rows of an excluded pair.
    `provenance_unknown` ones have an excluded variable and record no provenance, so they may
    be sound. `not_judged` counts each version once, under its first reason in name order."""

    read: Counter[Api] = field(default_factory=Counter)
    excluded: int = 0
    provenance_unknown: int = 0
    not_judged: Counter[Unjudged] = field(default_factory=Counter)


def list_excluded_versions(
    store: DatasetStore, listed: ListedVersions, *, page_versions: int
) -> None:
    """Judge every stored version, `/v2` first, each API in key order, and count it in `listed`.
    Writes one `datasets_excluded_version_found` line for each version with an excluded pair, and
    one `datasets_version_not_judged` warning for each it cannot judge."""
    for api, sql in _PAGES.items():
        after = ("", "")
        while True:
            with store.transaction() as tx:
                tx.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                page = [_stored(row) for row in tx.fetch_all(sql, (*after, page_versions))]
                found, unjudged = _judged(tx, api, page)
            for line in found:
                emit("datasets_excluded_version_found", **line)
            for line in unjudged:
                emit("datasets_version_not_judged", severity="WARNING", **line)
            judgements = Counter(line["judgement"] for line in found)
            listed.excluded += judgements["excluded"]
            listed.provenance_unknown += judgements["provenance_unknown"]
            listed.not_judged.update(
                cast("list[Unjudged]", line["reasons"])[0] for line in unjudged
            )
            listed.read[api] += len(page)
            if len(page) < page_versions:
                break
            after = (page[-1].dataset, page[-1].version)


def _stored(row: Mapping[str, object]) -> _Stored:
    return _Stored(
        dataset=cast(str, row["dataset"]),
        version=cast(str, row["version"]),
        newest=cast(bool, row["newest"]),
        record=_Record(row["trace"], tuple(cast("Sequence[str]", row["inputs"] or ()))),
    )


def _judged(
    tx: Transaction, api: Api, page: Sequence[_Stored]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """The fields of a line for each version of `page` with an excluded pair, then of one for each
    that cannot be judged."""
    records = _input_records(tx, (each for stored in page for each in stored.record.inputs))
    judgements = [(stored, _judge(stored.record, records)) for stored in page]
    withdrawn = withdrawn_references(
        tx, {_reference(api, stored) for stored, judged in judgements if judged.pairs}
    )
    found: list[dict[str, object]] = []
    unjudged: list[dict[str, object]] = []
    for stored, judged in judgements:
        named: dict[str, object] = {
            "api": api,
            "version": stored.version if api == "/v2" else f"{stored.dataset}@{stored.version}",
            "dataset": stored.dataset,
        }
        if judged.pairs:
            unknown = all(provenance is None for _, provenance in judged.pairs)
            found.append(
                {
                    **named,
                    "judgement": "provenance_unknown" if unknown else "excluded",
                    "pairs": [
                        {"variable": variable, "provenance": provenance}
                        for variable, provenance in sorted(
                            judged.pairs, key=lambda pair: (pair[0], pair[1] or "")
                        )
                    ],
                    "computed_from": sorted(stored.record.inputs),
                    "newest": stored.newest,
                    "withdrawn": _reference(api, stored) in withdrawn,
                    **_drawn_or_kept(tx, api, stored),
                }
            )
        elif judged.unjudged:
            unjudged.append({**named, "reasons": sorted(judged.unjudged)})
    return found, unjudged


def _reference(api: Api, stored: _Stored) -> VersionReference:
    return stored.version if api == "/v2" else (stored.dataset, stored.version)


def _drawn_or_kept(tx: Transaction, api: Api, stored: _Stored) -> dict[str, object]:
    """The live holds of a `/v2` version by kind of holder, or for a `/api` one the `/v2` version
    it is kept as, which a takedown takes in its place."""
    if api == "/v2":
        holds = Counter(hold.holder_kind for hold in live_holds(tx, stored.version))
        return {"live_holds": dict(sorted(holds.items()))}
    kept = get_pinned_mapping(tx, stored.dataset, stored.version)
    return {"kept_as": None if kept is None else kept.new_version}


def _input_records(tx: Transaction, version_ids: Iterable[str]) -> dict[str, list[_Record]]:
    """The records each of `version_ids` names and those its own inputs lead to, by id. An id with
    no row has an empty list. An input of a `/api` version is a bare content version, which can
    name records of several datasets with the same rows."""
    records: dict[str, list[_Record]] = {}
    wanted = set(version_ids)
    while wanted:
        found: dict[str, list[_Record]] = {each: [] for each in wanted}
        for version, lineage in get_lineages(tx, sorted(wanted)).items():
            found[version].append(_Record(lineage.trace, tuple(lineage.inputs.values())))
        for row in tx.fetch_all(
            "SELECT content_version, trace, input_content_versions AS inputs "
            "FROM datasets.version_record WHERE content_version = ANY(%s)",
            (sorted(wanted),),
        ):
            inputs = tuple(cast("Sequence[str]", row["inputs"] or ()))
            found[cast(str, row["content_version"])].append(_Record(row["trace"], inputs))
        records.update(found)
        wanted = {
            each for held in found.values() for record in held for each in record.inputs
        } - records.keys()
    return records


def _judge(record: _Record, records: Mapping[str, Sequence[_Record]]) -> _Judgement:
    """The excluded pairs of `record` and of every version it was computed from, with the reasons
    that keep any of them from being judged."""
    pairs: set[Pair] = set()
    unjudged: set[Unjudged] = set()
    seen: set[str] = set()
    pending = [record]
    while pending:
        current = pending.pop()
        if not current.inputs:
            if (reason := _unjudged(current.trace)) is not None:
                unjudged.add(reason)
            else:
                pairs |= excluded_pairs(current.trace)
            continue
        for each in current.inputs:
            if each in seen:
                continue
            seen.add(each)
            if not records[each]:
                unjudged.add("input_not_stored")
            pending.extend(records[each])
    return _Judgement(frozenset(pairs), frozenset(unjudged))


def _unjudged(trace: object) -> Unjudged | None:
    if trace is None:
        return "no_trace"
    if not isinstance(trace, Mapping):
        return "unreadable_trace"
    named = cast("Mapping[str, object]", trace).get("resolved_stat_vars")
    if named is None or named == []:
        return "no_variables"
    if not isinstance(named, list) or not all(
        isinstance(entry, Mapping) and isinstance(entry.get("ref"), str) for entry in named
    ):
        return "unreadable_trace"
    return None


def list_excluded_versions_command() -> int:
    """Run `list_excluded_versions` over the runtime store and write one
    `datasets_excluded_versions_listed` line of totals. Exits 1 when a read failed, with
    `complete` false and the counts up to there, or when a trace could not be read. A version
    that records too little to judge leaves the exit at 0 and is in `not_judged`."""
    listed = ListedVersions()
    store = LiveDatasetStore(connections=shared_pool())
    complete = True
    try:
        list_excluded_versions(store, listed, page_versions=PAGE_VERSIONS)
    except Exception as exc:
        complete = False
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="list-excluded-versions",
            error=failure_text(exc),
        )
    finally:
        close_shared_pool()
    emit(
        "datasets_excluded_versions_listed",
        severity="INFO" if complete and not listed.not_judged else "WARNING",
        complete=complete,
        read={api: listed.read[api] for api in _PAGES},
        excluded=listed.excluded,
        provenance_unknown=listed.provenance_unknown,
        not_judged=dict(sorted(listed.not_judged.items())),
    )
    return 0 if complete and not listed.not_judged["unreadable_trace"] else 1


__all__ = [
    "PAGE_VERSIONS",
    "ListedVersions",
    "list_excluded_versions",
    "list_excluded_versions_command",
]
