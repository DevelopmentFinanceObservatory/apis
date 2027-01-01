"""The recipe store: the recipes of derived (`ops_` and `ocv_`) frames, their replay index and their
run warnings.

Stored warnings are validated as `WarningModel`, so changing that model's shape needs a migration of
the rows. Store errors become `DatasetsStoreUnavailable` after the transaction exits.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from dfo_apis.datasets.analysis.recipes.forms import (
    RecipeRecord,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.wire.warnings import REPORTER_CODES
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

_REPORTER_COUNT = "reporting_organisation_count"


def warnings_digest(stored: Sequence[Mapping[str, object]]) -> str:
    """JSONB keeps neither key order nor spacing, so the digest is over canonical JSON."""
    canonical = json.dumps(
        [dict(warning) for warning in stored],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _read_warnings(
    stored: Sequence[Mapping[str, object]], *, count: int | None, count_of: str | None
) -> tuple[Mapping[str, object], ...]:
    """The stored warnings, given the reporting organisation `count` only while their digest matches
    `count_of`: an image without the count may have replaced the warnings since.
    """
    if count is None or count_of != warnings_digest(stored):
        return tuple(stored)
    return tuple(
        {**warning, _REPORTER_COUNT: count} if warning.get("code") in REPORTER_CODES else warning
        for warning in stored
    )


@dataclass(frozen=True)
class RunWarnings:
    """The warnings the analysis runs of a frame raised under one overlap policy.

    `summed_reporters` is the distinct reporter sets the summed values add together, empty when a
    root version's warning raised them. A row whose sets were too large has their union, which also
    warns under a policy naming two reporters that no single value added.
    """

    policy_key: str
    overlapping_reporters: frozenset[str]
    summed_reporters: frozenset[frozenset[str]]
    warnings: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class ReplayedFrame:
    spec_id: str
    content_version: str


class RecipeReader(Protocol):
    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None: ...

    def read_run_warnings(self, *, spec_id: str, content_version: str) -> list[RunWarnings]:
        """Every run warning row of the pair, oldest first, without reading a recipe body."""
        ...


class RecipeStore(RecipeReader, Protocol):
    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None: ...


_READ_RECIPE = (
    "SELECT normal_form_hash, replay_key, recipe FROM datasets.frame_recipe "
    "WHERE subject_id = %s AND content_version = %s"
)


def _stored_sets(stored: object) -> frozenset[frozenset[str]]:
    sets: set[frozenset[str]] = set()
    for each in stored if isinstance(stored, list) else [stored]:
        if not isinstance(each, list) or not all(isinstance(name, str) for name in each):
            raise ValueError(
                f"a run warning row's summed_reporters is not an array of arrays of reporters: "
                f"{stored!r:.200}"
            )
        sets.add(frozenset(cast(list[str], each)))
    return frozenset(sets)


def _recipe_record(
    row: Mapping[str, object], *, spec_id: str, content_version: str
) -> RecipeRecord:
    return RecipeRecord(
        spec_id=spec_id,
        content_version=content_version,
        normal_form_hash=cast(str, row["normal_form_hash"]),
        replay_key=cast(str, row["replay_key"]),
        body=cast(Mapping[str, object], row["recipe"]),
    )


class LiveRecipeStore:
    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        row = self._fetch_one(
            _READ_RECIPE,
            (spec_id, content_version),
            reading=f"recipe spec_id {spec_id!r} content_version {content_version!r}",
        )
        if row is None:
            return None
        return _recipe_record(row, spec_id=spec_id, content_version=content_version)

    def read_run_warnings(self, *, spec_id: str, content_version: str) -> list[RunWarnings]:
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(_READ_RUN_WARNINGS, (spec_id, content_version))
        except Exception as exc:
            failure = (
                f"reading the run warnings of spec_id {spec_id!r} content_version "
                f"{content_version!r} failed: {safe_diagnostics(exc)}"
            )
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return [_run_warnings(row) for row in rows]

    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None:
        row = self._fetch_one(
            "SELECT subject_id, content_version FROM datasets.frame_recipe "
            "WHERE replay_key = %s AND superseded_at IS NULL",
            (replay_key,),
            reading=f"replay_key {replay_key!r}",
        )
        if row is None:
            return None
        return ReplayedFrame(
            spec_id=cast(str, row["subject_id"]),
            content_version=cast(str, row["content_version"]),
        )

    def _fetch_one(
        self, sql: str, params: tuple[object, ...], *, reading: str
    ) -> Mapping[str, object] | None:
        failure: str | None = None
        sqlstate: str | None = None
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(sql, params)
        except Exception as exc:
            failure = f"reading {reading} failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return row


_READ_RUN_WARNINGS = (
    "SELECT policy_key, overlapping_reporters, summed_reporters, warnings, "
    "reporting_organisation_count, reporting_organisation_count_of, recorded_at "
    "FROM datasets.frame_run_warning "
    "WHERE subject_id = %s AND content_version = %s "
    "ORDER BY recorded_at, policy_key"
)


def _run_warnings(row: Mapping[str, object]) -> RunWarnings:
    return RunWarnings(
        policy_key=cast(str, row["policy_key"]),
        overlapping_reporters=frozenset(cast(list[str], row["overlapping_reporters"])),
        summed_reporters=_stored_sets(row["summed_reporters"]),
        warnings=_read_warnings(
            cast(list[Mapping[str, object]], row["warnings"]),
            count=cast("int | None", row["reporting_organisation_count"]),
            count_of=cast("str | None", row["reporting_organisation_count_of"]),
        ),
    )
