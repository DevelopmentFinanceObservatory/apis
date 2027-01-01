"""The recipe store: the recipes of derived frames, their replay index and their run warnings.

A recipe is the op-spec tree that computed an `ops_`/`ocv_` frame. It is in
`datasets.frame_recipe`, keyed by the frame's pair. Its `schema_version` states its form: 2
(`RECIPE_FORM`) is the canonical form (`forms.form_faults`), and `maintenance normalise-recipes`
brings the rows at 1 to it where it can. The row's `normal_form_hash` and `replay_key` columns
have the frame's identity, which the render door compares across frames. `replay_key` hashes the
recipe's normal form, what each member its sums leave out covered, its root dataset versions, and
the execution identity, so one key identifies one frame. A row that gave up its key has
`superseded_at` and is read by its pair alone. The store gives `tree` as stored, whatever its
shape: `replay_verdict` says whether the runner can read it.

The warnings of the analysis runs of a frame are in `datasets.frame_run_warning`, keyed by the pair
and the run's overlap policy (`RunWarnings.policy_key`). The `reporting_organisation_count` of a
`reporters_summed` or `reporters_combined` warning has a separate column beside the digest of the
warnings it was written with, and is given back on read while that digest matches
(`_read_warnings`). The manifest validates each stored warning as a `WarningModel`, so a change of
that model's shape needs a migration of this table's rows.

Store errors become `DatasetsStoreUnavailable` after the transaction exits.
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
    """The sha256 of the canonical JSON of `stored`, a run warning row's `warnings` as stored,
    which the row's `reporting_organisation_count_of` stores beside the
    count written with them. JSONB keeps neither key order nor spacing, so the digest sorts
    keys and drops spaces, and gives the same value for the warnings as written and as read."""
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
    """A run warning row's `warnings`, the `reporters_summed` or `reporters_combined` warning
    given `count`, the row's `reporting_organisation_count`, when it is set and `count_of`, the
    digest it was written with, is that of `stored` (`warnings_digest`). An image without the
    count that replaced the warnings since leaves a digest of others, and its warnings do not get a
    count."""
    if count is None or count_of != warnings_digest(stored):
        return tuple(stored)
    return tuple(
        {**warning, _REPORTER_COUNT: count} if warning.get("code") in REPORTER_CODES else warning
        for warning in stored
    )


@dataclass(frozen=True)
class RunWarnings:
    """The warnings the analysis runs of a frame raised under one overlap policy:
    `overlapping_reporters`, the reporting organisations the code index declared overlapping, and
    `policy_key`, their key (`reporter_counts.overlap_policy_key`). `warnings` are Datasets
    warnings as JSON, and a row has at least one. `summed_reporters` is the evidence they rest on:
    the distinct sets of `overlapping_reporters` the values of the frame adding two or more of them
    add together, or none when a root version's warning raised them. A row whose sets were too
    large has their union, one set, which also warns under a policy naming two reporters no single
    value added together."""

    policy_key: str
    overlapping_reporters: frozenset[str]
    summed_reporters: frozenset[frozenset[str]]
    warnings: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class ReplayedFrame:
    """The frame stored under one replay key."""

    spec_id: str
    content_version: str


class RecipeReader(Protocol):
    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        """Return the pair's stored recipe, or `None` when it has none."""
        ...

    def read_run_warnings(self, *, spec_id: str, content_version: str) -> list[RunWarnings]:
        """Return every run warning row of the pair, oldest `recorded_at` first, then by
        `policy_key`, reading no recipe body."""
        ...


class RecipeStore(RecipeReader, Protocol):
    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None:
        """Return the frame stored under `replay_key`, or `None` when no recipe has it."""
        ...


_READ_RECIPE = (
    "SELECT normal_form_hash, replay_key, recipe FROM datasets.frame_recipe "
    "WHERE subject_id = %s AND content_version = %s"
)


def _stored_sets(stored: object) -> frozenset[frozenset[str]]:
    """A run warning row's `summed_reporters`, a JSON array of arrays of reporters.

    Raises:
        ValueError: `stored` is not an array of arrays of strings.
    """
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
    """The recipe store over the Datasets database."""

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
"""Every run warning row of one pair, oldest `recorded_at` first, then by `policy_key`. The
table's key leads with the pair, so the read touches the pair's rows alone."""


def _run_warnings(row: Mapping[str, object]) -> RunWarnings:
    """A `_READ_RUN_WARNINGS` row as `RunWarnings`."""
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
