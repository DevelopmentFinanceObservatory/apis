"""Whether a calculation reads a source row that an operator named as wrong.

A version built before the row was named can still have it, so an analysis or a grouping compares
the rows of each base version under it before it publishes.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_apis.datasets.frames.withheld import matching_rows, of_sources, refused_rows
from dfo_apis.datasets.versions.manifests.description_facts import resolved_variables
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier, file_location
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import frame_entity_columns

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BaseVersion:
    """A version whose rows were read from a source."""

    trace: Mapping[str, object] = field(default_factory=dict)
    profile: Mapping[str, object] = field(default_factory=dict)
    file: tuple[Tier, str] | None = None
    v1: tuple[str, str] | None = None

    @property
    def variables(self) -> frozenset[str] | None:
        """`None` unless the profile says that the trace names every variable."""
        if self.profile.get("stat_vars_within_trace") is not True:
            return None
        return frozenset(variable for variable, _ in resolved_variables(self.trace)) or None


def refused_input(
    bases: Iterable[BaseVersion],
    entries: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> WithheldRows | None:
    """The first of `entries` that a stored row matches. A base that cannot be read counts as a
    match.
    """
    for base in bases if entries else ():
        variables = base.variables
        try:
            found = stored_row(base, entries, reads=reads, index=index)
        except (KeyError, ValueError, ObjectMissing):
            found = next(
                each
                for each in of_sources(entries, source_refs_of(base.trace), index)
                if variables is None or each.stat_var in variables
            )
            logger.warning(
                "The rows of an input (file %s) could not be read, so its calculation is refused "
                "for the row of %s named under %s",
                None if base.file is None else base.file[1],
                found.stat_var,
                found.version_id,
                exc_info=True,
            )
        if found is not None:
            return found
    return None


def stored_row(
    base: BaseVersion,
    entries: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> WithheldRows | None:
    return refused_rows(
        stored_rows(base, reads),
        entries,
        trace=base.trace,
        index=index,
        variables=base.variables,
    )


def stored_matches(
    base: BaseVersion,
    entries: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> Iterator[pa.Table]:
    for table in stored_rows(base, reads, values=True):
        yield matching_rows(table, entries, trace=base.trace, index=index)


def stored_rows(
    base: BaseVersion, reads: Mapping[Tier, NamedReads], *, values: bool = False
) -> Iterator[pa.Table]:
    """A `KeyError` says that `base` has no file, or that `reads` lacks its tier."""
    if base.file is None:
        raise KeyError("parquet")
    tier, name = base.file
    with reads[tier].open_reader(name) as stored:
        file = pq.ParquetFile(stored)
        names = file.schema_arrow.names
        compared = [STAT_VAR_COLUMN, *frame_entity_columns(names), TIME_PERIOD_COLUMN]
        columns = None if values else compared
        for batch in file.iter_batches(columns=columns):
            yield pa.Table.from_batches([batch])


def v2_base(version: v2_versions.Version) -> BaseVersion:
    return BaseVersion(
        trace=version.record.trace or {},
        profile=version.record.profile or {},
        file=file_location(version, "parquet") if "parquet" in version.files else None,
    )


def bases_under(tx: Transaction, content_versions: Iterable[str]) -> list[BaseVersion]:
    """The base versions under `content_versions`, at any depth and of either API.

    One `cv_` is read under each dataset that records it. What was made from a version with no
    record comes last.
    """
    bases: list[BaseVersion] = []
    made: list[tuple[BaseVersion, set[str]]] = []
    gone: set[str] = set()
    seen: set[str] = set()
    level = set(content_versions)
    while level:
        seen |= level
        below: set[str] = set()
        found: set[str] = set()
        for row in tx.fetch_all(_RECORDS_SQL, (sorted(level),)):
            found.add(cast(str, row["content_version"]))
            inputs = cast("list[str]", row["inputs"])
            below.update(inputs)
            tier = cast("str | None", row["tier"])
            base = BaseVersion(
                trace=_mapping(row["trace"]),
                profile=_mapping(row["output_profile"]),
                file=None if tier is None else (Tier(tier), cast(str, row["object_name"])),
                v1=(cast(str, row["subject_id"]), cast(str, row["content_version"])),
            )
            if inputs:
                made.append((base, set(inputs)))
            else:
                bases.append(base)
        for version_id, version in v2_versions.get_versions(tx, sorted(level - found)).items():
            found.add(version_id)
            below.update(version.inputs.values())
            if version.inputs:
                made.append((v2_base(version), set(version.inputs.values())))
            else:
                bases.append(v2_base(version))
        gone |= level - found
        level = below - seen
    return [
        *bases,
        *(BaseVersion() for _ in gone),
        *(base for base, inputs in made if inputs & gone),
    ]


_RECORDS_SQL = """
    SELECT v.subject_id, v.content_version, v.trace, v.output_profile, file.tier, file.object_name,
        ARRAY(
            SELECT v.base_content_version WHERE v.base_content_version IS NOT NULL
            UNION SELECT jsonb_array_elements_text(v.input_content_versions)
            UNION SELECT root -> 'dataset' ->> 'content_version'
            FROM datasets.frame_recipe r CROSS JOIN LATERAL
                jsonb_path_query(r.recipe, '$.roots[*]') AS root
            WHERE r.subject_id = v.subject_id AND r.content_version = v.content_version
            AND root -> 'dataset' ->> 'content_version' IS NOT NULL
        ) AS inputs
    FROM datasets.version_record v
    LEFT JOIN LATERAL (
        SELECT l.tier, l.object_name FROM datasets.version_artifact a
        JOIN datasets.artifact_location l ON l.artifact_digest = a.artifact_digest
        WHERE a.subject_id = v.subject_id AND a.content_version = v.content_version
        AND a.rendering = '{"format": "frame"}'::jsonb
        ORDER BY l.tier LIMIT 1
    ) AS file ON true
    WHERE v.content_version = ANY(%s)
    ORDER BY v.content_version, v.subject_id
"""


def _mapping(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}


__all__ = [
    "BaseVersion",
    "bases_under",
    "refused_input",
    "stored_matches",
    "stored_row",
    "stored_rows",
    "v2_base",
]
