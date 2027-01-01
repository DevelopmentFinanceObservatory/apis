from __future__ import annotations

import hashlib
import json
import pickle
import re
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import cast

import pyarrow as pa

from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.output_options import movable_totals_roles
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    CitationModel,
    CitationSource,
    FactsKey,
    facts_row_under,
    linked_move_facts,
)
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.collapse import STAT_VAR_REF_PREFIX
from dfo_apis.datasets.render.renditions import (
    DATA_LAYOUT_VERSION,
    FRAME_LAYOUT,
    LAYOUT_KEY,
    RENDITION_KEY,
    is_canonical_frame_rendering,
)
from dfo_apis.datasets.render.reshape import (
    FORMAT_WRITERS,
)
from dfo_apis.datasets.versions.storage.version_store import enriched_rendering_key
from dfo_apis.datasets.wire.records.artifact_delivery import (
    FRAME_FILE_KIND,
    STATISTICS_FILE_KIND,
    artifact_download_path,
    artifact_file_name,
)
from dfo_apis.datasets.wire.records.versions import carries_party_kind
from dfo_apis.stores.artifacts.store import StoredArtifact
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.materialise.download.bundle import (
    SourceProvenance,
)
from dfo_data_tools.materialise.download.bundle_sources import source_provenance
from dfo_data_tools.materialise.output.formats import (
    Rendering,
    Sink,
    Table,
    WrittenArtifact,
)
from dfo_data_tools.materialise.output.projection import PriceBasis
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError


def bundle_sources(
    provenance_refs: Sequence[str], citations: Mapping[str, CitationSource]
) -> tuple[SourceProvenance, ...]:
    return tuple(
        source_provenance(
            ref,
            cited.model_dump(mode="json") if (cited := citations.get(ref)) is not None else None,
        )
        for ref in dict.fromkeys(provenance_refs)
    )


def _source_names(sources: Sequence[SourceProvenance]) -> list[str]:
    return list(dict.fromkeys(source.name for source in sources))


def cited_source_names(
    provenance_refs: Sequence[str], citations: Mapping[str, CitationSource]
) -> list[str]:
    """Bundle headings and download file names derive from these. A ref the citation lacks stands as
    its name.
    """
    return _source_names(bundle_sources(provenance_refs, citations))


def stored_artifact_file_name(
    location: StoredArtifactLocation,
    *,
    citation: CitationModel,
    prepared_at: datetime,
    content_version: str,
) -> str:
    """Names a linked artefact as the mint names it."""
    refs = [source.ref for source in citation.sources]
    return artifact_file_name(
        source_names=cited_source_names(refs, citation.sources_by_ref()),
        prepared_at=prepared_at,
        content_version=content_version,
        media_type=location.media_type,
        rendering=location.rendering,
        kind=_file_kind(location.rendering),
        shape=_file_shape(location.rendering),
    )


def _file_kind(rendering: Mapping[str, object]) -> str | None:
    if is_statistics_rendering(rendering):
        return STATISTICS_FILE_KIND
    if is_canonical_frame_rendering(rendering):
        return FRAME_FILE_KIND
    return None


_SHAPE_WORD = re.compile(r"[a-z][a-z0-9]{0,15}")


def _file_shape(rendering: Mapping[str, object]) -> str | None:
    """The file-name token of a requested rendering, `None` for the default long table. The hash
    tells two renderings apart and omits the render format salt, so a name survives a format
    change.
    """
    if _file_kind(rendering) is not None:
        return None
    shaping = {
        key: value
        for key, value in rendering.items()
        if key not in ("format", "bundle", RENDITION_KEY)
        and not (key == LAYOUT_KEY and value == DATA_LAYOUT_VERSION)
    }
    if not shaping:
        return None
    words = [
        value if isinstance(value, str) and _SHAPE_WORD.fullmatch(value) else key
        for key, value in sorted(shaping.items())
    ]
    canonical = json.dumps(shaping, sort_keys=True, default=str)
    return "-".join([*words, hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:6]])


def stored_artifact_entry(
    location: StoredArtifactLocation,
    *,
    subject_id: str,
    content_version: str,
    enrichment_digest: str | None,
    facts_key: FactsKey | None = None,
) -> ArtifactEntryModel:
    """`enrichment_stamp` is stated only for a file linked under the key the serving digest salts,
    since no other key says which index rendered it. Facts are those stored under `facts_key`.
    """
    stamped = (
        enrichment_digest is not None
        and carries_party_kind(location.rendering)
        and location.rendering_key == enriched_rendering_key(location.rendering, enrichment_digest)
    )
    states = facts_key is not None and states_rendered_move_facts(location.rendering)
    row = facts_row_under(location.move_facts, facts_key) if states else None
    return ArtifactEntryModel(
        artifact_digest=location.artifact_digest,
        rendering=dict(location.rendering),
        bytes=location.size_bytes,
        media_type=location.media_type,
        # The manifest uses first-sighting time. Retention uses this tier's `stored_at`.
        created_at=location.created_at.isoformat(),
        tier=location.tier,
        url=artifact_download_path(
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
        ),
        enrichment_stamp=enrichment_digest if stamped else None,
        move_facts=linked_move_facts(
            row, subject_id=subject_id, artifact_digest=location.artifact_digest
        ),
        move_facts_stamp=facts_key.stamp if facts_key is not None and row is not None else None,
        move_facts_judged=facts_key.judged if facts_key is not None and states else None,
    )


def states_rendered_move_facts(rendering: Mapping[str, object]) -> bool:
    return (
        rendering.get(LAYOUT_KEY) == FRAME_LAYOUT
        and rendering.get("format") == "parquet"
        and not rendering.get("bundle")
    )


def write_data(
    chunks: Iterable[Table],
    *,
    options: MintOptions,
    rendering: Rendering,
    sink: Sink,
    totals: Callable[[], Iterable[Table]] | None,
    observe: Callable[[pa.Table], None] | None = None,
) -> WrittenArtifact:
    """Writes one data file in `options.format`. XLSX writes `totals` on its second sheet, and
    Parquet calls `observe` per row group.
    """
    extras: dict[str, object] = {}
    if options.format == "xlsx":
        extras["totals"] = totals
    elif options.format == "parquet":
        extras["observe"] = observe
    return FORMAT_WRITERS[options.format](chunks, rendering=rendering, sink=sink, **extras)


def refuse_composite_without_index(
    provenance_refs: Sequence[str], *, code_index: CodeIndex | None
) -> None:
    if code_index is not None:
        return
    composites = sorted({ref for ref in provenance_refs if ref in DECLARED_COMPOSITES})
    if composites:
        raise MaterialisationUsageError(
            f"a render of the composites {composites!r} needs the code index to name them"
        )


def commit_stored(
    stored: StoredArtifact,
    *,
    media_type: str,
    rendering: Mapping[str, object],
    subject_id: str,
    content_version: str,
) -> ArtifactEntryModel:
    """Takes a committed sink result, so streaming writes do not buffer the whole artefact."""
    return ArtifactEntryModel(
        artifact_digest=stored.digest,
        rendering=dict(rendering),
        bytes=stored.size_bytes,
        media_type=media_type,
        created_at=datetime.now(UTC).isoformat(),
        tier="working",
        url=artifact_download_path(
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=stored.digest,
        ),
    )


def axis_labels(code_index: CodeIndex | None) -> dict[str, dict[str, str]]:
    if code_index is None:
        return {}
    labels: dict[str, dict[str, str]] = {code_system: {} for code_system in code_index.declarations}
    for row in code_index.codes:
        if (by_dcid := labels.get(row.code_system)) is not None:
            by_dcid[row.dcid] = row.label
    return labels


def native_price_basis(
    code_index: CodeIndex | None,
    *,
    resolved_stat_var_refs: Sequence[str],
    shape_qualifier: str | None,
) -> Callable[[object], PriceBasis | None]:
    """The price basis of a native currency unit from the row's `StatVar`, else the shape's
    qualifier. The code index has CRS statistical variables only.
    """
    shape_basis = PRICES_BY_QUALIFIER.get(shape_qualifier) if shape_qualifier else None
    if code_index is None:
        return lambda _stat_var: shape_basis
    by_bare = {ref.removeprefix(STAT_VAR_REF_PREFIX): ref for ref in resolved_stat_var_refs}
    by_ref: dict[object, PriceBasis | None] = {
        by_bare[row.dcid]: PRICES_BY_QUALIFIER.get(row.measurement_qualifier or "")
        for row in code_index.statvars
        if row.dcid in by_bare
    }
    bases = set(by_ref.values())
    shared = next(iter(bases)) if len(bases) == 1 and len(by_ref) == len(by_bare) else shape_basis
    return lambda stat_var: by_ref.get(stat_var, shared)


_TOTALS_SPOOL_MEMORY_BYTES = 16 * 1024 * 1024

_TOTALS_FORMATS = frozenset(("csv", "xlsx"))


class TotalRows:
    """The total rows a long CSV or XLSX keeps out of its main table, spooled so they wait out the
    main table without filling memory. A CSV has no place for them and keeps none.
    """

    def __init__(self, *, roles: Sequence[str], keep: bool) -> None:
        self.roles = tuple(roles)
        # `render_and_store` closes the spool once the file is written.
        self._spool = (
            tempfile.SpooledTemporaryFile(max_size=_TOTALS_SPOOL_MEMORY_BYTES)  # noqa: SIM115
            if keep
            else None
        )

    @classmethod
    def for_render(
        cls,
        options: MintOptions,
        *,
        identity: object,
        entity_columns: Sequence[str],
        parties: Mapping[str, PartyRow],
        datasets: Collection[str],
    ) -> TotalRows | None:
        """`None` for a format whose main table keeps totals, a pivot, or a definition with no role
        that can have one.
        """
        if options.format not in _TOTALS_FORMATS or options.pivot is not None:
            return None
        if not isinstance(identity, Mapping):
            return None
        roles = movable_totals_roles(
            cast("Mapping[str, object]", identity),
            entity_columns,
            parties=parties,
            datasets=datasets,
        )
        if not roles:
            return None
        return cls(roles=roles, keep=options.format == "xlsx")

    def add(self, table: Table) -> None:
        if self._spool is None or not table.rows:
            return
        pickle.dump(table, self._spool, protocol=pickle.HIGHEST_PROTOCOL)

    def tables(self) -> Iterator[Table]:
        if self._spool is None:
            return
        self._spool.seek(0)
        while True:
            try:
                yield pickle.load(self._spool)
            except EOFError:
                return

    def close(self) -> None:
        if self._spool is not None:
            self._spool.close()
