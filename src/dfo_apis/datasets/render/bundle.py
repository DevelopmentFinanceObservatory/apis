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
    Manifest,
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
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.versions.storage.version_store import enriched_rendering_key
from dfo_apis.datasets.wire.records.artifact_delivery import (
    FRAME_FILE_KIND,
    STATISTICS_FILE_KIND,
    artifact_download_path,
    artifact_file_name,
)
from dfo_apis.datasets.wire.records.versions import carries_party_kind
from dfo_apis.stores.artifacts.errors import ArtifactRecordConflictError
from dfo_apis.stores.artifacts.store import ArtifactStore, StoredArtifact, Tier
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
    """The distinct sources of `provenance_refs`, in first-seen order."""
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
    """The distinct cited names of `provenance_refs` in first-seen order. A ref the citation
    lacks stands as its name. A version's bundle headings and download file names derive
    from these names."""
    return _source_names(bundle_sources(provenance_refs, citations))


def stored_artifact_file_name(
    location: StoredArtifactLocation,
    *,
    citation: CitationModel,
    prepared_at: datetime,
    content_version: str,
) -> str:
    """Name a linked artefact from its version's cited source names, `prepared_at` and
    `content_version`, as the mint names it.

    A definition's sources are its citation's. A ref the citation lacks stands as its name.
    """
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


def linked_under(manifest: Manifest, subject_id: str) -> Manifest:
    """`manifest` with every artefact's download link naming `subject_id`, the id the request
    named. A click on the link then checks the revocations the request honoured: a request
    naming the served id honours revocations under it, and a request naming a posted id
    honours those under the posted and the served id.
    """
    return manifest.model_copy(
        update={
            "artifacts": [
                artifact.model_copy(
                    update={
                        "url": artifact_download_path(
                            subject_id=subject_id,
                            content_version=manifest.content_version,
                            artifact_digest=artifact.artifact_digest,
                        )
                    }
                )
                for artifact in manifest.artifacts
            ]
        }
    )


def _file_kind(rendering: Mapping[str, object]) -> str | None:
    """The file-name kind of a linked artefact: the statistics file's or the canonical frame's,
    else `None` for a requested rendering."""
    if is_statistics_rendering(rendering):
        return STATISTICS_FILE_KIND
    if is_canonical_frame_rendering(rendering):
        return FRAME_FILE_KIND
    return None


# A text value identifies its field in a file name only when it is a short lowercase word.
_SHAPE_WORD = re.compile(r"[a-z][a-z0-9]{0,15}")


def _file_shape(rendering: Mapping[str, object]) -> str | None:
    """The file-name shape token of a requested rendering, `None` for the default long table
    and for a file with a `_file_kind`.

    The shaping fields are the rendering without the keys every requested rendering includes
    whatever its shape (`format`, `bundle`, a bundle's `RENDITION_KEY` and a bare file's
    `LAYOUT_KEY = DATA_LAYOUT_VERSION`), so the default table keeps its name. The token names
    each field in key order, by its value when that is a short lowercase word (`frame`, `incomplete`) and by its
    key otherwise (`columns`, `groupby`, `pivot`), then the first six hex characters of a
    SHA-256 over the fields' sorted JSON, so two renderings that differ in any field, such as two
    pivots on other axes, take two names: `pivot-1a2b3c`, `frame-4d5e6f`. The hash covers the
    fields alone and omits the `versions.RENDER_FORMAT` salt that `rendering_key` adds to a
    frame-layout file's key, so a file's name stays the same when its format changes."""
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
    """The manifest entry of one linked artefact location, with its stable download link.
    Building it signs nothing.

    `enrichment_digest` is the serving code index's (`CodeIndex.enrichment_digest`). The entry
    includes it as `enrichment_stamp` when the location is linked under the key it salts
    (`version_store.enriched_rendering_key`), which only a file with party-kind cells read
    under it is (`versions.link_digest`). A file linked under any other key states no
    stamp: the key does not say which index an older file was rendered under.

    `facts_key` is the serving key of the version's move facts: the serving code index's facts
    stamp and the digest of the version's judged inputs (`move_facts.stored_judged`). The
    entry of a file that states move facts (`states_rendered_move_facts`) includes the facts of
    the row stored for its bytes under that key (`manifest_models.facts_row_under`), with the
    key's stamp when a row is stored, facts or none, and the key's `judged` whether or not. With no key it includes none."""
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
        # The manifest uses first-sighting time. Retention uses this tier's `stored_at`, and
        # pinning does not reset creation time.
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
    """Whether a file of `rendering`, a linked file's, states move facts: a bare frame-layout
    Parquet file, as `states_move_facts` reads a rendering's options."""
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
    """Writes one data file in `options.format` with its writer in `FORMAT_WRITERS`, the one
    dispatch. An XLSX file writes `totals`, called once its data sheet is written, on its second
    sheet (`formats.write_excel`). A Parquet file calls `observe` with each row group's Arrow
    table (`formats.write_parquet`). The CSV writer takes neither."""
    extras: dict[str, object] = {}
    if options.format == "xlsx":
        extras["totals"] = totals
    elif options.format == "parquet":
        extras["observe"] = observe
    return FORMAT_WRITERS[options.format](chunks, rendering=rendering, sink=sink, **extras)


def refuse_composite_without_index(
    provenance_refs: Sequence[str], *, code_index: CodeIndex | None
) -> None:
    """Raise `MaterialisationUsageError` when `provenance_refs` name a declared composite
    (`dfo_data_tools.indexes.code_index.model.composites.DECLARED_COMPOSITES`) and there is no `dfo_data_tools.indexes.code_index` to name and
    describe it from."""
    if code_index is not None:
        return
    composites = sorted({ref for ref in provenance_refs if ref in DECLARED_COMPOSITES})
    if composites:
        raise MaterialisationUsageError(
            f"a render of the composites {composites!r} needs the code index to name them"
        )


def store_artifact(
    *,
    data: bytes,
    media_type: str,
    rendering: Mapping[str, object],
    subject_id: str,
    content_version: str,
    artifact_store: ArtifactStore,
    phase_name: str,
) -> ArtifactEntryModel:
    """Store `data` as a working-tier artefact, timing the write under `phase_name`."""
    with phase(phase_name):
        try:
            stored = artifact_store.put(data, tier=Tier.working)
        except ArtifactRecordConflictError as exc:
            # `ArtifactRecordConflictError` has typed subject/version fields. This call has both
            # values, which the mint classifier reads for its reconciliation log.
            exc.subject_id = subject_id
            exc.content_version = content_version
            raise
    return commit_stored(
        stored,
        media_type=media_type,
        rendering=rendering,
        subject_id=subject_id,
        content_version=content_version,
    )


def commit_stored(
    stored: StoredArtifact,
    *,
    media_type: str,
    rendering: Mapping[str, object],
    subject_id: str,
    content_version: str,
) -> ArtifactEntryModel:
    """Builds the `ArtifactEntryModel` of a committed `put` or `open_put` result, with its
    stable download link. Streaming writes pass the committed sink result directly, avoiding a
    whole-artefact buffer."""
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
    """Each declared code system's `{code dcid: label}`, the lookup a long output's axis label
    columns read (`dfo_data_tools.materialise.output.projection.plan_long_projection`)."""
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
    """The price basis of a native currency unit on a row, from the row's `stat_var`: the
    `measurementQualifier` the code index records for that `StatVar` (`PRICES_BY_QUALIFIER`).
    A summed family ref takes the basis every resolved `StatVar` shares, when the index knows
    them all and they agree. Any other row takes `shape_qualifier`, the identity shape's
    `measurementQualifier`, which every member shares. The code index has the CRS statistical variables
    only, so an observation group from another source gets its basis from the shape."""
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
"""Total rows held in memory before `TotalRows` moves them to a temporary file."""


_TOTALS_FORMATS = frozenset(("csv", "xlsx"))
"""The formats whose long output keeps total rows out of its main table."""


class TotalRows:
    """The total rows a long CSV or XLSX render keeps out of its main table
    (`dfo_data_tools.materialise.output.projection.split_totals`): the rows where one of `roles` has a party of
    kind `total`, its `<role>_kind` cell reading `total` or `whole total`. Parties and
    residuals stay in the main table.
    `roles` are the roles that can have a total
    (`dfo_apis.datasets.frames.output_options.movable_totals_roles`), the ones the options document's
    `long_layout_totals` names, read from the definition before the first chunk, since the
    layout streams.

    With `keep` set the rows are spooled, one pickled table per chunk, in memory up to
    `_TOTALS_SPOOL_MEMORY_BYTES` and in a temporary file beyond it, so they wait out the main
    table without storing a large share of the data in memory. An XLSX keeps them for its
    second sheet. A CSV has no place for them and keeps none."""

    def __init__(self, *, roles: Sequence[str], keep: bool) -> None:
        self.roles = tuple(roles)
        # The spool outlives this call: `render_and_store` closes it once the file is written.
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
        """The total rows of a render under `options`, or `None` for a format outside
        `_TOTALS_FORMATS`, a pivot, or a definition with no role that can have a total, read
        over the code index's `parties` and the provenances the definition read, `datasets`."""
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
        """The kept tables in the order they were added."""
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
