from __future__ import annotations

import hashlib
import json
import pickle
import re
import tempfile
import zipfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast
from urllib.parse import urlencode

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
    ZIP_FIXED_DATE_TIME,
    RenderReads,
    known_labels,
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
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.materialise.download.bundle import ArtifactEntry as BundleArtifactEntry
from dfo_data_tools.materialise.download.bundle import (
    BundleContext,
    BundleLinks,
    CodeEntry,
    CompositeNote,
    MemberProvenance,
    SourceProvenance,
)
from dfo_data_tools.materialise.download.bundle_columns import (
    BundleCodes,
    TableScan,
    bundle_codes,
    column_docs,
    summary_line,
    year_window,
)
from dfo_data_tools.materialise.download.bundle_naming import heading, member_slugs, sources_slug
from dfo_data_tools.materialise.download.bundle_sources import source_provenance
from dfo_data_tools.materialise.output.formats import (
    DATA_SHEET_TITLE,
    TOTALS_SHEET_TITLE,
    Rendering,
    Sink,
    Table,
    WrittenArtifact,
    table_schema_for,
    write_csv,
)
from dfo_data_tools.materialise.output.projection import PriceBasis, axis_source_column
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.runtime.config import PublicSiteSettings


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
    honours those under the posted and the served id (`doors.snapshot.read_under_served_id`).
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
    key's stamp when a row is stored, facts or none, and the key's `judged` whether or not, so
    an analysis root's read of an entry with no row queues its refill
    (`operations.move_facts_refill`). With no key it includes none."""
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


def data_paths(
    member_sources: Sequence[Sequence[SourceProvenance]], *, format_: str
) -> tuple[str, ...]:
    """Each member's data file path, `data/<slug>.<format>`, slugged from its sources with
    `bundle_naming.member_slugs`, which keeps slugs distinct and clear of the codes table."""
    slugs = member_slugs([_source_names(sources) for sources in member_sources])
    return tuple(f"data/{slug}.{format_}" for slug in slugs)


def _sources_heading(names: Sequence[str], window: tuple[int, int] | None) -> str:
    if not names:
        return "Data"
    start, end = window if window is not None else (None, None)
    return heading(source_names=names, start_year=start, end_year=end)


def _member_provenance(
    *,
    spec_id: str,
    written: WrittenArtifact,
    frame: Table,
    rendering: Rendering,
    data_path: str,
    sources: Sequence[SourceProvenance],
    scan: TableScan,
    code_index: CodeIndex | None,
    description: str | None,
    composites: tuple[CompositeNote, ...],
) -> MemberProvenance:
    """One bundle member, titled by its sources and years, with each column documented from
    `scan`, naming the `composites` its rows include."""
    entry = BundleArtifactEntry(
        path=data_path,
        bytes=written.size_bytes,
        digest=written.digest,
        media_type=written.media_type,
        table_schema=table_schema_for(frame, rendering=rendering),
    )
    code_system_names = (
        {name: declaration.plain_name for name, declaration in code_index.declarations.items()}
        if code_index is not None
        else {}
    )
    return MemberProvenance(
        spec_id=spec_id,
        title=_sources_heading(_source_names(sources), year_window((scan,))),
        artifact=entry,
        sources=tuple(sources),
        columns=column_docs(scan, code_system_names=code_system_names, rendering=rendering),
        description=description,
        composites=composites,
    )


@dataclass(frozen=True)
class _TotalsFile:
    """A bundle's second CSV data file, with the total rows (`TotalRows`): its path, the
    written file, its scan and the first table written, which types its schema."""

    path: str
    written: WrittenArtifact
    scan: TableScan
    frame: Table


def _totals_path(data_path: str) -> str:
    """The totals file beside `data_path`: `data/<slug>-totals.<format>`."""
    stem, extension = data_path.rsplit(".", 1)
    return f"{stem}-totals.{extension}"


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


def write_totals_entry(
    zf: zipfile.ZipFile,
    totals: TotalRows,
    *,
    data_path: str,
    rendering: Rendering,
    scan: TableScan,
) -> _TotalsFile | None:
    """Writes the total rows as the CSV entry `_totals_path(data_path)` of `zf`, scanned by
    `scan`. `None`, writing nothing, when no row is a total."""
    if totals.first is None:
        return None
    path = _totals_path(data_path)
    with zf.open(
        zipfile.ZipInfo(path, date_time=ZIP_FIXED_DATE_TIME), mode="w", force_zip64=True
    ) as entry:
        written = write_csv(scan.observe(totals.tables()), rendering=rendering, sink=entry)
    return _TotalsFile(path=path, written=written, scan=scan, frame=totals.first)


_OBSERVATION_DESCRIPTION = "One row per observation."


def bundle_members(
    *,
    spec_id: str,
    written: WrittenArtifact,
    frame: Table,
    rendering: Rendering,
    data_path: str,
    sources: Sequence[SourceProvenance],
    scan: TableScan,
    options: MintOptions,
    code_index: CodeIndex | None,
    totals: TotalRows | None,
    totals_file: _TotalsFile | None,
    composites: tuple[CompositeNote, ...] = (),
) -> tuple[MemberProvenance, ...]:
    """The bundle's members: the data file, then the totals file when the total rows are
    written as one (`write_totals_entry`). Each description indicates where the total rows are,
    and the data file's says when it has no row because every row is a total. An XLSX file
    has both sheets, so when its data sheet has no row the totals sheet's first table
    types its schema."""
    if (
        options.format == "xlsx"
        and not frame.rows
        and totals is not None
        and totals.first is not None
    ):
        frame = totals.first
    main = _member_provenance(
        spec_id=spec_id,
        written=written,
        frame=frame,
        rendering=rendering,
        data_path=data_path,
        sources=sources,
        scan=scan,
        code_index=code_index,
        description=_data_description(
            options,
            scan=scan,
            totals=totals,
            totals_path=totals_file.path if totals_file is not None else None,
        ),
        composites=composites,
    )
    if totals_file is None:
        return (main,)
    return (
        main,
        _member_provenance(
            spec_id=spec_id,
            written=totals_file.written,
            frame=totals_file.frame,
            rendering=rendering,
            data_path=totals_file.path,
            sources=sources,
            scan=totals_file.scan,
            code_index=code_index,
            description=(
                "One row per observation of a total, a party that holds other parties' "
                "figures, such as a regional total. Adding these rows to those of "
                f"{data_path} counts those figures twice."
            ),
            composites=composites,
        ),
    )


def _data_description(
    options: MintOptions, *, scan: TableScan, totals: TotalRows | None, totals_path: str | None
) -> str | None:
    """What one row of the data file has, `None` for a pivot, which spreads observations
    across columns. With total rows set apart, it names where they are: `totals_path` for a
    CSV, the second sheet for an XLSX, whose `scan` covers both sheets."""
    if options.pivot is not None:
        return None
    if totals is None or not totals.rows:
        return _OBSERVATION_DESCRIPTION
    if totals_path is not None:
        if not scan.rows:
            return f"No rows: every observation is of a total, and the totals are in {totals_path}."
        return (
            "One row per observation of a party or a residual. The rows of totals are in "
            f"{totals_path}."
        )
    if scan.rows == totals.rows:
        return (
            f"No rows on the sheet {DATA_SHEET_TITLE}: every observation is of a total, and the "
            f"totals are on the sheet {TOTALS_SHEET_TITLE}."
        )
    return (
        f"One row per observation of a party or a residual, on the sheet {DATA_SHEET_TITLE}. "
        f"The rows of totals are on the sheet {TOTALS_SHEET_TITLE}."
    )


def table_scan(
    role_columns: Sequence[str], *, options: MintOptions, code_index: CodeIndex | None
) -> TableScan:
    """A scan of one data file written under `options`, told the pivot that shaped it and the
    axis code columns the file can have, each code taking its code system's plain name as its
    kind: `<code_system>` in long output and `stat_var_<code_system>` in pivot output."""
    pivot = options.pivot
    axis_kinds: dict[str, str] = {}
    if code_index is not None:
        for name, declaration in code_index.declarations.items():
            column = name if pivot is None else axis_source_column(name)
            axis_kinds[column] = declaration.plain_name
    return TableScan(
        role_columns=role_columns,
        axis_kinds=axis_kinds,
        pivot_index=pivot.index if pivot is not None else None,
        pivot_columns=pivot.columns if pivot is not None else None,
    )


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


def scanned_codes_table(
    scans: Sequence[TableScan],
    *,
    citations: Mapping[str, CitationSource],
    family: tuple[str, str] | None,
    code_index: CodeIndex | None,
    reads: RenderReads,
) -> BundleCodes:
    """The codes table of the scanned files. Cited sources take their cited names, a collapsed
    family's `(ref, label)` takes its label, and an axis code, in a cell or a pivot heading,
    takes its `dfo_data_tools.indexes.code_index` label, the name a long file's `<code_system>_label` cell has. The
    graph identifies every other code through the
    render's `reads`, so the read shares the render's deadline and makes none after a failed
    name read."""
    known = known_labels(citations, family, code_index=code_index)
    if code_index is not None:
        for scan in scans:
            codes = [code for column in scan.axis_kinds for code in scan.codes(column)]
            if scan.pivot_columns in scan.axis_kinds and scan.heading_kind is not None:
                codes.extend(scan.headings)
            for code in codes:
                if (row := code_index.code_by_dcid(code)) is not None:
                    known[code] = row.label
    return bundle_codes(scans, known_labels=known, lookup=reads.lookup)


def family(
    stat_var_ref: str | None, *, subject_id: str, subject_label: str | None
) -> tuple[str, str] | None:
    """The `(ref, label)` of `stat_var_ref`, the ref a collapse writes in `stat_var`, when it is
    the summed family's ref, `None` when it is absent or a member's ref, or without a label."""
    if stat_var_ref is None or subject_label is None:
        return None
    if stat_var_ref != f"{STAT_VAR_REF_PREFIX}{subject_id}":
        return None
    return stat_var_ref, subject_label


def _rebuild_request(spec: Mapping[str, object], options: MintOptions) -> dict[str, object]:
    """The `POST /api/datasets` body that mints a standalone definition again: its `spec_id`
    with the canonical definition, and these options."""
    return {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": spec.get("spec_id"), "definition": dict(spec)},
        "options": options.model_dump(mode="json", exclude_none=True),
    }


def _site_replayable(spec: Mapping[str, object]) -> bool:
    """Whether the website can open `spec`: its identity is a described arm, the only arm
    Search's `dataset_resubmit` replays."""
    return MemberQuery(cast("Mapping[str, object]", spec.get("identity", {}))).variable is None


def bundle_context(
    *,
    spec: Mapping[str, object],
    content_version: str,
    members: Sequence[MemberProvenance],
    scans: Sequence[TableScan],
    codes: Sequence[CodeEntry],
    options: MintOptions,
    prepared_at: datetime,
    site: PublicSiteSettings,
) -> BundleContext:
    """The bundle context of one version: headed and named by its distinct sources and years,
    summarised from `scans`, and linked under the public site. The website link (when
    `site.site_dataset_links` is on) goes only to a definition with a described identity: the
    website replays the identity through Search's `dataset_resubmit`, which refuses the pinned
    arm (`kind: "stat_var"`) that `statvar_set` mints."""
    subject_id = str(spec.get("spec_id"))
    names = _source_names([source for member in members for source in member.sources])
    origin = site.public_site_url
    site_link = (
        f"{origin}/data?{urlencode({'spec': subject_id, 'v': content_version})}"
        if site.site_dataset_links and _site_replayable(spec)
        else None
    )
    return BundleContext(
        heading=_sources_heading(names, year_window(scans)),
        summary=summary_line(scans, codes=codes),
        slug=sources_slug(names),
        version=content_version,
        prepared_at=prepared_at,
        site_url=origin,
        links=BundleLinks(
            version=f"{origin}/api/datasets/{subject_id}/{content_version}",
            latest=f"{origin}/api/datasets/{subject_id}",
            site=site_link,
        ),
        rebuild_request=_rebuild_request(spec, options),
        emit_v2_paths=site.emit_v2_paths,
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
    table without storing a large share of the data in memory. A bare CSV has no place for
    them and keeps none. `rows` counts the rows set apart either way, and `first` has the
    first non-empty table kept, which types the totals file's schema."""

    def __init__(self, *, roles: Sequence[str], keep: bool) -> None:
        self.roles = tuple(roles)
        self.rows = 0
        self.first: Table | None = None
        # The spool outlives this call: `render_and_store` closes it once the bundle is written.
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
        return cls(roles=roles, keep=options.bundle or options.format == "xlsx")

    def add(self, table: Table) -> None:
        if not table.rows:
            return
        self.rows += len(table.rows)
        if self._spool is None:
            return
        if self.first is None:
            self.first = table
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
