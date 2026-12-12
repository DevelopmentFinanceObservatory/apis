"""`LiveFrameStore` resolves frames from dataset snapshots and digest-verified artefacts.
It resolves best-effort labels for frames.

A published `ops_` frame's version stores only its lineage, so `load()` adds a citation as
`manifest["citation"]`. A frame whose recipe names roots that cite sources is cited as the
derived manifest cites it, its roots' citations merged (`dfo_apis.datasets.analysis.derived.recipe_citation`),
and those are filled as a dataset version's stored citation is. A frame with no recipe, or
whose roots cite nothing, is cited with the sources its `provenance` column names, read from
the graph. That read covers the first 300 distinct refs in row order. Later refs are cited by
their ref alone. A dataset version's stored citation is served with its empty documentation and licence fields
filled from a live read of the sources with an empty field
(`dfo_apis.datasets.versions.manifests.manifest.citation_healed_from`), as a Datasets bundle cites it; a stored
citation with every field set reads nothing. A frame that has a description record reads
every cited source, since its card words what each source's document says. Either citation
read documents each source it reads, one read per load, and the frame includes what each
source's document says, its publisher, last download and next release, as
`ResolvedFrame.source_documents`.

The label and citation graph reads stop at the earlier of two deadlines: the store's
`read_budget_seconds` from the start of `load()`, and the deadline a door sets with
`frame_reads_bounded_by` before it submits the job that calls `load()`. Each is less a grace of
one second or a tenth of its budget, whichever is smaller, so the graph reads stop before the
door's wait ends. A load whose graph label read or family definition read failed is not
cached, so the next load reads again. A quarantined family identity is a lasting state, so its
missing label is cached. The load that reads the labels stamps the frame with the graph
generation the read starts under and the build of the catalogue the load is bound to, with the
bound release (`ResolvedFrame.graph_generation`,
`ResolvedFrame.catalogue_build`), and the cached frame keeps
both, so a card's vocabulary revision names the read its labels came from. A cached frame's
words, its labels, its anchor's left-out labels, its citation and its source documents, are
read again from its cached bytes once the graph generation or the bound catalogue build moves
past those stamps, or once they are older than that generation's graph cache lifetime (a day
for a known generation, an hour for an unknown one), as the graph client's caches expire.
A load that re-reads them stamps the frame afresh. A re-read whose label, left-out label or
citation read fails keeps the cached words and their stamps and is tried again once
`_RECHECK` has passed. Cards keep the cached wording in the meantime, even if an
intervening load retries a citation or a record. A card revision
already issued keeps the description it was issued with.

With a `recipe_reader`, `load()` reads a published `ops_` frame's recipe and attaches its
replay key as `ResolvedFrame.replay_key` and its `anchor` as `ResolvedFrame.anchor`: the period "latest" identifies for that frame and the observation groups the rule
left out. A left-out observation group is absent from the derived frame, so its label is built here
from its coordinates as an observation group label is, through the same graph and family reads as the
frame's refs, with the raw ref where they have no name. A recipe that states a label keeps
it. Stored coordinates that name no observation groups are labelled by their raw content, so no stored
recipe fails a load. A frame with no recipe, or a recipe with a null anchor, loads with no anchor.

With a `description_reader`, `load()` reads the version's description record and attaches it as
`ResolvedFrame.description_record`. A version with no record yet loads with none, and a load
`_RECHECK` (a minute) or more later reads the record again, as it does for a
computed version's record with `steps: null`, which a later publish fills. A failed record
read raises `DatasetsStoreUnavailable`, as a failed version read does, so no frame loads
without the record its version has. A stored record that fails validation is logged as an
error, and its frame loads and is cached with none.

A computed version's record identifies the versions it was computed from. The load that reads the
record reads theirs too, in one batched read (`DescriptionReader.read_descriptions`), and
attaches them as `ResolvedFrame.input_records`, so a card identifies each input by its title. The
refs each input's title names (`dfo_apis.datasets.versions.manifests.description_steps.title_named`) join the frame's
label read under their bare dcids, within the label read's cap. An input with no record yet
is left out, and an input record with `steps: null` is stored, and either leaves the frame's
record not final, so a later load reads the inputs again. A
failed input read raises as a failed record read does.

The other refs a card's description of the version labels, such as the variables a step summed
or chose between (`dfo_apis.datasets.versions.manifests.description_steps.graph_named_refs`, without dimension
values), are read in a separate label read, beside the frame's, in step order and under
their cap (`_DESCRIPTION_LABEL_CAP`), and stop at a share of the load's time
(`_DESCRIPTION_READ_SHARE`) of the time left when the read starts, so the reads after them keep
theirs. A failure or deadline in that read, or an answer that leaves refs unread past its probe
budget, costs only the refs it left unread: the frame keeps its labels and is cached, a load
once `_RECHECK` has passed reads only those refs again and names the computed variables afresh
from them, and a refresh keeps the labels the cached frame had for those refs alone. A ref the
read confirms the graph names nothing for is final: it is not read again, and loses any label a
refresh kept for it. A card words a ref no read labelled with the label its record kept at
mint.

A version's warnings identify the bound entities and group members with no data,
the entities omitted during conversion, and the observation groups and provenances
the registry withheld. A stored warning's message may name
none of them (`dfo_data_tools.assembler.mint.provenance.warned_refs`, `dfo_data_tools.assembler.mint.provenance.warned_provenance_refs`). The
entities, members and observation groups have no row, so their refs join the frame's label read ahead of
its refs. A provenance is named as a source citation names it (`read_source_citations`):
use its catalogue row, its parent Dataset's name or the provenance's name, in that order. A card names them all by
label.

A decoded `stat_var_<code_system>` column has code dcids (`dfo_apis.datasets.frames.decode`). Each is
labelled from the code index (`_code_labels`), with no graph read and outside the label read's
caps, so an observation group split by a breakdown is named by the code's label.

A frame's continuation (`ResolvedFrame.continuation`, `dfo_data_tools.assembler.core.frame_view.frame_continuation`)
comes from its stored version alone: a dataset version's `trace.continuations`, or the
`continuations` a computed version stored when it was published, inherited from the versions it
was computed from, so a derived frame over an observation group its source's estimates continue groups
those rows into one observation group, as the root does, from its first load. Description records arriving
later do not change it. A computed version published without steps stores the continuations its
lineage gives, and the publish that fills its steps replaces them with those its retrieved
versions give; its record has `steps: null` until then, so a cached frame of it is read again
at most once per `_RECHECK`, and a load that finds the stored continuations changed computes the
structural view again. A computed version published before continuation storage marks them unknown (`continuations: null`, `dfo_data_tools.assembler.core.frame_view.continuation_known`) until the
`backfill-descriptions` task fills them; it loads ungrouped meanwhile, and its cached frame is not
final, so it is read again at most once per `_RECHECK` and groups once the backfill lands.

A computed version's rows sit under variables the graph does not have, which its record names
(`_computed_labels`). A step that writes a new variable names it in `stat_var`, and the variable
takes the name of that step's output (`dfo_data_tools.description.text.steps_text.step_output_names`), each input
named by its title (`dfo_data_tools.description.text.compose.version_title`) as the card's description names it. A
variable no step names takes the name `dfo_data_tools.description.text.steps_text.composed_names` words from the
record's `computed.composed` entry, a body stored before steps named their variables. A
version with no record, before the backfill describes it or after its publish could not,
words the composed variables in its stored lineage (`composed_stat_vars`) the same way. A
variable named by neither keeps its ref. The graph read leaves out the variables the record
names and reads the variables of composed entries' sides first, so the entries' sides are
labelled in the same read. A record that arrives or changes after the first load re-reads all
the frame's labels as the first load reads them, under a fresh generation stamp. That load
re-reads the frame's other words too, so a record arriving on a frame cached without one
widens its citation read to every cited source. When its label read fails, the new record is
cached with its names over the labels the frame had, under the old stamps, and both the
record and the words are read again once `_RECHECK` has passed. A name of two sides keeps both
sides and the word between them within `LABEL_MAX` characters
(`dfo_data_tools.assembler.catalogue.limits.joined_label`), and each name is capitalised and cut to `LABEL_MAX`
characters.

`load()` reads a version's stored frame (`dfo_apis.datasets.render.renditions.servable_frame_location`): its
canonical frame, Parquet, built into the parsed frame1 document the assembler reads
(`dfo_data_tools.materialise.output.formats.canonical_frame_document`), or for a version with only a frame1
document, that document. Distinct cells of the built document are shared objects, so a
250,000-row frame costs far less resident memory than a parsed frame1 document. A canonical
frame of more rows than `PUBLISH_MAX_ROWS` (250,000) refuses `missing_rendering`. A dataset
version, whose facts record `coverage.rows`, refuses on that count before its object is
fetched, which bounds the bytes and documents in one load. A published `ops_` frame,
whose lineage records no count, is fetched whole and refuses on its Parquet footer's count
before its rows are decoded, which bounds the document; the publish door bounds its rows at
the write.

`load()` caches resolved frames by `(spec_id, content_version)` up to 64 MiB, a canonical frame
counted at its estimated resident size (`_document_bytes`) and a frame1 document at its byte
length. A pair keeps
its first recipe, so the anchor is cached with the frame. A derived frame cached before it had a
recipe is marked so, and each later load reads the recipe again until one exists. A load whose
citation or documentation read failed is cached too, with the citation that read left, and a
load once `_RECHECK` has passed re-runs only the citation read, until one completes, so a
failing read costs at most one read a minute and never refetches the frame bytes. A cached
frame without a final description record is read the same way, at most once
per `_RECHECK`: a load that late reads only the record, and the labels it names,
until the record is final. One load at a time refreshes a cached frame. A load that finds it
refreshing waits for that load and serves what it cached, or, once its deadline passes,
the words the cache has. A load caches its result only over the entry it read, so it never
replaces a newer entry another load cached meanwhile. `load()` re-checks revocation and working-tier servability on every
call, cache hit or not, so a later takedown refuses the next load.

`load()` states the frame's rendering as `ResolvedFrame.rendering`. A dataset frame's is read
on every load from the version record and the files linked under it, the read the revocation
check makes (`dfo_apis.datasets.render.recorded_rendering.rendering_of`, as `StoredRendering.to_record`), since
a later fetch can link a file of another rendering under the same version. A version whose
records do not say has none. A derived frame has none: its recipe row in the recipe store has
its identity, which the render routes read there (`dfo_apis.presentation.doors.render`).

`pin()` records a presentation reference and promotes working artefacts to pinned. A derived
frame pins with the root versions its recipe names, and theirs in turn, by the rule
`LiveFrameStore.pin` states: the frame itself must pin, and each root pins while it is still available. A
derived frame with no recipe that a reference already names pins alone, and once a recipe
is written for it a pin names the roots again (`LiveFrameStore._recipe_roots`).
Each new pinned copy, the frame's or a root's, is admitted by
`dfo_apis.datasets.admission.retention_admission.copy_to_pinned` against the store's limit ledger, and a
copy skipped because its frame is pinned already spends nothing.
"""

from __future__ import annotations

import datetime
import logging
import threading
import time
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    UNIT_COLUMN,
)
from dfo_frame_grammar.grammar import (
    STAT_VAR_REF_PREFIX,
)
from pydantic import MISSING, ValidationError

from dfo_apis.datasets.admission.allowance import AllowanceExhausted, SharedAllowanceLedger
from dfo_apis.datasets.admission.retention_admission import (
    CopyClaimUnsettled,
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
    copy_to_pinned,
)
from dfo_apis.datasets.analysis.derived import recipe_citation, served_run_warnings
from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
from dfo_apis.datasets.analysis.recipes.forms import RecipeRecord
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.render.recorded_rendering import RenderingNotRecorded, rendering_of
from dfo_apis.datasets.render.renditions import servable_frame_location
from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.datasets.versions.manifests.description_record import (
    served_record,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    composed_variables,
    graph_named_refs,
    step_named_refs,
    title_named,
)
from dfo_apis.datasets.versions.manifests.manifest import (
    HEALED_FIELDS,
    build_citation,
    citation_healed_from,
    version_document,
)
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.models.manifest import CitationModel
from dfo_apis.datasets.wire.records.subject_ids import served_subject_ids
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    ArtifactReferenceWriter,
    FrameLineage,
    ManifestFacts,
    ServableVersion,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    read_servable_version,
)
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX, joined_label
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.frame_view import (
    compute_structural_view,
    continuation_known,
    dimension_columns,
    facet_dimension_names,
    frame_continuation,
)
from dfo_data_tools.assembler.core.ports import (
    TRANSIENT_FRAME_REASONS,
    Continuation,
    FrameRef,
    FrameUnavailable,
    LeftOutSeries,
    ResolvedFrame,
    RollingAnchor,
    StructuralView,
)
from dfo_data_tools.assembler.intents.bind import role_columns, series_label
from dfo_data_tools.assembler.mint.provenance import warned_provenance_refs, warned_refs
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.read_tally import tallying_reads
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.description.records.facts import ComposedVariable, DescriptionRecord
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.citation import figures_processed
from dfo_data_tools.description.text.compose import version_title
from dfo_data_tools.description.text.steps_text import (
    bound_entities,
    composed_names,
    step_output_names,
)
from dfo_data_tools.description.words.vocabulary import (
    SourceDocumentFacts,
    Vocabulary,
    build_vocabulary,
)
from dfo_data_tools.description.words.world_bank import WORLD_BANK_NAMESPACE
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, current_words_build
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.code_index.views.labels import family_label
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    STORED_FRAME_DECODE_ERRORS,
    canonical_frame_document,
    read_canonical_frame_table,
    read_frame1,
)
from dfo_data_tools.materialise.output.unit_cells import composed_unit_sides
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.provenance_doc import (
    SourceCitation,
    provenance_names,
    read_source_citations,
    unnamed_provenances,
)
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)
from dfo_data_tools.platform.wire.caller import Caller

__all__ = [
    "FRAME1_MEDIA_TYPE",
    "PRESENTATION_PIN_REFERENCE_KIND",
    "PRESENTATION_PRINCIPAL_PREFIX",
    "BytesPastBound",
    "DescriptionReader",
    "FrameRefusal",
    "LiveFrameStore",
    "RowsPastBound",
    "drawable_frame",
    "frame_reads_bounded_by",
    "frame_refusal",
    "input_versions",
    "recorded_frame_rows",
]

logger = logging.getLogger(__name__)

_FRAME_CACHE_MAX_BYTES = 64 * 1024 * 1024
"""Provisional (`limits.py`'s own naming-constant convention, mirrored here
rather than added there -- this bound is `presentation_store`'s own cache,
not an assembler-core resource maximum): total raw frame bytes this store's
per-instance cache holds before it evicts, oldest insertion first."""

_LABEL_RESOLUTION_CAP = 300
"""Distinct stat_var/entity/provenance refs `_resolve_labels` sends to
`GraphReader.node_arcs_many` in one `load()` call. A ref beyond this cap
keeps its raw-ref fallback rather than growing the batch further -- label
resolution's own contract already allows a partial map
(`dfo_data_tools.assembler.core.ports.ResolvedFrame.labels`: "may be partial") -- so a frame
with an unusually large distinct-ref count cannot threaten this door's own
read budget (`dfo_apis.presentation.config.PRESENTATION_FRAMES_TIMEOUT_SECONDS`,
default 30s)."""

_UNIT_LABEL_CAP = 100
"""Distinct unit dcid refs `_resolve_labels` adds to the same batch, after the
`_LABEL_RESOLUTION_CAP` dimension refs, so unit refs cannot crowd out stat_var, entity, or
provenance labels. A unit ref is a string `unit` cell or a string side of a composed unit. A
unit ref beyond this cap keeps its raw ref."""

_DESCRIPTION_LABEL_CAP = 300
"""Distinct refs a card's description labels (`graph_named_refs`), such as the variables a
step summed or chose between, that `_resolve_labels` reads in their own label read beside
the frame's, in step order (`step_named_refs`). A ref beyond this cap is worded by the label
its record kept at mint."""

_DESCRIPTION_READ_SECONDS = 10.0
_DESCRIPTION_READ_SHARE = 1 / 3
"""The description label read (`_described_labels`) stops at whichever comes first: the
load's deadline, `_DESCRIPTION_READ_SECONDS` after it starts, or `_DESCRIPTION_READ_SHARE` of
the load's time left when it starts. On the default 30 s load budget (29 s after the grace)
that is 9.7 s. The Datasets description door bounds the same label read, with its source
reads, at 10 s (`datasets_api.doors.description._GRAPH_READ_SECONDS`). A join of two
64-member sums sends three serial rounds: its 128 refs in three chunk POSTs at once, one
group retry of the refs answered empty, and one round of at most `_DESCRIPTION_PROBE_SLOTS`
probes, which leaves about 3 s a round on a cold graph. The anchor, World Development
Indicators and citation reads that follow keep two thirds of the load's time."""

_DESCRIPTION_PROBE_SLOTS = 8
"""Description label probes in flight at once, process-wide: half the 16 workers of the graph
client's shared probe pool, so description reads can never fill it ahead of a frame's row
probes or search's. A description read takes what is free when it starts, up to all of it."""

_GRAPH_BACKENDS = 2
"""The backends one graph read can span. `OriginGraphClient` gives each of its two backends a
read's whole `individual_probe_budget`, so a description read reserves this many probe slots
for each probe its budget allows."""


class _ProbeSlots:
    """A process-wide count of probe slots, which description label reads reserve while they
    run and return when they end."""

    def __init__(self, slots: int) -> None:
        self._lock = threading.Lock()
        self._free = slots

    @contextmanager
    def budget(self) -> Generator[int]:
        """The `individual_probe_budget` a read takes: the free slots divided among
        `_GRAPH_BACKENDS`, reserved for the block. If the result is zero, skip group
        retries and individual probes. The read fails with every empty dcid marked
        unread (`LiveFrameStore._described_labels`)."""
        with self._lock:
            budget = self._free // _GRAPH_BACKENDS
            self._free -= budget * _GRAPH_BACKENDS
        try:
            yield budget
        finally:
            with self._lock:
                self._free += budget * _GRAPH_BACKENDS


_DESCRIPTION_PROBES = _ProbeSlots(_DESCRIPTION_PROBE_SLOTS)

_DESCRIPTION_LABEL_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-description-labels"
)
"""Threads, process-wide, that run a load's description label read beside the frame's own
label read (`_label_refs`). A description read still queued when the frame's read ends is
cancelled and made on the load's own thread, so a busy pool delays no load beyond a serial
read."""

_CITATION_READ_CAP = 300
"""Distinct source refs `_cited_manifest` sends to `read_source_citations` in one `load()` call:
a derived frame's provenance refs in row order, a root frame's stored citation sources in their
order. On a derived frame a ref beyond the cap is cited by its ref alone, as a ref the graph does
not hold is. On a root frame a source beyond the cap keeps its stored fields and documents
nothing."""

_PROVENANCE_NAME_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-provenance-names"
)
"""Threads, process-wide, that read a load's provenance names beside its label read
(`_label_refs`). A name read still queued when the label read ends is cancelled and made on
the load's own thread, so a busy pool delays no load beyond a serial read."""

_RECHECK = datetime.timedelta(seconds=60)
"""How long a cached frame serves a description record that is not final, or words whose
refresh failed, before a load reads them again: at most one such read a minute for each frame,
however often it loads."""

_READ_BUDGET_SECONDS = 30.0
"""Default seconds a `load()` call may spend before its graph reads stop: the default of both
`PRESENTATION_COMPONENTS_TIMEOUT_SECONDS` and `PRESENTATION_FRAMES_TIMEOUT_SECONDS`, the doors
that call `load()`."""

PRESENTATION_PIN_REFERENCE_KIND = "presentation_draft"
"""This store's own `reference_kind` for `datasets.artifact_reference`
(migration `0007_artifact_references.sql`) -- that column is free text (its
own migration comment: "regardless of which reference_kind"), so this needs
no datasets-series migration to admit it, unlike the pin door's own `"pin"`
(`datasets_api.reference_store.PIN_REFERENCE_KIND`), a distinct kind: a
presentation component referencing a frame is a different fact from a
first-party principal pinning an artifact for its own retention."""

PRESENTATION_PRINCIPAL_PREFIX = "presentation:"
"""`pin()`'s own `datasets.artifact_reference.principal` prefix for a
`PRESENTATION_PIN_REFERENCE_KIND` reference -- the full principal is
`f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"`. Named so a reader of
the reference table (e.g. `LivePresentationStore
.list_orphaned_presentation_references`'s own caller) can invert it back to
a `component_id` without duplicating the literal."""

# A decoded code system's column (`stat_var_<code_system>`), whose cells are code dcids.
_AXIS_COLUMN_PREFIX = f"{STAT_VAR_COLUMN}_"

# Route `spec_` family refs to `_resolve_family_labels`.
# Graph refs use other prefixes.
_FAMILY_REF_PREFIX = "spec_"

# A published derived frame's spec id. Its version stores no citation.
_DERIVED_SPEC_PREFIX = "ops_"


_door_deadline: ContextVar[float | None] = ContextVar(
    "presentation_frame_read_deadline", default=None
)


def input_versions(record: DescriptionRecord) -> list[tuple[str, str]]:
    """The `(id, content_version)` of each version a computed version's record names as an
    input, once each, in its order: the inputs a card drawn from it is described with. An
    input recorded without an id, and every input of a dataset version's record, is left
    out."""
    if record.computed is None:
        return []
    return list(
        dict.fromkeys(
            (one.id, one.content_version) for one in record.computed.inputs if one.id is not None
        )
    )


class DescriptionReader(Protocol):
    """Reads versions' description records (`dfo_apis.datasets.versions.storage.description_store`)."""

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        """Return the version's record, or `None` when it has none.

        Raises:
            DatasetsStoreUnavailable: The store could not be read.
        """
        ...

    def read_descriptions(
        self, *, versions: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], DescriptionRecord]:
        """Return the records `versions` have, by `(id, content_version)`, in one read,
        leaving out a version that has none.

        Raises:
            DatasetsStoreUnavailable: The store could not be read.
        """
        ...


def _graph_deadline(seconds: float) -> float:
    """The absolute monotonic time `seconds` from now, less a grace of one second or a tenth of
    `seconds`, whichever is smaller."""
    return time.monotonic() + max(0.0, seconds - min(1.0, seconds * 0.1))


@contextmanager
def frame_reads_bounded_by(*, timeout_seconds: float) -> Generator[None]:
    """Bound the graph reads of every `LiveFrameStore.load()` run in this context, or in a copy
    of it such as `dfo_data_tools.platform.runtime.executor.submit_with_context` takes, to `timeout_seconds` from
    now, less the grace. A door enters it before it submits a job it waits `timeout_seconds`
    for."""
    token = _door_deadline.set(_graph_deadline(timeout_seconds))
    try:
        yield
    finally:
        _door_deadline.reset(token)


def drawable_frame(stored: ServableVersion, *, now: datetime.datetime) -> StoredArtifactLocation:
    """The servable stored frame of the version `stored` at `now`
    (`dfo_apis.datasets.render.renditions.servable_frame_location`), the one `LiveFrameStore.load` reads, for
    a dataset and an `ops_` version alike. The version is read already, so its revocation is
    settled.

    Raises:
        FrameUnavailable: `expired` when no location of the version is servable, as for a
            version whose working links aged out, and `missing_rendering` when no servable
            location has a canonical frame or a frame1 document.
    """
    version = stored.version
    if not stored.servable:
        raise FrameUnavailable(
            reason="expired",
            detail=(
                f"no servable artifact location for spec_id {version.subject_id!r} "
                f"content_version {version.content_version!r}"
            ),
        )
    canonical = servable_frame_location(stored.servable, now=now)
    if canonical is None:
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=(
                f"no servable stored frame for spec_id {version.subject_id!r} "
                f"content_version {version.content_version!r}"
            ),
        )
    return canonical


def _revoked(*, spec_id: str, content_version: str, reason: str | None) -> FrameUnavailable:
    """Build a revoked-frame refusal using the requested IDs, including when its base was
    revoked.
    """
    detail = f"{spec_id!r} at content_version {content_version!r} was taken down"
    if reason is not None:
        detail += f": {reason}"
    return FrameUnavailable(reason="revoked", detail=detail)


def _io_failure(
    *, action: str, digest: str, exc: Exception, retry_after_s: float | None = None
) -> FrameUnavailable:
    """Build a retryable I/O refusal that includes only the exception class."""
    return FrameUnavailable(
        reason="io",
        detail=f"{action} artifact_digest {digest!r} raised {type(exc).__name__}",
        retry_after_s=retry_after_s,
    )


# The errors Datasets refuses the same bytes by (`dfo_data_tools.materialise.output.formats.STORED_FRAME_DECODE_ERRORS`).
_MALFORMED_CONTENT = STORED_FRAME_DECODE_ERRORS

# How long a client waits before it retries a frame this instance had no memory to decode.
_DECODE_RETRY_AFTER_S = 30


@contextmanager
def _decoding(location: StoredArtifactLocation) -> Generator[None]:
    """Refuse what the block raises while it reads the content `location` names.

    The bytes are in memory and passed their digest check, so no failure to read them is a failed
    read. Malformed content refuses `missing_rendering`, logged with the traceback: the parsers'
    errors for bytes they cannot parse, and `FrameError` for content outside the grammar's
    forms. Any other exception is a defect, which reaches `internal_error` with a note naming the
    digest. `MemoryError`, which `pa.ArrowMemoryError` subclasses, says nothing about the bytes,
    so it refuses the retryable `io` and names a wait (`_DECODE_RETRY_AFTER_S`), since the next
    try needs memory this instance may not have."""
    try:
        yield
    except MemoryError as exc:
        raise _io_failure(
            action="decoding",
            digest=location.artifact_digest,
            exc=exc,
            retry_after_s=_DECODE_RETRY_AFTER_S,
        ) from exc
    except _MALFORMED_CONTENT as exc:
        logger.error(
            "artifact_digest %r did not decode as a frame: %s: %s",
            location.artifact_digest,
            type(exc).__name__,
            exc,
            exc_info=exc,
        )
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=(
                f"artifact_digest {location.artifact_digest!r} did not decode as a frame: "
                f"{type(exc).__name__}"
            ),
        ) from exc
    except (FrameUnavailable, BindingInvalid):
        raise
    except Exception as exc:
        exc.add_note(f"while reading artifact_digest {location.artifact_digest!r}")
        raise


def _structural_view(
    frame: Mapping[str, object],
    *,
    continuation: Continuation | None,
    location: StoredArtifactLocation,
) -> StructuralView:
    """`compute_structural_view` of the frame `location` stores, a function of its stored cells."""
    with _decoding(location):
        return compute_structural_view(frame=frame, continuation=continuation)


def _decode_frame(
    data: bytes, *, location: StoredArtifactLocation, max_rows: int
) -> tuple[Mapping[str, object], int]:
    """The frame1 document `data` has and the bytes the cache counts for it, `_document_bytes`
    of its rows and columns. Both stored forms read into a canonical frame table and build the
    document from it through `canonical_frame_document`, so their cells are shared alike: a
    canonical frame refused past `max_rows` on its Parquet footer (`frame_refusal`) before any
    row is decoded, then read by `read_canonical_frame_table`, the check Datasets reads one by,
    and a frame1 document through `dfo_data_tools.materialise.output.formats.read_frame1`, the one reader Datasets
    reads it by, which checks every cell. A frame1 document is not row-bounded: it predates
    canonical frames, and `dfo_apis.maintenance.frame1_backfill.run_backfill_frame1` gives such a version a
    canonical frame when this load reads that frame. `_decoding` refuses what does not
    decode."""
    with _decoding(location):
        if location.media_type == FRAME1_MEDIA_TYPE:
            table = read_frame1(data).table
        else:
            refusal = frame_refusal(location.media_type, data=data, max_rows=max_rows)
            if refusal is not None:
                raise _refused(location, refusal)
            table = read_canonical_frame_table(data)
        doc = canonical_frame_document(table)
    rows = cast("Sequence[Sequence[object]]", doc["rows"])
    return doc, _document_bytes(rows=len(rows), columns=len(cast("Sequence[str]", doc["columns"])))


@dataclass(frozen=True)
class RowsPastBound:
    """A canonical frame of `rows` rows, more than the `max_rows` the card load reads."""

    rows: int
    max_rows: int


@dataclass(frozen=True)
class BytesPastBound:
    """A frame1 document recorded at `size_bytes`, more than the `max_bytes` the card load
    decodes."""

    size_bytes: int
    max_bytes: int


type FrameRefusal = RowsPastBound | BytesPastBound
"""Why the card load refuses a stored frame (`frame_refusal`)."""


def frame_refusal(
    media_type: str,
    *,
    size_bytes: int | None = None,
    rows: int | None = None,
    data: bytes | None = None,
    max_rows: int = PUBLISH_MAX_ROWS,
    frame1_max_bytes: int = DEFAULT_FRAME1_DECODE_MAX_BYTES,
) -> FrameRefusal | None:
    """Why `LiveFrameStore.load` refuses a stored frame of `media_type`, or `None` when it reads
    it: the one admission check the load, `dfo_apis.maintenance.cli`'s `backfill-frame1` and its
    reference gate share. The defaults are the bounds the load runs with in production.

    A frame1 document is refused when `size_bytes`, its recorded size, passes
    `frame1_max_bytes`, and has no row bound. A canonical frame is refused when it has more
    than `max_rows` rows: by `rows`, a count its version records or the caller has, or else by
    the count the Parquet footer of `data`, its bytes, states, read before any row is decoded.
    Its size does not bound it.

    Raises:
        ValueError: A frame1 document is given no `size_bytes`.
        pa.ArrowException, OSError: `data`'s footer does not read as Parquet.
    """
    if media_type == FRAME1_MEDIA_TYPE:
        if size_bytes is None:
            raise ValueError("a frame1 document's admission needs its recorded size")
        if size_bytes > frame1_max_bytes:
            return BytesPastBound(size_bytes=size_bytes, max_bytes=frame1_max_bytes)
        return None
    if rows is None and data is not None:
        rows = pq.ParquetFile(pa.BufferReader(data)).metadata.num_rows
    if rows is not None and rows > max_rows:
        return RowsPastBound(rows=rows, max_rows=max_rows)
    return None


def _refused(location: StoredArtifactLocation, refusal: FrameRefusal) -> FrameUnavailable:
    """The `missing_rendering` the load answers for the stored frame at `location` that
    `frame_refusal` refuses."""
    match refusal:
        case RowsPastBound(rows=rows, max_rows=max_rows):
            detail = (
                f"artifact_digest {location.artifact_digest!r} holds {rows} rows, over the "
                f"{max_rows} rows Presentation loads"
            )
        case BytesPastBound(size_bytes=size_bytes, max_bytes=max_bytes):
            detail = (
                f"artifact_digest {location.artifact_digest!r} is a frame1 document of "
                f"{size_bytes} bytes, over the {max_bytes} bytes Presentation decodes"
            )
    return FrameUnavailable(reason="missing_rendering", detail=detail)


def recorded_frame_rows(stored: StoredVersion) -> int | None:
    """The row count a dataset version's facts record as `coverage.rows`, or `None` for a
    published frame's lineage, which records none."""
    if not isinstance(stored.facts, ManifestFacts):
        return None
    rows = stored.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None


_ROW_LIST_BYTES = 56
"""CPython's size of an empty list, the per-row container of a built document."""

_VALUE_CELL_BYTES = 32
"""The float or int a row's value cell holds, with its allocator overhead."""


def _document_bytes(*, rows: int, columns: int) -> int:
    """The estimated resident size of a built canonical frame document: per row, its list,
    one pointer per column and its value cell. Strings and units are shared across rows, so
    they add little at scale."""
    return rows * (_ROW_LIST_BYTES + 8 * columns + _VALUE_CELL_BYTES)


def _provenance_cells(
    *, columns: Sequence[str], rows: Sequence[Sequence[object]]
) -> frozenset[str]:
    """The provenance dcids the `provenance` column of `rows` has."""
    if PROVENANCE_COLUMN not in columns:
        return frozenset()
    index = columns.index(PROVENANCE_COLUMN)
    return frozenset(cast(str, row[index]) for row in rows if row[index] is not None)


# The `provenance` column is labelled like stat_var and entity refs. measurementMethod keeps raw
# refs. Unit dcid refs are labelled under their cap. Converted units do not need any label. A
# composed unit is labelled side by side, a string side as a unit ref and a `StatVar` side as a
# stat_var ref.
def _capped_refs(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    leading_refs: Sequence[str] = (),
    worded: Sequence[str] = (),
    named: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """The refs to label in `rows`, each mapped to the bare dcid a graph read takes: stat_var,
    entity, and provenance refs up to `_LABEL_RESOLUTION_CAP`, then unit dcid refs up to
    `_UNIT_LABEL_CAP`, each in row order. `leading_refs`, then the bare dcids in `worded`,
    then a composed unit's `StatVar` sides, count under the first cap ahead of the columns'
    refs, and a composed unit's string sides as unit refs. A ref in `named` is left out."""
    index_by_column = {column: position for position, column in enumerate(columns)}
    facets = facet_dimension_names()
    ref_columns = tuple(
        column
        for column in dimension_columns(columns=columns)
        if column not in facets or column == PROVENANCE_COLUMN
    )

    unit_parts: tuple[object, ...] = ()
    if UNIT_COLUMN in index_by_column:
        unit_index = index_by_column[UNIT_COLUMN]
        unit_parts = tuple(
            part
            for row in rows
            for part in composed_unit_sides(row[unit_index]) or (row[unit_index],)
        )

    # Keep frame refs as label keys. Graph calls use bare stat_var dcids. The sides of a
    # composed variable, the refs inputs' titles and steps' names word and the sides of a
    # composed unit come first, since each labels the whole card and frames have few of them.
    # A bare dcid is its key and strips to itself.
    leading = [*leading_refs, *worded]
    leading += [
        cast("Mapping[str, str]", part)["stat_var"]
        for part in unit_parts
        if isinstance(part, Mapping) and "stat_var" in part
    ]
    distinct: dict[str, str] = {
        ref: ref.removeprefix(STAT_VAR_REF_PREFIX) for ref in leading if ref not in named
    }
    for column in ref_columns:
        index = index_by_column[column]
        strip = column == STAT_VAR_COLUMN
        for row in rows:
            ref = row[index]
            if ref is None or ref in distinct or ref in named:
                continue
            distinct[cast(str, ref)] = (
                cast(str, ref).removeprefix(STAT_VAR_REF_PREFIX) if strip else cast(str, ref)
            )

    # Preserve row order when enforcing each cap. Later refs keep raw-ref fallbacks.
    capped = dict(tuple(distinct.items())[:_LABEL_RESOLUTION_CAP])
    unit_refs = dict.fromkeys(
        part for part in unit_parts if isinstance(part, str) and part not in capped
    )
    capped.update((ref, ref) for ref in tuple(unit_refs)[:_UNIT_LABEL_CAP])
    return capped


def _named_by_arcs(
    arcs_by_bare: Mapping[str, Mapping[str, Sequence[str]] | None],
    bare_to_refs: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """Each ref of `bare_to_refs` labelled by the `name` arcs of its bare dcid in
    `arcs_by_bare` (`label_or_self_name`). A dcid with no name labels none of its refs."""
    labels: dict[str, str] = {}
    for bare, arcs in arcs_by_bare.items():
        label = None if arcs is None else label_or_self_name(arcs.get("name", ()), bare)
        if label is None or bare not in bare_to_refs:
            continue
        for ref in bare_to_refs[bare]:
            labels[ref] = label
    return labels


def _described_refs(
    described: Sequence[str], *, read: Collection[str], named: Collection[str]
) -> tuple[str, ...]:
    """The bare dcids of `described` the description label read takes, in their order, up to
    `_DESCRIPTION_LABEL_CAP`: each once, less those the frame's read takes (`read`) and
    those present in `named`, either bare or as a `dcid:` ref."""
    kept = dict.fromkeys(
        ref
        for ref in described
        if ref not in read and ref not in named and STAT_VAR_REF_PREFIX + ref not in named
    )
    return tuple(kept)[:_DESCRIPTION_LABEL_CAP]


def _description_deadline(deadline: float) -> float:
    """The absolute monotonic time a description label read started now stops at
    (`_DESCRIPTION_READ_SHARE`), never after the load's `deadline`."""
    now = time.monotonic()
    share = max(0.0, deadline - now) * _DESCRIPTION_READ_SHARE
    return min(deadline, now + min(_DESCRIPTION_READ_SECONDS, share))


def _axis_positions(*, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> dict[int, str]:
    """The position of each decoded `stat_var_<code_system>` column of `rows` that has a code
    cell, mapped to its code system. Empty for a frame with no breakdown cell to label, which
    then reads no code index."""
    return {
        position: column.removeprefix(_AXIS_COLUMN_PREFIX)
        for position, column in enumerate(columns)
        if column.startswith(_AXIS_COLUMN_PREFIX)
        and any(isinstance(row[position], str) for row in rows)
    }


def _code_labels(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    index: Callable[[], CodeIndex],
) -> dict[str, str]:
    """The code index's label of each code dcid a decoded `stat_var_<code_system>` column of
    `rows` has (`dfo_apis.datasets.frames.decode`), the label the long layout's `<code_system>_label`
    writes. A breakdown cell is named so with no graph read and outside the label read's caps.
    `index` is called only when some such column has a code cell."""
    axes = _axis_positions(columns=columns, rows=rows)
    if not axes:
        return {}
    code_index = index()
    positions = [position for position, axis in axes.items() if axis in code_index.declarations]
    labels: dict[str, str] = {}
    for row in rows:
        for position in positions:
            cell = row[position]
            if (
                isinstance(cell, str)
                and cell not in labels
                and (code := code_index.code_by_dcid(cell)) is not None
            ):
                labels[cell] = code.label
    return labels


def _overlapping_under(
    doc: Mapping[str, object], *, index: Callable[[], CodeIndex]
) -> frozenset[str]:
    """The overlap policy a card counts the frame `doc`'s reporting organisations under
    (`reporter_counts.overlapping_reporters`), none for a frame with no reporter column.
    `index` is called only for a frame with one."""
    if REPORTING_ORGANISATION_COLUMN not in cast("Sequence[str]", doc["columns"]):
        return frozenset()
    return overlapping_reporters(index())


def _codes_by_label(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    index: Callable[[], CodeIndex],
) -> dict[str, dict[str, str]]:
    """For each decoded `stat_var_<code_system>` column of `rows`, each code dcid in that column by
    the code's label, for the labels no other code of the code system includes
    (`ResolvedFrame.codes_by_label`). A frame whose cells have labels has these, each naming
    one code. `index` is called only when some such column has a code cell."""
    axes = _axis_positions(columns=columns, rows=rows)
    if not axes:
        return {}
    code_index = index()
    by_label: dict[str, dict[str, str]] = {}
    for position, axis in axes.items():
        if axis not in code_index.declarations:
            continue
        held: dict[str, str] = {}
        for cell in dict.fromkeys(row[position] for row in rows):
            if not isinstance(cell, str) or (code := code_index.code_by_dcid(cell)) is None:
                continue
            carriers = [
                hit.dcid
                for hit in code_index.codes_by_text(code.label)
                if hit.code_system == axis and hit.label == code.label
            ]
            if carriers == [cell]:
                held[code.label] = cell
        if held:
            by_label[columns[position]] = held
    return by_label


def _composed(
    record: DescriptionRecord | None, *, stored: StoredVersion
) -> Sequence[ComposedVariable]:
    """The composed variables of a computed version: its record's `computed.composed` entries,
    or for a version with no record, those in the stored lineage under `composed_stat_vars`
    (`dfo_apis.datasets.versions.manifests.description_steps.composed_variables`), which a record is built from. A
    stored list that does not read as composed variables is logged and names none, so no
    stored lineage fails a load."""
    if record is not None:
        return (record.computed.composed or []) if record.computed is not None else []
    if not isinstance(stored.facts, FrameLineage):
        return []
    try:
        return composed_variables(stored.facts.composed_stat_vars) or []
    except (KeyError, TypeError, ValidationError):
        logger.warning(
            "Stored composed_stat_vars of spec_id %s content_version %s do not read as "
            "composed variables; naming them by ref",
            stored.subject_id,
            stored.content_version,
        )
        return []


def _settled(record: DescriptionRecord) -> bool:
    """Whether `record` has every member Datasets fills after the write. A computed record
    with `steps: null` does not, since a later publish fills its steps
    (`dfo_apis.datasets.versions.manifests.version_descriptions.PublishDescriber.settle`)."""
    return record.computed is None or record.steps is not None


def _named_refs(
    record: DescriptionRecord | None, *, composed: Sequence[ComposedVariable]
) -> Iterator[str]:
    """The `dcid:` refs of the variables a computed version names: each step's `stat_var` in
    its record and each of its `composed` entries' variable."""
    if record is not None and record.computed is not None:
        for step in record.steps or ():
            if step.stat_var is not MISSING:
                yield f"{STAT_VAR_REF_PREFIX}{step.stat_var}"
    for entry in composed:
        yield f"{STAT_VAR_REF_PREFIX}{entry.variable}"


def _step_entities(record: DescriptionRecord | None) -> Iterator[str]:
    """The bare dcids of the entities a computed version's steps record on their sides or
    narrow a side to (`bound_entities`), which a two-sided step names its sides by."""
    if record is not None and record.computed is not None:
        for step in record.steps or ():
            yield from bound_entities(step)


def _composed_sides(composed: Sequence[ComposedVariable]) -> list[str]:
    """The `dcid:` refs of the variables on the sides of `composed`, in entry order."""
    return [
        f"{STAT_VAR_REF_PREFIX}{ref}" for entry in composed for ref in (*entry.first, *entry.second)
    ]


def _source_documents(live: Mapping[str, SourceCitation]) -> dict[str, SourceDocumentFacts]:
    """What each documented source's document says, by provenance dcid, as the Datasets
    description door reads it: its publisher, its last download and its next release."""
    return {
        ref: SourceDocumentFacts(
            publisher=doc.source.ref if doc.source is not None else None,
            last_downloaded=doc.last_update,
            next_release=doc.next_expected_update,
        )
        for ref, cited in live.items()
        if (doc := cited.documentation) is not None
    }


def _documented(live: Mapping[str, SourceCitation]) -> bool:
    """Whether every documentation read behind `live` answered."""
    return not any(cited.documentation_read_failed for cited in live.values())


def _joined_within_label_max(first: str, joiner: str, second: str) -> str:
    """Two sides of a variable's name joined within `LABEL_MAX` (`joined_label`), so both
    sides and the joiner stay in the name."""
    return joined_label(first, second, joiner=f" {joiner} ")


def _dataset_rendering(
    frame_ref: FrameRef, *, servable: ServableVersion
) -> Mapping[str, object] | None:
    """The rendering a dataset frame's version record and linked files say it is, or `None`
    when they do not say (`RenderingNotRecorded`)."""
    try:
        rendering = rendering_of(
            spec_id=frame_ref.spec_id,
            version=servable.version,
            renderings=[
                location.rendering for location in (*servable.servable, *servable.aged_out)
            ],
        )
    except RenderingNotRecorded:
        return None
    return rendering.to_record()


def _left_out_label(coordinates: Mapping[str, str], *, labels: Mapping[str, str]) -> str:
    """An omitted observation group's label, built as in `dfo_data_tools.assembler.intents.bind.series_label`.
    Coordinates that have neither `stat_var` nor an entity role are labelled by their raw
    content, so a stored recipe never fails its frame's load."""
    columns = tuple(coordinates)
    if STAT_VAR_COLUMN in coordinates or role_columns(columns=columns):
        return series_label(coordinates=coordinates, columns=columns, labels=labels)
    return ", ".join(f"{column}={value}" for column, value in coordinates.items())


@dataclass(frozen=True, slots=True)
class _CachedFrame:
    """A cached load: the frame bytes' size, the resolved frame, when a load next retries a
    citation read that did not complete (`None` once one has), whether its anchor is final, when
    a load next reads its description record, and when its words were read. A citation read
    that failed, or whose documentation read failed, is retried once `_RECHECK` has passed, and
    the frame serves the citation that read left in between. The anchor of a derived frame is final
    once its recipe has been read, and that of any other frame always. The description record
    is final once a read finds every member Datasets fills later
    (`_description_records`), and always for a store with no description reader. No load reads
    a final record again (`None`). A load reads one that is not final once
    `_RECHECK` has passed since its last read. The frame's words are its labels,
    its anchor's left-out labels, its citation and its source documents, all read from the
    graph and the origin catalogue under the frame's stamps (`LiveFrameStore._words_stale`).
    `words_retry_at` is when a load next tries to refresh stale words whose last refresh
    failed, `None` when none has. `unread_described` has the refs a card's description labels
    that the last description label read left unread (`LiveFrameStore._read_described`).
    While any ref is unread, `ref_labels` keeps the labels from before the computed
    variables were named. A load from `described_retry_at` on reads only those refs again,
    under the frame's stamps, and names the computed variables afresh. A failed refresh puts
    the retry off with the words', so words gone stale on a moved graph generation or
    catalogue build are always refreshed whole first (`LiveFrameStore._words_stale`)."""

    size_bytes: int
    resolved: ResolvedFrame
    citation_retry_at: datetime.datetime | None
    anchor_final: bool
    description_recheck_at: datetime.datetime | None
    words_read_at: datetime.datetime
    words_retry_at: datetime.datetime | None = None
    unread_described: tuple[str, ...] = ()
    ref_labels: Mapping[str, str] | None = None
    described_retry_at: datetime.datetime | None = None

    def citation_due(self, now: datetime.datetime) -> bool:
        """Whether a load at `now` retries the citation read."""
        return self.citation_retry_at is not None and now >= self.citation_retry_at

    def description_due(self, now: datetime.datetime) -> bool:
        """Whether a load at `now` reads the description record again."""
        return self.description_recheck_at is not None and now >= self.description_recheck_at

    def described_due(self, now: datetime.datetime) -> bool:
        """Whether a load at `now` reads the refs in `unread_described` again."""
        return self.described_retry_at is not None and now >= self.described_retry_at


@dataclass(frozen=True, slots=True)
class _Words:
    """A frame's labels as `LiveFrameStore._resolve_labels` reads them: every label, the ref
    labels the computed variables' names were worded from, the World Development Indicators
    descriptions, whether the frame's reads succeeded, and the refs a card's description labels
    that their read left unread."""

    labels: dict[str, str]
    ref_labels: dict[str, str]
    descriptions: dict[str, str]
    resolved: bool
    unread: tuple[str, ...]


class LiveFrameStore:
    """`graph` supplies entity/provenance labels, and `None` disables them. `spec_reader`
    supplies family labels and the served id a frame ref's revocation check covers. `None`
    disables those labels and narrows the check to the ref's id. Every other dependency is
    required.
    `recipe_reader` supplies a derived frame's rolling anchor, and `None` loads every frame
    without one. `description_reader` supplies each version's description record, and `None`
    loads every frame without one. `allowances` is the ledger each new pinned copy `pin()` makes
    spends from. It has no default: `None` pins without spending, for an operator's import, and
    must be passed as such.
    `dfo_data_tools.indexes.code_index` and `measure_index` are fixed when given. Left out, each read takes the
    indexes the request reads (`get_index`, `get_measure_index`), which can change between
    requests. `now` supplies the clock for expiry checks and reference timestamps.
    `read_budget_seconds` bounds the graph reads of one `load()` from its start, as the module
    docstring describes, for a caller that does not set any door deadline. `frame_max_rows` bounds the
    rows of a canonical frame `load()` decodes, since the whole frame is built in memory. A
    larger frame refuses `missing_rendering`, before its object is fetched when the version's
    facts record its row count. `frame1_max_bytes` is Datasets' `frame1_decode_max_bytes`
    (`dfo_apis.datasets.runtime.config.Frame1DecodeSettings`), which bounds a frame1 document by its
    recorded size as a Datasets read bounds it. A larger document refuses
    `missing_rendering` before its object is fetched, so one stored document is served or
    refused by both surfaces alike.
    """

    def __init__(
        self,
        *,
        snapshots: SnapshotReader,
        artifacts: ArtifactStore,
        graph: GraphReader | None,
        reference_writer: ArtifactReferenceWriter,
        allowances: SharedAllowanceLedger | None,
        spec_reader: SpecReader | None = None,
        recipe_reader: RecipeReader | None = None,
        description_reader: DescriptionReader | None = None,
        code_index: CodeIndex | None = None,
        measure_index: MeasureIndex | None = None,
        now: Clock = utc_now,
        cache_max_bytes: int = _FRAME_CACHE_MAX_BYTES,
        read_budget_seconds: float = _READ_BUDGET_SECONDS,
        frame_max_rows: int = PUBLISH_MAX_ROWS,
        frame1_max_bytes: int = DEFAULT_FRAME1_DECODE_MAX_BYTES,
    ) -> None:
        self._snapshots = snapshots
        self._artifacts = artifacts
        self._graph = graph
        self._reference_writer = reference_writer
        self._spec_reader = spec_reader
        self._recipe_reader = recipe_reader
        self._description_reader = description_reader
        self._allowances = allowances
        self._given_code_index = code_index
        self._given_measure_index = measure_index
        self._now = now
        self._cache_max_bytes = cache_max_bytes
        self._read_budget_seconds = read_budget_seconds
        self._frame_max_rows = frame_max_rows
        self._frame1_max_bytes = frame1_max_bytes
        self._cache_lock = threading.Lock()
        self._cache: dict[tuple[str, str], _CachedFrame] = {}
        self._cache_bytes = 0
        self._refreshing: set[tuple[str, str]] = set()
        self._refresh_ended = threading.Condition(self._cache_lock)

    @property
    def _code_index(self) -> CodeIndex:
        return self._given_code_index if self._given_code_index is not None else get_index()

    @property
    def _measure_index(self) -> MeasureIndex:
        if self._given_measure_index is not None:
            return self._given_measure_index
        return get_measure_index()

    # -- FrameStore ---------------------------------------------------

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        # Recheck revocation and servability on every load. The cache keeps the frame bytes for
        # good and re-reads the frame's words and description record as they go stale.
        deadline = _graph_deadline(self._read_budget_seconds)
        door_deadline = _door_deadline.get()
        if door_deadline is not None:
            deadline = min(deadline, door_deadline)
        servable, canonical = self._resolve_canonical_location(frame_ref)
        if frame_ref.spec_id.startswith(_DERIVED_SPEC_PREFIX):
            return self._cached_or_resolved(
                frame_ref, stored=servable.version, canonical=canonical, deadline=deadline
            )
        rendering = _dataset_rendering(frame_ref, servable=servable)
        frame = self._cached_or_resolved(
            frame_ref,
            stored=servable.version,
            canonical=canonical,
            deadline=deadline,
            rendering=rendering,
        )
        # A file of another rendering linked under the version since the frame was cached. The
        # frame loaded afresh includes `rendering`, so the usual load returns the cached frame
        # itself and copies it only after such a link.
        return frame if frame.rendering == rendering else replace(frame, rendering=rendering)

    def _cached_or_resolved(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        deadline: float,
        rendering: Mapping[str, object] | None = None,
    ) -> ResolvedFrame:
        """Return `_cached_or_resolved_frame` with the stored `incomplete_after` in its
        manifest (`_with_stored_record`)."""
        frame = self._cached_or_resolved_frame(
            frame_ref, stored=stored, canonical=canonical, deadline=deadline, rendering=rendering
        )
        return self._with_stored_record(
            (frame_ref.spec_id, frame_ref.content_version), frame, stored
        )

    def _with_stored_record(
        self, cache_key: tuple[str, str], frame: ResolvedFrame, stored: StoredVersion
    ) -> ResolvedFrame:
        """`frame` with the `incomplete_after` its version stores, read with the version every
        load reads, and on the way out the reporter verdict its manifest serves
        (`_served_record`). A later mint of a dataset version replaces the first
        (`dfo_apis.datasets.versions.storage.version_store`), so a cached frame takes it on its next load, as it takes
        a version's changed continuations, and the cache keeps the frame that has it. The
        cache keeps the stored description record, so a recheck compares stored with stored,
        and every load states the verdict afresh: a backfill rewrites a dataset version's
        warnings and a run a computed version's run warning row. Neither reads a frame. A
        computed version's verdict reads its recipe and run warning rows in one store read."""
        held = stored.facts.incomplete_after
        record = None if held is None else [dict(entry) for entry in held]
        if frame.manifest.get("incomplete_after") != record:
            manifest = {k: v for k, v in frame.manifest.items() if k != "incomplete_after"}
            if record is not None:
                manifest["incomplete_after"] = record
            updated = replace(frame, manifest=manifest)
            entry = self._cache_get(cache_key)
            if entry is not None and entry.resolved is frame:
                self._cache_put(cache_key, replace(entry, resolved=updated), expected=entry)
            frame = updated
        described = self._served_record(
            frame.description_record,
            stored=stored,
            frame_ref=FrameRef(spec_id=cache_key[0], content_version=cache_key[1]),
        )
        if described is frame.description_record:
            return frame
        return replace(frame, description_record=described)

    def _cached_or_resolved_frame(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        deadline: float,
        rendering: Mapping[str, object] | None = None,
    ) -> ResolvedFrame:
        """The cached frame while it is fresh, else the frame `_resolve` loads or refreshes,
        a frame loaded afresh with `rendering`."""
        cache_key = (frame_ref.spec_id, frame_ref.content_version)
        cached = self._cache_get(cache_key)
        if cached is None:
            return self._resolve(
                frame_ref,
                stored=stored,
                canonical=canonical,
                cached=None,
                deadline=deadline,
                rendering=rendering,
            )
        if self._fresh(cached, now=self._now()):
            return cached.resolved
        with self._refresh_turn(cache_key, deadline=deadline) as turn:
            if not turn:
                # Another load's refresh of this frame outlasted this load's budget, so this
                # load serves the words the cache has, as a failed refresh does.
                return cached.resolved
            # A load that waited takes the entry the refresh before it left.
            cached = self._cache_get(cache_key)
            if cached is not None and self._fresh(cached, now=self._now()):
                return cached.resolved
            return self._resolve(
                frame_ref,
                stored=stored,
                canonical=canonical,
                cached=cached,
                deadline=deadline,
                rendering=rendering,
            )

    def _fresh(self, cached: _CachedFrame, *, now: datetime.datetime) -> bool:
        """Whether a load at `now` serves `cached` as it stands, reading nothing."""
        return (
            not cached.citation_due(now)
            and cached.anchor_final
            and not cached.description_due(now)
            and not cached.described_due(now)
            and not self._words_stale(cached, now=now)
        )

    @contextmanager
    def _refresh_turn(self, cache_key: tuple[str, str], *, deadline: float) -> Generator[bool]:
        """Run one refresh of a cached frame at a time: wait until no other load refreshes the
        frame under `cache_key`, then have the turn for the body. Yields `False`, with no
        turn, when the wait reaches the monotonic `deadline` first."""
        with self._refresh_ended:
            turn = self._refresh_ended.wait_for(
                lambda: cache_key not in self._refreshing,
                timeout=max(0.0, deadline - time.monotonic()),
            )
            if turn:
                self._refreshing.add(cache_key)
        if not turn:
            yield False
            return
        try:
            yield True
        finally:
            with self._refresh_ended:
                self._refreshing.discard(cache_key)
                self._refresh_ended.notify_all()

    def _served_record(
        self, record: DescriptionRecord | None, *, stored: StoredVersion, frame_ref: FrameRef
    ) -> DescriptionRecord | None:
        """`record` with the reporter verdict the version's manifest serves, as the description
        door states it (`description_record.served_record`): a dataset version's stored
        warnings, which reads nothing, or a computed version's derived manifest warnings from
        its serving run row (`derived.served_run_warnings`), left as stored with no
        `recipe_reader`."""
        if record is None:
            return None
        facts = stored.facts
        if isinstance(facts, ManifestFacts):
            return served_record(record, warnings=facts.warnings)
        if self._recipe_reader is None:
            return record
        return served_record(
            record,
            warnings=served_run_warnings(
                self._recipe_reader,
                spec_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                serving_policy=overlapping_reporters(self._code_index),
            ),
        )

    def _resolve(
        self,
        frame_ref: FrameRef,
        *,
        stored: StoredVersion,
        canonical: StoredArtifactLocation,
        cached: _CachedFrame | None,
        deadline: float,
        rendering: Mapping[str, object] | None,
    ) -> ResolvedFrame:
        """Load the frame afresh when `cached` is `None`, or refresh what `cached` has that is
        due, and cache the result in place of `cached` if the cache still has it. A frame
        loaded afresh includes `rendering`."""
        cache_key = (frame_ref.spec_id, frame_ref.content_version)
        now = self._now()
        document = version_document(stored)
        if cached is None:
            refusal = frame_refusal(
                canonical.media_type,
                size_bytes=canonical.size_bytes,
                rows=recorded_frame_rows(stored),
                max_rows=self._frame_max_rows,
                frame1_max_bytes=self._frame1_max_bytes,
            )
            if refusal is not None:
                raise _refused(canonical, refusal)
            record, inputs, description_final = self._description_records(frame_ref)
            data = self._fetch_bytes(canonical)
            doc, size_bytes = _decode_frame(data, location=canonical, max_rows=self._frame_max_rows)
            continuation = frame_continuation(manifest=document)
            structural_view = _structural_view(doc, continuation=continuation, location=canonical)
            graph_generation, catalogue_build = self._read_under()
            words = self._resolve_labels(
                doc,
                record=record,
                composed=_composed(record, stored=stored),
                inputs=inputs,
                warned=warned_refs(manifest=document),
                warned_provenances=warned_provenance_refs(manifest=document),
                deadline=deadline,
            )
            frame = ResolvedFrame(
                frame_ref=frame_ref,
                frame=doc,
                structural_view=structural_view,
                continuation=continuation,
                manifest=document,
                labels=words.labels,
                descriptions=words.descriptions,
                retrieved_on=canonical.created_at.astimezone(datetime.UTC).date(),
                description_record=record,
                input_records=inputs,
                graph_generation=graph_generation,
                catalogue_build=catalogue_build,
                rendering=rendering,
                codes_by_label=_codes_by_label(
                    columns=cast("Sequence[str]", doc["columns"]),
                    rows=cast("Sequence[Sequence[object]]", doc["rows"]),
                    index=lambda: self._code_index,
                ),
                overlapping_reporters=_overlapping_under(doc, index=lambda: self._code_index),
            )
            citation_due, citation_retry_at, anchor_final = True, None, False
            recheck_at = (
                None
                if description_final and continuation_known(manifest=document)
                else now + _RECHECK
            )
            words_read_at = now
            labels_resolved, unread, ref_labels = words.resolved, words.unread, words.ref_labels
            described_read, described_retry_at = True, None
            refreshing = record_changed = False
        else:
            frame, size_bytes, labels_resolved = cached.resolved, cached.size_bytes, True
            unread, ref_labels = cached.unread_described, cached.ref_labels
            described_read, described_retry_at = False, cached.described_retry_at
            citation_due, citation_retry_at = cached.citation_due(now), cached.citation_retry_at
            anchor_final = cached.anchor_final
            recheck_at, words_read_at = cached.description_recheck_at, cached.words_read_at
            record, inputs = frame.description_record, frame.input_records
            if cached.description_due(now):
                record, inputs, description_final = self._description_records(frame_ref)
                recheck_at = (
                    None
                    if description_final and continuation_known(manifest=document)
                    else now + _RECHECK
                )
            record_changed = (record, inputs) != (frame.description_record, frame.input_records)
            continuation = frame_continuation(manifest=document)
            if continuation != frame.continuation:
                # The late steps of a version published without them replace its stored
                # continuations, in the write that fills its record's steps, and the backfill
                # fills those of a version recorded before versions stored them.
                frame = replace(
                    frame,
                    structural_view=_structural_view(
                        frame.frame, continuation=continuation, location=canonical
                    ),
                    continuation=continuation,
                )
            refreshing = not record_changed and self._words_stale(cached, now=now)
            if record_changed or refreshing:
                # Re-read every word of the cached frame under one stamp: its labels, its
                # anchor's left-out labels, and its citation and source documents, which a
                # record arriving widens to every cited source. The bytes stay cached.
                citation_due, anchor_final = True, False
                words_read_at = now
                graph_generation, catalogue_build = self._read_under()
                words = self._resolve_labels(
                    frame.frame,
                    record=record,
                    composed=_composed(record, stored=stored),
                    inputs=inputs,
                    warned=warned_refs(manifest=document),
                    warned_provenances=warned_provenance_refs(manifest=document),
                    deadline=deadline,
                )
                labels, descriptions, labels_resolved = (
                    words.labels,
                    words.descriptions,
                    words.resolved,
                )
                unread, ref_labels, described_read = words.unread, words.ref_labels, True
                if record_changed and not labels_resolved:
                    # The new record's names stand, over the cached labels of the refs the
                    # failed read left unlabelled. The cached stamps keep the words due.
                    labels = {**frame.labels, **labels}
                    descriptions = {**frame.descriptions, **descriptions}
                    graph_generation, catalogue_build = (
                        frame.graph_generation,
                        frame.catalogue_build,
                    )
                    words_read_at = cached.words_read_at
                elif unread:
                    # A failed description read keeps the labels the cached frame's good reads
                    # gave the refs it left unread.
                    kept = {ref: frame.labels[ref] for ref in unread if ref in frame.labels}
                    labels, ref_labels = {**kept, **labels}, {**kept, **ref_labels}
                frame = replace(
                    frame,
                    description_record=record,
                    input_records=inputs,
                    labels=labels,
                    descriptions=descriptions,
                    graph_generation=graph_generation,
                    catalogue_build=catalogue_build,
                )
            elif cached.described_due(now) and ref_labels is not None:
                # Only the refs the last description label read left unread are read again,
                # under the cached words' stamps, and the computed variables named afresh. A ref
                # the read confirms has no name drops the label a refresh kept for it.
                retried = unread
                read, unread = self._read_described(retried, deadline=deadline)
                nameless = set(retried).difference(read, unread)
                ref_labels = {
                    ref: label
                    for ref, label in {**ref_labels, **read}.items()
                    if ref not in nameless
                }
                composed = _composed(record, stored=stored)
                frame = replace(
                    frame,
                    labels={
                        **ref_labels,
                        **self._computed_labels(
                            record, composed=composed, inputs=inputs, labels=ref_labels
                        ),
                    },
                )
                described_read = True

        if not anchor_final:
            recipe, anchor, anchor_final, anchor_labelled = self._recipe_facts(
                frame, deadline=deadline
            )
            if recipe is not None and frame.replay_key is None:
                # A recipe written after the frame was cached names the roots it cites.
                citation_due = True
            frame = replace(
                frame, replay_key=recipe.replay_key if recipe is not None else None, anchor=anchor
            )
            labels_resolved = labels_resolved and anchor_labelled
        if citation_due:
            manifest, documents, citation_complete = self._cited_manifest(
                frame, stored_manifest=document, deadline=deadline
            )
            frame = replace(frame, manifest=manifest, source_documents=documents)
            citation_retry_at = None if citation_complete else now + _RECHECK
        if (
            cached is not None
            and refreshing
            and not (labels_resolved and citation_retry_at is None)
        ):
            # A failed refresh of stale words keeps the cached words and their stamps, so no
            # card falls back where it already has a label, and tries again once
            # `_RECHECK` has passed.
            self._cache_put(
                cache_key,
                replace(
                    cached,
                    description_recheck_at=recheck_at,
                    words_retry_at=now + _RECHECK,
                    # The refresh that retries the words retries the unread refs with them.
                    described_retry_at=(
                        now + _RECHECK if cached.described_retry_at is not None else None
                    ),
                ),
                expected=cached,
            )
            return cached.resolved
        # A load that read no words keeps a failed refresh's retry time.
        words_retry_at = (
            cached.words_retry_at
            if cached is not None and not (refreshing or record_changed)
            else None
        )
        # Refs the description label read left unread are cached, and read again alone once
        # `_RECHECK` has passed, so a card words them at mint for a minute at most.
        if described_read:
            described_retry_at = now + _RECHECK if unread else None
        relabel_failed = record_changed and not labels_resolved
        if relabel_failed:
            # A record that changed under a failed label read is cached with its words, which
            # are tried again, and the record read again, once `_RECHECK` has passed.
            recheck_at = words_retry_at = now + _RECHECK
        if labels_resolved or relabel_failed:
            self._cache_put(
                cache_key,
                _CachedFrame(
                    size_bytes=size_bytes,
                    resolved=frame,
                    citation_retry_at=citation_retry_at,
                    anchor_final=anchor_final,
                    description_recheck_at=recheck_at,
                    words_read_at=words_read_at,
                    words_retry_at=words_retry_at,
                    unread_described=unread,
                    ref_labels=ref_labels if unread else None,
                    described_retry_at=described_retry_at,
                ),
                expected=cached,
            )
        return frame

    def _words_stale(self, cached: _CachedFrame, *, now: datetime.datetime) -> bool:
        """Whether a load at `now` reads the cached frame's words again, as the graph client's
        caches decide for their entries: once the graph generation or the bound catalogue
        build differs from the one they were read under (`_read_under`, read without I/O), or
        once they are older than that generation's cache lifetime
        (`dfo_data_tools.platform.generation.stamp.GenerationStamp.max_age_s`: a day for a known generation, an
        hour for an unknown one). Words whose last read failed are stale from `words_retry_at`
        on, and not before. A store with no graph reads no words that can change."""
        if self._graph is None:
            return False
        if cached.words_retry_at is not None:
            return now >= cached.words_retry_at
        frame = cached.resolved
        if (frame.graph_generation, frame.catalogue_build) != self._read_under():
            return True
        lifetime = GenerationStamp(token=frame.graph_generation).max_age_s
        return now - cached.words_read_at >= datetime.timedelta(seconds=lifetime)

    def _read_under(self) -> tuple[str | None, str | None]:
        """The graph generation token a graph read starts under now, and the build of the
        catalogue this load is bound to, joined to the bound release (`current_words_build`), or
        `(None, None)` for a store with no graph."""
        if self._graph is None:
            return None, None
        return self._graph.generation_stamp().token, current_words_build()

    def _description_records(
        self, frame_ref: FrameRef
    ) -> tuple[DescriptionRecord | None, tuple[DescriptionRecord, ...], bool]:
        """The version's description record, the records of the inputs it was computed from
        (`_input_records`), and whether that answer is final. A store with no description
        reader has none, finally. A version with no record yet has none, not final, so a later
        load reads again. A record is final once it and each of its inputs' records is settled
        (`_settled`) and it found every input's record. A stored record that fails validation is logged
        as an error and counts as none, finally, since reading it again returns the same record.

        A failed read raises `DatasetsStoreUnavailable`, which the doors answer as a retryable
        503, as they answer the version read every load makes from the same store. A frame
        loaded without its stored record would mint a card with no description and its
        computed variables named by ref, and the card keeps both.

        Raises:
            DatasetsStoreUnavailable: The record or an input record could not be read.
        """
        if self._description_reader is None:
            return None, (), True
        try:
            record = self._description_reader.read_description(
                id=frame_ref.spec_id, content_version=frame_ref.content_version
            )
        except ValidationError:
            logger.error(
                "Description record for spec_id %s content_version %s failed validation; "
                "serving the frame without one",
                frame_ref.spec_id,
                frame_ref.content_version,
                exc_info=True,
            )
            return None, (), True
        if record is None:
            return None, (), False
        inputs, inputs_final = self._input_records(record, reader=self._description_reader)
        return record, inputs, inputs_final and _settled(record)

    def _input_records(
        self, record: DescriptionRecord, *, reader: DescriptionReader
    ) -> tuple[tuple[DescriptionRecord, ...], bool]:
        """The records of the versions a computed version was computed from, in the order its
        record lists them, read in one batch, and whether that answer is final. An input
        without an id is left out, finally. An input with no record yet is left out, not final,
        since the backfill (`dfo_apis.maintenance.descriptions.run_backfill_descriptions`) can write one
        later. An input record that is not settled (`_settled`) is kept for now, since a
        later publish fills its steps. A stored input record that fails validation is logged as an error and leaves
        none, finally. A failed read raises `DatasetsStoreUnavailable`."""
        versions = input_versions(record)
        if not versions:
            return (), True
        try:
            found = reader.read_descriptions(versions=versions)
        except ValidationError:
            logger.error(
                "An input description record of spec_id %s content_version %s failed "
                "validation; naming its inputs by id",
                record.id,
                record.content_version,
                exc_info=True,
            )
            return (), True
        held = tuple(found[version] for version in versions if version in found)
        return held, len(held) == len(versions) and all(_settled(one) for one in held)

    def _recipe_facts(
        self, frame: ResolvedFrame, *, deadline: float
    ) -> tuple[RecipeRecord | None, RollingAnchor | None, bool, bool]:
        """A derived frame's recipe and the rolling anchor it records, whether that answer is
        final, and whether every label read behind it succeeded.

        A frame that is not derived, and any frame of a store with no recipe reader, has no
        recipe and no anchor, finally. A derived frame with no recipe has none yet, since a recipe can be
        written after the frame is published. Each left-out observation group is labelled from its
        coordinates (`_left_out_label`), over the frame's labels plus one `_label_refs` read of
        the refs the frame does not label. A label the recipe states is kept."""
        spec_id = frame.frame_ref.spec_id
        if self._recipe_reader is None or not spec_id.startswith(_DERIVED_SPEC_PREFIX):
            return None, None, True, True
        recipe = self._recipe_reader.read_recipe(
            spec_id=spec_id, content_version=frame.frame_ref.content_version
        )
        if recipe is None:
            return None, None, False, True
        body = cast("Mapping[str, object] | None", recipe.body.get("anchor"))
        if body is None:
            return recipe, None, True, True

        left_out = cast("Sequence[Mapping[str, object]]", body["left_out"])
        coordinates = [cast("Mapping[str, str]", one["coordinates"]) for one in left_out]
        columns = tuple(dict.fromkeys(column for one in coordinates for column in one))
        rows = [[one.get(column) for column in columns] for one in coordinates]
        coded = _code_labels(columns=columns, rows=rows, index=lambda: self._code_index)
        refs = {
            ref: bare
            for ref, bare in _capped_refs(columns=columns, rows=rows).items()
            if ref not in frame.labels and ref not in coded
        }
        read, labelled, _ = self._label_refs(
            refs, provenances=_provenance_cells(columns=columns, rows=rows), deadline=deadline
        )
        labels = {**frame.labels, **coded, **read}
        anchor = RollingAnchor(
            period=cast(str, body["period"]),
            rule=cast(str, body["rule"]),
            left_out=tuple(
                LeftOutSeries(
                    root=cast(int, one["root"]),
                    coordinates=series,
                    label=cast("str | None", one.get("label"))
                    or _left_out_label(series, labels=labels),
                )
                for one, series in zip(left_out, coordinates, strict=True)
            ),
        )
        return recipe, anchor, True, labelled

    def _cited_manifest(
        self, frame: ResolvedFrame, *, stored_manifest: Mapping[str, object], deadline: float
    ) -> tuple[Mapping[str, object], dict[str, SourceDocumentFacts], bool]:
        """The manifest with its live citation, what each cited source's document says, and
        whether every citation read completed. One documented citation read
        (`_source_citations`) serves both. A derived frame whose recipe roots cite sources
        (`_roots_citation`) is cited with them, filled as a root frame's stored citation is.
        Any other derived frame cites its provenance refs from the graph. A root frame's stored
        citation has its empty fields filled
        (`dfo_apis.datasets.versions.manifests.manifest.citation_healed_from`) from a read of its distinct sources with
        an empty `HEALED_FIELDS` member, or of all its distinct sources when the frame has a
        description record, whose card words what each source's document says. The read
        covers the first `_CITATION_READ_CAP` of those. A source beyond the cap stands as
        stored and documents nothing. A root frame with no source to read reads nothing. With no
        graph, or no stored citation on a root frame, the stored manifest stands, documents
        nothing and is complete."""
        frame_ref = frame.frame_ref
        if frame_ref.spec_id.startswith(_DERIVED_SPEC_PREFIX):
            cited = self._roots_citation(frame_ref)
            if cited is None:
                return self._derived_citation(
                    frame.frame,
                    stored_manifest=stored_manifest,
                    frame_ref=frame_ref,
                    steps=()
                    if frame.description_record is None
                    else frame.description_record.known_steps,
                    retrieved=frame.retrieved_on,
                    deadline=deadline,
                )
            stored_manifest = {**stored_manifest, "citation": cited.model_dump(mode="json")}
        if self._graph is None or "citation" not in stored_manifest:
            return stored_manifest, {}, True
        stored_citation = CitationModel.model_validate(stored_manifest["citation"])
        described = frame.description_record is not None
        refs = list(
            dict.fromkeys(
                source.ref
                for source in stored_citation.sources
                if described or any(getattr(source, name) is None for name in HEALED_FIELDS)
            )
        )
        if not refs:
            return stored_manifest, {}, True
        live = self._source_citations(
            refs[:_CITATION_READ_CAP], frame_ref=frame_ref, deadline=deadline
        )
        if live is None:
            return stored_manifest, {}, False
        citation = citation_healed_from(stored_citation, live)
        if citation != stored_citation:
            stored_manifest = {**stored_manifest, "citation": citation.model_dump(mode="json")}
        return stored_manifest, _source_documents(live), _documented(live)

    def _roots_citation(self, frame_ref: FrameRef) -> CitationModel | None:
        """A derived frame's citation as the derived manifest gives it, its recipe roots'
        citations merged (`dfo_apis.datasets.analysis.derived.recipe_citation`), or `None` when the store
        reads no recipes, the frame has no recipe yet, or its roots cite no source."""
        if self._recipe_reader is None:
            return None
        record = self._recipe_reader.read_recipe(
            spec_id=frame_ref.spec_id, content_version=frame_ref.content_version
        )
        citation = recipe_citation(self._snapshots, record)
        return citation if citation.sources else None

    def pin(self, *, frame_ref: FrameRef, component_id: str, caller: Caller | None = None) -> bool:
        """Pin `frame_ref` for `component_id`, and, for a derived frame, each root version its
        recipe names, through every derived root down to the datasets. Returns whether any
        reference was created or reactivated.

        Each frame or root not pinned yet is copied through
        `retention_admission.copy_to_pinned`, spending the pin budget and, for an open `caller`,
        the open callers' budget and its `pin` limit. A spent budget or limit refuses
        the call at the copy it stops, and the copies made before it stand with their units.

        The frame `frame_ref` names is what the card draws, so it must pin or the call refuses.
        Its roots pin so the data it was computed from stays fetchable, and the frame is stored
        without them. The recipes are read first, so a refusal over them pins nothing. A
        derived frame, or a derived root, whose recipe is not written yet refuses
        `recipe_pending`, since the recipe a publish writes after its frame, or a later recipe
        write, makes a retry pin the roots. A derived frame with no recipe that a reference
        already names pins with no roots (`_recipe_roots`). A store with no recipe reader, and
        a recipe root that names no dataset version, refuse `recipe_unreadable`, a server
        fault no retry clears (`dfo_apis.presentation.wire.refusals`). Then the frame pins,
        and a refusal there pins nothing either. Then each root pins while it is still available: a
        root that aged out of the working tier, was revoked, or cannot be read is left unpinned
        and logged. A root whose pin fails transiently (`TRANSIENT_FRAME_REASONS`) raises it, and
        a retry pins what is left.

        Raises:
            FrameUnavailable: The frame cannot be pinned, its roots cannot be named, or a
                root's pin failed transiently.
            PinBudgetExhausted: The day's pin budget is spent.
            OpenPinBudgetExhausted: The open callers' pin budget is spent.
            PinUnitHeld: A claim has the last unit of a limit.
            CopyClaimUnsettled: The copy ran out of lease before it began.
            AllowanceExhausted: `caller`'s `pin` limit is spent.
        """
        roots = self._root_closure(frame_ref)
        changed = self._pin_frame(frame_ref, component_id=component_id, caller=caller)
        for root in roots:
            try:
                changed = self._pin_frame(root, component_id=component_id, caller=caller) or changed
            except FrameUnavailable as exc:
                if exc.reason in TRANSIENT_FRAME_REASONS:
                    raise
                logger.warning(
                    "root %s at %s of %s at %s left unpinned for %s: %s %s",
                    root.spec_id,
                    root.content_version,
                    frame_ref.spec_id,
                    frame_ref.content_version,
                    component_id,
                    exc.reason,
                    exc.detail,
                )
        return changed

    def _root_closure(self, frame_ref: FrameRef) -> list[FrameRef]:
        """Every root version below `frame_ref`, through the recipes of its derived roots, each
        once, in the order they are first named. None for a dataset frame."""
        roots: list[FrameRef] = []
        pending, seen = [frame_ref], {frame_ref}
        while pending:
            for root in self._recipe_roots(pending.pop()):
                if root not in seen:
                    seen.add(root)
                    roots.append(root)
                    pending.append(root)
        return roots

    def _recipe_roots(self, frame_ref: FrameRef) -> list[FrameRef]:
        """The root versions a derived frame's recipe names (each root's `dataset`), none for a
        dataset frame.

        A derived frame with no recipe that a reference row already names, live or removed
        (`ArtifactReferenceWriter.holds_reference`), has none either. Every pin reads a derived
        frame's recipe before it writes a reference, and the datasets pin door names `spec_`
        ids alone, so only a pin made before recipes were stored references a derived frame
        with no recipe. A share of it draws the frame's stored rows. The recipe is read again
        after the reference is found, so a recipe written between the two reads names the
        roots, and one written later (the recipe write route, `dfo_apis.datasets.doors.computed.recipe`)
        makes the next pin name them.

        Raises:
            FrameUnavailable: `recipe_pending` for a derived frame with no recipe yet, and
                `recipe_unreadable` for a store with no recipe reader or a root naming no
                dataset version.
        """
        if not frame_ref.spec_id.startswith(_DERIVED_SPEC_PREFIX):
            return []
        if self._recipe_reader is None:
            raise FrameUnavailable(
                reason="recipe_unreadable",
                detail=(
                    f"derived frame {frame_ref.spec_id!r} cannot be pinned with its roots: "
                    "this store reads no recipes"
                ),
            )
        recipe = self._recipe_reader.read_recipe(
            spec_id=frame_ref.spec_id, content_version=frame_ref.content_version
        )
        if recipe is None and self._reference_writer.holds_reference(
            subject_id=frame_ref.spec_id, content_version=frame_ref.content_version
        ):
            # A recipe written after the first read names the roots after all.
            recipe = self._recipe_reader.read_recipe(
                spec_id=frame_ref.spec_id, content_version=frame_ref.content_version
            )
            if recipe is None:
                logger.info(
                    "derived frame %s at %s holds no recipe and a reference already names it, "
                    "so it pins with no roots",
                    frame_ref.spec_id,
                    frame_ref.content_version,
                )
                return []
        if recipe is None:
            raise FrameUnavailable(
                reason="recipe_pending",
                detail=(
                    f"derived frame {frame_ref.spec_id!r} at content_version "
                    f"{frame_ref.content_version!r} holds no recipe yet, so its roots cannot be "
                    "named; retry once its recipe is written"
                ),
            )
        roots: list[FrameRef] = []
        for root in cast("Sequence[Mapping[str, object]]", recipe.body.get("roots") or ()):
            dataset = root.get("dataset")
            pair = cast("Mapping[str, object]", dataset) if isinstance(dataset, Mapping) else {}
            spec_id, content_version = pair.get("spec_id"), pair.get("content_version")
            if not (isinstance(spec_id, str) and isinstance(content_version, str)):
                raise FrameUnavailable(
                    reason="recipe_unreadable",
                    detail=(
                        f"a root of derived frame {frame_ref.spec_id!r} at content_version "
                        f"{frame_ref.content_version!r} names no dataset version, so its roots "
                        "cannot be pinned with it"
                    ),
                )
            roots.append(FrameRef(spec_id=spec_id, content_version=content_version))
        return roots

    def _pin_frame(self, frame_ref: FrameRef, *, component_id: str, caller: Caller | None) -> bool:
        # The read and the write-time recheck honour revocations under the same ids.
        revoked_under = self._revoked_under(frame_ref.spec_id)
        _, canonical = self._resolve_canonical_location(frame_ref, revoked_under=revoked_under)
        if canonical.tier != Tier.pinned.value:
            try:
                copy_to_pinned(
                    self._artifacts,
                    canonical.artifact_digest,
                    source=(canonical.bucket, canonical.object_name),
                    allowances=self._allowances,
                    caller=caller,
                    clock=self._now,
                )
            except (
                PinBudgetExhausted,
                OpenPinBudgetExhausted,
                PinUnitHeld,
                CopyClaimUnsettled,
                AllowanceExhausted,
            ):
                raise
            except ArtifactNotFoundError as exc:
                raise FrameUnavailable(
                    reason="expired",
                    detail=(
                        f"artifact_digest {canonical.artifact_digest!r} aged out of the working "
                        "tier before it could be pinned"
                    ),
                ) from exc
            except Exception as exc:
                # Ledger, copy-side write or inventory failure -- see `_io_failure`.
                raise _io_failure(
                    action="pinning", digest=canonical.artifact_digest, exc=exc
                ) from None

        principal = f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"
        try:
            claim = getattr(self._reference_writer, "claim_reference_unless_revoked", None)
            if claim is None:
                self._reference_writer.record_reference_unless_revoked(
                    principal=principal,
                    artifact_digest=canonical.artifact_digest,
                    subject_id=frame_ref.spec_id,
                    content_version=frame_ref.content_version,
                    reference_kind=PRESENTATION_PIN_REFERENCE_KIND,
                    now=self._now(),
                    revoked_under=revoked_under,
                )
                return True
            write = claim(
                principal=principal,
                artifact_digest=canonical.artifact_digest,
                subject_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                reference_kind=PRESENTATION_PIN_REFERENCE_KIND,
                now=self._now(),
                revoked_under=revoked_under,
            )
        except SnapshotRevoked as exc:
            raise FrameUnavailable(reason="revoked", detail=str(exc)) from exc
        except ArtifactNotFound as exc:
            # A re-render replaced the link after its working copy aged out during the copy.
            raise FrameUnavailable(reason="expired", detail=str(exc)) from exc
        return write.changed

    def release_pin(self, *, frame_ref: FrameRef, component_id: str) -> None:
        """Remove this component's reference after resolving the artefact digest. The pinned
        copy stays available for other references or inventory sweeps.
        """
        _, canonical = self._resolve_canonical_location(frame_ref)
        principal = f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"
        self._reference_writer.remove_reference(
            principal=principal,
            artifact_digest=canonical.artifact_digest,
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reference_kind=PRESENTATION_PIN_REFERENCE_KIND,
            now=self._now(),
        )

    # -- Resolution -----------------------------------------------------

    def _revoked_under(self, spec_id: str) -> tuple[str, ...]:
        """The ids whose revocation withdraws a frame ref naming `spec_id`, as for a Datasets
        request: a ref naming a served id honours revocations under it, and a ref naming a
        posted id honours revocations under the posted id and every served id the registry
        binds to it (`dfo_apis.datasets.wire.records.subject_ids.served_subject_ids`). An id no definition
        registers, such as an `ops_` op-spec, has no served id, nor does any id when the store
        has no spec reader.

        The check fails closed: a quarantined id, or a quarantined served id bound to it,
        refuses `quarantined`, and a registry that cannot answer raises
        `SpecRegistryUnavailable` or `SpecRegistryStoreError`, which the doors answer as
        retryable 503."""
        if self._spec_reader is None:
            return ()
        try:
            return served_subject_ids(spec_id, spec_reader=self._spec_reader)
        except SpecNotFound:
            return ()
        except IdentityQuarantined as exc:
            raise FrameUnavailable(reason="quarantined", detail=str(exc)) from None

    def _resolve_canonical_location(
        self, frame_ref: FrameRef, *, revoked_under: Sequence[str] | None = None
    ) -> tuple[ServableVersion, StoredArtifactLocation]:
        """Resolve a frame ref to its stored version and servable stored frame location in one
        `read_servable_version` transaction, the check the snapshot door makes. A missing
        `spec_` row is `unknown`. A missing `ops_` row is `ops_unsupported` until published.
        Revocation of the requested or base version yields `revoked`, under the ref's id and,
        for a ref naming a posted id, its served id too (`_revoked_under`, read here unless the
        caller passes `revoked_under`). The stored frame is the version's `drawable_frame`.
        """
        now = self._now()
        try:
            stored = read_servable_version(
                self._snapshots,
                subject_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                now=now,
                revoked_under=(
                    self._revoked_under(frame_ref.spec_id)
                    if revoked_under is None
                    else revoked_under
                ),
            )
        except SnapshotNotFound:
            if frame_ref.spec_id.startswith("ops_"):
                raise FrameUnavailable(
                    reason="ops_unsupported",
                    detail=(
                        f"spec_id {frame_ref.spec_id!r} content_version "
                        f"{frame_ref.content_version!r} names an Analysis Toolkit op-spec "
                        "frame that was minted but not published to the platform"
                    ),
                ) from None
            raise FrameUnavailable(
                reason="unknown",
                detail=(
                    f"no stored version for spec_id {frame_ref.spec_id!r} content_version "
                    f"{frame_ref.content_version!r}"
                ),
            ) from None
        except SnapshotRevoked as exc:
            raise _revoked(
                spec_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                reason=exc.reason,
            ) from None

        return stored, drawable_frame(stored, now=now)

    def _fetch_bytes(self, canonical: StoredArtifactLocation) -> bytes:
        try:
            return self._artifacts.get(
                artifact_digest=canonical.artifact_digest, tier=Tier(canonical.tier)
            )
        except ArtifactIntegrityError as exc:
            raise FrameUnavailable(
                reason="digest_mismatch",
                detail=f"artifact_digest {canonical.artifact_digest!r} failed integrity verification",
            ) from exc
        except ArtifactNotFoundError as exc:
            raise FrameUnavailable(
                reason="expired",
                detail=f"artifact_digest {canonical.artifact_digest!r} is no longer stored",
            ) from exc
        except Exception as exc:
            # Transport/driver failure -- see `_io_failure`.
            raise _io_failure(
                action="fetching", digest=canonical.artifact_digest, exc=exc
            ) from None

    def _derived_citation(
        self,
        doc: Mapping[str, object],
        *,
        stored_manifest: Mapping[str, object],
        frame_ref: FrameRef,
        steps: Sequence[Step],
        retrieved: datetime.date,
        deadline: float,
    ) -> tuple[Mapping[str, object], dict[str, SourceDocumentFacts], bool]:
        """`stored_manifest` with the citation of a derived frame's distinct `provenance` refs,
        in row order, a declared composite's cited by its component tables
        (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`) as a version of it is, shaped as a dataset
        version manifest's `citation`, each source with its documentation and the text written
        for the `retrieved` date; what each source's document says, and whether every read
        behind them completed. The line routes through the DFO as the steps its description
        the record's `steps` decide
        (`dfo_data_tools.description.text.citation.figures_processed`). The read covers the first
        `_CITATION_READ_CAP` refs. With no graph, and for refs beyond the cap, each source is
        named by its ref alone. A failed or overdue citation read leaves the citation out and
        is not complete, so `load` retries it. A failed documentation read leaves only that
        source's `documentation` out and is not complete either. A source the graph documents
        nothing for is complete.
        """
        columns = tuple(cast("Sequence[str]", doc["columns"]))
        refs: list[str] = []
        if PROVENANCE_COLUMN in columns:
            index = columns.index(PROVENANCE_COLUMN)
            rows = cast("Sequence[Sequence[object]]", doc["rows"])
            refs = list(
                dict.fromkeys(
                    dataset
                    for row in rows
                    if row[index]
                    for dataset in provenance_datasets(cast(str, row[index]))
                )
            )
        live: dict[str, SourceCitation] = {}
        if self._graph is not None and refs:
            read = self._source_citations(
                refs[:_CITATION_READ_CAP], frame_ref=frame_ref, deadline=deadline
            )
            if read is None:
                return stored_manifest, {}, False
            live = read
        citation, _ = build_citation(
            provenance_refs=refs,
            source_citations=live,
            retrieved=retrieved,
            processed=figures_processed(version_id=frame_ref.spec_id, steps=steps),
        )
        manifest = {**stored_manifest, "citation": citation.model_dump(mode="json")}
        return manifest, _source_documents(live), _documented(live)

    def _source_citations(
        self, refs: Sequence[str], *, frame_ref: FrameRef, deadline: float
    ) -> dict[str, SourceCitation] | None:
        """Each of `refs` cited with its documentation (`read_source_citations` with
        `documented`), read from the origin catalogue, else the graph, within the absolute
        monotonic `deadline` and timed as the call's `citation` phase, or `None` when the read
        failed, which is logged. The store has a graph."""
        assert self._graph is not None
        try:
            with phase("citation"):
                return read_source_citations(
                    self._graph,
                    refs,
                    catalogue=current_catalogue(),
                    deadline=deadline,
                    documented=True,
                )
        except GraphReadError:
            logger.warning(
                "Citation read failed for spec_id %s content_version %s (%d refs); "
                "serving the frame with its stored citation, if any",
                frame_ref.spec_id,
                frame_ref.content_version,
                len(refs),
                exc_info=True,
            )
            return None

    def _resolve_labels(
        self,
        doc: Mapping[str, object],
        *,
        record: DescriptionRecord | None,
        composed: Sequence[ComposedVariable],
        inputs: Sequence[DescriptionRecord],
        warned: Sequence[str],
        warned_provenances: Sequence[str],
        deadline: float,
    ) -> _Words:
        """Resolve the frame's ref labels (`_resolve_ref_labels`), with the entities, group
        members and observation groups counted in its version's warnings (`warned`, `dfo_data_tools.assembler.mint.provenance.warned_refs`)
        under their `dcid:` refs, since what served nothing, was left out or was withheld has no
        row, the provenances they count (`warned_provenances`), and the refs
        each of `inputs` names in its title (`dfo_apis.datasets.versions.manifests.description_steps.title_named`) and the
        entities `record`'s steps record on their sides (`bound_entities`) under their bare dcids,
        and in a label read of their the other refs a card's description of `record`
        labels (`graph_named_refs` without dimension values), in step order
        (`step_named_refs`) and then by dcid, then add the name of each variable
        `record` and `composed` name (`_computed_labels`), under the ref in its `stat_var` cells,
        and read the description of the World Development Indicators variable `record`
        resolved to (`_world_bank_descriptions`). `_Words.resolved` says the frame's label
        reads and the World Development Indicators description read succeeded, and
        `_Words.unread` names the refs the description label read left unread."""
        worded = set(_step_entities(record))
        described_refs: list[str] = []
        if record is not None:
            indexed = self._vocabulary(labels={})
            worded = worded.union(
                *(title_named(held, index=self._code_index, indexed=indexed) for held in inputs)
            )
            card_refs = graph_named_refs(
                record,
                inputs=inputs,
                index=self._code_index,
                indexed=indexed,
                dimension_values=False,
            )
            order = {ref: position for position, ref in enumerate(step_named_refs(record))}
            described_refs = sorted(
                card_refs - worded, key=lambda ref: (order.get(ref, len(order)), ref)
            )
        ref_labels, resolved, unread = self._resolve_ref_labels(
            doc,
            leading_refs=[*_composed_sides(composed), *warned],
            worded=sorted(worded),
            described=described_refs,
            named=frozenset(_named_refs(record, composed=composed)),
            warned_provenances=warned_provenances,
            deadline=deadline,
        )
        labels = {
            **ref_labels,
            **self._computed_labels(record, composed=composed, inputs=inputs, labels=ref_labels),
        }
        descriptions, described = self._world_bank_descriptions(record, deadline=deadline)
        return _Words(
            labels=labels,
            ref_labels=ref_labels,
            descriptions=descriptions,
            resolved=resolved and described,
            unread=unread,
        )

    def _world_bank_descriptions(
        self, record: DescriptionRecord | None, *, deadline: float
    ) -> tuple[dict[str, str], bool]:
        """The graph `description` of the one variable `record`'s definition resolved to, by
        bare dcid, when that variable is a World Development Indicators variable
        (`worldBank/`), read in one graph read that stops at the absolute monotonic
        `deadline`, and whether it succeeded. Such a description defines a card's measure
        (`dfo_data_tools.description.words.world_bank.world_bank_definition`). A computed version, a version that
        resolved to several variables and any other variable have none read. A store with no
        graph reads nothing."""
        variables = record.variables if record is not None else None
        variable = variables.variable if variables is not None else None
        if self._graph is None or variable is None or not variable.startswith(WORLD_BANK_NAMESPACE):
            return {}, True
        try:
            arcs_by_dcid = self._graph.node_arcs_many(
                (variable,), properties=("description",), deadline=deadline
            )
        except GraphReadError:
            logger.warning(
                "World Development Indicators description read failed for %s; "
                "serving the frame without it",
                variable,
                exc_info=True,
            )
            return {}, False
        arcs = arcs_by_dcid.get(variable)
        values = arcs.get("description", ()) if arcs is not None else ()
        return ({variable: values[0]} if values else {}), True

    def _resolve_ref_labels(
        self,
        doc: Mapping[str, object],
        *,
        leading_refs: Sequence[str],
        named: frozenset[str],
        worded: Sequence[str] = (),
        described: Sequence[str] = (),
        warned_provenances: Sequence[str] = (),
        deadline: float,
    ) -> tuple[dict[str, str], bool, tuple[str, ...]]:
        """Resolve labels for stat_var, entity, and provenance refs, capped at 300 in row
        order, with each code dcid a decoded axis column has labelled from the code index outside
        the caps (`_code_labels`), then unit dcid refs, capped at 100 in row order, with the `dcid:`
        refs of `warned_provenances` past both caps, and say whether the graph read succeeded. The
        provenance cells and `warned_provenances` are named as `_label_refs` names a provenance.
        `leading_refs`, then a composed unit's `StatVar` sides, count as stat_var refs ahead of the
        columns' refs, and a composed unit's string sides as unit refs. A ref in `named` is left
        out of the read. Each bare dcid in `worded` counts under the first cap after `leading_refs`.
        A ref in `described` that is a provenance cell past the cap joins the frame's read.
        The other bare dcids in `described` that no frame ref reads and `named` omits
        are read in their order, up to `_DESCRIPTION_LABEL_CAP`, in a separate label read
        (`_read_described`), whose failure leaves the frame's labels and flag as they are and
        returns the refs it left unread.
        `dcid:spec_...` family refs use stored definitions and `CodeIndex`. Other refs use one graph
        batch that stops at the absolute monotonic `deadline`. Missing readers, lookup/store
        failures, and over-cap refs remain unlabelled without failing the load. A graph failure, the
        deadline included, preserves family labels. A graph failure or a failed family definition
        read returns `False`, so `load` skips the cache.
        """
        columns = tuple(cast("Sequence[str]", doc["columns"]))
        if STAT_VAR_COLUMN not in columns:
            return {}, True, ()
        rows = tuple(cast("Sequence[Sequence[object]]", doc["rows"]))
        coded = _code_labels(columns=columns, rows=rows, index=lambda: self._code_index)
        refs = _capped_refs(
            columns=columns,
            rows=rows,
            leading_refs=leading_refs,
            worded=worded,
            named=named | coded.keys(),
        )
        warned = {ref: ref.removeprefix(STAT_VAR_REF_PREFIX) for ref in warned_provenances}
        refs.update(warned)
        provenances = _provenance_cells(columns=columns, rows=rows) | set(warned.values())
        read = set(refs.values())
        refs.update((ref, ref) for ref in described if ref in provenances and ref not in read)
        labels, resolved, unread = self._label_refs(
            refs,
            provenances=provenances,
            deadline=deadline,
            described=_described_refs(
                described, read=set(refs.values()), named=named | coded.keys()
            ),
        )
        return {**labels, **coded}, resolved, unread

    def _computed_labels(
        self,
        record: DescriptionRecord | None,
        *,
        composed: Sequence[ComposedVariable],
        inputs: Sequence[DescriptionRecord],
        labels: Mapping[str, str],
    ) -> dict[str, str]:
        """The label of each variable a computed version names, by `dcid:` ref: the name of
        the output of the step of its record whose `stat_var` it is, else the name its
        `composed` entry (`_composed`) words from the sides' `labels`. The step names read a
        vocabulary of `labels` and this store's indexes (`_vocabulary`), in which each of
        `inputs` is named by its title (`dfo_data_tools.description.text.compose.version_title`), as a card's
        description names it. A name of two sides fits them within `LABEL_MAX` characters
        (`_joined_within_label_max`), and each name is capitalised and cut to `LABEL_MAX`
        characters. A dataset version names nothing."""
        steps = record.steps if record is not None and record.computed is not None else None
        if not composed and not steps:
            return {}
        bare_labels = {
            ref.removeprefix(STAT_VAR_REF_PREFIX): label for ref, label in labels.items()
        }
        names = composed_names(composed, bare_labels, join=_joined_within_label_max)
        if steps:
            vocabulary = self._vocabulary(labels=bare_labels)
            titles = {
                held.id: title
                for held in inputs
                if (title := version_title(held, vocabulary)) is not None
            }
            if titles:
                vocabulary = self._vocabulary(labels=bare_labels | titles)
            by_step = step_output_names(steps, vocabulary, join=_joined_within_label_max)
            names.update(
                (step.stat_var, by_step[step.id])
                for step in steps
                if step.stat_var is not MISSING and step.id in by_step
            )
        return {
            f"{STAT_VAR_REF_PREFIX}{variable}": (name[:1].upper() + name[1:])[:LABEL_MAX]
            for variable, name in names.items()
        }

    def _vocabulary(self, *, labels: Mapping[str, str]) -> Vocabulary:
        """`labels` and this store's indexes as a vocabulary, whose revision nothing reads."""
        return build_vocabulary(
            index=self._code_index,
            measure_index=self._measure_index,
            labels=labels,
            sources={},
            graph_generation=None,
            catalogue_build=None,
        )

    def _label_refs(
        self,
        refs: Mapping[str, str],
        *,
        provenances: frozenset[str],
        deadline: float,
        described: Sequence[str] = (),
    ) -> tuple[dict[str, str], bool, tuple[str, ...]]:
        """Label `refs`, a map from each ref to its bare dcid, and `described`, bare dcids a
        card's description labels, and say whether every read of `refs` succeeded, as
        `_resolve_labels` describes, and which refs of `described` the reads of them left
        unread (`_read_described`), all of them when a read of `refs` failed. A ref whose bare
        dcid is in `provenances` is named by `dfo_data_tools.materialise.reads.provenance_doc.provenance_names`,
        timed as the call's `provenance_names` phase, and a family ref by its stored
        definition. Every other graph ref of `refs` is labelled by one `node_arcs_many` of
        `name`. `described` uses separate label reads (`_read_described`), which stop
        at a share of the time left when they start, so they leave the load's later reads
        their time. When several read the graph, the name read and the
        description reads run beside the label read, so neither adds a serial step. When a
        read of `refs` fails, the load gives up the description reads: one still queued is
        cancelled and one running is not waited for."""
        catalogue = current_catalogue()
        family_refs: dict[str, str] = {}
        provenance_refs: dict[str, list[str]] = {}
        graph_bare_to_refs: dict[str, list[str]] = {}
        for ref, bare in refs.items():
            if bare.startswith(_FAMILY_REF_PREFIX):
                family_refs[ref] = bare
            elif bare in provenances:
                provenance_refs.setdefault(bare, []).append(ref)
            else:
                graph_bare_to_refs.setdefault(bare, []).append(ref)
        graph = self._graph
        labels: dict[str, str] = {}
        family_read_ok = True
        if family_refs:
            family_labels, family_read_ok = self._resolve_family_labels(family_refs)
            labels.update(family_labels)

        if graph is None:
            described_labels, unread = (
                self._read_described(described, deadline=deadline)
                if family_read_ok
                else ({}, tuple(described))
            )
            return {**described_labels, **labels}, family_read_ok, unread

        unlisted = unnamed_provenances(list(provenance_refs), catalogue=catalogue)

        def name_provenances() -> tuple[dict[str, str], bool]:
            with phase("provenance_names"):
                return provenance_names(
                    graph,
                    list(provenance_refs),
                    catalogue=catalogue,
                    deadline=deadline,
                    unlisted=unlisted,
                )

        beside = (
            submit_with_context(
                _DESCRIPTION_LABEL_POOL, self._read_described, described, deadline=deadline
            )
            if described and family_read_ok and (graph_bare_to_refs or provenance_refs)
            else None
        )
        if graph_bare_to_refs and unlisted:
            named = submit_with_context(_PROVENANCE_NAME_POOL, name_provenances)
            graph_labels, read_ok = self._graph_labels(graph, graph_bare_to_refs, deadline)
            # A name read still queued behind other loads' runs here instead.
            names, named_ok = name_provenances() if named.cancel() else named.result()
        else:
            graph_labels, read_ok = self._graph_labels(graph, graph_bare_to_refs, deadline)
            names, named_ok = name_provenances() if provenance_refs else ({}, True)
        refs_ok = family_read_ok and read_ok and named_ok
        described_labels: dict[str, str] = {}
        unread = () if refs_ok else tuple(described)
        if not refs_ok:
            # The load is not cached, so it neither waits for nor starts the description reads.
            if beside is not None:
                beside.cancel()
        elif beside is not None:
            # A description read still queued behind other loads' runs here instead.
            described_labels, unread = (
                self._read_described(described, deadline=deadline)
                if beside.cancel()
                else beside.result()
            )
        elif described:
            described_labels, unread = self._read_described(described, deadline=deadline)
        labels = {**described_labels, **labels, **graph_labels}
        labels.update((ref, name) for bare, name in names.items() for ref in provenance_refs[bare])
        return labels, refs_ok, unread

    def _read_described(
        self, described: Sequence[str], *, deadline: float
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        """Label `described`, refs a card's description labels: its family refs from one
        definition read (`_resolve_family_labels`) and its other refs by their bare dcids
        (`_described_labels`), a read that stops at `_description_deadline` of the load's
        `deadline`, taken when this read starts. Returns the labels and, in `described`'s
        order, the refs left unread: every family ref when the definition read failed, every
        graph ref when the graph read failed, and else each graph ref the graph read answered
        empty without confirming it. A ref whose empty answer the read confirmed has no name
        and is not unread."""
        if not described:
            return {}, ()
        family = {ref: ref for ref in described if ref.startswith(_FAMILY_REF_PREFIX)}
        graph_refs = [ref for ref in described if ref not in family]
        labels: dict[str, str] = {}
        unread: set[str] = set()
        if family:
            family_labels, family_ok = self._resolve_family_labels(family)
            labels.update(family_labels)
            if not family_ok:
                unread.update(family)
        if self._graph is not None and graph_refs:
            graph_labels, graph_unread = self._described_labels(
                self._graph, graph_refs, _description_deadline(deadline)
            )
            labels.update(graph_labels)
            unread.update(graph_unread)
        return labels, tuple(ref for ref in described if ref in unread)

    @staticmethod
    def _graph_labels(
        graph: GraphReader, bare_to_refs: Mapping[str, list[str]], deadline: float
    ) -> tuple[dict[str, str], bool]:
        """Each ref of `bare_to_refs` labelled from one `node_arcs_many` of its bare dcid's
        `name`, and whether the read succeeded."""
        if not bare_to_refs:
            return {}, True
        try:
            arcs_by_bare = graph.node_arcs_many(
                list(bare_to_refs), properties=("name",), deadline=deadline
            )
        except GraphReadError:
            return {}, False
        return _named_by_arcs(arcs_by_bare, bare_to_refs), True

    @staticmethod
    def _described_labels(
        graph: GraphReader, dcids: Sequence[str], deadline: float
    ) -> tuple[dict[str, str], frozenset[str]]:
        """Each of `dcids`, refs a card's description labels, labelled by its bare dcid from
        one `node_arcs_many` of `name` that stops at `deadline`, and the dcids the read left
        unread. The read probes as many refs alone as the probe slots free when it starts
        allow (`_DESCRIPTION_PROBES`). A failed read, the deadline included, labels none and
        leaves every dcid unread. A read that answers some dcids without confirming their
        empty answers, past its probe budget, leaves those unread
        (`dfo_data_tools.datacommons.graph.read_tally.note_unread`), since a cold graph can answer a named dcid empty;
        a dcid whose empty answer it confirmed has no name and is read. The read's wall time,
        its dcid count, its requests, its probes and its unread dcids are logged at INFO,
        whether it succeeded or not, each also a field of the record (`label_read_ok`,
        `label_refs`, `label_requests`, `label_probes`, `label_unread`)."""
        if not dcids:
            return {}, frozenset()
        started = time.monotonic()
        read_ok = False
        with tallying_reads() as tally, _DESCRIPTION_PROBES.budget() as budget:
            try:
                arcs_by_bare = graph.node_arcs_many(
                    list(dcids),
                    properties=("name",),
                    individual_probe_budget=budget,
                    deadline=deadline,
                )
                read_ok = True
            except GraphReadError:
                unread = frozenset(dcids)
                return {}, unread
            finally:
                requests = sum(reads.requests for reads in tally.by_phase().values())
                if read_ok:
                    unread = tally.unread.intersection(dcids)
                read_ok = read_ok and not unread
                logger.info(
                    "Description label read of %d refs %s in %.0f ms with %d requests, "
                    "%d probes and %d unread",
                    len(dcids),
                    "answered" if read_ok else "failed",
                    (time.monotonic() - started) * 1000,
                    requests,
                    tally.probes,
                    len(unread),
                    extra={
                        "label_read_ok": read_ok,
                        "label_refs": len(dcids),
                        "label_requests": requests,
                        "label_probes": tally.probes,
                        "label_unread": len(unread),
                    },
                )
        return _named_by_arcs(arcs_by_bare, {dcid: [dcid] for dcid in dcids}), unread

    def _resolve_family_labels(self, family_refs: Mapping[str, str]) -> tuple[dict[str, str], bool]:
        """Label family refs with one batched definition read and `family_label`, and say
        whether the read succeeded. Missing readers, definitions, or code-index labels omit the
        label without failing the load. A quarantined identity omits every label and counts as
        a successful read. An unavailable or failing registry returns `False`.
        """
        if self._spec_reader is None:
            return {}, True
        spec_ids = tuple(dict.fromkeys(family_refs.values()))
        try:
            stored_by_id = self._spec_reader.read_definitions(spec_ids)
        except IdentityQuarantined:
            return {}, True
        except (SpecRegistryUnavailable, SpecRegistryStoreError):
            return {}, False

        labels: dict[str, str] = {}
        for ref, spec_id in family_refs.items():
            stored = stored_by_id.get(spec_id)
            if stored is None:
                continue
            label = family_label(
                stored.identity, index=self._code_index, measure_index=self._measure_index
            )
            if label is not None:
                labels[ref] = label
        return labels, True

    # -- Cache ------------------------------------------------------------

    def _cache_get(self, cache_key: tuple[str, str]) -> _CachedFrame | None:
        with self._cache_lock:
            return self._cache.get(cache_key)

    def _cache_put(
        self, cache_key: tuple[str, str], entry: _CachedFrame, *, expected: _CachedFrame | None
    ) -> None:
        """Byte-bounded insertion-order cache keyed by `(spec_id, content_version)`. Frame refs
        identify immutable bytes, so entries do not need any expiry; `load` refreshes an entry's words
        and record in place (`_words_stale`, `_CachedFrame.description_due`). `entry` replaces
        the entry under `cache_key` only while that entry is `expected`, the one its load read
        (`None` for a key it found absent), so a load never overwrites a newer entry another
        load cached meanwhile. Eviction follows insertion order and can drop hot entries. Keep
        one oversized frame. Adjust byte counts on replacement.
        """
        with self._cache_lock:
            prior = self._cache.get(cache_key)
            if prior is not expected:
                return
            if prior is not None:
                self._cache_bytes -= prior.size_bytes
            self._cache[cache_key] = entry
            self._cache_bytes += entry.size_bytes
            while self._cache_bytes > self._cache_max_bytes and self._cache:
                oldest_key = next(iter(self._cache))
                if oldest_key == cache_key and len(self._cache) == 1:
                    # Keep one oversized frame so repeated reads can hit the cache.
                    break
                self._cache_bytes -= self._cache.pop(oldest_key).size_bytes
