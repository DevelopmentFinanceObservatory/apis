"""Protocols for frame access, revision writes, catalogue releases, and a card's words.

Live frame and revision stores live in `presentation_store`.
The baked release registry is in `dfo_data_tools.assembler.catalogue`."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, NamedTuple, Protocol, get_args

from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.description.words.vocabulary import SourceDocumentFacts, Vocabulary
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.platform.wire.caller import Caller

__all__ = [
    "FRAME_UNAVAILABLE_OUTCOME",
    "TRANSIENT_FRAME_REASONS",
    "CompositionAppend",
    "CompositionMembership",
    "DimensionView",
    "DraftNotFound",
    "EditConflict",
    "FrameOutcome",
    "FrameRef",
    "FrameStore",
    "FrameUnavailable",
    "LeftOutSeries",
    "PriorCreate",
    "ReleaseRegistry",
    "ResolvedFrame",
    "RevisionRecord",
    "RevisionStore",
    "RollingAnchor",
    "StructuralView",
    "VocabularySource",
    "WriteContext",
    "WriteSubjectKind",
    "WriteTokenInUse",
]

type WriteSubjectKind = Literal["component", "composition"]


@dataclass(frozen=True)
class FrameRef:
    """Names a Datasets definition or Analysis Toolkit op-spec and its materialised result.

    An `ops_`/`ocv_` pair loads after analysis-mcp publishes it.
    Before publication, `FrameStore.load` raises `FrameUnavailable(reason="ops_unsupported")`."""

    spec_id: str
    content_version: str


@dataclass(frozen=True)
class DimensionView:
    """A frame dimension's capped values, full count, and plural status. `total_count` counts
    non-null values. `holds_null` says whether any row has a null in the column."""

    name: str
    values: tuple[str, ...]
    total_count: int
    truncated: bool
    plural: bool
    holds_null: bool


@dataclass(frozen=True)
class StructuralView:
    # Computed once at frame load for frame views and unbound-facet disclosure.
    dimensions: tuple[DimensionView, ...]
    period_grain: str
    coverage: tuple[str, str] | None
    # The one span every row shares, or `None` for a frame of points.
    span: str | None
    series_count: int


@dataclass(frozen=True)
class LeftOutSeries:
    """an observation group with no row at a rolling anchor's period.

    `root` is the index of the population the observation group belongs to, in the order of the
    recipe's populations: one per root dataset. `coordinates` maps that dataset's columns
    to the observation group's values, and `label` is its display name."""

    root: int
    coordinates: Mapping[str, str]
    label: str


@dataclass(frozen=True)
class NamedSeries:
    """an observation group a card names without drawing it: its display `label`, and the `coordinates`
    that identify it, each dimension it is known by mapped to its value."""

    label: str
    coordinates: Mapping[str, str]


@dataclass(frozen=True)
class RollingAnchor:
    """The period "latest" names on a derived frame, as its recipe records it.

    `rule` names the anchor rule that chose `period`, `dfo_frame_grammar.rolling.ANCHOR_RULE`
    when the recipe was written. `left_out` lists the observation group that rule left without a row at
    `period`, in the recipe's order, and is empty when the recipe left none out. `left_out` is `None`
    when the period comes from a record that names no left-out groups, such as a v2 version's
    resolved periods. `latest` then names the selected groups with no row at `period`."""

    period: str
    rule: str
    left_out: tuple[LeftOutSeries, ...] | None = ()


@dataclass(frozen=True)
class Continuation:
    """How a frame's observation group continue past their last period with the same source's
    estimates: each entry names the continuing method and the method and source of the observation group
    it continues (`dfo_data_tools.materialise.vocabulary.continued_series.ContinuedSeries`). A row an entry admits
    extends the observation group that has the same cells under the method it continues."""

    series: tuple[ContinuedSeries, ...]


@dataclass(frozen=True)
class ResolvedFrame:
    """`manifest` is the stored Datasets version document the frame was minted under
    (`dfo_apis.datasets.versions.manifests.manifest.version_document`). `retrieved_on` is the UTC date the platform first
    stored this frame's canonical frame, which is when its values were read from their
    sources, or for a v2 calculation the oldest such date of the versions it read, and `None` where
    that is not known. A minted component's `provenance.sources[]` states it as `retrieved`. `anchor` is the
    rolling anchor a derived frame's recipe records, and `None` for a dataset frame or a recipe
    without one. An intent's relative periods count from `anchor.period` when it is set, and from
    the newest period half of the component's observation groups have otherwise (`dfo_data_tools.assembler.intents.rolling`).
    `description_record` is the version's description record, and `None` for a version that
    has none yet or whose record could not be read. `replay_key` is the key a derived frame's
    recipe replays it under, and `None` for a dataset frame or a frame with no recipe yet.
    `dfo_data_tools.platform.generation` is the graph generation token the store's label read started under, and
    `catalogue_build` the build id of the origin catalogue that load was bound to, with the
    bound release (`dfo_data_tools.indexes.binding.catalogue.current_words_build`).
    both are `None` for a store that reads no graph, and `dfo_data_tools.platform.generation` is `None` when the
    generation was unknown. A card's vocabulary revision hashes both
    (`dfo_data_tools.assembler.mint.card_description`).
    `source_documents` has what each cited source's document says today, by provenance dcid,
    as the store's citation read found it: the publisher, the last download and the next
    release. A source the read did not document has no entry. `input_records` has the
    records of the versions a computed version was computed from, in the order its record lists
    them, read with `description_record`; an input without an id or a record has none, and the
    tuple is empty for a dataset version or where the read failed. `labels` then maps each bare
    dcid, the labels of the refs each input's title names, so a card identifies each input by its
    title (`dfo_data_tools.description.text.compose.version_title`). Where a growth or a rank makes
    the rows of a variable changes of it or ranks by it, its `dcid:` ref has a label that says so,
    and its bare dcid the variable's own. `continuation` is the continuation
    `dfo_data_tools.assembler.core.frame_view.frame_continuation` reads from `manifest`, the
    one `structural_view` counts observation group under and selectors resolve under, and `None` when
    nothing continues the frame's observation group. `descriptions` has the graph `description` of the
    one variable the version's definition resolved to, by bare dcid, when that variable is a
    World Development Indicators variable, and defines the version's measure
    (`dfo_data_tools.description.words.world_bank`). It is empty otherwise. `rendering` is the JSON object a card
    revision stores with the frame (`RevisionRecord.frame_rendering`), as the frame's stored
    records say at this load. It has a dataset frame's groupby and party-totals cut, and is
    `None` for a derived frame, whose recipe row has its identity, and when the records do
    not say.
    `codes_by_label` maps each decoded `stat_var_<code_system>` column name to a map of
    unique labels to code dcids. A stored revision's `select` value naming such a label binds that
    dcid on a render (`dfo_data_tools.assembler.intents.rolling.StoredSelect`), for a revision written on a frame
    whose column contained labels. It is empty for a store that reads no code index.
    `overlapping_reporters` has the reporting organisations a card counts in the
    `reporting_organisation` cells it draws (`dfo_data_tools.assembler.mint.selection`): the member provenances
    of the datasets the code index declares `members_report_overlapping_accounts` for
    (`dfo_apis.datasets.render.reporter_counts.overlapping_reporters`), the policy of a dataset frame and a
    computed one alike. It is empty for a frame with no reporter column and for a store that
    reads no code index.
    `priced_unit` gives what a drawing states for the unit of a row and its `stat_var`. The unit is a
    ref, `None`, or the JSON form of a converted or composed unit, and is stated as
    `{currency, prices, base_year}`, as words, or as a composed unit of these. It gives `None`
    for one that is stated as it is. A drawing on a frame without it
    states every native unit by its label.
    `ordinal` says that the values are ranks, 1 being first. A bar chart whose intent has no `order`
    then draws rank 1 first.
    """

    frame_ref: FrameRef
    frame: Mapping[str, object]
    structural_view: StructuralView
    manifest: Mapping[str, object]
    labels: Mapping[str, str]
    retrieved_on: datetime.date | None
    anchor: RollingAnchor | None = None
    description_record: DescriptionRecord | None = None
    replay_key: str | None = None
    graph_generation: str | None = None
    catalogue_build: str | None = None
    source_documents: Mapping[str, SourceDocumentFacts] = field(default_factory=dict)
    input_records: Sequence[DescriptionRecord] = ()
    continuation: Continuation | None = None
    descriptions: Mapping[str, str] = field(default_factory=dict)
    rendering: Mapping[str, object] | None = None
    codes_by_label: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    overlapping_reporters: frozenset[str] = frozenset()
    priced_unit: Callable[[object, object], Mapping[str, object] | str | None] | None = None
    ordinal: bool = False


# Why a frame does not load. Publishing an `ops_`/`ocv_` pair can make `ops_unsupported` succeed
# on retry. `recipe_pending` (a derived frame with no recipe yet), which a recipe write clears, and
# `recipe_unreadable` (a store with no recipe reader, or a recipe root naming no dataset version),
# which no retry clears, refuse a pin. `io` is a failure to obtain a frame's bytes, or the memory
# to decode them.
FrameUnavailableReason = Literal[
    "revoked",
    "expired",
    "missing_rendering",
    "digest_mismatch",
    "ops_unsupported",
    "quarantined",
    "recipe_pending",
    "recipe_unreadable",
    "io",
    "busy",
    "unknown",
]


class FrameOutcome(NamedTuple):
    """What a `FrameUnavailable` reason refuses with. `retryable` is the client's bit: the same
    request may pass once the client or the frame's owner acts. `transient` is a reader's: a
    later read of this same frame may pass with nothing done, so a reader that falls back when a
    frame cannot be loaded raises it instead."""

    code: str
    retryable: bool
    transient: bool


# The outcome of each `FrameUnavailable` reason. `expired`, `ops_unsupported` and
# `recipe_pending` can succeed once the frame is republished or its recipe written. Revoked,
# missing, digest mismatch, quarantined, and unknown refs are permanent. A store that fails to
# answer (`io`), and a Datasets surface at capacity (`busy`), is `service_unavailable` and
# transient. A recipe the store cannot read (`recipe_unreadable`) is write-once, so no retry
# clears it.
FRAME_UNAVAILABLE_OUTCOME: Mapping[FrameUnavailableReason, FrameOutcome] = MappingProxyType(
    {
        "expired": FrameOutcome("frame_unavailable", retryable=True, transient=False),
        "revoked": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "ops_unsupported": FrameOutcome("frame_unavailable", retryable=True, transient=False),
        "missing_rendering": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "digest_mismatch": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "quarantined": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "recipe_pending": FrameOutcome("frame_unavailable", retryable=True, transient=False),
        "unknown": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "io": FrameOutcome("service_unavailable", retryable=True, transient=True),
        "busy": FrameOutcome("service_unavailable", retryable=True, transient=True),
        "recipe_unreadable": FrameOutcome("internal_error", retryable=False, transient=False),
    }
)

# Fail at import if a reason and its outcome drift apart, or a transient reason is one the
# client may not retry.
if set(FRAME_UNAVAILABLE_OUTCOME) != set(get_args(FrameUnavailableReason)):
    raise AssertionError(
        f"FRAME_UNAVAILABLE_OUTCOME {sorted(FRAME_UNAVAILABLE_OUTCOME)} does not match "
        f"FrameUnavailableReason {sorted(get_args(FrameUnavailableReason))}"
    )
if any(
    outcome.transient and not outcome.retryable for outcome in FRAME_UNAVAILABLE_OUTCOME.values()
):
    raise AssertionError("a transient FrameUnavailable reason is not retryable")

# The reasons a later read of the same frame may pass (`FrameOutcome.transient`).
TRANSIENT_FRAME_REASONS: frozenset[FrameUnavailableReason] = frozenset(
    reason for reason, outcome in FRAME_UNAVAILABLE_OUTCOME.items() if outcome.transient
)


class FrameUnavailable(Exception):
    def __init__(
        self,
        *,
        reason: FrameUnavailableReason,
        detail: str,
        retry_after_s: float | None = None,
    ) -> None:
        self.reason = reason
        self.detail = detail
        self.retry_after_s = retry_after_s
        super().__init__(detail)


class FrameStore(Protocol):
    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame: ...
    # `True` means created or reactivated. `False` means already active.
    # `None` leaves the change status unknown. A new pinned copy spends the pin budgets, and an
    # open `caller`'s `pin` limit too (`dfo_apis.datasets.admission.retention_admission`).
    def pin(
        self, *, frame_ref: FrameRef, component_id: str, caller: Caller | None = None
    ) -> bool | None: ...


@dataclass(frozen=True)
class RevisionRecord:
    component_id: str
    revision: int
    stored_intent: Mapping[str, object]
    resolved_payload: Mapping[str, object]
    catalog_version: str
    schema_version: int
    # The minting release's formatter profile. Reads format the fact summary from it.
    formatter_profile: Mapping[str, object]
    # One id/coordinates entry per resolved observation group, stored outside the validated envelope.
    # `None` on older revisions reads back as empty coordinates for each observation group.
    series_coordinates: Sequence[Mapping[str, object]] | None = None
    # The instant the store recorded the revision, which never changes. `None` only on a record
    # the write path builds before the store stamps it. Every read returns it set.
    created_at: datetime.datetime | None = None
    # The rendering of the frame `stored_intent.frame_ref` names, recorded when the revision
    # first drew that frame (`ResolvedFrame.rendering`) and kept by every revision on the same
    # frame, so a draw on a later frame matches the rendering the card was made from. Recorded
    # at create; `None` for a note, a derived frame, a frame whose records did not say, and a
    # revision stored before migration 0011. A revision written on a derived frame while its
    # recipe hash was recorded here has `{"normal_form_hash": ...}`, which no reader reads,
    # since the recipe rows have a derived frame's identity.
    frame_rendering: Mapping[str, object] | None = None


@dataclass(frozen=True)
class CompositionMembership:
    """A component's composition and its current head revision.

    Membership is fixed at creation."""

    composition_id: str
    revision: int


class DraftNotFound(Exception):
    """No component or composition exists at this id. Maps to `not_found`. `detail`, which a
    door answers the caller with, names the id, and the message, which a log prints, does not."""

    def __init__(self, *, subject_kind: str, subject_id: str) -> None:
        self.subject_kind = subject_kind  # "component" | "composition"
        self.subject_id = subject_id
        self.detail = f"no {subject_kind} exists at id {subject_id!r}"
        super().__init__(f"no such {subject_kind}")


class EditConflict(Exception): ...  # -> edit_conflict (vanished component/revision mid-flight)


class WriteTokenInUse(Exception):
    """A create's `write_token_sha256` already names a committed component.

    Raised by `begin_write` on a create whose digest another create stored first, including one
    that committed while this create waited on it. The write rolls back. `prior_create` then
    names the component that has the digest."""

    def __init__(self) -> None:
        super().__init__("a component already stores this write-token digest")


@dataclass(frozen=True)
class PriorCreate:
    """The component a write-token digest names, and the request hash its create stored.

    `composition_id` is the composition the component joined at create, or `None`.
    `create_request_sha256` is `None` when the create stored no request hash."""

    component_id: str
    composition_id: str | None
    create_request_sha256: bytes | None


class WriteContext(Protocol):
    # Entry locks the stored-intent row (SELECT ... FOR UPDATE).
    # `append` returns the new composition revision, or `None` if untouched.
    @property
    def component_id(self) -> str: ...  # echoes begin_write's component_id, create or revise

    @property
    def composition_id(
        self,
    ) -> str | None: ...  # resolved id ("new" already minted), None when untouched

    @property
    def current(self) -> RevisionRecord | None: ...  # None on create

    def append(
        self, *, record: RevisionRecord, composition_entry: CompositionAppend | None
    ) -> (
        int | None
    ): ...  # returns the minted composition revision, None when no composition touched


class RevisionStore(Protocol):
    """With a `cmp_` or `cps_` id grants read. The store keeps each draft's write-token
    digest and hands it back, and the pipeline compares it, so the store checks no caller."""

    def read_current(self, *, component_id: str) -> RevisionRecord | None: ...

    # An unknown `component_id` raises `DraftNotFound`.

    def read_revision(self, *, component_id: str, revision: int) -> RevisionRecord | None: ...

    # An unknown `component_id` raises `DraftNotFound`. `None` means that revision is missing.

    def allocate_component_id(self) -> str: ...

    # Called before create's transaction so frame pinning runs outside the row lock.
    # The store owns the `cmp_` + ULID format. Allocation does no I/O or locking.

    def composition_of(self, *, component_id: str) -> CompositionMembership | None: ...

    # An unknown `component_id` raises `DraftNotFound`. `None` means the component has no
    # composition.

    def write_token_digest(
        self, *, subject_kind: WriteSubjectKind, subject_id: str
    ) -> bytes | None: ...

    # The SHA-256 digest of the subject's write token, stored once at creation and never
    # changed. `None` means the subject predates write tokens. An unknown id raises
    # `DraftNotFound`.

    def prior_create(self, *, write_token_sha256: bytes) -> PriorCreate | None: ...

    # The component whose create stored this write-token digest, read in its transaction,
    # so it sees any create committed before the call. `None` means no component stores it.

    def begin_write(
        self,
        *,
        component_id: str,
        is_create: bool,
        composition_id: str | None,
        write_token_sha256: bytes | None = None,
        composition_write_token_sha256: bytes | None = None,
        create_request_sha256: bytes | None = None,
    ) -> AbstractContextManager[WriteContext]: ...

    # `component_id` is allocated before create. `is_create` selects insert or revise.
    # `composition_id="new"` mints `cps_`. An unknown composition id, or a revise of an
    # unknown component id, raises `DraftNotFound`. A create stores `write_token_sha256` on
    # the new component, and `composition_id="new"` stores `composition_write_token_sha256`
    # on the new composition, and `create_request_sha256` on the new component. A revise
    # ignores all three. An omitted write-token digest stores NULL, which leaves the draft
    # read-only. A component write-token digest is unique: a create whose digest another
    # component already stores raises `WriteTokenInUse`. If a pending create reserved the
    # digest, wait for that create to finish first.
    # Locks acquire composition before component.


@dataclass(frozen=True)
class CompositionAppend:
    composition_id: str  # resolved id (post-"new"-minting)
    actor: str  # "model" (provisional, no caller identity exists)


class ReleaseRegistry(Protocol):
    def pinned(self) -> CatalogueRelease: ...  # this deployment's mint-side release


class VocabularySource(Protocol):
    """Today's words a card's description is worded from.

    `current` gives the words no frame has: the code index, the measure index and the
    publisher short names. The assembler adds the labels and source documents of the frame a
    card draws, and revises the vocabulary's revision with the graph generation and catalogue
    build they were read under (`dfo_data_tools.assembler.mint.card_description`)."""

    def current(self) -> Vocabulary: ...
