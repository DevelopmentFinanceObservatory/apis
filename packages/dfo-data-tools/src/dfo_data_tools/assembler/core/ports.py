"""Protocols for frame access, revision writes, catalogue releases and a card's words."""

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
    "ReleaseRegistry",
    "ResolvedFrame",
    "RevisionRecord",
    "RevisionStore",
    "RollingAnchor",
    "StructuralView",
    "VocabularySource",
    "WriteContext",
]


@dataclass(frozen=True)
class FrameRef:
    """Names a Datasets definition or Analysis Toolkit op-spec and its materialised result.

    An `ops_`/`ocv_` pair loads after analysis-mcp publishes it.
    Before publication, `FrameStore.load` raises `FrameUnavailable(reason="ops_unsupported")`."""

    spec_id: str
    content_version: str


@dataclass(frozen=True)
class DimensionView:
    """`total_count` counts non-null values."""

    name: str
    values: tuple[str, ...]
    total_count: int
    truncated: bool
    plural: bool
    holds_null: bool


@dataclass(frozen=True)
class StructuralView:
    dimensions: tuple[DimensionView, ...]
    period_grain: str
    coverage: tuple[str, str] | None
    span: str | None
    series_count: int


@dataclass(frozen=True)
class LeftOutSeries:
    """A series with no row at a rolling anchor's period. `root` indexes the recipe's populations."""

    root: int
    coordinates: Mapping[str, str]
    label: str


@dataclass(frozen=True)
class NamedSeries:
    label: str
    coordinates: Mapping[str, str]


@dataclass(frozen=True)
class RollingAnchor:
    """The period "latest" names on a derived frame. `left_out` is `None` when its record names no
    left-out groups.
    """

    period: str
    rule: str
    left_out: tuple[LeftOutSeries, ...] | None = ()


@dataclass(frozen=True)
class Continuation:
    series: tuple[ContinuedSeries, ...]


@dataclass(frozen=True)
class ResolvedFrame:
    """A loaded frame with what a card draws and states from it.

    `manifest` is the stored version document. Relative periods count from `anchor.period` when
    `anchor` is set. `retrieved_on` is when the platform first stored the frame, or the oldest such
    date of the versions a calculation read. It and `description_record` are `None` when unknown.
    Without `priced_unit`, native units are stated by label. `ordinal` says the values are ranks, 1
    first. `codes_by_label` maps each decoded code column to its unique labels' dcids.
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


# `recipe_missing` and `recipe_unreadable` refuse a pin, and no retry clears them.
FrameUnavailableReason = Literal[
    "revoked",
    "expired",
    "missing_rendering",
    "digest_mismatch",
    "ops_unsupported",
    "quarantined",
    "recipe_missing",
    "recipe_unreadable",
    "io",
    "busy",
    "unknown",
]


class FrameOutcome(NamedTuple):
    """`retryable` is the client's bit. `transient` means a later read may pass with nothing done,
    so a reader with a fallback raises instead.
    """

    code: str
    retryable: bool
    transient: bool


FRAME_UNAVAILABLE_OUTCOME: Mapping[FrameUnavailableReason, FrameOutcome] = MappingProxyType(
    {
        "expired": FrameOutcome("frame_unavailable", retryable=True, transient=False),
        "revoked": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "ops_unsupported": FrameOutcome("frame_unavailable", retryable=True, transient=False),
        "missing_rendering": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "digest_mismatch": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "quarantined": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "recipe_missing": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "unknown": FrameOutcome("frame_unavailable", retryable=False, transient=False),
        "io": FrameOutcome("service_unavailable", retryable=True, transient=True),
        "busy": FrameOutcome("service_unavailable", retryable=True, transient=True),
        "recipe_unreadable": FrameOutcome("internal_error", retryable=False, transient=False),
    }
)

# Fail at import if a reason and its outcome drift apart, or a transient one is not retryable.
if set(FRAME_UNAVAILABLE_OUTCOME) != set(get_args(FrameUnavailableReason)):
    raise AssertionError(
        f"FRAME_UNAVAILABLE_OUTCOME {sorted(FRAME_UNAVAILABLE_OUTCOME)} does not match "
        f"FrameUnavailableReason {sorted(get_args(FrameUnavailableReason))}"
    )
if any(
    outcome.transient and not outcome.retryable for outcome in FRAME_UNAVAILABLE_OUTCOME.values()
):
    raise AssertionError("a transient FrameUnavailable reason is not retryable")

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
    # `True` means created or reactivated, `False` already active, `None` unknown. A new pinned copy
    # spends the pin budgets.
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
    formatter_profile: Mapping[str, object]
    # `None` on older revisions reads back as empty coordinates.
    series_coordinates: Sequence[Mapping[str, object]] | None = None
    # `None` only before the store stamps it.
    created_at: datetime.datetime | None = None
    # The rendering recorded when a revision first drew `stored_intent.frame_ref`, kept so a later
    # draw matches. `None` for a note, a derived frame or a revision before migration 0011.
    frame_rendering: Mapping[str, object] | None = None


@dataclass(frozen=True)
class CompositionMembership:
    composition_id: str
    revision: int


class DraftNotFound(Exception):
    """`detail` names the id. The log message leaves it out."""

    def __init__(self, *, subject_kind: str, subject_id: str) -> None:
        self.subject_kind = subject_kind  # "component" | "composition"
        self.subject_id = subject_id
        self.detail = f"no {subject_kind} exists at id {subject_id!r}"
        super().__init__(f"no such {subject_kind}")


class EditConflict(Exception): ...  # -> edit_conflict (vanished component/revision mid-flight)


class WriteContext(Protocol):
    # Entry locks the stored-intent row (SELECT ... FOR UPDATE). `append` returns `None` if
    # untouched.
    @property
    def component_id(self) -> str: ...  # echoes begin_write's component_id

    @property
    def composition_id(
        self,
    ) -> str | None: ...  # the component's composition, None when it has none

    @property
    def current(self) -> RevisionRecord | None: ...  # None when no revision is stored

    def append(
        self, *, record: RevisionRecord, composition_entry: CompositionAppend | None
    ) -> (
        int | None
    ): ...  # returns the minted composition revision, None when no composition touched


class RevisionStore(Protocol):
    """A `cmp_` or `cps_` id grants read, and the store checks no caller."""

    def read_current(self, *, component_id: str) -> RevisionRecord | None: ...

    # An unknown `component_id` raises `DraftNotFound`.

    def read_revision(self, *, component_id: str, revision: int) -> RevisionRecord | None: ...

    # An unknown `component_id` raises `DraftNotFound`. `None` means that revision is missing.

    def composition_of(self, *, component_id: str) -> CompositionMembership | None: ...

    # An unknown `component_id` raises `DraftNotFound`. `None` means the component has no
    # composition.

    def begin_write(self, *, component_id: str) -> AbstractContextManager[WriteContext]: ...

    # Revises a stored component. An unknown `component_id` raises `DraftNotFound`.
    # Locks acquire composition before component.


@dataclass(frozen=True)
class CompositionAppend:
    composition_id: str
    actor: str  # "model" (provisional, no caller identity exists)


class ReleaseRegistry(Protocol):
    def pinned(self) -> CatalogueRelease: ...  # this deployment's mint-side release


class VocabularySource(Protocol):
    """`current` gives the words no frame has. The assembler adds the frame's labels and source
    documents.
    """

    def current(self) -> Vocabulary: ...
