"""In-memory fakes for the frame, revision, release-registry and vocabulary ports.

They reproduce store refusals without a database or network. `FakeReleaseRegistry`
wraps one `CatalogueRelease`, and `FakeVocabularySource` one `Vocabulary`."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

from dfo_data_tools.assembler.catalogue import CatalogueRelease, load_release
from dfo_data_tools.assembler.core.ports import (
    CompositionAppend,
    CompositionMembership,
    DraftNotFound,
    EditConflict,
    FrameRef,
    FrameUnavailable,
    ResolvedFrame,
    RevisionRecord,
    WriteContext,
)
from dfo_data_tools.description.words.vocabulary import Vocabulary
from dfo_data_tools.platform.wire.caller import Caller

__all__ = ["FakeFrameStore", "FakeReleaseRegistry", "FakeRevisionStore", "FakeVocabularySource"]


class FakeFrameStore:
    """Stores frames by `FrameRef`, registered with `put`.

    `pin` is idempotent and records pins for assertions. Unknown frames raise
    `FrameUnavailable`. `release_pin_error` makes `release_pin` raise."""

    def __init__(
        self,
        *,
        frames: Mapping[FrameRef, ResolvedFrame] | None = None,
        release_pin_error: Exception | None = None,
    ) -> None:
        self._frames: dict[FrameRef, ResolvedFrame] = dict(frames or {})
        self._pins: list[tuple[FrameRef, str]] = []
        self.release_pin_error = release_pin_error

    def put(self, *, resolved_frame: ResolvedFrame) -> None:
        self._frames[resolved_frame.frame_ref] = resolved_frame

    def load(self, *, frame_ref: FrameRef) -> ResolvedFrame:
        try:
            return self._frames[frame_ref]
        except KeyError:
            raise FrameUnavailable(
                reason="io", detail=f"no fake frame registered for {frame_ref!r}"
            ) from None

    def pin(self, *, frame_ref: FrameRef, component_id: str, caller: Caller | None = None) -> bool:
        if frame_ref not in self._frames:
            raise FrameUnavailable(reason="io", detail=f"cannot pin unknown frame {frame_ref!r}")
        entry = (frame_ref, component_id)
        if entry in self._pins:
            return False
        self._pins.append(entry)
        return True

    def release_pin(self, *, frame_ref: FrameRef, component_id: str) -> None:
        if self.release_pin_error is not None:
            raise self.release_pin_error
        entry = (frame_ref, component_id)
        if entry in self._pins:
            self._pins.remove(entry)

    @property
    def pins(self) -> tuple[tuple[FrameRef, str], ...]:
        return tuple(self._pins)


class FakeRevisionStore:
    """Dict-backed `RevisionStore` fake, whose components `add_component` registers. An id
    grants read, as in the live store.

    An unknown component id raises `DraftNotFound`. `begin_write` snapshots `current`,
    stages appends, and commits on clean exit. A stale prior revision raises
    `EditConflict`. During an open write, calls from that thread to `composition_of` or
    `read_revision` raise `RuntimeError`. `read_current` is allowed. A committed revision's `created_at` is
    `clock()` at commit, as the live store's column default stamps it at insert."""

    def __init__(self, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._clock = clock
        self._revisions: dict[str, list[RevisionRecord]] = {}
        self._compositions: dict[str, list[CompositionAppend]] = {}
        # Composition membership is set once, by `add_component`, and stays fixed after that. This is a plain id map, independent of
        # `_compositions`, which has no `component_id` field.
        self._component_compositions: dict[str, str] = {}
        self._local = threading.local()

    def _refuse_if_write_open(self, *, method: str) -> None:
        if getattr(self._local, "write_depth", 0) > 0:
            raise RuntimeError(
                f"{method}() called on this store while a write is open on this thread"
            )

    def _require_component(self, *, component_id: str) -> list[RevisionRecord]:
        revisions = self._revisions.get(component_id)
        if revisions is None:
            raise DraftNotFound(subject_kind="component", subject_id=component_id)
        return revisions

    def read_current(self, *, component_id: str) -> RevisionRecord | None:
        revisions = self._require_component(component_id=component_id)
        return revisions[-1] if revisions else None

    def read_revision(self, *, component_id: str, revision: int) -> RevisionRecord | None:
        self._refuse_if_write_open(method="read_revision")
        for record in self._require_component(component_id=component_id):
            if record.revision == revision:
                return record
        return None

    def composition_of(self, *, component_id: str) -> CompositionMembership | None:
        self._refuse_if_write_open(method="composition_of")
        self._require_component(component_id=component_id)
        composition_id = self._component_compositions.get(component_id)
        if composition_id is None:
            return None
        return CompositionMembership(
            composition_id=composition_id, revision=len(self._compositions.get(composition_id, ()))
        )

    def add_component(self, *, component_id: str, composition_id: str | None = None) -> None:
        """Register a component with no revision yet, a member of `composition_id` when given."""
        self._revisions[component_id] = []
        if composition_id is not None:
            self._compositions.setdefault(composition_id, [])
            self._component_compositions[component_id] = composition_id

    @contextmanager
    def begin_write(self, *, component_id: str) -> Generator[WriteContext]:
        revisions = self._require_component(component_id=component_id)
        ctx = _WriteContextImpl(
            store=self,
            component_id=component_id,
            composition_id=self._component_compositions.get(component_id),
            current=revisions[-1] if revisions else None,
        )
        self._local.write_depth = getattr(self._local, "write_depth", 0) + 1
        try:
            yield ctx
        finally:
            self._local.write_depth -= 1
        ctx._commit()


@dataclass
class _WriteContextImpl:
    store: FakeRevisionStore
    component_id: str
    composition_id: str | None
    current: RevisionRecord | None
    _staged: RevisionRecord | None = field(default=None, init=False)
    _staged_composition: CompositionAppend | None = field(default=None, init=False)

    def append(
        self, *, record: RevisionRecord, composition_entry: CompositionAppend | None
    ) -> int | None:
        live = self.store._revisions.get(self.component_id, [])
        live_current = live[-1] if live else None
        expected_prior_revision = self.current.revision if self.current else 0
        actual_prior_revision = live_current.revision if live_current else 0
        if actual_prior_revision != expected_prior_revision or record.revision != (
            expected_prior_revision + 1
        ):
            raise EditConflict
        self._staged = record
        self._staged_composition = composition_entry
        if composition_entry is None:
            return None
        # Return the staged composition revision before the write context commits.
        return len(self.store._compositions.get(composition_entry.composition_id, [])) + 1

    def _commit(self) -> None:
        if self._staged is not None:
            self.store._revisions[self.component_id].append(
                dataclasses.replace(self._staged, created_at=self.store._clock())
            )
        if self._staged_composition is not None:
            self.store._compositions.setdefault(self._staged_composition.composition_id, []).append(
                self._staged_composition
            )


class FakeReleaseRegistry:
    """`ReleaseRegistry` fake with a configurable release.

    Loads the baked release lazily."""

    def __init__(self, *, release: CatalogueRelease | None = None) -> None:
        self._release = release

    def _resolved_release(self) -> CatalogueRelease:
        if self._release is None:
            self._release = load_release()
        return self._release

    def pinned(self) -> CatalogueRelease:
        return self._resolved_release()


class FakeVocabularySource:
    """`VocabularySource` fake that gives one `Vocabulary`."""

    def __init__(self, *, vocabulary: Vocabulary) -> None:
        self._vocabulary = vocabulary

    def current(self) -> Vocabulary:
        return self._vocabulary
