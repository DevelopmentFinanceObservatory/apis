"""The plan and handle types of a live root source (`RootPlan`, `Needs`), and what the sources
of one request share (`CarriedReads`, `RequestFacts`).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from typing import Any, Literal

from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    PinnedFileReplaced,
    RootPin,
    StoredHead,
)
from dfo_apis.datasets.serving.reads.frame_rendering import UnstoredFile
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    Manifest,
)
from dfo_apis.datasets.wire.records.versions import (
    HeadVersion,
)
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    StoredArtifactLocation,
)
from dfo_apis.stores.specs.reader import StoredDefinition

__all__ = [
    "CarriedReads",
    "RequestFacts",
]


logger = logging.getLogger(__name__)


_RENDERED_ANEW_RETRY_AFTER_S = 1.0
"""How long a request whose root rendered another frame than it was keyed on waits before its
retry, which keys on the version the render recorded."""


@dataclass(frozen=True)
class _FrameLayoutFile:
    """A root read from its frame-layout file `artifact`. `pin` is the digest the file must
    have, for a root that reads the file its pin names (`_pinned_handle`), which `read`
    asserts before it fetches a byte."""

    artifact: ArtifactEntryModel
    pin: str | None = None


@dataclass(frozen=True)
class _LocatedFrame:
    """A root read from its version's stored frame at `location`, as `locate` found it."""

    location: StoredArtifactLocation


@dataclass(frozen=True)
class _UnstoredFrameLayout:
    """A root read from the frame-layout bytes `data` a verification rendered in memory."""

    data: bytes


@dataclass(frozen=True)
class _UnstoredFrame:
    """A root read from the canonical frame `file` a verification rendered in memory."""

    file: UnstoredFile


@dataclass(frozen=True)
class _Deferred:
    """A root resolved from records whose rendering of the dataset version `root` names is not
    served: `locate` renders it (`LiveRootSource._rendered`) with the record `options`, under
    `revoked_under`, counting `stat_vars` as the version's statistical variables."""

    root: DatasetRoot
    options: Mapping[str, Any]
    revoked_under: tuple[str, ...]
    stat_vars: tuple[str, ...] | None


@dataclass(frozen=True)
class _RefusalKey:
    """What a refused sum is recorded under besides its version (`VersionFacts.refusal_key`):
    a column of `datasets.version_sum_refusal` each."""

    options_sha256: str
    rendered_under: str
    fold_version: int
    method_status: str


@dataclass
class RequestFacts:
    """What one request's sources learned besides records, shared by every source the request
    makes (`CarriedReads.facts`), each true of a dataset version whatever the request's fate:
    `stat_vars`, the statistical variables each old-trace dataset version has rows for, by (spec id,
    version), as a source read them from records or its stored frame, so a later source, the
    run prepared again after its keying among them, reads none again; and `sum_refused`, each
    refused sum a source met or read, by (spec id, version, and what
    `VersionFacts.refusal_key` keys its record by), so no source folds it again."""

    stat_vars: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    sum_refused: dict[tuple[str, str, _RefusalKey], dict[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class RootPlan:
    """What the records say of a root (`LiveRootSource._planned`): `named`, the dataset
    version it reads, whose manifest is `stored`, judged for revocation under
    `revoked_under`; `options`, the mint options it is read with, summed as the planner
    implies (`implied`), unsummed when that sum's refusal is recorded (`sum_refused`);
    `stat_vars`, the version's statistical variables with data, known whenever the options have a groupby
    or path words may imply one; and `head`, the stored head under `latest: "stored"`.

    `render` says what the records leave open:

    - `none`: `served`, the stored frame or a stored rendering, serves the read.
    - `same_version`: the record is known, `version` the version it names, and its rendering
      is made before it is read; `rendering_keys` are the keys of that rendering's links,
      whose stored move facts the root includes (`RecordedRenderings.linked_facts`).
    - `new_version`: a sum or party-totals cut no servable record names, whose version is known
      once it is rendered.
    - `count`: the version's statistical variables, and so its options, are known once its stored frame's
      `stat_var` column is read.

    `pinned` is the file the request root pins, and its verdict, decided from the link of the
    rendering the root names (`RootPlanner.pinned_link`), is either `pin_linked`, the
    rendering listing the pinned file that a read of that rendering reads
    (`RootPlanner.read_of`), with `pin_effects`, the writes that read makes, or
    `pin_refused`, the refusal (`_pin_verdict`). `pin_linked` is set only for a root that
    reads the pinned file. A sum the planner implies, a cut read from its base and a root that
    reads a stored frame include the pin with neither: the pin vouches for the version at
    resolution, and the read is performed as the unpinned root's is. A plan with
    `pin_refused` reads nothing more and waits on no fact, and `LiveRootSource._final` raises
    it. For a party-totals cut, defer the refusal until the plan reads the cut's rows unsummed,
    and drop it if the plan sums them from the base. A pin-refused root does not make any read,
    mark or renewal, and may still have written the facts an earlier plan of it learned,
    which remain valid whatever the request's fate: a head settled (`settle_head`) and a sum the fold
    refused (`record_sum_refused`).

    The writes the plan's reads make (`_Effect`) are applied as its planning ends, a refusal or
    a failure included (`LiveRootSource._planned`)."""

    named: DatasetRoot
    stored: Manifest
    revoked_under: tuple[str, ...]
    options: Mapping[str, Any]
    render: Literal["none", "same_version", "new_version", "count"] = "none"
    served: Manifest | None = None
    version: str | None = None
    implied: Mapping[str, Any] | None = None
    sum_refused: Mapping[str, str] | None = None
    stat_vars: tuple[str, ...] | None = None
    head: StoredHead | None = None
    rendering_keys: tuple[str, ...] = ()
    pinned: RootPin | None = None
    pin_linked: Manifest | None = None
    pin_effects: tuple[_Effect, ...] = ()
    pin_refused: PinnedFileReplaced | None = None


@dataclass(frozen=True)
class Needs:
    """A fact a root's plan waits on (`LiveRootSource._planned`), acquired
    (`LiveRootSource._acquire`) before the root is planned again: `head`, the settle of the
    newest dataset `served` names; `stat_vars`, the statistical variables of the version `plan` reads, from
    its stored frame's `stat_var` column; `render`, the rendering `plan` names, made and stored,
    or made in memory by a verification."""

    kind: Literal["head", "stat_vars", "render"]
    plan: RootPlan | None = None
    served: StoredDefinition | None = None


class _SettleNeeded(Exception):
    """A newest root's head that only a settle names the version of (`Needs`, `head`)."""

    def __init__(self, served: StoredDefinition) -> None:
        super().__init__(served.spec_id)
        self.served = served


# The most plans one root's resolution makes: one for each fact it may acquire, then the final
# plan. A root acquires at most five: a newest root's head settled, the statistical variables of the version
# it names, and of that version's base where a party-totals cut minted it (`RootPlanner.cut_base`), which
# a newest root's version passes through as any other, a sum rendered, and the root rendered
# unsummed once the sum is refused. A render that settles the head again renders once more
# within the same acquisition (`_HeadSettledAgain`).
_MOST_PLANS = 6


@dataclass(frozen=True)
class _Recorded:
    """The newest version a minting rendering recorded as made from a dataset version
    (`RecordedRenderings.lookup`): `version`, its record; `keys`, the keys of the
    rendering's links; `stored`, its servable state at `now`; `frame`, its servable stored
    frame, else `None`; and `manifest`, its manifest narrowed to the rendering's servable
    files, whether or not `frame` is served, built by `narrowed` on its first read, so a
    version that serves nothing builds none."""

    version: HeadVersion
    keys: tuple[str, ...]
    stored: ServableVersion
    frame: StoredArtifactLocation | None
    narrowed: Callable[[], Manifest]
    now: datetime

    @cached_property
    def manifest(self) -> Manifest:
        return self.narrowed()


type _MarkKey = tuple[str, str, str, str, tuple[str, ...]]
"""A write a read makes once per request: its kind, a rendering read marked for render ahead
(`ReadEffects.read_marked`), a recorded version whose rendering is not served
(`ReadEffects.unserved_marked`), a file renewed (`ReadEffects.renewals`), a move
facts refill offered, or the read of listed files offered (`ReadEffects.refills`); the Spec and dataset version read from; then
the version and files of the rendering read, the recorded version and its rendering keys left
unserved, the renewed file's digest with its tier and `stored_at`, or no version and the files
whose refill or read is offered."""


@dataclass(frozen=True)
class _Effect:
    """A write a root's read makes, named by `key` and made by `run`, which a request makes
    once whichever source or plan reads the root (`CarriedReads.apply`)."""

    key: _MarkKey
    run: Callable[[], None]


class CarriedReads:
    """The reads one request marked for render ahead (`ReadEffects.read_marked`,
    `ReadEffects.unserved_marked`), the files it renewed (`ReadEffects.renewals`) and
    the refills it offered (`ReadEffects.refills`), each an `_Effect` applied here
    (`apply`), shared by every source the request makes: each keying,
    the keying again after a settle, the run or anchor, and the same again once a stored frame
    is found unreadable. So the request makes each such write once, whichever source reads
    it. Sources of one request run one after another, and a lock keeps a write single where
    roots resolve on several threads.

    `facts` has what the request's sources learned besides records (`RequestFacts`)."""

    def __init__(self) -> None:
        self._marked: set[_MarkKey] = set()
        self._lock = threading.Lock()
        self.facts = RequestFacts()

    def first(self, key: _MarkKey) -> bool:
        """Whether `key` is marked here for the first time, recording it."""
        with self._lock:
            if key in self._marked:
                return False
            self._marked.add(key)
            return True

    def apply(self, effects: Sequence[_Effect]) -> None:
        """Make each of `effects` this request has not made yet, in order."""
        for effect in effects:
            if self.first(effect.key):
                effect.run()


@dataclass(frozen=True)
class _Unserved:
    """A version a minting rendering recorded as made from the dataset version a root names,
    whose stored frame or file of the rendering is not served (`RecordedRenderings.rendering`), with
    the keys of that rendering's links."""

    content_version: str
    rendering_keys: tuple[str, ...] = ()


_Handle = _FrameLayoutFile | _LocatedFrame | _UnstoredFrameLayout | _UnstoredFrame
"""What `read` reads. `resolve` gives a root read from its stored frame no handle, so a root
`locate` has not located holds none `read` accepts."""


class _HeadSettledAgain(Exception):
    """A source that settles heads settled a newest dataset's head once more, a stored frame of
    its version named unusable, and the rebuild named the same version and stored its frame
    again (`RequestHeads.settle_unreadable`), so what failed on that frame is read
    again. It never leaves the source."""
