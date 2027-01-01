"""The plan and handle types of a verification's root source (`RootPlan`, `Needs`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal

from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    PinnedFileReplaced,
    RootPin,
)
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    Manifest,
)
from dfo_apis.datasets.serving.reads.frame_rendering import UnstoredFile
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation


@dataclass(frozen=True)
class FrameLayoutFile:
    """`pin` is the digest the file must have, asserted before any byte is fetched."""

    artifact: ArtifactEntryModel
    pin: str | None = None


@dataclass(frozen=True)
class LocatedFrame:
    location: StoredArtifactLocation


@dataclass(frozen=True)
class UnstoredFrameLayout:
    data: bytes


@dataclass(frozen=True)
class UnstoredFrame:
    file: UnstoredFile


@dataclass(frozen=True)
class RefusalKey:
    options_sha256: str
    rendered_under: str
    fold_version: int
    method_status: str


@dataclass(frozen=True)
class RootPlan:
    """What the records say of a root.

    `render` is `none` when `served` answers the read, `render` when the rendering must be made in
    memory, and `count` when the statistical variables must first be read from the stored frame.

    At most one of `pin_linked` and `pin_refused` is set, and a plan with `pin_refused` waits on no
    fact. A root that reads no pinned file has neither.
    """

    named: DatasetRoot
    stored: Manifest
    options: Mapping[str, Any]
    render: Literal["none", "render", "count"] = "none"
    served: Manifest | None = None
    implied: Mapping[str, Any] | None = None
    sum_refused: Mapping[str, str] | None = None
    stat_vars: tuple[str, ...] | None = None
    pinned: RootPin | None = None
    pin_linked: Manifest | None = None
    pin_refused: PinnedFileReplaced | None = None


@dataclass(frozen=True)
class Needs:
    """A fact a root's plan waits on before it is planned again."""

    kind: Literal["stat_vars", "render"]
    plan: RootPlan


# One plan for each fact a root may acquire (the statistical variables of its version and of a cut's
# base), then the final one.
MOST_PLANS = 3


@dataclass(frozen=True)
class Recorded:
    """The newest version a rendering recorded as made from a dataset version. `frame` is its
    servable stored frame, and `manifest` is set whether or not that frame is served.
    """

    frame: StoredArtifactLocation | None
    narrowed: Callable[[], Manifest]

    @cached_property
    def manifest(self) -> Manifest:
        return self.narrowed()


Handle = FrameLayoutFile | LocatedFrame | UnstoredFrameLayout | UnstoredFrame
"""What `read` reads. A root resolved from its stored frame has no handle until `locate` finds it.
"""
