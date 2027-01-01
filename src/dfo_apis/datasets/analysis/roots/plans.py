"""The plan and handle types of a verification's root source (`RootPlan`, `Needs`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal

from dfo_apis.datasets.analysis.runner.requests import DatasetRoot
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    Manifest,
)
from dfo_apis.datasets.serving.reads.frame_rendering import UnstoredFile
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation


@dataclass(frozen=True)
class FrameLayoutFile:
    artifact: ArtifactEntryModel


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
class RootPlan:
    """What the records say of a root.

    `render` is `none` when `served` answers the read, `render` when the rendering must be made in
    memory, and `count` when the statistical variables must first be read from the stored frame.
    """

    named: DatasetRoot
    stored: Manifest
    options: Mapping[str, Any]
    render: Literal["none", "render", "count"] = "none"
    served: Manifest | None = None
    stat_vars: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Needs:
    """A fact a root's plan waits on before it is planned again."""

    kind: Literal["stat_vars", "render"]
    plan: RootPlan


# One plan for the one fact a root may acquire (the statistical variables of its version), then the
# final one.
MOST_PLANS = 2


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
