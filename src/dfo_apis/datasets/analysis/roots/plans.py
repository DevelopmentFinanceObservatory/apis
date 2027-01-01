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
    """A root read from its frame-layout file `artifact`."""

    artifact: ArtifactEntryModel


@dataclass(frozen=True)
class LocatedFrame:
    """A root read from its version's stored frame at `location`, as `locate` found it."""

    location: StoredArtifactLocation


@dataclass(frozen=True)
class UnstoredFrameLayout:
    """A root read from the frame-layout bytes `data` a verification rendered in memory."""

    data: bytes


@dataclass(frozen=True)
class UnstoredFrame:
    """A root read from the canonical frame `file` a verification rendered in memory."""

    file: UnstoredFile


@dataclass(frozen=True)
class RootPlan:
    """What the records say of a root (`LiveRootSource._planned`): `named`, the dataset
    version it reads, whose manifest is `stored`; `options`, the mint options it is read with; and `stat_vars`, the
    version's statistical variables with data, which count what a groupby summed where no stored
    rendering does.

    `render` says what the records leave open:

    - `none`: `served`, the stored frame or a stored rendering, serves the read.
    - `render`: no stored file serves the rendering, which is made in memory before it is read.
    - `count`: the version's statistical variables are known once its stored frame's `stat_var`
      column is read."""

    named: DatasetRoot
    stored: Manifest
    options: Mapping[str, Any]
    render: Literal["none", "render", "count"] = "none"
    served: Manifest | None = None
    stat_vars: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Needs:
    """A fact a root's plan waits on (`LiveRootSource._planned`), acquired
    (`LiveRootSource._acquire`) before the root is planned again: `stat_vars`, the statistical
    variables of the version `plan` reads, from its stored frame's `stat_var` column; `render`, the
    rendering `plan` names, made in memory."""

    kind: Literal["stat_vars", "render"]
    plan: RootPlan


# The most plans one root's resolution makes: one for the fact it may acquire, then the final
# plan. A root acquires at most the statistical variables of the version its groupby sums. A
# rendering is made outside the resolution (`RenderNeeded`).
MOST_PLANS = 2


@dataclass(frozen=True)
class Recorded:
    """The newest version a minting rendering recorded as made from a dataset version
    (`RecordedRenderings.lookup`): `frame`, its servable stored frame, else `None`; and
    `manifest`, its manifest narrowed to the rendering's servable files, whether or not `frame` is
    served, built by `narrowed` on its first read, so a version that serves nothing builds
    none."""

    frame: StoredArtifactLocation | None
    narrowed: Callable[[], Manifest]

    @cached_property
    def manifest(self) -> Manifest:
        return self.narrowed()


Handle = FrameLayoutFile | LocatedFrame | UnstoredFrameLayout | UnstoredFrame
"""What `read` reads. `resolve` gives a root read from its stored frame no handle, so a root
`locate` has not located holds none `read` accepts."""
