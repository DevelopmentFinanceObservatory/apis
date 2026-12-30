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
    """A root read from its frame-layout file `artifact`. `pin` is the digest the file must
    have, for a root that reads the file its pin names (`_pinned_handle`), which `read`
    asserts before it fetches a byte."""

    artifact: ArtifactEntryModel
    pin: str | None = None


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
class RefusalKey:
    """What a refused sum is recorded under besides its version (`VersionFacts.refusal_key`):
    a column of `datasets.version_sum_refusal` each."""

    options_sha256: str
    rendered_under: str
    fold_version: int
    method_status: str


@dataclass(frozen=True)
class RootPlan:
    """What the records say of a root (`LiveRootSource._planned`): `named`, the dataset
    version it reads, whose manifest is `stored`; `options`, the mint options it is read with, summed as the planner
    implies (`implied`), unsummed when that sum's refusal is recorded (`sum_refused`);
    `stat_vars`, the version's statistical variables with data, known whenever the options have a groupby
    or path words may imply one.

    `render` says what the records leave open:

    - `none`: `served`, the stored frame or a stored rendering, serves the read.
    - `render`: no stored file serves the rendering, which is made in memory before it is read.
    - `count`: the version's statistical variables, and so its options, are known once its stored frame's
      `stat_var` column is read.

    `pinned` is the file the request root pins, and its verdict, decided from the link of the
    rendering the root names (`RootPlanner.pinned_link`), is either `pin_linked`, the
    rendering listing the pinned file that a read of that rendering reads
    (`RootPlanner.read_of`), or
    `pin_refused`, the refusal (`_pin_verdict`). `pin_linked` is set only for a root that
    reads the pinned file. A sum the planner implies, a cut read from its base and a root that
    reads a stored frame include the pin with neither: the pin vouches for the version at
    resolution, and the read is performed as the unpinned root's is. A plan with
    `pin_refused` reads nothing more and waits on no fact, and `LiveRootSource._final` raises
    it. For a party-totals cut, defer the refusal until the plan reads the cut's rows unsummed,
    and drop it if the plan sums them from the base."""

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
    """A fact a root's plan waits on (`LiveRootSource._planned`), acquired
    (`LiveRootSource._acquire`) before the root is planned again: `stat_vars`, the statistical
    variables of the version `plan` reads, from its stored frame's `stat_var` column; `render`, the
    rendering `plan` names, made in memory."""

    kind: Literal["stat_vars", "render"]
    plan: RootPlan


# The most plans one root's resolution makes: one for each fact it may acquire, then the final
# plan. A root acquires at most two here, the statistical variables of the version it names and
# of that version's base where a party-totals cut minted it (`RootPlanner.cut_base`). A rendering
# is made outside the resolution (`RenderNeeded`).
MOST_PLANS = 3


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
