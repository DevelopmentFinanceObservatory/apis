"""What the analysis runner reads and refuses, and the bounds of a run.

No verb but `join` writes more rows than its inputs have, so the bounds on nodes, root rows and join
rows bound every intermediate frame.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Protocol, cast

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from dfo_analysis_engine.identity.execution_identity import (
    ExecutionIdentity,
)
from dfo_analysis_engine.refusal import RetryMode as EngineRetryMode
from dfo_analysis_engine.run.calls import (
    CarriedFacts,
    LeftOutNames,
)
from dfo_analysis_engine.run.evaluate import (
    Evaluation,
)
from dfo_analysis_engine.run.one_year import SummedRows
from dfo_analysis_engine.run.policy import CoreContributors, Rules
from dfo_analysis_engine.run.result import VerbResult
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.spec.steps import TotalMembers
from dfo_analysis_engine.verbs.leave_out import Covers
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    FrozenReason,
    Settleable,
    recorded_roots,
)
from dfo_apis.datasets.analysis.recipes.root_options import (
    ROOT_MINT_OPTIONS,
    DatasetRoot,
    RootRendering,
)
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.frames.left_out import policy_members
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotReader,
    SnapshotRevoked,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET, AnyDataset
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis
from dfo_data_tools.platform.wire.problem import Refusal

logger = logging.getLogger(__name__)

PLACE_ROLE_WORD = "place"
PLACE_COLUMN = "observationAbout"
STAT_VAR_WORD = "stat_var"

# The frame slots that the first and second inputs of each verb fill, in that order.
SLOTS: Mapping[str, tuple[str, str | None]] = {
    Verb.AGGREGATE: ("frame_ref", None),
    Verb.GROWTH: ("frame_ref", None),
    Verb.RANK: ("frame_ref", None),
    Verb.FILTER: ("frame_ref", None),
    Verb.SUM_OF: ("frame_ref", "right_frame_ref"),
    Verb.JOIN: ("frame_ref", "right_frame_ref"),
    Verb.SHARE_OF: ("frame_ref", "denominator_frame_ref"),
    Verb.QUOTIENT_OF: ("frame_ref", "denominator_frame_ref"),
    Verb.COMPARE: ("right_frame_ref", "frame_ref"),
}

PRIMARY_SLOT = "frame_ref"
ROLLING = "rolling"
ANCHOR_ROOTS = "anchor_roots"
DEFAULT_MAX_NODES = 64
DEFAULT_MAX_ROOT_ROWS = 2_000_000
DEFAULT_MAX_JOIN_ROWS = 250_000


class DerivedRoot(BaseModel):
    """A frame an earlier analysis stored."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^ops_[0-9a-f]{32}$")
    content_version: str = Field(pattern=r"^ocv_[0-9a-f]{32}$")


type Latest = bool
"""`False` reads roots at the versions they name, `True` at their datasets' current versions."""


# --- Refusals and outcomes -----------------------------------------------------------------------


class FrameUnavailable(Refusal):
    """`latest_clears` is whether the same request with `latest=True` can answer."""

    latest_clears: bool = True

    def __init__(self, *, spec_id: str, content_version: str, reason: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.reason = reason
        if self.latest_clears:
            advice = " Run the analysis with latest=True to read its dataset's current version"
        else:
            advice = ""
        super().__init__(
            f"the frame {spec_id}, {content_version} cannot be read: {reason}.{advice}"
        )

    @property
    def fix(self) -> dict[str, Any]:
        if not self.latest_clears:
            return {}
        return {"spec_id": self.spec_id, "content_version": self.content_version, "latest": True}

    @property
    def retry_mode(self) -> EngineRetryMode:
        return (
            EngineRetryMode.CORRECT_AND_RETRY
            if self.latest_clears
            else EngineRetryMode.DO_NOT_RETRY
        )


class RootNotStored(FrameUnavailable):
    code = "snapshot_not_found"


class RootExpired(FrameUnavailable):
    code = "artifact_expired"


class RootRecipeMissing(FrameUnavailable):
    code = "recipe_not_found"
    latest_clears = False


class RootRenderingUnreadable(FrameUnavailable):
    """A stored recipe reads a root with options or a scope the runner does not read at any version,
    or with options a mint record may have copied from another request (`RENDERING_SHARED`).
    """

    code = "rendering_not_recorded"
    latest_clears = False


class RecipeFrozen(Refusal):
    """No retry clears it."""

    code = "recipe_frozen"

    def __init__(self, *, spec_id: str, content_version: str, verdict: Frozen) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        why = (
            f"its owner accepted it as frozen ({verdict.accepted})"
            if verdict.reason is FrozenReason.ACCEPTED
            else "its body is no recipe this runner reads"
        )
        super().__init__(
            f"the recipe of {spec_id}, {content_version} is never computed again: {why}; a card "
            "drawn from its frame keeps that frame"
        )


def recipe_roots(
    node: DerivedRoot,
    stored: Mapping[str, Any],
    *,
    pinned: bool = False,
) -> tuple[DatasetRoot, ...]:
    """With `pinned`, each root is pinned to the file its record names, so records of one version
    and rendering that read two files are two roots.

    Raises:
        RootRenderingUnreadable: The verdict names a root the runner does not read.
        RecipeFrozen: The body is no recipe the runner reads, or the owner accepted it as frozen.
    """
    found = recorded_roots(stored, pinned=pinned)
    match found:
        case tuple():
            return found
        case Settleable(scoped=scoped):
            # `recorded_roots` gives this verdict only for a recipe with a scoped root.
            assert scoped is not None
            # Only the recipe sweep clears a scope, so no retry clears this.
            dataset = stored["roots"][scoped]["dataset"]
            raise RootRenderingUnreadable(
                spec_id=dataset["spec_id"],
                content_version=dataset["content_version"],
                reason="its recipe reads it under a scope the runner does not read",
            )
        case Frozen(reason=FrozenReason.ROOT_NOT_READ | FrozenReason.RENDERING_SHARED):
            # Both reasons name a root, whose record names a dataset pair.
            assert found.root is not None
            dataset = stored["roots"][found.root]["dataset"]
            raise RootRenderingUnreadable(
                spec_id=dataset["spec_id"],
                content_version=dataset["content_version"],
                reason=_UNREAD_ROOT[found.reason],
            )
        case Frozen():
            raise RecipeFrozen(
                spec_id=node.spec_id, content_version=node.content_version, verdict=found
            )


_UNREAD_ROOT = {
    FrozenReason.ROOT_NOT_READ: (
        "a stored recipe reads it with options the runner does not read, or with a scope"
    ),
    FrozenReason.RENDERING_SHARED: (
        "a stored recipe copied its options from a mint record that may be another request's, "
        "so they do not name the rendering it was read in"
    ),
}


class AnalysisTooLarge(Refusal):
    code = "too_many_rows"

    def __init__(self, *, ceiling_kind: str, count: int, cap: int) -> None:
        self.ceiling_kind = ceiling_kind
        self.count = count
        self.cap = cap
        noun = _CEILING_NOUNS[ceiling_kind]
        super().__init__(f"the analysis holds {count} {noun}, over the ceiling of {cap}")


_CEILING_NOUNS = {
    "analysis_nodes": "nodes",
    "analysis_root_rows": "root rows",
    "analysis_output_rows": "output rows",
    "analysis_recipe_bytes": "bytes of recipe",
}


class RenderNeeded(Exception):
    """A root whose version is known only once a rendering is made, raised after the refusals the
    records decide.

    `rows` is an upper bound. Two roots with the same version and `options` read one frame. `read`
    makes the rendering from its plan, reading no record, and the caller must first reserve `charge`
    ledger bytes.
    """

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        rows: int,
        options: Mapping[str, Any],
        read: Callable[[], ResolvedRoot] | None = None,
        charge: int = 0,
    ) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.rows = rows
        self.options = dict(options)
        self.read = read
        self.charge = charge
        super().__init__(
            f"the rendering of {spec_id} {content_version} the root reads is not recorded"
        )


class StatVarsNeeded(RenderNeeded):
    """A root read summed, known only once the `stat_var` column of its version's stored frame is
    read.

    `rows` are the fewest the root can be read with, so a bound on them refuses no tree the run
    computes. `read` takes a separate reservation, and may raise the `RenderNeeded` that renders the
    root.
    """


ROOT_UNAVAILABLE = (FrameUnavailable, SnapshotRevoked)
"""What a root that cannot be read at its version raises."""


# --- Roots ---------------------------------------------------------------------------------------


RoleScope = Mapping[str, frozenset[str] | None]
"""The parties, as bare dcids, a root's data covers on each flow axis. `None` is every party."""


def role_scope_of(identity: Mapping[str, object]) -> RoleScope:
    scope: dict[str, frozenset[str] | None] = {
        str(axis): None for axis in cast("Sequence[str]", identity.get("open_roles") or ())
    }
    entities = cast("Mapping[str, Sequence[str]]", identity.get("entities") or {})
    for key, dcids in entities.items():
        if (axis := role_key_axis(key)) is not None:
            scope[axis] = frozenset(dcid.removeprefix("dcid:") for dcid in dcids)
    return scope


@dataclass(frozen=True, kw_only=True)
class ResolvedRoot:
    """`frame` is the pair the op-specs name the frame by, and `record` the mint record a recipe's
    `roots` has for it. `stat_vars_summed` has only the variables the version's trace names, so
    count them by `summed_count`. `carried` is `None` where the rendering states no move facts,
    which a run reads as every fact unknown.
    """

    frame: FrameRef
    dataset: FrameRef
    record: Mapping[str, Any]
    rendering: Mapping[str, Any]
    rows: int | None = None
    source: object = field(default=None, compare=False)
    stat_vars_summed: tuple[str, ...] = ()
    summed_count: int = 0
    reporters_summed: bool = False
    base_content_version: str | None = None
    # The datasets the version reads rows from, `None` where its source does not know them.
    datasets: tuple[str, ...] | None = None
    # `None` where the root's identity is unknown.
    role_scope: RoleScope | None = field(default=None, compare=False)
    # Whether a rolling period taken over another root of this one's dataset is counted without the
    # code columns that root lacks. A version 1 root leaves it off, and its run refuses.
    counted_without_codes: bool = field(default=False, compare=False)
    # Whether only a rolling period reads the root. It counts the lines with a row in each period
    # and none of their values, so the source may read a sum as those lines alone.
    counted_alone: bool = field(default=False, compare=False)
    carried: CarriedFacts | None = field(default=None, compare=False)
    # An upper bound on the version's groups, its roles' member counts multiplied, times the
    # statistical variables its trace resolved. `None` where it records none.
    groups: int | None = field(default=None, compare=False)
    # Reads the newest year the root's datasets report for its variables, `None` where its source
    # cannot. Called only for a tree that compares two years of a sum.
    newest_year: Callable[[], int | None] | None = field(default=None, compare=False, repr=False)
    # Whether the root's figures are known to be aid that leaves core contributions out of each
    # provider's figure, `None` where its source cannot say. Called only for a sum that leaves
    # providers out.
    bilateral_flows_alone: Callable[[], bool] | None = field(
        default=None, compare=False, repr=False
    )

    def version(self) -> dict[str, str]:
        """`base_content_version` is the version a `StatVar` sum read, when that is another. A
        rendering that cuts party totals names none.
        """
        read = {"spec_id": self.dataset.spec_id, "content_version": self.dataset.content_version}
        base = self.base_content_version
        if base is None or base == self.dataset.content_version:
            return read
        return {**read, "base_content_version": base}


@dataclass(frozen=True, kw_only=True)
class LocatedRoot(ResolvedRoot):
    """`RootSource.read` takes no other root, so a read that skips `locate_roots` fails the type
    check.

    `read_bytes` is `None` where the root is priced by its rows. `amount_rows` is how many rows
    state what its rows add up, `None` where each row is one separate amount. `optional_bytes` is
    read only where the run has room for it.
    """

    read_bytes: int | None = field(default=None, compare=False)
    amount_rows: int | None = field(default=None, compare=False)
    optional_bytes: int = field(default=0, compare=False)

    @classmethod
    def of(cls, root: ResolvedRoot, *, read_bytes: int | None = None) -> LocatedRoot:
        return cls(
            **{held.name: getattr(root, held.name) for held in fields(ResolvedRoot)},
            read_bytes=read_bytes,
        )


@dataclass(frozen=True, kw_only=True)
class LatestAsked:
    """How the reader of an analysis asked for its latest period.

    `named` is, by `spec_id`, the axes on which a dataset lists places or parties the reader names.
    `partners` state no such period but are matched in a step with a dataset counted from it.
    `period` is the latest period a rebuild repeats.
    """

    named: Mapping[str, frozenset[str]] = field(default_factory=dict)
    partners: frozenset[str] = frozenset()
    period: str | None = None


class SourceRules[Known](Rules[Known], Protocol):
    """What a build of a derived version knows of the frames it reads."""

    @property
    def latest_asked(self) -> LatestAsked | None: ...

    def covers(
        self, resolved: Sequence[ResolvedRoot]
    ) -> Callable[[frozenset[int]], Covers] | None: ...

    def core_contributors(
        self, resolved: Sequence[ResolvedRoot]
    ) -> Callable[[frozenset[int]], CoreContributors] | None: ...

    @property
    def replays(self) -> bool:
        """Whether the build repeats a version, whose steps were judged when it was first built."""
        ...

    def recorded_covers(
        self, read: Sequence[ResolvedRoot], *, grouped: Collection[str]
    ) -> Covers | None:
        """`None` for a build that is no rebuild. `grouped` are the columns whose members the sum
        lists.
        """
        ...

    def record_left_out(
        self,
        read: Sequence[ResolvedRoot],
        entries: Sequence[Mapping[str, Any]],
        *,
        grouped: Collection[str],
    ) -> None:
        """Keep `entries`, with what each covers, for the facts of the version."""
        ...

    @property
    def states_sums(self) -> bool:
        """Whether the run gives the rows of the sums its result is."""
        ...

    def root_sums(self, content_version: str) -> tuple[SummedRows, ...]: ...

    def root_left_out(self, content_version: str, frame: Frame) -> LeftOutNames: ...


class RootSource[Known](Protocol):
    @property
    def code_index(self) -> CodeIndex | None:
        """`None` where filter values on a breakdown column stay as stored."""
        ...

    def resolve(self, root: DatasetRoot, *, latest: Latest) -> ResolvedRoot: ...

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """Reads records only and makes the refusals they decide, before the run's ledger
        reservation.

        Raises:
            FrameUnavailable: The frame is missing from storage.
            SnapshotRevoked: The version is taken down.
            OverCeilingError: `bytes`, for a frame1 document past the decode bound.
        """
        ...

    def read(self, root: LocatedRoot) -> Frame:
        """Runs under the run's ledger reservation, and raises what `ROOT_UNAVAILABLE` lists."""
        ...

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None: ...

    def is_ratio(self, unit: UnitCell) -> bool:
        """Whether the values in `unit` are ratios, whose years no step may add."""
        ...

    def rules(self) -> SourceRules[Known] | None:
        """`None` where the cells of the frames decide, as in every version 1 analysis."""
        ...


@dataclass(frozen=True, kw_only=True)
class AnalysisStores:
    snapshot_reader: SnapshotReader
    artifact_store: ArtifactStore
    recipe_store: RecipeReader
    site: PublicSiteSettings
    now: Clock
    # `None` where no ledger bounds the process.
    ledger: ByteLedger | None


@dataclass(frozen=True, kw_only=True)
class AnalysisBounds:
    max_nodes: int = DEFAULT_MAX_NODES
    max_root_rows: int = DEFAULT_MAX_ROOT_ROWS
    max_join_rows: int = DEFAULT_MAX_JOIN_ROWS


@dataclass(frozen=True, kw_only=True)
class EvaluationFacts:
    """What a verification keeps of an `Evaluation` once its frame is freed."""

    ref: FrameRef
    shape: VerbResult = field(repr=False)
    execution_identity: ExecutionIdentity

    @classmethod
    def of(cls, evaluation: Evaluation) -> EvaluationFacts:
        return cls(
            ref=evaluation.ref,
            shape=evaluation.shape,
            execution_identity=evaluation.execution_identity,
        )


def party_total_members(
    codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], TotalMembers] | None:
    """The members of each party total that the roots a call reads may lack, which a rank's step
    counts where it does not rank them.

    A root open on the role's axis lacks none, since a member with no rows in it contributed
    nothing. A root that binds the axis has a total's rows only when it names the total, and then
    lacks the publishing members it does not name. A root of unknown scope, or without the axis, may
    lack every publishing member. A total whose members are not listed gives `None` when a root may
    lack members.
    """
    if codes is None:
        return None
    index = codes

    def for_roots(roots: frozenset[int]) -> TotalMembers:
        read = [resolved[root] for root in sorted(roots)]

        def members(role: str, total: str) -> frozenset[str] | None:
            axis = role_key_axis(role)
            lacking: list[tuple[ResolvedRoot, frozenset[str]]] = []
            for root in read:
                scope = root.role_scope
                if scope is None or axis is None or axis not in scope:
                    lacking.append((root, frozenset()))
                elif (bound := scope[axis]) is not None and total in bound:
                    lacking.append((root, bound))
            if not lacking:
                return frozenset()
            row = index.parties.get(total)
            if row is None or row.totals is None or not (held := policy_members(row.totals)):
                return None
            return frozenset(
                member
                for root, named in lacking
                for member in held
                if member not in named and _publishes(index, member, axis=axis, root=root)
            )

        return members

    return for_roots


def _publishes(index: CodeIndex, party: str, *, axis: RoleAxis | None, root: ResolvedRoot) -> bool:
    """True when the index has no row for the party. Any dataset counts when the root names none."""
    row = index.parties.get(party)
    if row is None:
        return True
    if axis is None:
        return False
    datasets: Collection[str] | AnyDataset = (
        ANY_DATASET
        if root.datasets is None
        else {dataset.removeprefix("dcid:") for dataset in root.datasets}
    )
    return row.publishes(axis, datasets)


__all__ = [
    "ROOT_MINT_OPTIONS",
    "ROOT_UNAVAILABLE",
    "AnalysisBounds",
    "AnalysisStores",
    "AnalysisTooLarge",
    "DatasetRoot",
    "DerivedRoot",
    "FrameUnavailable",
    "Latest",
    "LocatedRoot",
    "RecipeFrozen",
    "RenderNeeded",
    "ResolvedRoot",
    "RootExpired",
    "RootNotStored",
    "RootRecipeMissing",
    "RootRendering",
    "RootRenderingUnreadable",
    "RootSource",
    "StatVarsNeeded",
]
