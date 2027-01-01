"""What the analysis runner reads and refuses: the roots of a stored recipe, what each resolves to,
where they are read from, and the bounds of a run.

A derived root (`DerivedRoot`) names a frame the version 1 API computed and stored with its
recipe. The runner expands it into that recipe (`planning.plan_recipe`), so it computes the whole
chain from its root datasets. An expanded node keeps its stored op-spec, rolling overlay and literal
periods included. The runner reads any recipe whose roots it reads and none of whose roots states a
scope (`replay_verdict.recorded_roots`). A root in a rendering the runner does not reproduce, or one
that states a scope, refuses `rendering_not_recorded`, naming that root, and a body that is no
recipe `recipe_frozen`. With `latest` false every root is read at the version it names. With
`latest` true each is read at the version its source gives for the same rendering, and each rolling
literal follows the latest period of that data.

Each root of a recipe is a dataset version (`{"spec_id", "content_version": "cv_..."}`) and its
`rendering`, the mint options data-mcp records for a fetched frame: `without_party_totals`;
`columns`, the enrichment columns its frame is read with; and `groupby`, the sum its frame was read
with (`mint_models.GroupbyOptions`), such as a breakdown or a sum over statistical variables. The
rendering is part of the root's identity: its mint options are the root record's `options`, which
the recipe's normal form names. Under archived replay a root pins the file its record names
(`artifact_digest`), so two records of one version and rendering that read two files are two roots.

An `aggregate`'s `leave_out`, `[{"column": "origin", "values": ["country/GBR"]}]`, sums without the
members it names, and lists every other member where `group_by` names the column too. A party goes
with the bodies below it, a code with the codes below it, and a group with its current members
(`covering.left_out_covers`), and the sum's step counts what went in `kept`. The runner fills what
each name covers into the op-spec (`covering.with_left_out`), so a changed membership gives the same
sum another id. A stored recipe sums the rows it first summed while its roots are read at the
versions it names, and a root `latest` moves has its names covered as they are now, under another id
where that differs. A sum that may still include a member refuses, except a stored recipe's over the
versions it names, which was checked when it was stored. A `stat_var_unresolved` names the summed
read (`_with_summed_read`).

A recipe identifies the roots its latest period is taken over, its `anchor_roots`, on its top node
alone, placed by one rule (`recipe_store.canonical_tree`,
`dfo_analysis_engine.spec.rolling.anchor_roots_of`). Its normal form names them, its `roots` lists
them after the tree's roots, and a replay takes its period over them again.

`compute_analysis` resolves every root, then reads the root frames and evaluates the tree
(`dfo_analysis_engine.run.evaluate`) under one permit, and stores nothing. `verify_analysis`
computes the tree of a stored recipe again at the versions its roots name, compares its frame with
the frame stored under its pair by `cv_` and by output digest, and stores nothing. It names every
root it cannot read at its version in its answer, and records an engine refusal or a cap the
computation meets as its outcome. A match over a root the recipe marks `RENDERING_SHARED` answers
`rendering_unproven`, never `same`. `builds.plan.compute_plan` runs the plan of a calculation through
the same functions.

Bounds: a tree has at most `max_nodes` nodes, its root frames at most `max_root_rows` rows together,
and a `join` writes at most `max_join_rows`. Every other verb writes no more rows than its first side
has, so these bound every intermediate frame. The root rows are checked against the counts the roots'
versions record before any frame is read, and against the rows read so far after each read. The
computed frame has at most `pricing.MAX_OUTPUT_ROWS` rows, checked as soon as the tree's top step has
computed it. Each refuses `too_many_rows`.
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
"""How a recipe's roots are read: `False` at the versions they name, `True` at their datasets'
current versions."""


# --- Refusals and outcomes -----------------------------------------------------------------------


class FrameUnavailable(Refusal):
    """A root the runner cannot read. Each subclass names why under a Datasets code.
    `latest_clears` is whether the same request with `latest=True`, which reads the root's
    dataset at its current version, can answer: its message, `fix` and `retry_mode` say so, and
    a refusal it cannot clear names no fix and `do_not_retry`."""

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
    """No version is stored at the root's pair. Maps to `snapshot_not_found`."""

    code = "snapshot_not_found"


class RootExpired(FrameUnavailable):
    """The root's stored frame or file has aged out. Maps to `artifact_expired`."""

    code = "artifact_expired"


class RootRecipeMissing(FrameUnavailable):
    """A derived root has no stored recipe to compute it from, at any version of its roots.
    Maps to `recipe_not_found`."""

    code = "recipe_not_found"
    latest_clears = False


class RootRenderingUnreadable(FrameUnavailable):
    """A stored recipe reads a root in a rendering the runner does not reproduce at any
    version: options it does not read, such as a pivot, or a scope at `RECIPE_FORM`
    (`replay_verdict.FrozenReason.ROOT_NOT_READ`), a scope at version 1
    (`replay_verdict.Settleable.scoped`), or options a mint record may have copied from another
    request (`RENDERING_SHARED`). It names that root's dataset pair. Maps to
    `rendering_not_recorded`."""

    code = "rendering_not_recorded"
    latest_clears = False


class RecipeFrozen(Refusal):
    """A derived root whose stored recipe the runner never computes again: its body is no recipe
    the runner reads (`replay_verdict.FrozenReason.BODY_UNREADABLE`), or the owner accepted it as
    frozen (`forms.FROZEN_MARK`) and a root of it states a scope. Maps to `recipe_frozen` (422),
    which no retry clears: a card drawn from the frame keeps the frame it last drew."""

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
    """The dataset roots the stored recipe `stored` of the derived root `node` is expanded
    over: those of any recipe whose roots the runner reads and none of whose roots states a scope
    (`replay_verdict.recorded_roots`). With `pinned`, as archived replay reads a recipe, each root
    is pinned to the file its record names, so records of one version and rendering that read two
    files are two roots.

    Raises:
        RootRenderingUnreadable: A root states a rendering the runner does not read, a root of
            a `Settleable` recipe states a scope, or a root is marked `RENDERING_SHARED` beside a
            scoped root. It names that root.
        RecipeFrozen: The body is no recipe the runner reads, or the owner accepted it as
            frozen beside a scoped root.
    """
    found = recorded_roots(stored, pinned=pinned)
    match found:
        case tuple():
            return found
        case Settleable(scoped=scoped):
            # `recorded_roots` gives this verdict only for a recipe with a scoped root.
            assert scoped is not None
            # Only the sweep clears a scope, and a row it left `scope_unverified` stays so, so
            # no retry clears this. Rules 1 and 2 read every root record as naming a dataset.
            dataset = stored["roots"][scoped]["dataset"]
            raise RootRenderingUnreadable(
                spec_id=dataset["spec_id"],
                content_version=dataset["content_version"],
                reason="its recipe reads it under a scope the runner does not read",
            )
        case Frozen(reason=FrozenReason.ROOT_NOT_READ | FrozenReason.RENDERING_SHARED):
            # Both reasons name a root, whose record rules 1 and 2 read as naming a dataset pair.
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
"""Why a root a stored recipe's verdict names (`Frozen.root`) cannot be read, by reason."""


class AnalysisTooLarge(Refusal):
    """A tree, its root frames or its output pass a bound. Maps to `too_many_rows` (422)."""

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
    """A root whose version, and so its record, is known only once a rendering is made: a sum or party-totals cut no record names, or whose newest recorded
    version is not served so its render may make another. A verification's source raises it
    for every rendering it makes in memory. A source resolving with renders deferred raises it
    after the refusals the records decide. `rows` is the upper bound recorded by the version
    the root will render. `options` are the mint options it
    renders from `{spec_id, content_version}`, so two roots needing one rendering are known to
    read one frame.

    `read` resolves the root again making the rendering. From a verification's source it
    makes the rendering in memory from the plan its records gave (`current.plan_unstored`),
    reading no record, for a caller with the reservation the rendering is charged to
    (`verify_analysis`). `charge` is, from a verification's source, the ledger bytes reserved for
    the rendering (`UnstoredPlan.charge`), which the verification reserves (`_verification_ask`),
    and 0 from any other source."""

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
    read: a version whose trace counts no observations, whose statistical variables no read
    recorded. `options` are the root's options. `rows` are, from a verification's source, the fewest the root can be read
    with as far as records say: those of a recorded sum of its version when one is recorded,
    else those its version records. From any other source, which bounds nothing by them, they
    are those its version records. `read` reads the column under a separate reservation
    (`pricing.stat_var_read`) and resolves the root again from records with renders still
    deferred, so it returns the root or raises the `RenderNeeded` that renders it
    (`_stat_vars_read`)."""


ROOT_UNAVAILABLE = (FrameUnavailable, SnapshotRevoked)
"""What a root that cannot be read at its version raises, whether met while it resolves, is
located or is read: its frame or file aged out, its version not stored, or taken down. A
verification names each such root (`UnavailableRoot`)."""


# --- Roots ---------------------------------------------------------------------------------------


RoleScope = Mapping[str, frozenset[str] | None]
"""The parties a root's data covers on each flow axis its identity breaks out, by bare dcid:
`None` for an axis it opens (every party, as "all donors" asks), else the parties it binds."""


def role_scope_of(identity: Mapping[str, object]) -> RoleScope:
    """The role scope (`RoleScope`) of a version whose identity is `identity` (`BaseIdentity`):
    each axis of `open_roles` open, and each `entities` key on a flow axis bound to its
    dcids (`role_key_axis`, which reads a role name or an axis label)."""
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
    """A root at the version it is read at.

    `frame` is the pair the op-specs name the frame by: the dataset pair for the stored frame,
    else the pair `analysis_roots.frame_ref_for` derives from its rendering. `record` is the mint
    record a recipe's `roots` has for it (`dataset`, `options`, and the rest).
    `rendering` is the ref format 2 root's rendering. `rows` is the frame's row count as its
    version records it, `None` where the reader has none. `source` is the reader's handle.
    `summed_count` is how many statistical variables a groupby summed into the frame, 0 where it sums none,
    and `stat_vars_summed` names them as bare dcids as far as its version's trace does. `carried` is what the move facts of its rendering state about its measure and periods
    (`calls.CarriedFacts`), `None` where its rendering states no move facts, which a run reads
    as every fact unknown. `reporters_summed` is whether the version's sum warns
    `reporters_summed`, adding the rows of two or more reporting organisations
    (`analysis_roots.root_reporters_summed`)."""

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
    # The datasets the root's version reads rows from (`trace_sources.trace_datasets`), or
    # `None` where its source does not know them.
    datasets: tuple[str, ...] | None = None
    # Each flow axis the root's identity breaks out (`role_scope_of`), or `None` where its
    # identity is unknown. Reads which members of a party total the root's data leaves out
    # (`party_total_members`).
    role_scope: RoleScope | None = field(default=None, compare=False)
    # Whether a rolling period taken over another root of this one's dataset
    # (the tree's `anchor_roots`) is counted without the code columns that root lacks
    # (`planning.uncounted_columns`). A version 1 root leaves it off, and its run refuses.
    counted_without_codes: bool = field(default=False, compare=False)
    # Whether only a rolling period reads the root, which counts the lines that have a row in each
    # period and none of their values, so its source may read a sum as those lines alone.
    counted_alone: bool = field(default=False, compare=False)
    carried: CarriedFacts | None = field(default=None, compare=False)
    # The most groups the root's version records: its roles' member counts multiplied, times
    # the statistical variables its trace resolved (`recorded_groups`), `None` where it records none. A
    # run's price reads it (`pricing.engine_bytes_per_row`).
    groups: int | None = field(default=None, compare=False)
    # Reads the newest year the root's datasets report for its variables
    # (`LiveRootSource._newest_year`), `None` where its source cannot. Called only for a tree
    # that compares two years of a sum (`Policy.newest_year`).
    newest_year: Callable[[], int | None] | None = field(default=None, compare=False, repr=False)
    # Whether the root's figures are known to be aid that leaves each provider's core
    # contributions out of its own figure (`covering.bilateral_flows_alone`), `None` where its
    # source cannot say. Called only for a sum that leaves providers out
    # (`covering.core_contributors`).
    bilateral_flows_alone: Callable[[], bool] | None = field(
        default=None, compare=False, repr=False
    )

    def version(self) -> dict[str, str]:
        """`{spec_id, content_version}`, the version the root reads, with
        `base_content_version`, the dataset version a `StatVar` sum read, when that is another
        version. A rendering that cuts party totals names none."""
        read = {"spec_id": self.dataset.spec_id, "content_version": self.dataset.content_version}
        base = self.base_content_version
        if base is None or base == self.dataset.content_version:
            return read
        return {**read, "base_content_version": base}


@dataclass(frozen=True, kw_only=True)
class LocatedRoot(ResolvedRoot):
    """A root `RootSource.locate` returned, the only root `RootSource.read` takes, so a read
    that skips `locate_roots` fails the type check. `read_bytes` is what its read has, priced
    from the location the source found (`pricing.root_read_bytes`), `None` where the source
    located no stored frame and the root is priced by its rows. `amount_rows` is how many rows
    state what its own rows add up (`dfo_analysis_engine.kernel.memberships.Amounts`), `None`
    where each row is an amount of its own. `optional_bytes` is what its read takes beside
    `read_bytes` where the run has room for it, `0` where it has none
    (`computing.with_room`)."""

    read_bytes: int | None = field(default=None, compare=False)
    amount_rows: int | None = field(default=None, compare=False)
    optional_bytes: int = field(default=0, compare=False)

    @classmethod
    def of(cls, root: ResolvedRoot, *, read_bytes: int | None = None) -> LocatedRoot:
        """`root` as located, with `read_bytes` reserved for the read."""
        return cls(
            **{held.name: getattr(root, held.name) for held in fields(ResolvedRoot)},
            read_bytes=read_bytes,
        )


@dataclass(frozen=True, kw_only=True)
class LatestAsked:
    """How the reader of an analysis asked for its latest period, by the `spec_id` of a dataset:
    `named`, the axes on which it lists places or parties the reader names, and `partners`, the
    datasets that a step matches with one counted from the latest period and that state no such
    period themselves (`dfo_analysis_engine.run.anchor.Asked`). `period` is the latest period a
    rebuild repeats."""

    named: Mapping[str, frozenset[str]] = field(default_factory=dict)
    partners: frozenset[str] = frozenset()
    period: str | None = None


class SourceRules[Known](Rules[Known], Protocol):
    """What a build of a derived version knows of the frames it reads (`policy.Rules`)."""

    @property
    def latest_asked(self) -> LatestAsked | None:
        """How the reader asked for the latest period, `None` where nobody did."""
        ...

    def covers(self, resolved: Sequence[ResolvedRoot]) -> Callable[[frozenset[int]], Covers] | None:
        """What each member that a sum leaves out covers now, for the indices in `resolved` of the
        roots the sum reads (`covering.left_out_covers`)."""
        ...

    def core_contributors(
        self, resolved: Sequence[ResolvedRoot]
    ) -> Callable[[frozenset[int]], CoreContributors] | None:
        """The members that a sum leaves out whose core contributions stay in it, for the indices in
        `resolved` of the roots the sum reads (`covering.core_contributors`)."""
        ...

    @property
    def replays(self) -> bool:
        """Whether the build repeats a version, whose steps were judged when it was first built
        (`evaluate.REPLAYED`)."""
        ...

    def recorded_covers(
        self, read: Sequence[ResolvedRoot], *, grouped: Collection[str]
    ) -> Covers | None:
        """What each such member covers for a sum over the roots `read` that lists the members of the
        columns `grouped`, as the version being rebuilt recorded it, and `None` for a build that is
        no rebuild."""
        ...

    def record_left_out(
        self,
        read: Sequence[ResolvedRoot],
        entries: Sequence[Mapping[str, Any]],
        *,
        grouped: Collection[str],
    ) -> None:
        """Keep the `leave_out` `entries` of a sum over the roots `read` that lists the members of the
        columns `grouped`, with what each covers, for the facts of the version."""
        ...

    @property
    def states_sums(self) -> bool:
        """Whether the run gives the rows of the sums its result is (`policy.Policy.states_sums`)."""
        ...

    def root_sums(self, content_version: str) -> tuple[SummedRows, ...]:
        """The rows of the sums that the root of `content_version` is (`policy.Policy.root_sums`)."""
        ...

    def root_left_out(self, content_version: str, frame: Frame) -> LeftOutNames:
        """The members that the sums behind the root of `content_version`, read as `frame`, left out
        (`evaluate.RootFrame.left_out`)."""
        ...


class RootSource[Known](Protocol):
    """Where the runner reads its roots from (`analysis_roots.LiveRootSource`)."""

    @property
    def code_index(self) -> CodeIndex | None:
        """The code index a filter value on a breakdown column resolves through
        (`planning.Engine.matched`), `None` where values stay as stored."""
        ...

    def resolve(self, root: DatasetRoot, *, latest: Latest) -> ResolvedRoot:
        """The version `root` is read at, as `latest` picks it.

        Raises:
            FrameUnavailable: The version is missing from storage.
        """
        ...

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root` with what `read` reads located from the records alone, and the refusals they
        decide made (`locate_roots`). Runs before the run takes its ledger reservation. The decode bound is the reading source's:
        `analysis_roots.LiveRootSource` and `recipe_replay.StoredRootSource` refuse here a
        frame1 document past `DatasetsBuildSettings.frame1_decode_max_bytes`.

        Raises:
            FrameUnavailable: The frame is missing from storage.
            SnapshotRevoked: The version is taken down, met by a render made here.
            OverCeilingError: `bytes`, for a frame1 document past the decode bound.
        """
        ...

    def read(self, root: LocatedRoot) -> Frame:
        """The frame of `root`, as `locate` returned it. Runs under the run's ledger
        reservation.

        Raises:
            FrameUnavailable: The frame is missing from storage.
            SnapshotRevoked: The version is taken down.
        """
        ...

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        """The stored recipe of a derived frame, or `None`."""
        ...

    def is_ratio(self, unit: UnitCell) -> bool:
        """Whether the values in `unit` are ratios, whose years no step may add
        (`dfo_analysis_engine.run.policy.Policy`)."""
        ...

    def rules(self) -> SourceRules[Known] | None:
        """What a step of a derived version goes by. `None` for a run whose frames' own cells
        decide, as every analysis of version 1 is."""
        ...


@dataclass(frozen=True, kw_only=True)
class AnalysisStores:
    """What a verification reads stored frames and recipes from."""

    snapshot_reader: SnapshotReader
    artifact_store: ArtifactStore
    recipe_store: RecipeReader
    site: PublicSiteSettings
    now: Clock
    # The ledger used for a verification's reservations, whose class caps its prices are checked
    # against (`pricing.class_cap`). `None` where none bounds the process.
    ledger: ByteLedger | None


@dataclass(frozen=True, kw_only=True)
class AnalysisBounds:
    """A run's bounds."""

    max_nodes: int = DEFAULT_MAX_NODES
    max_root_rows: int = DEFAULT_MAX_ROOT_ROWS
    max_join_rows: int = DEFAULT_MAX_JOIN_ROWS


@dataclass(frozen=True, kw_only=True)
class EvaluationFacts:
    """What a verification keeps of the engine's `Evaluation` once its frame is freed: the top
    node's pair, and its call's result shape (`calls.VerbCall.shape`) and
    execution identity."""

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
    """For the indices of the roots of `resolved` whose rows a call reads, the members of each
    party total that those roots' data may lack, which a rank's step counts where it does not
    rank them (`steps.unranked_counts`). `None` with no code index.

    A total's members are those the membership policy lists for the group the code index
    declares it the total of (`PartyRow.totals`, `policy_members`), as
    `search.engine.spec_build.total_members` reads them. A root's data may lack a member that
    publishes on the role's flow axis in a dataset the root reads rows from
    (`ResolvedRoot.datasets`, any dataset when it names none, `PartyRow.publishes`), or that
    the index has no row for, as the mint reads a group's members.

    The members the data may lack are the union of each root's, judged by its scope on the
    role's axis (`ResolvedRoot.role_scope`):
    - A root opening the axis ("all providers") lacks none. Every party's rows are in it, so a
      member with none contributed nothing.
    - A root binding the axis contains a total's rows only when it names the total, and then
      lacks the publishing members it does not name. A root not naming the total adds none.
    - A root whose scope is unknown, or leaves the axis out, may lack every publishing member,
      which the step counts against the ranking alone.

    A total with no declared group, or whose group does not list members, gives `None`
    when a root containing its rows may lack members (a root naming it, or of unknown
    scope), and an empty set otherwise."""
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
    """Whether a dataset `root` reads rows from publishes `party` on `axis`
    (`PartyRow.publishes`), any dataset when it names none, or the index has no row for it."""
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
