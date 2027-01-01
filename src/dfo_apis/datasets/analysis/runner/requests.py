"""What the analysis runner computes: a request for a recipe tree, and what its roots resolve to.

A request (`AnalysisRequest`) has a `tree` and a `latest` flag. A step node names a `verb`, its
`arguments` and its `inputs`: `data`, and for a two-sided verb `other`. A root node is one of:

- a Spec (`{"spec_id": "spec_..."}`), read at its newest version;
- a dataset version (`{"spec_id", "content_version": "cv_..."}`).
- a derived frame (`{"spec_id": "ops_...", "content_version": "ocv_..."}`).
- a ref (`{"ref": <DatasetRef>}`), which must have one member and reads as that member.

A Spec or dataset root includes a `rendering`, the mint options data-mcp records for a fetched
frame: `without_party_totals`, which a request may spell `party_totals: false` as a mint's
options may (`mint_models.fold_party_totals`); `columns`, the enrichment columns its frame is
read with; and `groupby`, the sum its frame was read with (`mint_models.GroupbyOptions`), such
as a breakdown or a sum over statistical variables. Left out, `columns` is the place-type and party-kind
columns the dataset's roles take (`default_enrichment`), which the verbs need to keep group
totals out of a sum or rank. The rendering is part of the root's identity: its mint options
are the root record's `options`, which the recipe's normal form names.
A Spec or dataset root may pin a file (`artifact_digest`): the frame-layout file the version it
reads links for the rendering it names. The source refuses a root whose version links another
file there, or none that is served (`PinnedFileReplaced`), whatever file the run then reads.

A Spec, dataset or ref root that states no `groupby`, under a step other than `filter`, is
planned with the column words the steps over it name on its side (`PlannedRoot`, `_path_words`),
and a root whose version has more than one `StatVar` is read summed, keeping the summable axes
those words name, unless they name `stat_var` (`analysis_roots.implied_groupby`). The sum is
the root's `groupby`, so its record, the normal form and the ref state it, and the answer counts
the statistical variables it summed (`stat_vars_summed`). A word naming a summable axis reads the
`stat_var_<axis>` column the sum keeps (`column_for`), whose cells are code dcids. With the
setting `analysis_sum_selected_codes` (`AnalysisBounds.sum_selected_codes`), the codes the
`filter` steps between the root and the nearest step above it that is no `filter` keep on a
kept axis become the sum's `codes` selection (`_kept_codes`, `_Plan.planned`), so the sum keeps
only the statistical variables those filters keep, and the filters still run. The sum's checks before its
folds read every row, and its folds check only the selected groups, so a root whose sum with no
selection refuses on a group the filters leave out answers. A root a rolling step reads selects
none where a rolling overlay states its population, which counts every row. A
`category_match` value on that column may be a code's dcid, its publisher code or a label naming
one code of the axis. The planner resolves it (`resolved_breakdown_values`), and a label naming several codes refuses
`breakdown_label_ambiguous`. An `aggregate`'s `leave_out`,
`[{"column": "origin", "values": ["country/GBR"]}]`, sums without the members it names, and lists
every other member where `group_by` names the column too. A column
is named as in `group_by`, and a code as a filter names it (`resolved_left_out`). A party goes
with the bodies below it, a code with the codes below it, and a group with its current members
(`covering.left_out_covers`), and the sum's step counts what went in `kept`. The runner
fills what each name covers into the op-spec (`covering.with_left_out`), so a request may not
state it, and a changed membership gives the same request another id. A stored recipe sums the
rows it first summed while its roots are read at the versions it names, and a root `latest` moves
has its names covered as they are now, under another id where that differs. A sum that may still include a member refuses, except a stored recipe's
over the versions it names, which was checked when it was stored. A `stat_var_unresolved` names the summed read, or the sum the
datasets door refused (`_with_summed_read`).

Arguments are the engine's op-spec parameters (`dfo_analysis_engine.spec.op_spec`) in the caller's
vocabulary. `data` and `other` fill the verb's frame slots: `frame_ref` and `right_frame_ref` for
`sum_of` and `join`, `frame_ref` and `denominator_frame_ref` for `share_of` and `quotient_of`, and
for `compare`, which subtracts its left side from its right, `data` the right and `other` the left,
so a call gives `data` minus `other`. `on` maps a column of `data` to the column of `other` with
the same entities, or lists columns both name alike. `compare` and `sum_of` take it as it is. For
`share_of` and `quotient_of` it names `numerator_by` and `denominator_by`, and for `join` its
`join_keys` and, where a pair names two columns, `right_keys`. A column may be named by its role.
`place` reads as `observationAbout`, and `origin` or `destination` as the one column of that flow
axis the side's frame includes
(`dfo_data_tools.platform.vocabulary.roles.role_key_axis`), so `{"destination": "place"}` pairs a recipient with a
place. A side's columns are those of the root its `data` chain reaches, since every verb names
its output's keys as `data` names them. A window bound or a threshold may be a relative year
(`dfo_analysis_engine.spec.op_spec.RelativeYear`, `{"anchor": "latest", "offset": -4}`, which states
no rule) in place of a period, and a rolling overlay may leave out
its `population`: the runner fills both, the populations from the tree
(`dfo_analysis_engine.spec.rolling.anchor_populations`) and each period from the one latest period of
the roots.

A request may name `anchor_roots`, the roots the latest period is taken over in place of the
tree's roots, such as both sides of a pairing when the tree grows one side. The runner reads them as it reads the tree's roots, at
the versions `latest` gives, and takes the period over them by
`dfo_analysis_engine.run.anchor.latest_period`, the period the run checks a rolling literal against. They are the top node's `anchor_roots` in the recipe's tree,
so the recipe's normal form names them, its `roots` lists them after the tree's roots, and a replay
of the stored recipe takes its period over them again. A recipe identifies its anchor roots on its
top node alone, placed by one rule (`recipe_store.canonical_tree`,
`dfo_analysis_engine.spec.rolling.anchor_roots_of`): a request's `anchor_roots` stand; otherwise each
rolling path takes the anchor roots of the nearest expanded derived root whose recipe named
them, else its rolling roots, the roots the engine takes the period over in their absence,
so a request naming no `anchor_roots` has the recipe of a request naming those roots. Anchor
roots below the top are removed.

A derived root is expanded into its stored recipe, so the runner computes the whole chain from
its root datasets. An expanded node keeps its stored op-spec, rolling overlay and literal
periods included, so two derived roots whose overlays state different populations refuse
`rolling_populations_differ`. A request with `rolling` set to `"tree"` has each expanded node
follow the larger tree instead: its overlay's `population` is dropped, each literal period the
overlay governs is left to fill (`_follow_tree`), and its `anchor_roots` are dropped, so the
runner fills one population list from the whole tree and every period from its one latest
period, and the inputs are computed again under that period. A request whose whole `tree` is a
derived root computes that recipe again under its ids. The runner reads any recipe whose roots
it reads and none of whose roots states a scope (`replay_verdict.recorded_roots`). A root in a
rendering the runner does not reproduce, or one that states a scope, refuses
`rendering_not_recorded`, naming that root, and a body that is no recipe `recipe_frozen`.
With `latest` false every root is read at the version it names. With `latest` true a Spec or
dataset root is read at its dataset's current version of the same rendering, and each rolling
literal follows the latest period of that data. Both read their roots through one `RootSource`.

`compute_analysis` resolves every root, then reads the root frames and evaluates the tree
(`dfo_analysis_engine.run.evaluate`) under one ledger reservation, and stores nothing.
`verify_analysis` computes the tree of a stored recipe again at the versions its roots name,
compares its frame with the frame stored under the tree's pair by `cv_` and by output digest, and
stores nothing. It names every root it cannot read at its version in its answer, and records an
engine refusal or a cap the computation meets as its outcome. A match over a root an expanded
recipe marks `RENDERING_SHARED` answers `rendering_unproven`, never `same`.

Bounds: a tree has at most `max_nodes` nodes after expansion, its root frames at most
`max_root_rows` rows together, and a `join` writes at most `max_join_rows`. Every other verb
writes no more rows than its `data` side has, so these bound every intermediate frame. The root
rows are checked against the counts the roots' versions record before any frame is read, and
against the rows read so far after each read. The computed frame has at most
`pricing.MAX_OUTPUT_ROWS` rows, checked as soon as the tree's top step has computed it. Each
refuses `too_many_rows`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, Self, cast

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    Tag,
    ValidationInfo,
    field_validator,
    model_validator,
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
from dfo_apis.datasets.analysis.recipes.forms import (
    RECIPE_FORM,
)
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
    artifact_digest_field,
)
from dfo_apis.datasets.analysis.recipes.store import (
    RecipeStore,
)
from dfo_apis.datasets.frames.left_out import policy_members
from dfo_apis.datasets.models.options import (
    PARTY_TOTALS,
    GroupbyOptions,
    fold_party_totals,
    party_totals_field,
    refuse_unfolded_party_totals,
    without_party_totals_field,
)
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

# The frame slots of each verb that `data` and `other` fill, in that order.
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


# --- Request -------------------------------------------------------------------------------------


class SpecRoot(BaseModel):
    """A Spec, read at its dataset's newest version. `artifact_digest` pins the file that
    version links for its rendering, as a dataset root's does."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^spec_[0-9a-f]{32}$")
    rendering: RootRendering = Field(default_factory=RootRendering)
    artifact_digest: str | None = artifact_digest_field()


class DerivedRoot(BaseModel):
    """A frame an earlier analysis stored."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^ops_[0-9a-f]{32}$")
    content_version: str = Field(pattern=r"^ocv_[0-9a-f]{32}$")


class _RefSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    spec_id: str = Field(pattern=r"^(?:spec|ops)_[0-9a-f]{32}$")


class _RefRendering(BaseModel):
    model_config = ConfigDict(extra="ignore")

    without_party_totals: bool = without_party_totals_field()
    # A ref may spell the cut `party_totals: false`.
    party_totals: bool | None = party_totals_field()
    _fold_party_totals = model_validator(mode="before")(fold_party_totals)
    _refuse_unfolded_party_totals = field_validator(PARTY_TOTALS)(refuse_unfolded_party_totals)
    groupby: GroupbyOptions | None = None


class _RefArtifact(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rendering: _RefRendering = Field(default_factory=_RefRendering)


class _RefMember(BaseModel):
    """A ref member, held to the pair a root of its kind takes (`DatasetRoot`, `DerivedRoot`),
    so a malformed member refuses as the request does."""

    model_config = ConfigDict(extra="ignore")

    spec: _RefSpec
    content_version: str = Field(pattern=r"^(?:cv|ocv)_[0-9a-f]{32}$")
    artifact: _RefArtifact | None = None

    @model_validator(mode="after")
    def _pair_of_one_kind(self) -> Self:
        if self.spec.spec_id.startswith("ops_") != self.content_version.startswith("ocv_"):
            raise ValueError(
                "a member pairs an `ops_` id with an `ocv_` version, and a `spec_` id with a "
                "`cv_` version"
            )
        return self


class _Ref(BaseModel):
    model_config = ConfigDict(extra="ignore")

    format_version: Literal[1, 2]
    members: list[_RefMember] = Field(min_length=1, max_length=256)


class RefRoot(BaseModel):
    """A DatasetRef, read as its one member."""

    model_config = ConfigDict(extra="forbid")

    ref: _Ref


def node_kind(value: object) -> str:
    """The tag of a node: `step`, `ref`, `derived`, `dataset` or `spec`, read from a parsed
    node's class or a JSON node's keys."""
    if isinstance(value, BaseModel):
        return _MODEL_KINDS[type(value).__name__]
    if not isinstance(value, Mapping):
        return "spec"
    if "verb" in value:
        return "step"
    if "ref" in value:
        return "ref"
    if str(value.get("spec_id", "")).startswith("ops_"):
        return "derived"
    return "dataset" if "content_version" in value else "spec"


_MODEL_KINDS: Mapping[str, str] = {
    "StepNode": "step",
    "RefRoot": "ref",
    "DerivedRoot": "derived",
    "DatasetRoot": "dataset",
    "SpecRoot": "spec",
}

Node = Annotated[
    Annotated["StepNode", Tag("step")]
    | Annotated[RefRoot, Tag("ref")]
    | Annotated[DerivedRoot, Tag("derived")]
    | Annotated[DatasetRoot, Tag("dataset")]
    | Annotated[SpecRoot, Tag("spec")],
    Discriminator(node_kind),
]


class StepInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: Node
    other: Node | None = None


class StepNode(BaseModel):
    """One verb over its inputs. `arguments` are the verb's op-spec parameters in the caller's
    vocabulary (see the module docstring)."""

    model_config = ConfigDict(extra="forbid")

    verb: Verb
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    inputs: StepInputs


StepInputs.model_rebuild()


type Latest = bool
"""How a request reads its roots: `False` at the versions they name, `True` at their datasets'
current versions."""


class AnalysisRequest(BaseModel):
    """An analysis run: the tree to compute, and how its roots pick their
    versions (`latest`). A `tree` that is a derived root alone computes that frame's stored
    recipe again. `rolling` `"tree"` takes the populations and the latest period of every rolling
    overlay a derived root's recipe holds from the whole tree, so derived rolling inputs are
    computed again under one latest period. Left out, each keeps its stored populations and
    periods.
    `verify` computes the tree again at the versions it names and compares it with the frame
    stored under its pair (`verify_analysis`). It reads the versions its roots name only, so it refuses `latest`
    and a Spec root, which reads its dataset's newest version."""

    model_config = ConfigDict(extra="forbid")

    verify: bool = Field(
        default=False,
        description="compute the tree again at the versions it names and compare its frame "
        "with the one stored under its pair, storing nothing; first-party callers only",
    )
    tree: Annotated[
        Annotated[StepNode, Tag("step")] | Annotated[DerivedRoot, Tag("derived")],
        Discriminator(node_kind),
    ]
    latest: Latest = Field(
        default=False,
        description="false reads each root at the version it names; true at its dataset's "
        "current version",
    )
    rolling: Literal["tree"] | None = None
    anchor_roots: (
        list[
            Annotated[
                Annotated[SpecRoot, Tag("spec")] | Annotated[DatasetRoot, Tag("dataset")],
                Discriminator(node_kind),
            ]
        ]
        | None
    ) = Field(default=None, min_length=1, max_length=DEFAULT_MAX_NODES)

    @field_validator("latest")
    @classmethod
    def _verify_names_no_latest(cls, latest: Latest, info: ValidationInfo) -> Latest:
        if latest and info.data.get("verify") is True:
            raise ValueError("verify reads the versions the tree names: send latest=false")
        return latest

    @model_validator(mode="after")
    def _verify_reads_pinned_versions(self) -> Self:
        if not self.verify:
            return self
        if _holds_spec_root(self.tree) or any(
            isinstance(root, SpecRoot) for root in self.anchor_roots or ()
        ):
            raise ValueError(
                "verify reads the versions the tree names, and a Spec root names none: name "
                "each dataset root by its spec_id and content_version"
            )
        return self


def _holds_spec_root(node: object) -> bool:
    """Whether the request node `node` reaches a Spec root."""
    if isinstance(node, SpecRoot):
        return True
    if isinstance(node, StepNode):
        return _holds_spec_root(node.inputs.data) or _holds_spec_root(node.inputs.other)
    return False


# --- Refusals and outcomes -----------------------------------------------------------------------


class SeveralMembers(Refusal):
    """A step input names a ref with several readings. Maps to `several_members` (422)."""

    code = "several_members"

    def __init__(self, *, verb: str, side: str, spec_ids: Sequence[str]) -> None:
        self.verb = verb
        self.side = side
        self.spec_ids = tuple(spec_ids)
        super().__init__(
            f"{verb} takes one reading per side; the Dataset at {side} holds "
            f"{len(spec_ids)}. Fetch one of its specs on its own, such as "
            f"fetch({spec_ids[0]!r}), and pass that Dataset"
        )

    @property
    def fix(self) -> dict[str, Any]:
        return {"parameter": self.side, "call": "fetch", "spec_ids": list(self.spec_ids)}


@dataclass(frozen=True)
class RootPin:
    """The file `artifact_digest` a request root pins (`DatasetRoot.artifact_digest`), the
    frame-layout file the version `{spec_id, content_version}` the root resolved to links for
    the rendering the root names. `posted` is whether that version is the one the request
    root posts: a dataset root read with no `latest`, where a Spec root, or any root under
    `latest`, reads the version its dataset resolves to."""

    spec_id: str
    content_version: str
    artifact_digest: str
    posted: bool = True


type PinAdvice = Literal["same_version", "newest"]
"""What a refused root that pins a file is told to fetch before it pins again
(`FrameUnavailable.pin_advice`): the version the pin names and the request posts, whose link
moved, or its dataset's newest version, when the pin held and the read failed or the root read
a version its dataset resolved to."""

PIN_ADVICE: dict[PinAdvice, str] = {
    "same_version": "Fetch this version and pin the file that fetch names",
    "newest": "Fetch its dataset's newest version and pin the file that fetch names",
}
"""The message each `PinAdvice` gives, beside the `fix` that names it."""


def pin_fix(spec_id: str, content_version: str, advice: PinAdvice) -> dict[str, Any]:
    """The `fix` of a refused root of `spec_id` at `content_version` that pins a file: a fetch
    naming `advice`. `content_version` is the version the refusal names, so a request that pins
    two versions of one dataset can tell which one refused."""
    return {
        "call": "fetch",
        "advice": advice,
        "spec_id": spec_id,
        "content_version": content_version,
    }


class FrameUnavailable(Refusal):
    """A root the runner cannot read. Each subclass names why under a Datasets code.
    `latest_clears` is whether the same request with `latest=True`, which reads the root's
    dataset at its current version, can answer: its message, `fix` and `retry_mode` say so, and
    a refusal it cannot clear names no fix and `do_not_retry`.

    `latest_clears` speaks for a root that pins no file. A root that pins one (`pin`) clears
    with no `latest`, which has the same pin, and its mode is `correct_and_retry`. Its
    `pin_advice` decides both its message (`PIN_ADVICE`) and its `fix`, which names it as
    `advice`: here `newest`, `{"call": "fetch", "advice": "newest", "spec_id",
    "content_version"}`, with the version the refusal names, so the caller
    fetches the dataset's newest version and pins the file that fetch names. A link moved under
    the version a root posts advises `same_version` (`PinnedFileReplaced`)."""

    latest_clears: bool = True
    pin_advice: PinAdvice = "newest"

    def __init__(
        self, *, spec_id: str, content_version: str, reason: str, pin: RootPin | None = None
    ) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.reason = reason
        self.pin = pin
        if pin is not None:
            advice = f" {PIN_ADVICE[self.pin_advice]}"
        elif self.latest_clears:
            advice = " Run the analysis with latest=True to read its dataset's current version"
        else:
            advice = ""
        super().__init__(
            f"the frame {spec_id}, {content_version} cannot be read: {reason}.{advice}"
        )

    @property
    def fix(self) -> dict[str, Any]:
        if self.pin is not None:
            return pin_fix(self.pin.spec_id, self.content_version, self.pin_advice)
        if not self.latest_clears:
            return {}
        return {"spec_id": self.spec_id, "content_version": self.content_version, "latest": True}

    @property
    def retry_mode(self) -> EngineRetryMode:
        return (
            EngineRetryMode.CORRECT_AND_RETRY
            if self.latest_clears or self.pin is not None
            else EngineRetryMode.DO_NOT_RETRY
        )


class RootNotStored(FrameUnavailable):
    """No version is stored at the root's pair. Maps to `snapshot_not_found`."""

    code = "snapshot_not_found"


class RootExpired(FrameUnavailable):
    """The root's stored frame or file has aged out. Maps to `artifact_expired`."""

    code = "artifact_expired"


class PinnedFileReplaced(RootExpired):
    """A root pins a file (`pin`), and the version it names links `linked` for the rendering it
    names, another file or `None` for no servable one, so the frame the pin named is gone.
    Maps to `artifact_expired`. Its `fix` names both digests. A root that reads the version it
    posts (`RootPin.posted`) advises `same_version`, a fetch of that version, which answers the
    file it links now for the caller to pin. A root that reads the version its dataset resolved
    to, a Spec root or one under `latest`, advises `newest`, since it reads that version again
    whatever version it posts."""

    pin_advice: PinAdvice = "same_version"

    def __init__(self, *, pin: RootPin, linked: str | None) -> None:
        self.linked = linked
        self.pin_advice = "same_version" if pin.posted else "newest"
        now = f"it links {linked}" if linked is not None else "it links no servable file of it"
        super().__init__(
            spec_id=pin.spec_id,
            content_version=pin.content_version,
            reason=f"it is pinned to the file {pin.artifact_digest} of the rendering it names, "
            f"and {now}",
            pin=pin,
        )

    @property
    def fix(self) -> dict[str, Any]:
        pin = cast(RootPin, self.pin)
        return {
            **pin_fix(pin.spec_id, pin.content_version, self.pin_advice),
            "artifact_digest": pin.artifact_digest,
            "linked": self.linked,
        }


class PinnedRootRevoked(SnapshotRevoked):
    """A root that pins a file (`artifact_digest`) whose version is taken down. It maps to
    `snapshot_revoked`, as the same root unpinned refuses, and names what clears it: its `fix`
    fetches the dataset's newest version (`pin_fix`, `newest`), as a verification names it
    (`UnavailableRoot`), and its mode is `correct_and_retry`."""

    retry_mode = EngineRetryMode.CORRECT_AND_RETRY

    def __init__(self, revoked: SnapshotRevoked, *, artifact_digest: str) -> None:
        super().__init__(
            id=revoked.id, content_version=revoked.content_version, reason=revoked.reason
        )
        self.artifact_digest = artifact_digest
        self.args = (f"{self.args[0]}. {PIN_ADVICE['newest']}",)

    @property
    def fix(self) -> dict[str, Any]:
        return pin_fix(self.id, self.content_version, "newest")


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


RECIPE_SETTLE_RETRY_AFTER_S = 3600
"""The `Retry-After` of `recipe_not_migrated`. Only an operator's `normalise-recipes` run, a
step of a release (deploy/README.md), settles the recipe, so a retry sooner than an hour finds
it as it was."""


class RecipeNotMigrated(Refusal):
    """A derived root whose stored recipe states a `schema_version` other than `RECIPE_FORM`
    (`replay_verdict.Settleable`) and that no run may expand as it is. Maps to retryable
    `recipe_not_migrated` (503): `maintenance normalise-recipes` settles such a row, and a retry
    then replays it, or the owner accepts it as frozen (`--accept`), and it then refuses
    `recipe_frozen`. `replay_verdict.recorded_roots` reads the roots of every such recipe that
    states no scope, and one that does refuses `rendering_not_recorded`
    (`RootRenderingUnreadable`)."""

    code = "recipe_not_migrated"
    retryable = True
    headers = MappingProxyType({"Retry-After": str(RECIPE_SETTLE_RETRY_AFTER_S)})

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        schema_version: object,
    ) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"the recipe of {spec_id}, {content_version} states schema_version "
            f"{schema_version!r}, a schema_version other than {RECIPE_FORM}; an operator "
            "settles this recipe with normalise-recipes, and a retry then replays it"
        )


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
        case Settleable(scoped=int(scoped)):
            # Only the sweep clears a scope, and a row it left `scope_unverified` stays so, so
            # no retry clears this. Rules 1 and 2 read every root record as naming a dataset.
            dataset = stored["roots"][scoped]["dataset"]
            raise RootRenderingUnreadable(
                spec_id=dataset["spec_id"],
                content_version=dataset["content_version"],
                reason="its recipe reads it under a scope the runner does not read",
            )
        case Settleable():
            raise RecipeNotMigrated(
                spec_id=node.spec_id,
                content_version=node.content_version,
                schema_version=stored.get("schema_version"),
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
    read one frame. A door keys such a request on its analysis thread.

    `read` resolves the root again making the rendering. From a verification's source it
    makes the rendering in memory from the plan its records gave (`current.plan_unstored`),
    reading no record, for a caller with the reservation the rendering is charged to
    (`verify_analysis`), and answers `None` when the fold refuses the sum the planner implied,
    which the source keeps, so the root resolves again reading it unsummed. `charge` is, from
    a verification's source, the ledger bytes reserved for the rendering (`UnstoredPlan.charge`),
    which the verification reserves (`_verification_ask`), and 0 from any other source."""

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        rows: int,
        options: Mapping[str, Any],
        read: Callable[[], ResolvedRoot | None] | None = None,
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
    """A root whose options are known only once the `stat_var` column of its version's stored
    frame is read: a version whose trace counts no observations, whose statistical variables no read
    recorded, read summed or under path words. `options` are the root's options before any
    implied sum. `rows` are, from a verification's source, the fewest the root can be read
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
    and `stat_vars_summed` names them as bare dcids as far as its version's trace does. `sum_refused` is the `{axis, precondition}` of the `rollup_not_summable`
    a sum the planner implied met, the root then read unsummed (`RootSource.resolve`), and
    `carried` is what the move facts of its rendering state about its measure and periods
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
    # Whether the steps over the root named `stat_var`, which left it unsummed (`_resolve`).
    stat_var_named: bool = False
    # The file the request root pins (`DatasetRoot.artifact_digest`), else `None`. The source
    # refuses a root whose file is another (`PinnedFileReplaced`).
    pinned: RootPin | None = None
    # Whether a rolling period taken over another root of this one's dataset
    # (`AnalysisRequest.anchor_roots`) is counted without the code columns that root lacks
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

    sum_refused: Mapping[str, str] | None = None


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
        (`resolved_breakdown_values`), `None` where values stay as the caller gave them."""
        ...

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """The version `root` is read at, as `latest` picks it. `path_words`, set on a request root that states no
        `groupby`, are the words the steps over it name (`PlannedRoot`): a version whose
        frame has more than one `StatVar` is read summed, keeping the summable axes those
        words name, unless they name `stat_var`. `codes`, set only beside `path_words`, are
        the code dcids the filters over the root keep on each axis, which that sum selects on
        each axis it keeps (`groupby.codes`).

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
    recipe_store: RecipeStore
    site: PublicSiteSettings
    now: Clock
    # The ledger used for a verification's reservations, whose class caps its prices are checked
    # against (`pricing.class_cap`). `None` where none bounds the process.
    ledger: ByteLedger | None


@dataclass(frozen=True, kw_only=True)
class AnalysisBounds:
    """A run's bounds, and `sum_selected_codes`, whether a sum the planner infers reads the codes
    the filters over its root keep (`Plan.planned`, setting `analysis_sum_selected_codes`)."""

    max_nodes: int = DEFAULT_MAX_NODES
    max_root_rows: int = DEFAULT_MAX_ROOT_ROWS
    max_join_rows: int = DEFAULT_MAX_JOIN_ROWS
    sum_selected_codes: bool = False


@dataclass(frozen=True, kw_only=True)
class EvaluationFacts:
    """What a verification keeps of the engine's `Evaluation` once its frame is freed: the top
    node's pair, the tree as computed, and its call's result shape (`calls.VerbCall.shape`) and
    execution identity."""

    ref: FrameRef
    tree: dict[str, Any] = field(repr=False)
    shape: VerbResult = field(repr=False)
    execution_identity: ExecutionIdentity

    @classmethod
    def of(cls, evaluation: Evaluation) -> EvaluationFacts:
        return cls(
            ref=evaluation.ref,
            tree=evaluation.tree,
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
    "PIN_ADVICE",
    "ROOT_MINT_OPTIONS",
    "ROOT_UNAVAILABLE",
    "AnalysisBounds",
    "AnalysisRequest",
    "AnalysisStores",
    "AnalysisTooLarge",
    "DatasetRoot",
    "DerivedRoot",
    "FrameUnavailable",
    "Latest",
    "LocatedRoot",
    "PinAdvice",
    "PinnedFileReplaced",
    "PinnedRootRevoked",
    "RecipeFrozen",
    "RecipeNotMigrated",
    "RefRoot",
    "RenderNeeded",
    "ResolvedRoot",
    "RootExpired",
    "RootNotStored",
    "RootPin",
    "RootRecipeMissing",
    "RootRendering",
    "RootRenderingUnreadable",
    "RootSource",
    "SeveralMembers",
    "SpecRoot",
    "StatVarsNeeded",
    "StepNode",
]
