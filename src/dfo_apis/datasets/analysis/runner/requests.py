"""The analysis runner: a recipe tree in, a stored derived frame and its format 2 ref out.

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
file there, or none that is served (`PinnedFileReplaced`), whatever file the run then reads,
and the pin keys the answer (`request_key`), so a pinned and an unpinned root never share
one.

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
one code of the axis. The planner resolves it before the request is keyed
(`resolved_breakdown_values`), and a label naming several codes refuses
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
tree's roots: the roots named in `POST /api/datasets/analysis/anchor`, such as both sides of
a pairing when the tree grows one side. The runner reads them as it reads the tree's roots, at
the versions `latest` gives, and takes the period over them by the anchor route's function
(`dfo_analysis_engine.run.anchor.latest_period`), so a rolling literal the anchor route gave is the
period the run checks it against. They are the top node's `anchor_roots` in the recipe's tree,
so the recipe's normal form names them, its `roots` lists them after the tree's roots, and a replay
of the stored recipe takes its period over them again. A recipe identifies its anchor roots on its
top node alone, placed by one rule (`recipe_store.canonical_tree`,
`dfo_analysis_engine.spec.rolling.anchor_roots_of`): a request's `anchor_roots` stand; otherwise each
rolling path takes the anchor roots of the nearest expanded derived root whose recipe named
them, else its rolling roots, the roots the engine takes the period over in their absence,
so a request naming no `anchor_roots` is stored under the recipe of a request naming those
roots. Anchor roots below the top are removed.

A derived root is expanded into its stored recipe, so the runner computes the whole chain from
its root datasets. An expanded node keeps its stored op-spec, rolling overlay and literal
periods included, so two derived roots whose overlays state different populations refuse
`rolling_populations_differ`. A request with `rolling` set to `"tree"` has each expanded node
follow the larger tree instead: its overlay's `population` is dropped, each literal period the
overlay governs is left to fill (`_follow_tree`), and its `anchor_roots` are dropped, so the
runner fills one population list from the whole tree and every period from its one latest
period, and the inputs are computed again under that period. A request whose whole `tree` is a
derived root computes that recipe again under its ids, which is how a client reads a derived
frame on its datasets' newest versions. A run that stores its answer expands a derived root, at
any depth, only when its recipe's verdict is `Replayable` (`replay_verdict.replay_verdict`), over
the roots that verdict names: a version 1 recipe refuses retryable `recipe_not_migrated` (503),
a root in a rendering the runner does not reproduce `rendering_not_recorded`, naming that root,
and a recipe the owner accepted as frozen, or whose body is no recipe, `recipe_frozen` (422). A
version 1 recipe with a root that states a scope refuses `rendering_not_recorded`, naming
that root, in every run, storing or not, since only `normalise-recipes` clears a scope and a
row it left `scope_unverified` stays so. A computation that stores nothing reads any other
recipe whose roots the runner reads (`replay_verdict.recorded_roots`). The refusal of a version 1 recipe in a run that stores its
answer has only with `AnalysisBounds.refuse_unmigrated_recipes` (setting
`analysis_refuse_unmigrated_recipes`, off by default). Off, such a run reads a `Settleable`
recipe as a computation storing nothing reads it, and every other verdict as above.
With `latest` false every root is read at the version it names. With `latest` true a Spec or
dataset root is read at its dataset's current version of the same rendering, and each rolling
literal follows the latest period of that data. With `latest` `"stored"` (`STORED`) every Spec
and dataset root, a derived root's recipe roots and `anchor_roots` included, is read at the
version its dataset's stored head names, as the rules of the head GET judge the head
(`analysis_roots.LiveRootSource`), with the head it resolved to on the root
(`ResolvedRoot.head`, `stored_heads`). The run is then keyed and computed as a `latest` false
request naming those versions, so the two share one stored answer and one frame, and a
rolling literal must be the latest period, as a request naming those versions must. All
three read their roots through one `RootSource`.

A run (`run_analysis`) resolves every root first, so a root still building answers
`AnalysisPending` with every rebuild it waits on submitted. It then has one ledger reservation
while it reads the root frames, evaluates the tree (`dfo_analysis_engine.run.evaluate`), takes the
output digest (`dfo_apis.datasets.analysis.recipes.output_digest`) and stores the frame as its canonical frame and its
bare frame-layout Parquet file (`doors.publish.store_published_frame`), so every frame it read
or computed is freed before the reservation is given back. With nothing, it then records the
frame with the step list its description record names (`described_steps`) and its recipe
through the recipe store (`doors.publish.record_published_frame`), unless the frame file is
stored and servable already, in which case it writes the recipe alone, and builds its answer
body (`answer_prepared`). The store keeps the recipe as first written, and the run's `warnings`
apart from it, under the frame's pair and the run's overlap policy (`overlap_policy_key`,
`recipe_store.RunWarnings`), when the run raised any. A rerun of one tree on the same roots
therefore records nothing new and answers the same ref. A tree pinning a unit at constant
prices that names no deflation basis is refused `op_spec_invalid` before anything is stored
(`_refuse_pins_without_basis`): the engine matches it only to cells naming no basis, so neither
the pin as given, outside the recipe store's canonical form, nor a pin naming a basis, which
would not recompute the frame, can be its recipe. The ref's `artifact.digest` names
the frame file (`render.FRAME_FILE_OPTIONS`), as a dataset ref names the file it was read as. The
recipe includes `left_out`, every observation group a step of the tree dropped for a data gap (`left_out_of`), which the derived reads serve
(`dfo_apis.datasets.analysis.derived`). The 200 body and the run warning row include `warnings`, `reporters_summed` when a
value adds the rows of two or more reporting organisations of a dataset declaring
`members_report_overlapping_accounts`, in a step, counting the reporters every step below it
read (`dfo_analysis_engine.run.evaluate.EvaluatedStep`), or in a root version's sum
(`analysis_warnings`), whatever the request's `include` names.
`compute_analysis` computes a tree as a run does and stores nothing.
`verify_analysis` computes a `verify` request's tree at the versions its roots name, past any
stored answer, compares its frame with the frame stored under the tree's pair by `cv_` and by
output digest, and stores nothing. It names every root it cannot read at its version in its
answer, and records an engine refusal or a cap the computation meets as its outcome. A match over
a root an expanded recipe marks `RENDERING_SHARED` answers `rendering_unproven`, never `same`.

A run is prepared (`prepare_analysis`) before any frame is read: its roots resolved and its
request key (`request_key`) taken, a hash of the working tree as sent, each resolved root's
record and version (with the base version a sum read), `latest`, the key of the overlapping
reporters of the datasets its roots read (`request_policy`, `overlap_policy_key`), the engine's
execution identity and the answer format (`ANSWER_FORMAT`). The run (`run_prepared`) stores its 200 body under that
key (`RecipeStore.write_answer`) once its frame is stored, beside its facts basis
(`facts_basis`), so a later request with the same key answers the stored body
(`stored_answer`) while the frame file it names is still served, reading no frame. An answer
whose check of what its sums count twice failed is stored for 15 minutes (`UNCHECKED_FOR`). The roots'
move facts decide no number and key nothing. A derived frame's move facts are a record stored
for its frame file under the derived stamp (`derived_facts_stamp`), one for each stamp, so the
two stamps a graph-index reload serves at once each keep theirs (`datasets.move_facts`),
written by the run that computes the frame, whether it published the frame or found it had, and every door states
that record (`manifest_models.derived_frame_facts`): the run's body states the record as
the link has it after its write, and a stored body states it in place of the facts it was
stored with. A stored body is a hit only while the record is read under the serving stamp and
stands against the request's roots (`dfo_analysis_engine.run.calls.facts_stand`): additivity,
dimensionlessness and the bound its calls end at, read from the roots' facts through the steps
its basis keeps, each as the record states it. Any other stored body is a miss, and the run
computes the answer and rewrites the record. The summary served, fresh or stored, passes
through `wire_summary` last, after the codes its unmatched values have are named and its move
facts are set from the record, so the contract's byte ceiling is measured on the JSON served. The body's
shape facts (`rows`, `role_keys`, `stat_var_count`, `exclusions`, `time`, `execution_identity`)
are read from the evaluation's typed fields, whatever envelope the summary takes; under the
minimal envelope the body states `exclusions` null with `exclusion_counts` in its place
(`AnalysisResult.body`). A taken-down
output pair refuses `snapshot_revoked` on both paths, a stored answer and a run that would reuse
the stored frame, as a derived read of the pair does.

Bounds: a tree has at most `max_nodes` nodes after expansion, its root frames at most
`max_root_rows` rows together, and a `join` writes at most `max_join_rows`. Every other verb
writes no more rows than its `data` side has, so these bound every intermediate frame. The root
rows are checked against the counts the roots' versions record before any frame is read, and
against the rows read so far after each read. The computed frame has at most the rows the
publish door stores (`PUBLISH_MAX_ROWS`), checked as soon as the tree's top step has computed
it, before it is digested or stored. Each refuses `over_ceiling`. The door bounds the run's
time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, Self, cast

import pyarrow as pa
from dfo_client_contract.analysis_summary import (
    envelope_kind,
    exclusion_counts,
    fit_summary,
)
from dfo_frame_grammar import Frame, shift_period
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
from dfo_analysis_engine.kernel.columnar import (
    distinct_sets,
    no_sets,
)
from dfo_analysis_engine.kernel.memberships import Checked, CountedTwice
from dfo_analysis_engine.refusal import RetryMode as EngineRetryMode
from dfo_analysis_engine.run.anchor import ResolvedPeriods
from dfo_analysis_engine.run.calls import (
    CarriedFacts,
    LeftOutNames,
)
from dfo_analysis_engine.run.evaluate import (
    EvaluatedStep,
    Evaluation,
)
from dfo_analysis_engine.run.one_year import OneYearMembers, SummedRows
from dfo_analysis_engine.run.policy import CoreContributors, Rules
from dfo_analysis_engine.run.result import VerbResult
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.spec.recipe import (
    derived_nodes,
    rolling_literals,
)
from dfo_analysis_engine.spec.steps import TotalMembers
from dfo_analysis_engine.verbs.leave_out import Covers
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.counted_twice import counted_twice_message
from dfo_apis.datasets.analysis.recipes.forms import (
    RECIPE_FORM,
)
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    FrozenReason,
    Replayable,
    Settleable,
    recorded_roots,
    replay_verdict,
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
from dfo_apis.datasets.models.manifest import (
    RecordRead,
    WarningModel,
)
from dfo_apis.datasets.models.options import (
    PARTY_TOTALS,
    GroupbyOptions,
    fold_party_totals,
    party_totals_field,
    refuse_unfolded_party_totals,
    without_party_totals_field,
)
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key, overlapping_reporters
from dfo_apis.datasets.wire.records.versions import VersionRecordWriter
from dfo_apis.datasets.wire.warnings import (
    DATASETS_WARNING_CATALOGUE,
    PLACES_OR_DONORS_OVERLAP,
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
    reporters_combined_message,
    reporters_summed_message,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotReader,
    SnapshotRevoked,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET, AnyDataset
from dfo_data_tools.indexes.code_index.views.members import reports_overlapping_accounts
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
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


# How a request reads its roots: `False` at the versions they name, `True` at their datasets'
# current versions, rebuilt as the definition GET rebuilds a stale head, and `"stored"` at the
# versions their datasets' stored heads name, read from records alone (`STORED`).
type Latest = bool | Literal["stored"]

STORED: Literal["stored"] = "stored"
"""The `latest` that resolves each root to its dataset's stored head (see the module
docstring)."""

# The optional members of a 200 a request names in `include`.
type Included = Literal["manifest", "summary"]


class AnalysisRequest(BaseModel):
    """`POST /api/datasets/analysis`: the tree to compute, and how its roots pick their
    versions (`latest`). A `tree` that is a derived root alone computes that frame's stored
    recipe again, so `latest` reads it on its datasets' newest versions under the recipe's own
    ids. `rolling` `"tree"` takes the populations and the latest period of every rolling
    overlay a derived root's recipe holds from the whole tree, so derived rolling inputs are
    computed again under one latest period. Left out, each keeps its stored populations and
    periods. `include` names the optional members of the 200 (`doors.analysis.AnalysisReady`).
    `verify` computes the tree again at the versions it names, past any stored answer, and
    stores nothing (`verify_analysis`). It reads the versions its roots name only, so it refuses `latest`,
    `include` and a Spec root, which reads its dataset's newest version."""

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
        'current version, rebuilt when its head is stale; "stored" at the version its '
        "dataset's stored head names, from records alone, answering 202 pending with the "
        "queued rebuild when the dataset has no servable head",
    )
    include: list[Included] | None = Field(
        default=None,
        description="the optional members of the 200: `manifest`, the derived manifest of the "
        "answer's pair, and `summary`, which a request that states `include` receives only "
        "when it names it",
        json_schema_extra={"uniqueItems": True},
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
        if latest is not False and info.data.get("verify") is True:
            raise ValueError("verify reads the versions the tree names: send latest=false")
        return latest

    @field_validator("include")
    @classmethod
    def _include_each_once(
        cls, include: list[Included] | None, info: ValidationInfo
    ) -> list[Included] | None:
        if include is None:
            return None
        if info.data.get("verify") is True:
            raise ValueError("verify answers no ready body: send no include")
        if len(set(include)) != len(include):
            raise ValueError("include names each member once")
        return include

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


class HeadFrameUnreadable(RootExpired):
    """A newest root's version, the one its dataset's head named, links a servable stored frame
    whose bytes are missing or corrupt, so the root can neither read nor render it. Only a
    rebuild of the head stores the bytes again. A source that settles heads settles that head
    once more itself when a render meets the gone bytes before the run reserves
    (`analysis_roots.LiveRootSource`), so this reaches its caller only from a source given
    `settled`, from a read inside the run's reservation, or once the head was settled again.
    The analysis door then settles that head once more with `artifact_digest` named unusable
    (`analysis_roots.settle_heads`) and runs the request again. A caller that settles no head
    again refuses it as `RootExpired`."""

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        artifact_digest: str,
        reason: str,
        pin: RootPin | None = None,
    ) -> None:
        self.artifact_digest = artifact_digest
        super().__init__(spec_id=spec_id, content_version=content_version, reason=reason, pin=pin)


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
    """A run that stores its answer, with `AnalysisBounds.refuse_unmigrated_recipes` on,
    expands a derived root, at any depth of its tree, whose stored recipe states a
    `schema_version` other than `RECIPE_FORM` (`replay_verdict.Settleable`). Such a row's hashes are its writer's, so a bare replay of it
    would answer another recipe than the recipe stored with its card, and its roots are unrewritten and
    unjudged, so a recipe the run stores over them would record roots nobody judged. A recipe
    with a root that states a scope refuses `rendering_not_recorded` instead
    (`RootRenderingUnreadable`). Maps to retryable `recipe_not_migrated` (503).
    `maintenance normalise-recipes` settles such a row, and a retry then replays it, or the
    owner accepts it as frozen (`--accept`), and it then refuses `recipe_frozen`. Its
    `Retry-After` is `RECIPE_SETTLE_RETRY_AFTER_S`."""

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
    """A run that stores its answer expands a derived root whose stored recipe the runner never
    computes again: the owner accepted it as frozen (`recipe_store.FROZEN_MARK`), or its body
    is no recipe the runner reads (`replay_verdict.FrozenReason.BODY_UNREADABLE`), which a run
    storing nothing refuses the same way, as it does an accepted recipe with a scoped root.
    Maps to `recipe_frozen` (422), which no retry clears: a card drawn from the frame keeps the
    frame it last drew."""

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
    stores_answer: bool,
    refuse_unmigrated: bool,
    pinned: bool = False,
) -> tuple[DatasetRoot, ...]:
    """The dataset roots the stored recipe `stored` of the derived root `node` is expanded
    over. A run that stores its answer expands a `Replayable` recipe
    (`replay_verdict.replay_verdict`), at any depth of its tree, and, unless
    `refuse_unmigrated`, a `Settleable` one as a run storing nothing reads it. A run storing
    nothing, as `maintenance diff-recipes` and `verify` compute, reads any recipe whose roots it
    reads and none of whose roots states a scope (`replay_verdict.recorded_roots`), and refuses
    any other by its verdict as a storing run does. With `pinned`, as archived replay reads a
    recipe, a run storing nothing pins each root to the file its record names
    (`replay_verdict.recorded_roots`), so records of one version and rendering that read two
    files are two roots.

    Raises:
        RecipeNotMigrated: The recipe is `Settleable` with no scoped root, under
            `stores_answer` with `refuse_unmigrated`.
        RootRenderingUnreadable: A root states a rendering the runner does not read, a root of
            a `Settleable` recipe states a scope, or a root is marked `RENDERING_SHARED` under
            `stores_answer` or beside a scoped root. It names that root.
        RecipeFrozen: The body is no recipe the runner reads, or the owner accepted it as
            frozen under `stores_answer` or beside a scoped root.
    """
    found = replay_verdict(stored) if stores_answer else recorded_roots(stored, pinned=pinned)
    if isinstance(found, Settleable) and not refuse_unmigrated:
        found = recorded_roots(stored)
    match found:
        case Replayable(roots=roots):
            return roots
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
    """A tree, its root frames or its output pass a bound. Maps to `over_ceiling` (422)."""

    code = "over_ceiling"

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


class AnalysisStoreDiverges(Refusal):
    """The pair a run computed already has a recipe, a replay key or frame bytes that differ
    from the run's inputs. The pair is minted from those inputs, so this is a fault of the
    runner or the stores. Maps to non-retryable `internal_error` (500),
    logged with both identities."""

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} already holds a stored "
            "frame or recipe that differs from this run's own"
        )


class AnalysisRecipeInvalid(Refusal):
    """The recipe store refuses the recipe a run built (`recipe_store.RecipeFormRefused`). The
    runner writes every recipe in the canonical form, so this is a fault of the runner, never
    of the request. Maps to non-retryable `internal_error` (500), logged with the faults."""

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"the recipe this run built for spec_id {spec_id!r} content_version "
            f"{content_version!r} is not in the form the recipe store takes"
        )


class AnalysisPending(Exception):
    """A root is still building. `operations` are the queued rebuilds, and the caller retries
    after `retry_after_s`."""

    def __init__(self, *, operations: Sequence[str], retry_after_s: float) -> None:
        self.operations = tuple(operations)
        self.retry_after_s = retry_after_s
        super().__init__(f"the analysis waits on {len(operations)} rebuild(s)")


class HeadsUnsettled(Exception):
    """Newest roots whose dataset versions a source that settles no head cannot read from
    records (`analysis_roots.LiveRootSource` given `settled`): `heads` maps each such
    dataset's served id to the id a root posted it under. `resolve_roots` collects them across
    every root, so the caller settles them all at once (`analysis_roots.settle_heads`) and
    resolves the request again over the versions settled."""

    def __init__(self, heads: Mapping[str, str]) -> None:
        self.heads = dict(heads)
        super().__init__(f"{len(self.heads)} dataset head(s) need settling")


class RenderNeeded(Exception):
    """A root whose version, and so its record and the request key, is known only once a
    rendering is made: a sum or party-totals cut no record names, or whose newest recorded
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


@dataclass(frozen=True, kw_only=True)
class StoredHead:
    """The stored head a root resolved to under `latest: "stored"`: its dataset's served
    `spec_id`, the head's dataset version, and the `freshness` the head GET states for it
    (`current`, `pending` while its check runs, `stale` when the check could not be
    submitted)."""

    spec_id: str
    content_version: str
    freshness: Literal["current", "pending", "stale"]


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
    `sum_refused_by` the `by` that sum was implied with, which the line logging it names.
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
    # `None` where its source does not know them. Keys the overlap policy (`request_policy`).
    datasets: tuple[str, ...] | None = None
    # Each flow axis the root's identity breaks out (`role_scope_of`), or `None` where its
    # identity is unknown. Reads which members of a party total the root's data leaves out
    # (`party_total_members`).
    role_scope: RoleScope | None = field(default=None, compare=False)
    # Whether the steps over the root named `stat_var`, which left it unsummed (`_resolve`).
    stat_var_named: bool = False
    # The file the request root pins (`DatasetRoot.artifact_digest`), else `None`. The source
    # refuses a root whose file is another (`PinnedFileReplaced`), and the pin keys the answer
    # (`request_key`), so a pinned and an unpinned root never share one.
    pinned: RootPin | None = None
    # Whether a rolling period taken over another root of this one's dataset
    # (`AnalysisRequest.anchor_roots`) is counted without the code columns that root lacks
    # (`planning.uncounted_columns`). A version 1 root leaves it off, and its run refuses.
    counted_without_codes: bool = field(default=False, compare=False)
    # Whether only a rolling period reads the root, which counts the lines that have a row in each
    # period and none of their values, so its source may read a sum as those lines alone.
    counted_alone: bool = field(default=False, compare=False)
    # The stored head the root resolved to under `latest: "stored"`, else `None`. Not part of
    # the root's identity, so it never reaches a key.
    head: StoredHead | None = field(default=None, compare=False)
    carried: CarriedFacts | None = field(default=None, compare=False)
    # Whether the file its facts are read from has no move facts row under the serving key,
    # which a refill may yet make a read of facts (`rendering.resolved_root`).
    facts_unread: bool = field(default=False, compare=False)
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
        version. A rendering that cuts party totals names none (conformance C121f)."""
        read = {"spec_id": self.dataset.spec_id, "content_version": self.dataset.content_version}
        base = self.base_content_version
        if base is None or base == self.dataset.content_version:
            return read
        return {**read, "base_content_version": base}

    sum_refused: Mapping[str, str] | None = None
    sum_refused_by: tuple[str, ...] | None = field(default=None, compare=False)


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
        """The version `root` is read at, as `latest` picks it (`Latest`); under `"stored"` the
        root names the head it resolved to (`ResolvedRoot.head`). `path_words`, set on a request root that states no
        `groupby`, are the words the steps over it name (`PlannedRoot`): a version whose
        frame has more than one `StatVar` is read summed, keeping the summable axes those
        words name, unless they name `stat_var`. `codes`, set only beside `path_words`, are
        the code dcids the filters over the root keep on each axis, which that sum selects on
        each axis it keeps (`groupby.codes`).

        Raises:
            AnalysisPending: The root's dataset is still building, or under `"stored"` has no
                servable head and its rebuild is queued.
            FrameUnavailable: The version is missing from storage.
        """
        ...

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root` with what `read` reads located from the records alone, and the refusals they
        decide made (`locate_roots`). Runs once the run has no stored answer, before it takes
        its ledger reservation. The decode bound is the reading source's:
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
    """What a run writes to and reads stored frames from."""

    snapshot_reader: SnapshotReader
    version_writer: VersionRecordWriter
    artifact_store: ArtifactStore
    recipe_store: RecipeStore
    enrichment: EnrichmentLookup
    site: PublicSiteSettings
    now: Clock
    # The ledger used for a run's reservations, whose class caps its prices are checked
    # against (`pricing.class_cap`). `None` where none bounds the process.
    ledger: ByteLedger | None
    # The stamp a derived frame's move facts record is written and read under
    # (`derived_facts_stamp`).
    facts_stamp: str


@dataclass(frozen=True, kw_only=True)
class AnalysisBounds:
    """A run's bounds; `sum_selected_codes`, whether a sum the planner infers reads the codes
    the filters over its root keep (`_Plan.planned`, setting `analysis_sum_selected_codes`);
    and `refuse_unmigrated_recipes`, whether a run that stores its answer refuses a derived root
    whose recipe is `Settleable` (`recipe_roots`, setting
    `analysis_refuse_unmigrated_recipes`)."""

    max_nodes: int = DEFAULT_MAX_NODES
    max_root_rows: int = DEFAULT_MAX_ROOT_ROWS
    max_join_rows: int = DEFAULT_MAX_JOIN_ROWS
    sum_selected_codes: bool = False
    refuse_unmigrated_recipes: bool = False


@dataclass(frozen=True, kw_only=True)
class EvaluationFacts:
    """What a run keeps of the engine's `Evaluation` once its frame is freed: the top node's
    pair, the tree as computed, its call's result shape (`calls.VerbCall.shape`), summary and
    execution identity, the latest
    period the rolling op-specs count from, `None` for a tree of fixed periods, and its steps
    (`Evaluation.steps`), which have no frame and state the reporters each step adds
    (`analysis_warnings`), what its values count twice (`Evaluation.counted_twice`), and the
    members a change over a sum has for one of its years alone (`Evaluation.one_year_members`)."""

    ref: FrameRef
    tree: dict[str, Any] = field(repr=False)
    shape: VerbResult = field(repr=False)
    summary: dict[str, Any] = field(repr=False)
    execution_identity: ExecutionIdentity
    resolved_periods: ResolvedPeriods | None
    steps: tuple[EvaluatedStep, ...] = field(default=(), repr=False)
    counted_twice: Checked[CountedTwice] = field(default_factory=Checked)
    one_year_members: tuple[OneYearMembers, ...] | None = None

    @classmethod
    def of(cls, evaluation: Evaluation) -> EvaluationFacts:
        return cls(
            ref=evaluation.ref,
            tree=evaluation.tree,
            shape=evaluation.shape,
            summary=evaluation.summary,
            execution_identity=evaluation.execution_identity,
            resolved_periods=evaluation.resolved_periods,
            steps=tuple(evaluation.steps),
            counted_twice=evaluation.counted_twice,
            one_year_members=evaluation.one_year_members,
        )


@dataclass(frozen=True, kw_only=True)
class AnalysisResult:
    """A run's answer: the stored frame's pair and digests, its top step's summary, and the
    format 2 ref naming it. It has no frame."""

    evaluation: EvaluationFacts
    frame_content_version: str
    output_digest: str
    artifact_digest: str
    roots: tuple[ResolvedRoot, ...]
    resolved_periods: tuple[dict[str, Any], ...]
    created: bool
    recipe: Mapping[str, str]
    # The record of the frame's move facts its summary states (`_recorded_facts`), `None` for
    # none this build reads.
    record: RecordRead | None = None

    def ref(self) -> dict[str, Any]:
        """The format 2 ref naming the stored frame, with the hashes from its stored recipe."""
        evaluation = self.evaluation
        recipe = dict(self.recipe)
        return {
            "format_version": 2,
            "members": [
                {
                    "parts": [],
                    "sentence": _sentence(evaluation),
                    "spec": {"spec_id": evaluation.ref.spec_id, "recipe": recipe},
                    "content_version": evaluation.ref.content_version,
                    "output_digest": self.output_digest,
                    "roots": _unique(
                        {
                            "spec_id": root.dataset.spec_id,
                            "content_version": root.dataset.content_version,
                            "rendering": dict(root.rendering),
                        }
                        for root in self.roots
                    ),
                    "execution_identity": evaluation.execution_identity.canonical_string(),
                    "resolved_periods": list(self.resolved_periods),
                    "artifact": {
                        "digest": self.artifact_digest,
                        "rendering": {"format": "parquet", "bundle": False, "layout": "frame"},
                    },
                }
            ],
        }

    def body(self) -> dict[str, Any]:
        """The 200 body of `POST /api/datasets/analysis` (`doors.analysis.AnalysisReady`): its
        summary as served (`wire_summary`), and its shape facts read from the evaluation's
        typed fields (`Evaluation.shape`), stating `exclusions` as `served_exclusions` does."""
        evaluation = self.evaluation
        summary = wire_summary(evaluation.summary)
        shape = evaluation.shape.model_dump(
            mode="json", include={"rows", "role_keys", "stat_var_count", "exclusions", "time"}
        )
        return {
            "status": "ready",
            "ref": self.ref(),
            "frame_content_version": self.frame_content_version,
            "output_digest": self.output_digest,
            "summary": summary,
            "rows": shape["rows"],
            "role_keys": shape["role_keys"],
            "stat_var_count": shape["stat_var_count"],
            **served_exclusions(summary, shape["exclusions"]),
            "time": shape["time"],
            "execution_identity": asdict(evaluation.execution_identity),
            "resolved_periods": list(self.resolved_periods),
            "derived_roots": _unique(
                version
                for version in (root.version() for root in self.roots)
                if "base_content_version" in version
            ),
            "stat_vars_summed": _unique(
                {
                    "spec_id": root.dataset.spec_id,
                    "content_version": root.dataset.content_version,
                    "count": root.summed_count,
                }
                for root in self.roots
                if root.summed_count
            ),
            "warnings": [
                warning.model_dump(mode="json")
                for warning in analysis_warnings(self.evaluation, self.roots)
            ],
            **(
                {}
                if evaluation.one_year_members is None
                else {
                    "one_year_members": [
                        entry.model_dump(mode="json") for entry in evaluation.one_year_members
                    ]
                }
            ),
        }


def wire_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """`summary` as `POST /api/datasets/analysis` serves it, fitted within the contract's byte
    ceiling (`dfo_client_contract.analysis_summary.fit_summary`). A fresh body passes its
    summary here once the codes its unmatched values have are named and its move facts are set
    from the record (`_with_record`); nothing changes a summary after this,
    so the served JSON stays within the ceiling. A summary the fit cuts to a smaller envelope is
    logged at error, since only a value of megabytes reaches the ceiling."""
    fitted = fit_summary(summary)
    if (kind := envelope_kind(fitted)) != envelope_kind(summary):
        logger.error(
            "a %s summary passes SUMMARY_MAX_BYTES and is served as its %s envelope",
            summary.get("verb"),
            kind,
        )
    return fitted


def served_exclusions(summary: Mapping[str, Any], exclusions: list[Any] | None) -> dict[str, Any]:
    """The body members stating a run's `exclusions` beside `summary`, the summary served:
    the list whole, or, when the summary is its minimal envelope, `exclusions` null and
    `exclusion_counts`, the rows they leave out per reason and side, since a list the summary
    could not fit within the byte ceiling would make the body as large. `exclusions` null, as
    a stored body states them under a minimal summary, stays null beside its stored
    `exclusion_counts`."""
    if exclusions is None:
        return {"exclusions": None}
    if envelope_kind(summary) == "minimal":
        return {"exclusions": None, "exclusion_counts": exclusion_counts(exclusions)}
    return {"exclusions": exclusions}


def _unique(items: Iterator[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for item in items:
        if item not in kept:
            kept.append(item)
    return kept


def _sentence(evaluation: Evaluation | EvaluationFacts) -> str:
    verbs = [str(node["op_spec"]["verb"]) for node in derived_nodes(evaluation.tree)]
    return f"Computed by DFO: {', then '.join(reversed(verbs))}."


def request_policy(codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]) -> frozenset[str]:
    """The overlapping reporters a request over `resolved` can add: those of the datasets
    declaring overlapping accounts (`overlapping_reporters`) that some root reads rows from
    (`ResolvedRoot.datasets`), and all of them when a root does not name its datasets. A
    value adds only reporters whose rows a root has, so a request reading no declared
    dataset keys no reporter, and a release changing another dataset's declaration keeps its
    key (`request_key`)."""
    if codes is None:
        return frozenset()
    if any(root.datasets is None for root in resolved):
        return overlapping_reporters(codes)
    read = {dataset for root in resolved for dataset in root.datasets or ()}
    return frozenset(
        provenance
        for dataset in codes.datasets
        if dataset in read and reports_overlapping_accounts(codes, dataset)
        for provenance in codes.provenances_of(dataset)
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


def analysis_warnings(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> list[WarningModel]:
    """The warnings of an evaluated tree: `reporters_summed` when a value of the frame adds the
    rows of two or more reporting organisations of an overlapping-accounts dataset, in any
    step (`EvaluatedStep.reporters_summed`, 2 or more) or in a root version's sum
    (`ResolvedRoot.reporters_summed`). A derived root's steps run again in the tree
    (`_expand`), so its sums are among the steps'. The warning states
    `reporting_organisation_count`, the most reporting organisations one value of the top step
    adds, when that step adds two or more: the count the engine's summary does not state, its
    field being no fact of the bounded summary.

    Else `reporters_combined` when the frame's rows set those of two or more reporting
    organisations side by side, counting them (`framed_reporters`): no step of the tree adds
    two of them, so the numbers stay those of reporters that must not be added together.
    `reporters_summed` already says the frame has several, so the tree raises one of the
    two.

    After either, `places_or_donors_overlap` when a value of the result adds two places or parties
    that include the same amounts, or may (`_overlap_warnings`)."""
    return [*_reporter_warnings(evaluation, roots), *_overlap_warnings(evaluation)]


def _reporter_warnings(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> list[WarningModel]:
    """The one of `reporters_summed` and `reporters_combined` the tree raises, or none."""
    if not _tree_sums_reporters(evaluation, roots):
        return _combined_warnings(framed_reporters(evaluation))
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[REPORTERS_SUMMED]
    top = min(evaluation.steps, key=lambda step: step.node, default=None)
    count = top.reporters_summed if top is not None and top.reporters_summed >= 2 else None
    return [
        WarningModel(
            code=REPORTERS_SUMMED,
            severity=severity,
            message=reporters_summed_message(),
            reporting_organisation_count=count,
        )
    ]


def _overlap_warnings(evaluation: Evaluation | EvaluationFacts) -> list[WarningModel]:
    """One `places_or_donors_overlap` warning for what the values of `evaluation` count twice
    (`Evaluation.counted_twice`) or for a check that could not be made, none where they count no
    amount twice."""
    if (checked := evaluation.counted_twice) == Checked():
        return []
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[PLACES_OR_DONORS_OVERLAP]
    return [
        WarningModel(
            code=PLACES_OR_DONORS_OVERLAP,
            severity=severity,
            message=counted_twice_message(checked.found),
        )
    ]


def _tree_sums_reporters(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> bool:
    """Whether a value of `evaluation` adds the rows of two or more reporting organisations, in
    a step (`EvaluatedStep.reporters_summed`) or a root version's sum
    (`ResolvedRoot.reporters_summed`)."""
    return any(step.reporters_summed >= 2 for step in evaluation.steps) or any(
        root.reporters_summed for root in roots
    )


def framed_reporters(evaluation: Evaluation | EvaluationFacts) -> frozenset[str]:
    """The overlapping reporters the rows of `evaluation`'s frame set side by side: its top
    step's (`EvaluatedStep.framed_reporters`), counted over the frame's rows, or over the
    rows its values read where the frame has no `reporting_organisation` column."""
    top = min(evaluation.steps, key=lambda step: step.node, default=None)
    return frozenset() if top is None else top.framed_reporters


def _combined_warnings(reporters: frozenset[str]) -> list[WarningModel]:
    """`reporters_combined` counting `reporters`, or none when they are fewer than two
    (`analysis_warnings`)."""
    count = len(reporters)
    if count < 2:
        return []
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[REPORTERS_COMBINED]
    return [
        WarningModel(
            code=REPORTERS_COMBINED,
            severity=severity,
            message=reporters_combined_message(count),
            reporting_organisation_count=count,
        )
    ]


def summed_evidence(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> pa.Array:
    """The overlapping reporters the `reporters_summed` warning of `analysis_warnings` rests
    on, as distinct sets joined by `REPORTER_SEPARATOR`: none when a root version's sum
    raises it, since that stored warning reads no policy, else those each value adding two or
    more adds together, over every summing step (`EvaluatedStep.summed_reporters`). Any policy
    naming two members of one set warns of that value, so a stored warning row has under it
    (`derived.frame_warnings`). The row stores them within its budget
    (`recipe_store.stored_summed_reporters`). A tree raising `reporters_combined` has no step
    adding two reporters. Its row rests on the reporters its frame's rows set side by side as
    one set (`_run_warnings`, `framed_reporters`), so it warns under a policy naming two of
    them and under no policy declaring none."""
    if any(root.reporters_summed for root in roots):
        return no_sets()
    return distinct_sets(
        *(step.summed_reporters for step in evaluation.steps if step.reporters_summed >= 2)
    )


# --- The plan ------------------------------------------------------------------------------------


# --- Caller vocabulary to op-specs ---------------------------------------------------------------


def resolved_periods(
    tree: Mapping[str, Any], *, period: str | None, rule: str | None
) -> tuple[dict[str, Any], ...]:
    """Each period the computed recipe `tree` states relative to the latest `period`, once, by
    offset, under the anchor `rule`; none when the recipe has no rolling anchor (`rule`
    `None`). A literal the tree leaves out for `latest` to fill
    (`dfo_analysis_engine.spec.op_spec.latest_fills`) is the latest `period` at its offset."""
    if rule is None or period is None:
        return ()
    periods = {
        reference.offset: {
            "anchor": "latest",
            "offset": reference.offset,
            "rule": rule,
            "period": shift_period(period, reference.offset) if literal is None else literal,
        }
        for node in derived_nodes(tree)
        for literal, reference in rolling_literals(node["op_spec"]["parameters"])
    }
    return tuple(periods[offset] for offset in sorted(periods))


# --- Recipe and persistence ----------------------------------------------------------------------


# --- The run -------------------------------------------------------------------------------------


# --- Verification --------------------------------------------------------------------------------


# --- The anchor ----------------------------------------------------------------------------------


__all__ = [
    "PIN_ADVICE",
    "ROOT_MINT_OPTIONS",
    "ROOT_UNAVAILABLE",
    "STORED",
    "AnalysisBounds",
    "AnalysisPending",
    "AnalysisRecipeInvalid",
    "AnalysisRequest",
    "AnalysisResult",
    "AnalysisStoreDiverges",
    "AnalysisStores",
    "AnalysisTooLarge",
    "DatasetRoot",
    "DerivedRoot",
    "FrameUnavailable",
    "HeadFrameUnreadable",
    "HeadsUnsettled",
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
    "StoredHead",
    "overlap_policy_key",
    "resolved_periods",
]
