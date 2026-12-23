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
`breakdown_label_ambiguous`. A `stat_var_unresolved` names the summed read, or the sum the
datasets door refused (`_with_summed_read`).

Arguments are the engine's op-spec parameters (`dfo_analysis_engine.op_spec`) in the caller's
vocabulary. `data` and `other` fill the verb's frame slots: `frame_ref` and `right_frame_ref` for
`sum_of` and `join`, `frame_ref` and `denominator_frame_ref` for `share_of` and `quotient_of`, and
for `compare`, which subtracts its left side from its right, `data` the right and `other` the left,
so a call gives `data` minus `other`. `on` maps a column of `data` to the column of `other` with
the same entities, or lists columns both name alike. `compare` and `sum_of` take it as it is. For
`share_of` and `quotient_of` it names `numerator_by` and `denominator_by`, and for `join` its
`join_keys` and, where a pair names two columns, `right_keys`. A column may be named by its role.
`place` reads as `observationAbout`, and `origin` or `destination` as the one column of that flow
axis the side's frame includes
(`dfo_platform.roles.role_key_axis`), so `{"destination": "place"}` pairs a recipient with a
place. A side's columns are those of the root its `data` chain reaches, since every verb names
its output's keys as `data` names them. A window bound or a threshold may be a relative year
(`dfo_analysis_engine.op_spec.RelativeYear`, `{"anchor": "latest", "offset": -4}`, which states
no rule) in place of a period, and a rolling overlay may leave out
its `population`: the runner fills both, the populations from the tree
(`dfo_analysis_engine.rolling.anchor_populations`) and each period from the one latest period of
the roots.

A request may name `anchor_roots`, the roots the latest period is taken over in place of the
tree's roots: the roots named in `POST /api/datasets/analysis/anchor`, such as both sides of
a pairing when the tree grows one side. The runner reads them as it reads the tree's roots, at
the versions `latest` gives, and takes the period over them by the anchor route's function
(`dfo_analysis_engine.anchor.latest_period`), so a rolling literal the anchor route gave is the
period the run checks it against. They are the top node's `anchor_roots` in the recipe's tree,
so the recipe's normal form names them, its `roots` lists them after the tree's roots, and a replay
of the stored recipe takes its period over them again. A recipe identifies its anchor roots on its
top node alone, placed by one rule (`recipe_store.canonical_tree`,
`dfo_analysis_engine.rolling.anchor_roots_of`): a request's `anchor_roots` stand; otherwise each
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
while it reads the root frames, evaluates the tree (`dfo_analysis_engine.evaluate`), takes the
output digest (`datasets_api.output_digest`) and stores the frame as its canonical frame and its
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
(`datasets_api.derived`). The 200 body and the run warning row include `warnings`, `reporters_summed` when a
value adds the rows of two or more reporting organisations of a dataset declaring
`members_report_overlapping_accounts`, in a step, counting the reporters every step below it
read (`dfo_analysis_engine.evaluate.EvaluatedStep`), or in a root version's sum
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
stands against the request's roots (`dfo_analysis_engine.calls.facts_stand`): additivity,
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

import copy
import hashlib
import json
import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import timedelta
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, Self, cast, overload

import pyarrow as pa
import rfc8785
from dfo_client_contract.analysis_summary import (
    BOUNDED_MEMBER,
    envelope_kind,
    exclusion_counts,
    fit_summary,
)
from dfo_descriptions import MAX_STEPS_BYTES, StepsError, check_steps, steps_bytes
from dfo_frame_grammar import Frame, FrameError, RollingError, shift_period
from dfo_frame_grammar.content_version import mint_content_version
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    Tag,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from artifact_store import ArtifactStore
from code_index import CodeIndex, CodeRow
from code_index.members import reports_overlapping_accounts
from code_index.query import fold_text
from code_index.types import ANY_DATASET, AnyDataset
from dataset_store.clock import Clock
from dataset_store.snapshot import (
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
)
from datasets_api import pricing
from datasets_api.config import Frame1DecodeSettings
from datasets_api.counted_twice import (
    OverlapCheck,
    OverlapReads,
    named_overlaps,
    run_memberships,
)
from datasets_api.description_record import MAX_SUMMED_NAMED
from datasets_api.doors.publish import (
    PUBLISH_MAX_ROWS,
    StoredFrame,
    comparable_frame_copies,
    record_published_frame,
    store_published_frame,
    write_frame_recipe,
)
from datasets_api.ledger import ByteLedger, CapacityOverCeiling
from datasets_api.manifest_models import (
    DERIVED_JUDGED,
    FactsKey,
    RecordRead,
    WarningModel,
    derived_frame_facts,
    facts_row,
)
from datasets_api.mint_models import (
    PARTY_TOTALS,
    GroupbyOptions,
    fold_party_totals,
    party_totals_field,
    refuse_unfolded_party_totals,
    without_party_totals_field,
)
from datasets_api.output_digest import minted_variable_names, output_digest, stat_vars
from datasets_api.pricing import Price
from datasets_api.publish_models import (
    MAX_RECIPE_BYTES,
    MAX_RECIPE_LEFT_OUT_SERIES,
    MAX_STEPS,
    Recipe,
    RecipeAnchor,
    RecipeDroppedSeries,
    RecipeLeftOut,
    RecipeStepRef,
)
from datasets_api.recipe_store import (
    RECIPE_FORM,
    RENDERING_SHARED,
    ROOT_RECORD_MEMBERS,
    AnswerRecord,
    RecipeFormRefused,
    RecipeStore,
    RecipeWritten,
    ReplayKeyHeld,
    RunWarnings,
    RunWarningsRefused,
    anchors_by_record,
    canonical_recipe,
    canonical_tree,
    pins_without_basis,
    recipe_hashes,
    root_merge_key,
    run_warnings_breach,
    stored_summed_reporters,
    with_root_index,
)
from datasets_api.render import frame_file_location, linked_stored_frame, stored_frame_sha256
from datasets_api.replay_verdict import (
    Frozen,
    FrozenReason,
    Replayable,
    Settleable,
    recorded_roots,
    replay_verdict,
)
from datasets_api.reporter_counts import overlap_policy_key, overlapping_reporters
from datasets_api.root_options import (
    ROOT_MINT_OPTIONS,
    DatasetRoot,
    RootRendering,
    artifact_digest_field,
)
from datasets_api.store_errors import DatasetsStoreUnavailable
from datasets_api.timings import phase
from datasets_api.versions import VersionRecordWriter
from datasets_api.warnings import (
    DATASETS_WARNING_CATALOGUE,
    PLACES_OR_DONORS_OVERLAP,
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
    places_or_donors_overlap_message,
    reporters_combined_message,
    reporters_summed_message,
)
from description.steps import Step
from dfo_analysis_engine.anchor import ResolvedPeriods, latest_period
from dfo_analysis_engine.call_steps import shed_coverage
from dfo_analysis_engine.calls import (
    CarriedFacts,
    admit,
    facts_stand,
    lift_relative_years,
    rolling_ref,
    states_relative_year,
)
from dfo_analysis_engine.engine.columnar import (
    REPORTER_SEPARATOR,
    distinct,
    distinct_sets,
    no_sets,
)
from dfo_analysis_engine.engine.memberships import CountedTwice
from dfo_analysis_engine.evaluate import (
    EvaluatedStep,
    Evaluation,
    Policy,
    RootFrame,
    carried_through,
    evaluate,
    latest_period_of,
    may_add,
)
from dfo_analysis_engine.execution_identity import ExecutionIdentity, current_execution_identity
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.op_spec import WINDOW_BOUNDS, Populations, RollingRef, Verb
from dfo_analysis_engine.recipe import (
    RECIPE_SCHEMA_VERSION,
    derived_nodes,
    pair,
    rolling_literals,
    rolling_places,
)
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.refusal import RefusalCode as EngineRefusalCode
from dfo_analysis_engine.refusal import RetryMode as EngineRetryMode
from dfo_analysis_engine.result import VerbResult
from dfo_analysis_engine.rolling import (
    PairingKeysUnstatedError,
    PopulationEmptyError,
    PopulationLevelColumnMissingError,
    anchor_populations,
    canonical_populations,
)
from dfo_analysis_engine.steps import TotalMembers
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from dfo_platform.config import PublicSiteSettings
from dfo_platform.problem import Refusal
from dfo_platform.roles import RoleAxis, role_key_axis
from materialise import EnrichmentLookup
from materialise.errors import OverCeilingError

logger = logging.getLogger(__name__)

PLACE_ROLE_WORD = "place"
PLACE_COLUMN = "observationAbout"
STAT_VAR_WORD = "stat_var"
# A groupby keeps a summable axis as `stat_var_<axis>` (conformance C115).
STAT_VAR_PREFIX = "stat_var_"

# The frame slots of each verb that `data` and `other` fill, in that order.
_SLOTS: Mapping[str, tuple[str, str | None]] = {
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

_PRIMARY_SLOT = "frame_ref"
_ROLLING = "rolling"
_ANCHOR_ROOTS = "anchor_roots"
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


def _node_kind(value: object) -> str:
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
    Discriminator(_node_kind),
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
        Discriminator(_node_kind),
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
                Discriminator(_node_kind),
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


def _recipe_roots(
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
    # The datasets the root's version reads rows from (`analysis_roots.trace_datasets`), or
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
    # The stored head the root resolved to under `latest: "stored"`, else `None`. Not part of
    # the root's identity, so it never reaches a key.
    head: StoredHead | None = field(default=None, compare=False)
    carried: CarriedFacts | None = field(default=None, compare=False)
    # Whether the file its facts are read from has no move facts row under the serving key,
    # which a refill may yet make a read of facts (`analysis_roots._root`).
    facts_unread: bool = field(default=False, compare=False)
    # The most groups the root's version records: its roles' member counts multiplied, times
    # the statistical variables its trace resolved (`recorded_groups`), `None` where it records none. A
    # run's price reads it (`pricing.engine_bytes_per_row`).
    groups: int | None = field(default=None, compare=False)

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
    located no stored frame and the root is priced by its rows."""

    read_bytes: int | None = field(default=None, compare=False)

    @classmethod
    def of(cls, root: ResolvedRoot, *, read_bytes: int | None = None) -> LocatedRoot:
        """`root` as located, with `read_bytes` reserved for the read."""
        return cls(
            **{held.name: getattr(root, held.name) for held in fields(ResolvedRoot)},
            read_bytes=read_bytes,
        )


class RootSource(Protocol):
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
    whose recipe is `Settleable` (`_recipe_roots`, setting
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
    (`analysis_warnings`)."""

    ref: FrameRef
    tree: dict[str, Any] = field(repr=False)
    shape: VerbResult = field(repr=False)
    summary: dict[str, Any] = field(repr=False)
    execution_identity: ExecutionIdentity
    resolved_periods: ResolvedPeriods | None
    steps: tuple[EvaluatedStep, ...] = field(default=(), repr=False)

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


def _policy_members(group: str) -> frozenset[str]:
    """The members the membership policy lists for `group`, empty when it lists none, as
    `search.scope.region.policy_members` reads them. The policy is imported here, as
    `search.role_kinds` imports it, since building it loads resolvekit, which importing
    `datasets_api` must not."""
    from entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    if group not in policy:
        return frozenset()
    held = policy.members(group).members
    return frozenset(held) if isinstance(held, tuple) else frozenset()


def party_total_members(
    codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], TotalMembers] | None:
    """For the indices of the roots of `resolved` whose rows a call reads, the members of each
    party total that those roots' data may lack, which a rank's step counts where it does not
    rank them (`steps.unranked_counts`). `None` with no code index.

    A total's members are those the membership policy lists for the group the code index
    declares it the total of (`PartyRow.totals`, `_policy_members`), as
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
            if row is None or row.totals is None or not (held := _policy_members(row.totals)):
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

    After either, `places_or_donors_overlap` when a step adds two places or parties that include
    the same amounts, or may (`_overlap_warnings`)."""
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


def surest_overlap(evaluation: Evaluation | EvaluationFacts) -> CountedTwice | None:
    """The surest of what the steps of `evaluation` count twice (`EvaluatedStep.counted_twice`), the
    later step's of two as sure."""
    found = [
        step.counted_twice
        for step in sorted(evaluation.steps, key=lambda step: step.node)
        if step.counted_twice is not None
    ]
    return min(found, key=lambda one: one.doubt, default=None)


def _overlap_warnings(evaluation: Evaluation | EvaluationFacts) -> list[WarningModel]:
    """One `places_or_donors_overlap` warning for what the steps of `evaluation` count twice
    (`surest_overlap`). None where no step counts an amount twice."""
    first = surest_overlap(evaluation)
    if first is None:
        return []

    def shown(ref: str) -> str:
        name = first.names.get(ref, ref)
        return ref if name == ref else f"{name} ({ref})"

    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[PLACES_OR_DONORS_OVERLAP]
    return [
        WarningModel(
            code=PLACES_OR_DONORS_OVERLAP,
            severity=severity,
            message=places_or_donors_overlap_message(
                [shown(ref) for ref in first.refs],
                shared=None if first.member is None else shown(first.member),
                in_some_years=None if first.in_some_years is None else shown(first.in_some_years),
                period=first.period,
            ),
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


@dataclass(frozen=True, kw_only=True)
class PlannedRoot:
    """A root of the working tree. `path_words` are the column words the steps over it name on
    its side, set only on a root the request states with no `groupby` under a step other than
    `filter` (`_path_words`, `_plan_node`), so a stored recipe's roots, a stated groupby and a
    root under filters alone are read as stated. `codes`, set only beside `path_words`, maps a
    code system to the code dcids the `filter` steps between the root and the nearest step
    above it that is no `filter` keep on its `stat_var_<axis>` column (`_Plan.planned`), the
    `groupby.codes` selection an implied sum keeping that axis reads with
    (`analysis_roots.implied_groupby`)."""

    root: SpecRoot | DatasetRoot
    path_words: frozenset[str] | None = None
    codes: Mapping[str, tuple[str, ...]] | None = None


# The code dcids the `filter` steps over a root keep on each code system's `stat_var_<axis>`
# column (`_kept_codes`), or `None` where a value names no code of its axis or two filters on
# one axis do not keep any code in common, so the root is read with no selection.
type _Selection = Mapping[str, frozenset[str]] | None


@dataclass(kw_only=True)
class _Plan:
    """The tree with every root numbered by its first reach, derived roots expanded. Nodes are
    counted as the walk reaches them, so a tree past `max_nodes` refuses at the first node over
    it, before the rest is expanded or any further recipe is read. A root reached under two
    sets of path words is two roots until they resolve alike (`merged_roots`)."""

    max_nodes: int
    rolling_tree: bool = False
    # Whether the run stores its answer, so it expands `Replayable` recipes, and `Settleable`
    # ones only with `refuse_unmigrated_recipes` off (`_recipe_roots`).
    stores_answer: bool = False
    # Whether such a run refuses a `Settleable` recipe (`AnalysisBounds`).
    refuse_unmigrated_recipes: bool = False
    # Whether a run storing nothing pins each expanded root to the file its record names, as
    # archived replay reads a recipe (`_recipe_roots`).
    pinned_records: bool = False
    # Whether a sum the planner infers reads a selection at all (`AnalysisBounds`).
    sum_selected_codes: bool = False
    nodes: int = 0
    indices: dict[str, int] = field(default_factory=dict)
    roots: list[PlannedRoot] = field(default_factory=list)
    # The selection each reach of a request root read with path words includes, by `_root_key`,
    # with whether a rolling step is above it (`_is_rolling_step`).
    selections: dict[str, list[tuple[_Selection, bool]]] = field(default_factory=dict)
    # Whether a rolling overlay of the tree states its population rather than taking it from
    # the tree (`_states_population`).
    stated_population: bool = False
    # The dataset pair of each root an expanded recipe marks `RENDERING_SHARED`, once each in
    # the order met: roots whose recorded options may be another request's, which only a run
    # storing nothing reads (`_recipe_roots`).
    shared: dict[tuple[str, str], None] = field(default_factory=dict)

    def count(self) -> None:
        """Count one node.

        Raises:
            AnalysisTooLarge: The node is past `max_nodes`.
        """
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise AnalysisTooLarge(
                ceiling_kind="analysis_nodes", count=self.nodes, cap=self.max_nodes
            )

    def root(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        path_words: frozenset[str] | None = None,
        selection: _Selection = None,
        rolled: bool = False,
    ) -> dict[str, Any]:
        """Count `root` and number it, once per distinct root and path words, and keep the
        `selection` of a reach with path words, and whether a rolling step is above it
        (`rolled`). A root that states a `groupby` does not keep any path words."""
        self.count()
        if root.rendering.groupby is not None:
            path_words = None
        key = _root_key(root)
        if path_words is not None:
            self.selections.setdefault(key, []).append((selection, rolled))
            key += f":{sorted(path_words)}"
        if key not in self.indices:
            self.indices[key] = len(self.roots)
            self.roots.append(PlannedRoot(root=root, path_words=path_words))
        return {"root": self.indices[key]}

    def planned(self) -> list[PlannedRoot]:
        """The roots, each with path words given the codes its reaches select when every reach
        of its request root with path words selects the same codes. A request root read by two
        branches that keep different codes, or by one that keeps none, is read with no
        selection, so its reaches resolve as they would with none and still merge into one
        root (`merged_roots`). Where a rolling overlay states its population, the latest
        period is counted over every row of each root a rolling step reads, whatever the
        filters keep, so such a reach selects none; a population taken from the tree binds the
        filters' values, so it counts the rows a selection keeps. With
        `sum_selected_codes` off no root selects."""
        if not self.sum_selected_codes:
            return list(self.roots)
        planned: list[PlannedRoot] = []
        for held in self.roots:
            reaches = [
                None if rolled and self.stated_population else selection
                for selection, rolled in self.selections.get(_root_key(held.root), [])
            ]
            first = reaches[0] if reaches and held.path_words is not None else None
            if first and all(reach == first for reach in reaches):
                held = replace(
                    held, codes={axis: tuple(sorted(codes)) for axis, codes in first.items()}
                )
            planned.append(held)
        return planned


def _root_key(root: SpecRoot | DatasetRoot) -> str:
    """The key that tells request roots apart: their kind and JSON form."""
    return f"{type(root).__name__}:{root.model_dump_json()}"


def _member_root(member: _RefMember) -> DerivedRoot | DatasetRoot:
    if member.spec.spec_id.startswith("ops_"):
        return DerivedRoot(spec_id=member.spec.spec_id, content_version=member.content_version)
    rendering = member.artifact.rendering if member.artifact is not None else _RefRendering()
    return DatasetRoot(
        spec_id=member.spec.spec_id,
        content_version=member.content_version,
        rendering=RootRendering(
            without_party_totals=rendering.without_party_totals, groupby=rendering.groupby
        ),
    )


# The arguments that list columns of a verb's primary slot.
_COLUMN_LISTS = ("group_by", "entity_by", "rank_by", "partition_by", "numerator_by", "join_keys")


def _words(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {word for word in value if isinstance(word, str)}
    return set()


def _path_words(step: StepNode) -> dict[str, set[str]]:
    """The column words `step` names on each input, `data` and `other`, slot by slot as
    `_translated` names its columns: each of `_COLUMN_LISTS` and each predicate's column on the
    verb's primary slot, an entity binding's keys on its slot, a pairing's keys on one side
    and its values on the other, and a join's `join_keys` on its other side too when it states
    no `right_keys`."""
    data_slot, other_slot = _SLOTS[step.verb]
    paired = step.inputs.other is not None
    side_of = {data_slot: "data", other_slot: "other"} if paired else {}

    def side(slot: str | None) -> str:
        return side_of.get(slot or data_slot, "data")

    words: dict[str, set[str]] = {"data": set(), "other": set()}
    arguments = step.arguments
    for name in _COLUMN_LISTS:
        words[side(_PRIMARY_SLOT)] |= _words(arguments.get(name))
    for name, slot in (
        ("left_entity", _PRIMARY_SLOT),
        ("right_entity", "right_frame_ref"),
        ("numerator_entity", _PRIMARY_SLOT),
        ("denominator_entity", "denominator_frame_ref"),
    ):
        if isinstance(binding := arguments.get(name), dict):
            words[side(slot)] |= set(binding)
    for name, left in (
        ("on", data_slot),
        ("denominator_by", _PRIMARY_SLOT),
        ("right_keys", _PRIMARY_SLOT),
    ):
        pairs = arguments.get(name)
        if isinstance(pairs, list):
            words[side(left)] |= _words(pairs)
            words[side(other_slot)] |= _words(pairs)
        elif isinstance(pairs, dict):
            words[side(left)] |= set(pairs)
            words[side(other_slot)] |= _words(list(pairs.values()))
    predicates = arguments.get("predicates")
    for predicate in predicates if isinstance(predicates, list) else ():
        if isinstance(predicate, dict):
            words[side(_PRIMARY_SLOT)] |= _words(predicate.get("column"))
    if step.verb is Verb.JOIN and not arguments.get("right_keys"):
        # With no `right_keys`, each `join_keys` column keys both sides under its name.
        words[side(other_slot)] |= _words(arguments.get("join_keys"))
    return words


# The columns a filter predicate on which keeps other rows of a frame's statistical variables than of their
# sum: the value, its status, its reporting organisation, and the facets a sum across statistical variables
# does not keep row by row.
_OBSERVATION_COLUMNS = frozenset(
    {VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN, *FACET_IDENTITY_COLUMNS}
)


def _reads_observations(step: StepNode) -> bool:
    """Whether `step`, a `filter`, has a predicate on one of `_OBSERVATION_COLUMNS`. A
    predicate on a role, a kept `stat_var_<axis>` column, `time_period` or `unit` keeps the
    same rows before a sum as after it."""
    predicates = step.arguments.get("predicates")
    return any(
        isinstance(predicate, dict) and predicate.get("column") in _OBSERVATION_COLUMNS
        for predicate in (predicates if isinstance(predicates, list) else ())
    )


# The verbs whose two sides have one grain, so the words of the steps over them name both.
_SYMMETRIC = frozenset({Verb.COMPARE, Verb.SUM_OF})


def _is_rolling_step(arguments: Mapping[str, Any], *, verb: Verb) -> bool:
    """Whether a `verb` step with `arguments`, as the caller sent them, states a period
    relative to the latest one: a window bound or predicate value that is a relative year
    (`_lift_rolling`), a `rolling` overlay, or a rolling predicate.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for an object in place of a period that is no
            relative year, and for a relative year where `verb` declares no period
            (`dfo_analysis_engine.calls.states_relative_year`).
    """
    if states_relative_year(arguments, verb=verb):
        return True
    if isinstance(arguments.get(_ROLLING), Mapping):
        return True
    predicates = arguments.get("predicates")
    return isinstance(predicates, list) and any(
        isinstance(predicate, Mapping)
        and rolling_ref(predicate.get(_ROLLING), at=f"predicates.{index}.rolling") is not None
        for index, predicate in enumerate(predicates)
    )


def _working_rolling(node: Mapping[str, Any]) -> bool:
    """Whether the derived working node `node`, an expanded op-spec or a request step, has a
    rolling period."""
    if "op_spec" in node:
        return isinstance(node["op_spec"]["parameters"].get(_ROLLING), Mapping)
    step: StepNode = node["step"]
    return _is_rolling_step(step.arguments, verb=step.verb)


def _holds_working_rolling(node: Mapping[str, Any]) -> bool:
    if "root" in node:
        return False
    return _working_rolling(node) or any(
        _holds_working_rolling(child) for child in node["inputs"].values()
    )


def _unanchored_working(node: Mapping[str, Any]) -> Mapping[str, Any]:
    """The working node `node` with no `anchor_roots` on it or below it."""
    if "root" in node:
        return node
    out = {key: value for key, value in node.items() if key != _ANCHOR_ROOTS}
    out["inputs"] = {slot: _unanchored_working(child) for slot, child in node["inputs"].items()}
    return out


def _anchors_read(node: Mapping[str, Any], *, top: bool, rolled: bool) -> Mapping[str, Any]:
    """The working tree `node` keeping the `anchor_roots` the anchor rule reads
    (`dfo_analysis_engine.rolling.anchor_roots_of`): a top node's roots, else along each
    rolling path the nearest node's below the top. Every other `anchor_roots` is removed."""
    if "root" in node:
        return node
    stated = node.get(_ANCHOR_ROOTS)
    if stated and (top or rolled or _holds_working_rolling(node)):
        return {
            **node,
            "inputs": {slot: _unanchored_working(child) for slot, child in node["inputs"].items()},
        }
    rolled = rolled or _working_rolling(node)
    out = {key: value for key, value in node.items() if key != _ANCHOR_ROOTS}
    out["inputs"] = {
        slot: _anchors_read(child, top=False, rolled=rolled)
        for slot, child in node["inputs"].items()
    }
    return out


def _read_anchors_only(
    working: dict[str, Any], roots: Sequence[PlannedRoot]
) -> tuple[dict[str, Any], list[PlannedRoot]]:
    """`working` keeping only the `anchor_roots` the anchor rule reads (`_anchors_read`), and
    the planned roots it still reaches, renumbered in their planned order, so a root only a
    dropped anchor named is never resolved and no run waits on its build."""
    kept = dict(_anchors_read(working, top=True, rolled=False))
    reached = sorted(set(_roots_under(kept)))
    if len(reached) == len(roots):
        return kept, list(roots)
    renumbered = {old: new for new, old in enumerate(reached)}

    def renumber(node: Mapping[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return {**node, "root": renumbered[node["root"]]}
        out = {**node, "inputs": {slot: renumber(child) for slot, child in node["inputs"].items()}}
        if _ANCHOR_ROOTS in node:
            out[_ANCHOR_ROOTS] = [renumber(anchor) for anchor in node[_ANCHOR_ROOTS]]
        return out

    return renumber(kept), [roots[index] for index in reached]


def _states_population(parameters: Mapping[str, Any]) -> bool:
    """Whether `parameters`' rolling overlay states the `population` its latest period is
    counted over, which the runner otherwise fills from the tree (`_fill_populations`)."""
    overlay = parameters.get(_ROLLING)
    return isinstance(overlay, Mapping) and "population" in overlay


def _kept_codes(step: StepNode, codes: CodeIndex | None, held: _Selection) -> _Selection:
    """`held`, the codes the filters above `step` keep, narrowed by `step`, a `filter` as the
    caller sent it: each `category_match` on a code system's column, `<axis>` or
    `stat_var_<axis>`, keeps the codes its values name (`_codes_named`), and the codes two
    predicates or filters keep on one axis intersect. `None` when `held` is, when a value
    names no code of its axis, so the filter still lists every value the column has
    (`unmatched_breakdown_values`), or when an axis does not keep any code."""
    predicates = step.arguments.get("predicates")
    if held is None or codes is None or not isinstance(predicates, list):
        return held
    kept = dict(held)
    for predicate in predicates:
        if not (
            isinstance(predicate, dict)
            and predicate.get("kind") == "category_match"
            and isinstance(values := predicate.get("values"), list)
            and (axis := _axis_of(predicate.get("column"), codes)) is not None
        ):
            continue
        named: set[str] = set()
        for value in values:
            rows = _codes_named(value, axis, codes) if isinstance(value, str) else ()
            if len(rows) != 1:
                return None
            named.add(rows[0].dcid)
        kept[axis] = kept[axis] & named if axis in kept else frozenset(named)
        if not kept[axis]:
            return None
    return kept


def _plan_node(
    node: Node,
    plan: _Plan,
    *,
    source: RootSource,
    verb: str,
    side: str,
    path_words: frozenset[str] = frozenset(),
    reduced: bool = False,
    value_filtered: bool = False,
    selection: _Selection = None,
    rolled: bool = False,
) -> Any:
    """`node` as the runner's working tree: a step as `{"step", "inputs"}`, a stored recipe's
    node as `{"op_spec", "inputs"}`, a root as `{"root": i}`. A ref or a derived root counts as
    the nodes it stands for.

    `path_words` are the words the steps above `node` name on its side. A step adds words
    through `_path_words`. Its `data` input inherits the words above it, and its `other` input
    inherits them under `compare` and `sum_of` only, whose sides have one grain. Under
    `share_of`, `quotient_of` and `join` the other side is keyed by its words.
    `reduced` is whether a step above `node` is a verb other than `filter`, which reads one
    `StatVar`. A root under `filter` steps alone selects rows and keeps every `StatVar`'s, so it is
    planned with no path words and read as stated. `value_filtered` is whether a `filter`
    between `node` and the nearest step above it that is no `filter` has a predicate that
    does not commute with a sum (`_reads_observations`): a threshold on `value` keeps other
    rows of the statistical variables than of their sum, so a root under one is read as stated too, as a
    saved filter's root is. `selection` is the codes the `filter` steps between `node` and
    the nearest step above it that is no `filter` keep (`_kept_codes`): a step that is no
    `filter` starts it afresh for its inputs, so a filter above a step that reduces or
    reshapes the rows selects nothing below it. `rolled` is whether a rolling step is above
    `node` (`_is_rolling_step`), whose latest period may read every row of the roots under it
    (`_Plan.planned`)."""
    match node:
        case StepNode():
            plan.count()
            sent = node
            plan.stated_population |= _states_population(sent.arguments)
            # Every step is checked, so a relative year its verb declares no period for refuses
            # before any frame is read.
            rolled = _is_rolling_step(sent.arguments, verb=sent.verb) or rolled
            node = resolved_breakdown_values(node, source.code_index)
            words = _path_words(node)
            below = reduced or node.verb is not Verb.FILTER
            filtered = (
                value_filtered or _reads_observations(node) if node.verb is Verb.FILTER else False
            )
            kept = (
                _kept_codes(sent, source.code_index, selection) if node.verb is Verb.FILTER else {}
            )
            inputs = {
                "data": _plan_node(
                    node.inputs.data,
                    plan,
                    source=source,
                    verb=node.verb,
                    side="data",
                    path_words=path_words | words["data"],
                    reduced=below,
                    value_filtered=filtered,
                    selection=kept,
                    rolled=rolled,
                )
            }
            if node.inputs.other is not None:
                inherited = path_words if node.verb in _SYMMETRIC else frozenset()
                inputs["other"] = _plan_node(
                    node.inputs.other,
                    plan,
                    source=source,
                    verb=node.verb,
                    side="other",
                    path_words=inherited | words["other"],
                    reduced=below,
                    value_filtered=filtered,
                    selection=kept,
                    rolled=rolled,
                )
            return {"step": node, "inputs": inputs}
        case RefRoot():
            members = node.ref.members
            if len(members) > 1:
                raise SeveralMembers(
                    verb=str(verb), side=side, spec_ids=[m.spec.spec_id for m in members]
                )
            return _plan_node(
                _member_root(members[0]),
                plan,
                source=source,
                verb=verb,
                side=side,
                path_words=path_words,
                reduced=reduced,
                value_filtered=value_filtered,
                selection=selection,
                rolled=rolled,
            )
        case DerivedRoot():
            stored = source.recipe(spec_id=node.spec_id, content_version=node.content_version)
            if stored is None:
                raise RootRecipeMissing(
                    spec_id=node.spec_id,
                    content_version=node.content_version,
                    reason="no recipe is stored for it",
                )
            roots = _recipe_roots(
                node,
                stored,
                stores_answer=plan.stores_answer,
                refuse_unmigrated=plan.refuse_unmigrated_recipes,
                pinned=plan.pinned_records,
            )
            # `_recipe_roots` read every root record as naming a dataset pair.
            for record in stored["roots"]:
                if record.get(RENDERING_SHARED) is True:
                    dataset = record["dataset"]
                    plan.shared[(dataset["spec_id"], dataset["content_version"])] = None
            return _expand(stored["tree"], roots, plan)
        case SpecRoot() | DatasetRoot():
            summed = reduced and not value_filtered
            return plan.root(
                node,
                path_words=path_words if summed else None,
                selection=selection,
                rolled=rolled,
            )


def _expand(tree: Mapping[str, Any], roots: Sequence[DatasetRoot], plan: _Plan) -> dict[str, Any]:
    """A stored recipe's `tree` as working nodes over `roots`, the dataset root each of its
    root records names (`_recipe_roots`). Under `plan.rolling_tree` each rolling overlay
    follows the larger tree (`_follow_tree`) and the stored `anchor_roots` are dropped, so the
    period is taken over that tree. Filter values stay as stored, and are matched to the frames
    read once they are read (`_Engine.matched`)."""
    if "root" in tree:
        return plan.root(roots[tree["root"]])
    plan.count()
    op_spec = tree["op_spec"]
    parameters = copy.deepcopy(op_spec["parameters"])
    if plan.rolling_tree:
        _follow_tree(parameters)
    plan.stated_population |= _states_population(parameters)
    expanded: dict[str, Any] = {
        "op_spec": {"verb": op_spec["verb"], "parameters": parameters},
        "inputs": {slot: _expand(child, roots, plan) for slot, child in tree["inputs"].items()},
    }
    if (anchors := tree.get(_ANCHOR_ROOTS)) and not plan.rolling_tree:
        expanded[_ANCHOR_ROOTS] = [_expand(root, roots, plan) for root in anchors]
    return expanded


# --- Caller vocabulary to op-specs ---------------------------------------------------------------


def role_columns(frame: Frame) -> tuple[str, ...]:
    """The role columns of `frame`, between `stat_var` and `time_period`."""
    return frame.columns[1 : frame.columns.index(TIME_PERIOD_COLUMN)]


def column_for(word: str, columns: Sequence[str], *, parameter: str) -> str:
    """The column of `columns` that `word` names: itself when a column is so named, else
    `stat_var_<word>` when a groupby kept the summable axis `word` as that column, else
    `observationAbout` for `place`, else the one column on the flow axis `origin` or
    `destination` names. Any other word passes through for the engine to judge.

    Raises:
        AnalysisRefused: `role_ambiguous`, when several columns sit on the axis.
    """
    if word in columns:
        return word
    if (kept := f"{STAT_VAR_PREFIX}{word}") in columns:
        return kept
    if word == PLACE_ROLE_WORD:
        return PLACE_COLUMN
    on_axis = [column for column in columns if role_key_axis(column) == word]
    if len(on_axis) > 1:
        raise AnalysisRefused(
            EngineRefusal.role_ambiguous(
                parameter=parameter, columns=[word], available=list(columns)
            )
        )
    return on_axis[0] if on_axis else word


def _axis_of(word: object, codes: CodeIndex) -> str | None:
    """The code system the column word `word` names, as the axis or as its `stat_var_<axis>`
    column, else `None`."""
    if not isinstance(word, str):
        return None
    axis = word.removeprefix(STAT_VAR_PREFIX)
    return axis if axis in codes.declarations else None


def _codes_named(value: str, axis: str, codes: CodeIndex) -> tuple[CodeRow, ...]:
    """The codes of `axis` that `value` names: the code whose dcid it is, else the code whose
    publisher code it is, else the codes whose label it is under `fold_text`, else those
    whose synonym it is (`CodeIndex.codes_by_text`)."""
    if (row := codes.code_by_dcid(value)) is not None and row.code_system == axis:
        return (row,)
    if (row := codes.code_by_code(axis, value)) is not None:
        return (row,)
    hits = [row for row in codes.codes_by_text(value) if row.code_system == axis]
    folded = fold_text(value)
    return tuple([row for row in hits if fold_text(row.label) == folded] or hits)


def _label_names_one_code(row: CodeRow, codes: CodeIndex) -> bool:
    """Whether no other code of `row`'s axis has `row`'s label, so a frame with label cells used this label for `row` alone."""
    folded = fold_text(row.label)
    return [
        hit.dcid
        for hit in codes.codes_by_text(row.label)
        if hit.code_system == row.code_system and fold_text(hit.label) == folded
    ] == [row.dcid]


def _engine_values(values: list[Any], *, column: str, axis: str, codes: CodeIndex) -> list[Any]:
    """`values` of a `category_match` on the breakdown column `column` as the engine matches
    them: a value naming one code of `axis` as the code's dcid, followed by its label when that
    label names no other code of the axis, and any other value as given.

    Raises:
        AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
    """
    sent: list[Any] = []
    for value in values:
        named = _codes_named(value, axis, codes) if isinstance(value, str) else ()
        if len(named) > 1:
            raise AnalysisRefused(
                EngineRefusal.breakdown_label_ambiguous(
                    column=column,
                    value=value,
                    candidates=[{"dcid": row.dcid, "label": row.label} for row in named],
                )
            )
        if not named:
            spelled = [value]
        elif _label_names_one_code(row := named[0], codes):
            spelled = [row.dcid, row.label]
        else:
            spelled = [row.dcid]
        sent.extend(one for one in spelled if one not in sent)
    return sent


def resolved_breakdown_values(step: StepNode, codes: CodeIndex | None) -> StepNode:
    """`step` with each `category_match` value on a breakdown column, `<axis>` or
    `stat_var_<axis>` for a code system of `codes`, as the engine matches it
    (`_engine_values`): a code dcid, a publisher code and a label naming one code of the axis
    all become that code's dcid and, while its label names no other code, that label, so a
    frame with dcid cells and one with label cells both match. A value naming
    no code of the axis stays as given, and does not keep any row the column does not have. The planner
    resolves values before the request key is taken, so each spelling of one code keys one
    stored answer, and the engine's filter stays exact.

    Raises:
        AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
    """
    predicates = step.arguments.get("predicates")
    if codes is None or not isinstance(predicates, list):
        return step
    resolved: list[JsonValue] = []
    for predicate in predicates:
        if (
            isinstance(predicate, dict)
            and predicate.get("kind") == "category_match"
            and isinstance(values := predicate.get("values"), list)
            and (axis := _axis_of(column := predicate.get("column"), codes)) is not None
        ):
            assert isinstance(column, str)
            predicate = {
                **predicate,
                "values": _engine_values(values, column=column, axis=axis, codes=codes),
            }
        resolved.append(predicate)
    return step.model_copy(update={"arguments": {**step.arguments, "predicates": resolved}})


@dataclass(frozen=True, kw_only=True)
class _Sides:
    """The role columns each frame slot of one step reads."""

    by_slot: Mapping[str, Sequence[str]]

    def name(self, slot: str, word: object, *, parameter: str) -> object:
        if not isinstance(word, str):
            return word
        return column_for(
            word, self.by_slot.get(slot, self.by_slot[_PRIMARY_SLOT]), parameter=parameter
        )

    def names(self, slot: str, words: object, *, parameter: str) -> object:
        if isinstance(words, list):
            return [self.name(slot, word, parameter=parameter) for word in words]
        return self.name(slot, words, parameter=parameter)

    def keys(self, slot: str, binding: object, *, parameter: str) -> object:
        if not isinstance(binding, Mapping):
            return binding
        return {self.name(slot, key, parameter=parameter): value for key, value in binding.items()}

    def pairing(self, left: str, right: str, pairs: object, *, parameter: str) -> object:
        if isinstance(pairs, list):
            pairs = {word: word for word in pairs if isinstance(word, str)}
        if not isinstance(pairs, Mapping):
            return pairs
        return {
            self.name(left, key, parameter=parameter): self.name(right, value, parameter=parameter)
            for key, value in pairs.items()
        }


def _translated(verb: Verb, arguments: Mapping[str, Any], sides: _Sides) -> dict[str, Any]:
    """`arguments` with every column named in the caller's vocabulary named by its column."""
    data_slot, other_slot = _SLOTS[verb]
    other = other_slot or data_slot
    out = copy.deepcopy(dict(arguments))
    for name in _COLUMN_LISTS:
        if name in out:
            out[name] = sides.names(_PRIMARY_SLOT, out[name], parameter=name)
    for name, slot in (
        ("left_entity", _PRIMARY_SLOT),
        ("right_entity", "right_frame_ref"),
        ("numerator_entity", _PRIMARY_SLOT),
        ("denominator_entity", "denominator_frame_ref"),
    ):
        if name in out:
            out[name] = sides.keys(slot, out[name], parameter=name)
    if "on" in out:
        out["on"] = sides.pairing(data_slot, other, out["on"], parameter="on")
        if verb in (Verb.SHARE_OF, Verb.QUOTIENT_OF, Verb.JOIN):
            _keyed(verb, out)
    for name in ("denominator_by", "right_keys"):
        if name in out:
            out[name] = sides.pairing(_PRIMARY_SLOT, other, out[name], parameter=name)
    for predicate in out.get("predicates") or ():
        if isinstance(predicate, dict) and "column" in predicate:
            predicate["column"] = sides.name(
                _PRIMARY_SLOT, predicate["column"], parameter="predicates"
            )
    return out


def _keyed(verb: Verb, arguments: dict[str, Any]) -> None:
    """`on` as the keys of a keyed verb: `numerator_by` and `denominator_by` for `share_of` and
    `quotient_of`, `join_keys` and, where a pair names two columns, `right_keys` for `join`."""
    on = arguments.pop("on")
    if not isinstance(on, Mapping):
        raise AnalysisRefused(EngineRefusal.op_spec_invalid(detail="on: a mapping or a list"))
    if verb is Verb.JOIN:
        arguments["join_keys"] = sorted({*arguments.get("join_keys", ()), *on})
        if any(key != value for key, value in on.items()):
            arguments["right_keys"] = {**arguments.get("right_keys", {}), **on}
        return
    arguments["numerator_by"] = sorted({*arguments.get("numerator_by", ()), *on})
    arguments["denominator_by"] = {**arguments.get("denominator_by", {}), **on}


def _lift_rolling(parameters: dict[str, Any], *, verb: Verb) -> bool:
    """Move each relative year given in place of a period into the rolling overlay of the
    `verb` op-spec (`dfo_analysis_engine.calls.lift_relative_years`). Return whether one was.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for `predicates` stated as anything but a list of
            objects, null included, which the rolling walks read before the engine checks the
            op-spec, and for a relative year where `verb` declares no period or the op-spec's
            rules refuse it.
    """
    predicates = parameters.get("predicates", [])
    if not isinstance(predicates, list) or not all(isinstance(p, dict) for p in predicates):
        raise AnalysisRefused(
            EngineRefusal.op_spec_invalid(detail="predicates: must be a list of objects")
        )
    return lift_relative_years(parameters, verb=verb)


def _follow_tree(parameters: dict[str, Any]) -> None:
    """Leave each literal period the rolling overlay of a stored op-spec governs to fill, and
    drop its stated `population`, so both follow the tree the op-spec is expanded into. The
    mirror of `_lift_rolling` for an op-spec already lifted."""
    for holder, key, _ in list(rolling_places(parameters)):
        holder[key] = None
    if isinstance(overlay := parameters.get(_ROLLING), dict):
        overlay.pop("population", None)


@dataclass(kw_only=True)
class _Engine:
    """The working tree turned to the engine's tree over the read root frames. `codes` is the
    code index a stored op-spec's filter values resolve through (`matched`)."""

    frames: Sequence[Frame]
    resolved: Sequence[ResolvedRoot]
    codes: CodeIndex | None = None
    lifted: bool = False

    def columns(self, node: Mapping[str, Any]) -> Sequence[str]:
        """The role columns of the root `node`'s `data` chain reaches."""
        while "root" not in node:
            inputs = node["inputs"]
            if "step" in node:
                node = inputs["data"]
            elif node["op_spec"]["verb"] == Verb.COMPARE and "right_frame_ref" in inputs:
                node = inputs["right_frame_ref"]
            else:
                node = inputs[_PRIMARY_SLOT]
        return role_columns(self.frames[node["root"]])

    def matched(self, node: Mapping[str, Any]) -> Mapping[str, Any]:
        """The op-spec of the stored recipe node `node`, each `category_match` predicate on a
        breakdown column of `codes` resolved as a request's is (`_engine_values`) when a value
        it specifies is missing from the column in the root frames under `node` while a code it
        names is present there, as a stored label is against a frame whose cells have dcids. Any
        other predicate stays as stored, so a recipe whose values match its frames keeps its
        ids.

        Raises:
            AnalysisRefused: `breakdown_label_ambiguous`, for a label naming several codes.
        """
        op_spec = node["op_spec"]
        predicates = op_spec["parameters"].get("predicates")
        codes = self.codes
        if codes is None or not isinstance(predicates, list):
            return op_spec
        resolved: list[Any] = []
        for predicate in predicates:
            if (
                isinstance(predicate, dict)
                and predicate.get("kind") == "category_match"
                and isinstance(values := predicate.get("values"), list)
                and (axis := _axis_of(column := predicate.get("column"), codes)) is not None
            ):
                assert isinstance(column, str)
                held = self.held(node, column)
                if any(
                    row.dcid in held
                    for value in values
                    if isinstance(value, str) and value not in held
                    for row in _codes_named(value, axis, codes)
                ):
                    predicate = {
                        **predicate,
                        "values": _engine_values(values, column=column, axis=axis, codes=codes),
                    }
            resolved.append(predicate)
        if resolved == predicates:
            return op_spec
        return {**op_spec, "parameters": {**op_spec["parameters"], "predicates": resolved}}

    def held(self, node: Mapping[str, Any], column: str) -> set[object]:
        """The values of `column` in the root frames under `node` that have it."""
        held: set[object] = set()
        for index in _roots_under(node):
            frame = self.frames[index]
            if column in frame.columns:
                held.update(frame.table.column(column).unique().to_pylist())
        return held

    def tree(self, node: Mapping[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return {"root": node["root"]}
        anchors = {_ANCHOR_ROOTS: node[_ANCHOR_ROOTS]} if _ANCHOR_ROOTS in node else {}
        if "op_spec" in node:
            # A stored op-spec has every literal filled, so a null one is a period
            # `_follow_tree` left to fill.
            self.lifted |= any(
                literal is None for literal, _ in rolling_literals(node["op_spec"]["parameters"])
            )
            return {
                "op_spec": self.matched(node),
                "inputs": {slot: self.tree(child) for slot, child in node["inputs"].items()},
                **anchors,
            }
        step: StepNode = node["step"]
        data_slot, other_slot = _SLOTS[step.verb]
        inputs = node["inputs"]
        if "other" in inputs and other_slot is None:
            raise AnalysisRefused(
                EngineRefusal.op_spec_invalid(detail=f"{step.verb} takes no other input")
            )
        slots = {data_slot if "other" in inputs else _PRIMARY_SLOT: inputs["data"]}
        if "other" in inputs:
            assert other_slot is not None
            slots[other_slot] = inputs["other"]
        sides = _Sides(by_slot={slot: self.columns(child) for slot, child in slots.items()})
        parameters = _translated(step.verb, step.arguments, sides)
        for slot in ("frame_ref", "right_frame_ref", "denominator_frame_ref"):
            parameters.pop(slot, None)
        self.lifted |= _lift_rolling(parameters, verb=step.verb)
        return {
            "op_spec": {"verb": str(step.verb), "parameters": parameters},
            "inputs": {slot: self.tree(child) for slot, child in slots.items()},
            **anchors,
        }


def _roots_under(node: Mapping[str, Any]) -> Iterator[int]:
    """The root indices of the working tree `node`, its anchor roots included."""
    if "root" in node:
        yield node["root"]
        return
    for child in (*node["inputs"].values(), *node.get(_ANCHOR_ROOTS, ())):
        yield from _roots_under(child)


def _renumbered(tree: dict[str, Any], count: int) -> tuple[dict[str, Any], list[int]]:
    """`tree` with its roots numbered in the order a depth-first walk first reaches them,
    slots in `recipe.input_slots` order and then a node's anchor roots, and the old index of
    each new one."""
    order: list[int] = []

    def walk(node: dict[str, Any]) -> dict[str, Any]:
        if "root" in node:
            if node["root"] not in order:
                order.append(node["root"])
            return {"root": order.index(node["root"])}
        inputs = node["inputs"]
        ordered = [_PRIMARY_SLOT, *sorted(slot for slot in inputs if slot != _PRIMARY_SLOT)]
        walked = {slot: walk(inputs[slot]) for slot in ordered if slot in inputs}
        renumbered = {"op_spec": node["op_spec"], "inputs": walked}
        if _ANCHOR_ROOTS in node:
            renumbered[_ANCHOR_ROOTS] = [walk(root) for root in node[_ANCHOR_ROOTS]]
        return renumbered

    renumbered = walk(tree)
    assert len(order) <= count
    return renumbered, order


def _fill_populations(
    tree: dict[str, Any], records: Sequence[Mapping[str, Any]], frames: Sequence[Frame]
) -> None:
    """Set the populations of every rolling overlay that states none, from the tree."""
    missing = [
        node["op_spec"]["parameters"][_ROLLING]
        for node in derived_nodes(tree)
        if isinstance(node["op_spec"]["parameters"].get(_ROLLING), dict)
        and "population" not in node["op_spec"]["parameters"][_ROLLING]
    ]
    if not missing:
        return
    try:
        populations = anchor_populations(
            tree, records, root_columns=[frame.columns for frame in frames]
        )
    except (
        PopulationEmptyError,
        PopulationLevelColumnMissingError,
        PairingKeysUnstatedError,
    ) as exc:
        raise AnalysisRefused(
            EngineRefusal.op_spec_invalid(detail=f"rolling.population: {exc}")
        ) from exc
    for overlay in missing:
        overlay["population"] = populations


_POPULATIONS: TypeAdapter[Populations] = TypeAdapter(Populations)


def _fill_literals(tree: Mapping[str, Any], period: str) -> None:
    """Set each period left to fill to the latest `period` at its rolling reference's offset
    (`dfo_analysis_engine.calls.rolling_ref`). A null period no rolling reference states is
    left for the engine to refuse.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for an overlay entry that is no rolling reference
            and for an offset that moves `period` off the calendar.
    """

    def shifted(reference: RollingRef) -> str:
        offset = reference.offset
        try:
            return shift_period(period, offset)
        except (RollingError, FrameError) as exc:
            raise AnalysisRefused(
                EngineRefusal.op_spec_invalid(
                    detail=f"offset {offset} from {period} leaves the calendar"
                )
            ) from exc

    for node in derived_nodes(tree):
        parameters = node["op_spec"]["parameters"]
        overlay = parameters.get(_ROLLING)
        for bound in WINDOW_BOUNDS:
            if (
                parameters.get(bound, "") is None
                and isinstance(overlay, Mapping)
                and (reference := rolling_ref(overlay.get(bound), at=f"rolling.{bound}"))
                is not None
            ):
                parameters[bound] = shifted(reference)
        for index, predicate in enumerate(parameters.get("predicates") or ()):
            at = f"predicates.{index}.rolling"
            if (
                isinstance(predicate, Mapping)
                and predicate.get("value", "") is None
                and (reference := rolling_ref(predicate.get(_ROLLING), at=at)) is not None
            ):
                predicate["value"] = shifted(reference)


def resolved_periods(
    tree: Mapping[str, Any], *, period: str | None, rule: str | None
) -> tuple[dict[str, Any], ...]:
    """Each period the computed recipe `tree` states relative to the latest `period`, once, by
    offset, under the anchor `rule`; none when the recipe has no rolling anchor (`rule`
    `None`). A literal the tree leaves out for `latest` to fill
    (`dfo_analysis_engine.op_spec.latest_fills`) is the latest `period` at its offset."""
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


def _recipe_body(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> Mapping[str, Any]:
    """The `tree`, `roots` and `execution_identity` of the recipe of `evaluation` over
    `roots`, in the canonical form every stored recipe takes (`recipe_store.canonical_recipe`):
    the evaluated tree already is, its anchors placed (`_evaluated_tree`) and its roots
    numbered (`_renumbered`) by the same rule."""
    return canonical_recipe(
        {
            "tree": evaluation.tree,
            "roots": [dict(root.record) for root in roots],
            "execution_identity": evaluation.execution_identity.canonical_string(),
        }
    )


def _recipe_hashes(
    evaluation: Evaluation | EvaluationFacts, roots: Sequence[ResolvedRoot]
) -> dict[str, str]:
    """The `normal_form_hash` and `replay_key` of the recipe of `evaluation` over `roots`
    (`recipe_store.recipe_hashes`)."""
    normal_hash, key = recipe_hashes(_recipe_body(evaluation, roots))
    return {"normal_form_hash": normal_hash, "replay_key": key}


# The call's word for each engine side a two-input verb names, where its summary states no
# `sides`: `join` and the keyed verbs read `data` on the left or the numerator.
_CALLER_SIDES: Mapping[str, Literal["data", "other"]] = {
    "left": "data",
    "right": "other",
    "numerator": "data",
    "denominator": "other",
}


def _caller_side(
    engine_side: str | None, sides: Mapping[str, str] | None
) -> Literal["data", "other"]:
    """The step input, `data` or `other`, that `engine_side` names. A single-input verb's
    rows come from `data`. `compare` and `sum_of` state which side each input fills."""
    if engine_side is None:
        return "data"
    if sides is not None:
        return "data" if sides.get("data") == engine_side else "other"
    return _CALLER_SIDES[engine_side]


def _compact_bytes(value: object) -> int:
    """The UTF-8 bytes of `value`'s compact JSON, as `Recipe` measures a recipe."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def left_out_of(evaluation: Evaluation, *, max_bytes: int | None = None) -> RecipeLeftOut:
    """Every observation group a step of the evaluated tree dropped for a data gap, step by step in
    `derived_nodes` order, each naming its step, the step input it came from and why, at
    most `MAX_RECIPE_LEFT_OUT_SERIES` of them, and with `max_bytes` set only those whose
    compact JSON list fits in it."""
    series = [
        RecipeDroppedSeries(
            coordinates=dict(dropped.coordinates),
            step=RecipeStepRef(verb=step.verb, node=step.node),
            side=_caller_side(dropped.side, step.sides),
            reason=dropped.reason,
            rows=dropped.rows,
        )
        for step in evaluation.steps
        for dropped in step.dropped
    ]
    kept = series[:MAX_RECIPE_LEFT_OUT_SERIES]
    if max_bytes is not None:
        room = max_bytes
        for count, one in enumerate(kept):
            # Each observation group after the first adds its separating comma.
            room -= _compact_bytes(one.model_dump(mode="json")) + (1 if count else 0)
            if room < 0:
                kept = kept[:count]
                break
    return RecipeLeftOut(series=kept, complete=len(kept) == len(series))


def _recipe(evaluation: Evaluation, roots: Sequence[ResolvedRoot]) -> Recipe:
    """The recipe of `evaluation`, its left-out list cut to the room `MAX_RECIPE_BYTES` leaves
    beside the rest of the recipe.

    Raises:
        AnalysisTooLarge: The recipe exceeds `MAX_RECIPE_BYTES` even before listing the observation groups.
    """
    body = _recipe_body(evaluation, roots)
    normal_hash, key = recipe_hashes(body)
    fields: dict[str, Any] = {
        "schema_version": RECIPE_SCHEMA_VERSION,
        "normal_form_hash": normal_hash,
        "replay_key": key,
        "execution_identity": body["execution_identity"],
        "tree": body["tree"],
        "roots": list(body["roots"]),
        "anchor": None
        if evaluation.resolved_periods is None
        else RecipeAnchor.model_validate(evaluation.resolved_periods.as_json()),
    }
    # `complete: false` is the longer flag, so the bare size is never under the stored one.
    bare = Recipe.model_construct(**fields, left_out=RecipeLeftOut(series=[], complete=False))
    size = _compact_bytes(bare.stored_body())
    if size > MAX_RECIPE_BYTES:
        raise AnalysisTooLarge(
            ceiling_kind="analysis_recipe_bytes", count=size, cap=MAX_RECIPE_BYTES
        )
    return Recipe(**fields, left_out=left_out_of(evaluation, max_bytes=MAX_RECIPE_BYTES - size))


_STEPS: TypeAdapter[list[Step]] = TypeAdapter(list[Step])


def described_steps(evaluation: Evaluation, roots: Sequence[ResolvedRoot]) -> list[Step] | None:
    """The step list of `evaluation`'s frame, as `common.steps.assemble_steps` in dfo-ai joins
    the steps of a frame the MCP published: each root as a `retrieve` step whose input is its
    dataset pair and whose `options` are its mint options, and each derived node as its call's
    step (`EvaluatedStep.step`), each once, after the steps of the frames it reads, in the
    order a depth-first walk of the inputs first finishes them. Steps are numbered `s1`,
    `s2`, ..., and each input names the step of the frame in that role. A list over the kit's
    byte bound (`MAX_STEPS_BYTES`) sheds coverage members until it fits
    (`dfo_analysis_engine.call_steps.shed_coverage`). A step states `reporters_summed` where a
    value of it adds the rows of two or more reporting organisations of an overlapping-accounts
    dataset: a call's step whose `EvaluatedStep.reporters_summed` is 2 or more, and a root's
    `retrieve` step whose version's sum warns so (`ResolvedRoot.reporters_summed`), the
    facts `analysis_warnings` reads. No step states `reporters_combined`: a read states it on
    the top step from the frame's serving run row (`description_record.served_record`). A
    list over `MAX_STEPS`, or still over
    the kit's bounds with no coverage left, or with a step the engine could not build
    (`EvaluatedStep.step` `None`), is logged and gives `None`, which publishes the frame without
    steps."""
    ref = evaluation.ref
    if any(call.step is None for call in evaluation.steps):
        logger.warning(
            "A step of %s %s could not be built; publishing it without steps",
            ref.spec_id,
            ref.content_version,
        )
        return None
    calls = iter(evaluation.steps)
    ids: dict[tuple[str, str], str] = {}
    steps: list[dict[str, Any]] = []

    def emit(pair: Mapping[str, str], step: dict[str, Any]) -> str:
        key = (pair["spec_id"], pair["content_version"])
        if key not in ids:
            ids[key] = step["id"] = f"s{len(steps) + 1}"
            steps.append(step)
        return ids[key]

    def walk(node: Mapping[str, Any]) -> str:
        if "root" in node:
            root = roots[node["root"]]
            retrieve: dict[str, Any] = {
                "op": "retrieve",
                "input": {
                    "id": root.dataset.spec_id,
                    "content_version": root.dataset.content_version,
                },
                "options": dict(root.record.get("options") or {}),
            }
            if root.summed_count:
                retrieve["summed"] = {
                    "count": root.summed_count,
                    "variables": [{"ref": ref} for ref in root.stat_vars_summed[:MAX_SUMMED_NAMED]],
                }
            if root.reporters_summed:
                retrieve["reporters_summed"] = True
            return emit(node["frame"], retrieve)
        call = next(calls)
        # Every step was built: a `None` step returned above.
        assert call.step is not None
        step = call.step.model_dump(mode="json")
        if call.reporters_summed >= 2:
            step["reporters_summed"] = True
        read = {slot: walk(child) for slot, child in node["inputs"].items()}
        by_pair = {
            (child["frame"]["spec_id"], child["frame"]["content_version"]): read[slot]
            for slot, child in node["inputs"].items()
        }

        def named(ref: Mapping[str, str]) -> str:
            return by_pair[ref["id"], ref["content_version"]]

        if "input" in step:
            step["input"] = named(step["input"])
        else:
            step["inputs"] = {role: named(ref) for role, ref in step["inputs"].items()}
        return emit(node["frame"], step)

    walk(evaluation.tree)
    try:
        if len(steps) > MAX_STEPS:
            raise ValueError(f"{len(steps)} steps, over MAX_STEPS={MAX_STEPS}")
        size = steps_bytes(steps)
        if size > MAX_STEPS_BYTES:
            steps, shed = shed_coverage(steps, size=size, max_bytes=MAX_STEPS_BYTES)
            logger.info(
                "The steps of %s %s over the %d-byte bound shed %d coverage member(s)",
                ref.spec_id,
                ref.content_version,
                MAX_STEPS_BYTES,
                shed,
            )
        check_steps(steps)
    except (StepsError, ValueError):
        logger.warning(
            "The steps of %s %s pass the kit's bounds; publishing it without steps",
            ref.spec_id,
            ref.content_version,
            exc_info=True,
        )
        return None
    return _STEPS.validate_python(steps)


@dataclass(frozen=True)
class _HeldFile:
    """A recorded pair's servable frame file's digest, the frame hash its version records
    (`StoredVersion.frame_sha256`), and the file's location."""

    artifact_digest: str
    recorded_frame_sha256: str | None
    location: StoredArtifactLocation

    @property
    def recorded_content_version(self) -> str | None:
        """The frame-grammar `cv_` its recorded frame hash names, `None` with no hash."""
        recorded = self.recorded_frame_sha256
        return None if recorded is None else mint_content_version(frame_sha256=recorded)


def _held_file(stores: AnalysisStores, ref: FrameRef) -> _HeldFile | None:
    """The servable frame file (`render.frame_file_location`) of the recorded pair `ref`, or
    `None`. Servability is the derived read's (`read_servable_version`).

    Raises:
        SnapshotRevoked: The pair is taken down.
    """
    try:
        stored = read_servable_version(
            stores.snapshot_reader,
            subject_id=ref.spec_id,
            content_version=ref.content_version,
            now=stores.now(),
        )
    except SnapshotNotFound:
        return None
    location = frame_file_location(stored.servable, site=stores.site)
    if location is None:
        return None
    return _HeldFile(
        artifact_digest=location.artifact_digest,
        recorded_frame_sha256=stored.version.frame_sha256,
        location=location,
    )


@dataclass(frozen=True, kw_only=True)
class _StoredRead:
    """One read of a pair's stored frame to compare it, planned from records with nothing:
    the pair's links, the frame hash its record has, the minted variables its output digest
    is taken over (`None` takes none), the `cv_` the caller matches first, the process's
    frame1 decode bound, and the read's price, on the links before any is read
    (`pricing.stored_frame_compare`) at the most rows a published frame has, since a computed
    pair records none."""

    links: Sequence[StoredArtifactLocation]
    recorded: str | None
    names: Mapping[str, str] | None
    same_as: str | None
    frame1_max_bytes: int
    price: Price


def _stored_read(
    stores: AnalysisStores,
    links: Sequence[StoredArtifactLocation],
    *,
    recorded: str | None,
    names: Mapping[str, str] | None,
    same_as: str | None,
) -> _StoredRead:
    """The read of the stored frame `links` have, priced before any is read. A frame1 copy past
    the process's decode bound is passed over unread and priced at nothing.

    Raises:
        CapacityOverCeiling: `bytes`, the read's price passes the caller's class cap.
    """
    frame1_max_bytes = Frame1DecodeSettings.from_env().frame1_decode_max_bytes
    return _StoredRead(
        links=links,
        recorded=recorded,
        names=names,
        same_as=same_as,
        frame1_max_bytes=frame1_max_bytes,
        price=pricing.stored_frame_compare(
            comparable_frame_copies(links, frame1_max_bytes=frame1_max_bytes),
            rows=PUBLISH_MAX_ROWS,
            ledger=stores.ledger,
        ),
    )


def _read_stored(stores: AnalysisStores, read: _StoredRead) -> tuple[str | None, str | None]:
    """The frame hash of the stored frame `read` plans, its recorded one when it has one
    (`render.stored_frame_sha256`), and its output digest over `read.names`, from one read of
    the frame (`render.linked_stored_frame`). The caller has a reservation of at least
    `read.price`, and nothing here reads a record. The digest is `None` when `read.names` is,
    when there is no hash, when the hash names `read.same_as`, or when the store has no
    copy of the frame. The frame is released before this returns.

    Raises:
        StoredFrameUnreadable: A copy of the stored frame does not decode and no other reads.
        Frame1PastDecodeBound: `bytes`, its only readable copy is a frame1 document past the
            decode bound.
    """
    links = read.links
    frame = linked_stored_frame(
        links,
        artifact_store=stores.artifact_store,
        now=stores.now(),
        frame1_max_bytes=read.frame1_max_bytes,
    )
    sha256 = (
        read.recorded
        if read.recorded is not None
        else stored_frame_sha256(lambda: frame, recorded=None, locations=links)
    )
    if (
        frame is None
        or read.names is None
        or sha256 is None
        or mint_content_version(frame_sha256=sha256) == read.same_as
    ):
        return sha256, None
    return sha256, output_digest(frame, read.names)


def _content_version_of(sha256: str | None) -> str | None:
    return None if sha256 is None else mint_content_version(frame_sha256=sha256)


def _stored_frame_read(
    stores: AnalysisStores, links: Sequence[StoredArtifactLocation], *, permit: Permit
) -> str | None:
    """The frame hash of the stored frame `links` have, read under `permit` of the read's
    price (`_stored_read`, `_read_stored`), as `doors.publish.record_published_frame` compares
    a pair recording none.

    Raises:
        As `_stored_read` and `_read_stored`, and `MintBackpressure` when the read's bytes are
        not free.
    """
    read = _stored_read(stores, links, recorded=None, names=None, same_as=None)
    with permit(read.price):
        return _read_stored(stores, read)[0]


type _Compared = tuple[str | None, str | None] | _StoredRead
"""A pair's frame `cv_` and output digest decided from records, or the read that decides them
(`_compared_from_records`)."""


def _compared_from_records(
    stores: AnalysisStores,
    ref: FrameRef,
    *,
    recorded: str | None,
    facts: ComputedFacts | None = None,
    same_as: str | None = None,
) -> _Compared:
    """The frame-grammar `cv_` of the frame the pair `ref` stores, by its frame hash as the
    publish door names it, `recorded` when its record has one, and, given the `facts` of a
    computation, its output digest, its minted variables named over the roots that
    computation read (`_stored_minted_names`), when records decide them, else the one read of
    its stored frame that does (`_StoredRead`). Reads records only.

    The `cv_` is `None` when the pair has no hash to name its frame by. The output digest is
    `None` when the `cv_` is, when it is `same_as`, a `cv_` the caller matches first, or when
    the minted variables cannot be named or no copy of the frame is stored. The frame is read
    only when one of the two needs it: the record has no frame hash, or the digest is taken.

    Raises:
        CapacityOverCeiling: As `_stored_read`.
    """
    recorded_cv = _content_version_of(recorded)
    if recorded_cv is not None and recorded_cv == same_as:
        return recorded_cv, None
    names = None if facts is None else _stored_minted_names(stores, ref, facts)
    if recorded_cv is not None and names is None:
        return recorded_cv, None
    links = stores.snapshot_reader.read_artifact_locations(ref.spec_id, ref.content_version)
    return _stored_read(stores, links, recorded=recorded, names=names, same_as=same_as)


def _decided(stores: AnalysisStores, compared: _Compared) -> tuple[str | None, str | None]:
    """The `cv_` and output digest `compared` gives, reading the stored frame it plans under
    the reservation the caller has."""
    if not isinstance(compared, _StoredRead):
        return compared
    sha256, digest = _read_stored(stores, compared)
    return _content_version_of(sha256), digest


def _stored_frame_facts(
    stores: AnalysisStores,
    ref: FrameRef,
    *,
    permit: Permit,
    recorded: str | None,
    facts: ComputedFacts | None = None,
    same_as: str | None = None,
) -> tuple[str | None, str | None]:
    """`_compared_from_records` decided, its read under `permit` of the read's price. The
    caller has nothing.

    Raises:
        As `_stored_read` and `_read_stored`, and `MintBackpressure` when the read's bytes are
        not free.
    """
    compared = _compared_from_records(stores, ref, recorded=recorded, facts=facts, same_as=same_as)
    if not isinstance(compared, _StoredRead):
        return compared
    with permit(compared.price):
        return _decided(stores, compared)


@dataclass(frozen=True)
class _StoredFrame:
    """The frame a run answers: its pair, its frame file's digest, its frame-grammar `cv_`,
    whether the run published it, and the `normal_form_hash` and `replay_key` the pair's stored
    recipe records (`_held_hashes`)."""

    ref: FrameRef
    artifact_digest: str
    frame_content_version: str
    created: bool
    recipe: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class _Evaluated:
    """What a run's reservation hands on once its frames are freed: the facts of its
    computation, its recipe, the step list its description record names (`described_steps`),
    and the canonical frame and frame file it stored at the evaluated pair, unrecorded
    (`doors.publish.StoredFrame`). It has no frame."""

    facts: ComputedFacts
    recipe: Recipe
    steps: list[Step] | None
    stored: StoredFrame
    run_warnings: RunWarnings | None = None


def _record_run(
    evaluated: _Evaluated, stores: AnalysisStores, *, permit: Permit, trace_id: str | None
) -> _StoredFrame:
    """Record the frame `evaluated` stored and its recipe, with nothing, and return the frame
    a ref names: the frame at the evaluated pair when its file is servable, else the servable
    frame a recipe of the same replay key is stored under (`_replayed`), else the evaluated
    frame recorded at the evaluated pair (`doors.publish.record_published_frame`). The
    inventory rows the run's stores owe are written first. A frame stored already gains the
    recipe, which the store keeps once. The run's warnings, when it raised any
    (`_Evaluated.run_warnings`), are stored beside the recipe under the pair and the run's
    overlap policy. A stored frame is reused only when its content matches
    the evaluated frame's: at the evaluated pair its frame `cv_`. Root frames whose cells a
    render format rewrites are named apart (`analysis_roots.frame_ref_for`), so a stored frame of
    another `cv_` at the run's pair is a fault, refused loudly. A comparison that reads a
    stored frame takes a separate reservation (`_stored_frame_facts`).

    A run answered from a pair whose frame file is not the one it stored leaves its stored
    objects unlinked, with inventory rows, as a failed record does, and logs one
    `datasets_analysis_frame_left_unlinked` line naming them (`_log_left_unlinked`).

    A write refused because another pair has the replay key (`ReplayKeyHeld`), as when
    `normalise-recipes` moved a row onto it after `_replayed` looked, looks for the replay once
    more: it answers that pair's frame when it serves one, and else writes at its pair
    once more, `_replayed` having given up the key.

    Raises:
        AnalysisStoreDiverges: The pair has a recipe or frame bytes that differ from these,
            or a servable frame whose `cv_` differs from the evaluated frame's.
        AnalysisRecipeInvalid: The recipe store refuses the recipe the run built, before
            anything is recorded.
        RunWarningsRefused: The run's warnings break the bounds of a warning row, checked
            before anything is stored.
        SnapshotRevoked: The pair answered is taken down.
        StoredFrameUnreadable: A pair recording no frame hash has a copy of its stored frame
            that does not decode, read to name it, and no other copy reads
            (`render.linked_stored_frame`).
        CapacityOverCeiling: `bytes`, a stored frame read passes the caller's class cap, or a
            pair read records no frame hash and its only copy is a frame1 document past the
            decode bound, so the stored frame cannot be named.
        MintBackpressure: A stored frame read's bytes are not free.
    """
    facts, recipe, stored = evaluated.facts, evaluated.recipe, evaluated.stored
    ref = facts.evaluation.ref
    frame_content_version = facts.frame_content_version
    if stored.inventory:
        with phase("record"):
            stores.version_writer.write_inventory(
                stored.inventory, subject_id=stored.spec_id, content_version=stored.content_version
            )
        stored = replace(stored, inventory=())
    with phase("compare_stored"):
        held = _held_file(stores, ref)
        if held is not None:
            stored_cv, _ = _stored_frame_facts(
                stores, ref, permit=permit, recorded=held.recorded_frame_sha256
            )
            if stored_cv != frame_content_version:
                logger.error(
                    "an analysis run computes another frame than the one stored under its pair "
                    "spec_id=%s content_version=%s stored_frame_content_version=%s "
                    "run_frame_content_version=%s",
                    ref.spec_id,
                    ref.content_version,
                    stored_cv,
                    frame_content_version,
                )
                raise AnalysisStoreDiverges(
                    spec_id=ref.spec_id, content_version=ref.content_version
                )
        answered = (
            (ref, held.artifact_digest, frame_content_version)
            if held is not None
            else _replayed(facts, recipe, stores, permit=permit)
        )

    def hashed(links: Sequence[StoredArtifactLocation]) -> str | None:
        return _stored_frame_read(stores, links, permit=permit)

    def recorded_at(answered: tuple[FrameRef, str, str] | None) -> _StoredFrame:
        if answered is not None:
            answered_ref, artifact_digest, answered_cv = answered
            with phase("recipe"):
                written = write_frame_recipe(
                    recipe_store=stores.recipe_store,
                    spec_id=answered_ref.spec_id,
                    content_version=answered_ref.content_version,
                    recipe=recipe,
                    run_warnings=evaluated.run_warnings,
                )
            if artifact_digest != stored.frame_file.artifact_digest:
                _log_left_unlinked(stored, answered=answered_ref, artifact_digest=artifact_digest)
            return _StoredFrame(
                ref=answered_ref,
                artifact_digest=artifact_digest,
                frame_content_version=answered_cv,
                created=False,
                recipe=_held_hashes(recipe, written),
            )
        published = record_published_frame(
            stored,
            input_content_versions=list(
                dict.fromkeys(root.dataset.content_version for root in facts.roots)
            ),
            snapshot_reader=stores.snapshot_reader,
            version_writer=stores.version_writer,
            stored_frame_hash=hashed,
            trace_id=trace_id,
            recipe=recipe,
            recipe_store=stores.recipe_store,
            run_warnings=evaluated.run_warnings,
            steps=evaluated.steps,
            enrichment=stores.enrichment,
        )
        return _StoredFrame(
            ref=ref,
            artifact_digest=published.artifact_digest,
            frame_content_version=frame_content_version,
            created=published.created,
            recipe=_held_hashes(recipe, published.recipe),
        )

    # The pair whose recipe the run writes: the answered pair, or the run's pair.
    target = ref if answered is None else answered[0]
    try:
        try:
            return recorded_at(answered)
        except ReplayKeyHeld:
            # `normalise-recipes` can move a row onto this replay key after `_replayed` looked,
            # so the run looks once more: it answers that row's frame where it serves one, and
            # else writes at its pair again, whose version the refused write recorded.
            with phase("compare_stored"):
                again = _replayed(facts, recipe, stores, permit=permit)
            target = ref if again is None else again[0]
            return recorded_at(again)
    except RecipeFormRefused as refused:
        logger.error(
            "the recipe store refuses the recipe an analysis run built "
            "spec_id=%s content_version=%s faults=%s",
            target.spec_id,
            target.content_version,
            ",".join(fault.value for fault in refused.faults),
        )
        raise AnalysisRecipeInvalid(
            spec_id=target.spec_id, content_version=target.content_version
        ) from refused
    except Refusal as refused:
        if refused.code != _CONFLICT:
            raise
        _log_divergence(
            refused, recipe, stores, spec_id=target.spec_id, content_version=target.content_version
        )
        raise AnalysisStoreDiverges(
            spec_id=target.spec_id, content_version=target.content_version
        ) from refused


def _refuse_pins_without_basis(tree: Mapping[str, Any]) -> None:
    """Refuse `tree` as `op_spec_invalid` when an op-spec pins a unit at constant prices that
    names no deflation basis (`recipe_store.pins_without_basis`), the pin the recipe store
    refuses as `FormFault.PIN_WITHOUT_BASIS`.

    The engine matches a pin to a frame's `unit` cells by equality, and every conversion since
    deflation bases were recorded writes the basis into its cells, so such a pin evaluates only
    over cells that name none either: roots converted before then, or a pin whose slice includes
    no row. A recipe naming a basis the cells lack would not recompute its frame, and one
    naming none is outside the canonical form, so the run stores neither and refuses.

    Raises:
        AnalysisRefused: `op_spec_invalid`, naming each such pin's parameter.
    """
    pins = pins_without_basis(tree)
    if not pins:
        return
    named = ", ".join(dict.fromkeys(pins))
    raise AnalysisRefused(
        EngineRefusal.op_spec_invalid(
            detail=(
                f"{named} pins a unit at constant prices with no deflation_basis, and a "
                "result is stored only for a pin naming whose prices deflate it (donor, "
                "recipient or national); pin a unit the input's unit_heterogeneous refusal "
                "lists, reading the roots at their current versions where their units name "
                "no basis"
            )
        )
    )


def _held_hashes(recipe: Recipe, written: RecipeWritten | None) -> dict[str, str]:
    """The `normal_form_hash` and `replay_key` the recipe stored at the answered pair includes:
    those its write returned, which are the stored row's where the store keeps a recipe that
    names the same computation under other hashes (`recipe_store.names_same_recipe`), so a
    ref names the hashes a replay finds. `recipe`'s for a publish that wrote none."""
    if written is None:
        return {"normal_form_hash": recipe.normal_form_hash, "replay_key": recipe.replay_key}
    return {"normal_form_hash": written.normal_form_hash, "replay_key": written.replay_key}


_CONFLICT = "publish_conflict"

_LEFT_UNLINKED_EVENT = "datasets_analysis_frame_left_unlinked"


def _log_left_unlinked(stored: StoredFrame, *, answered: FrameRef, artifact_digest: str) -> None:
    """Log one `datasets_analysis_frame_left_unlinked` line: a run answered from the pair
    `answered`, whose frame file is `artifact_digest`, and left the canonical frame and frame
    file it stored at its pair unlinked."""
    logger.info(
        "an analysis run answered from a stored pair and left its own stored frame unlinked "
        "spec_id=%s content_version=%s answered_spec_id=%s answered_content_version=%s "
        "canonical_digest=%s frame_file_digest=%s",
        stored.spec_id,
        stored.content_version,
        answered.spec_id,
        answered.content_version,
        stored.canonical.artifact_digest,
        stored.frame_file.artifact_digest,
        extra={
            JSON_FIELDS_ATTR: {
                "event": _LEFT_UNLINKED_EVENT,
                "spec_id": stored.spec_id,
                "content_version": stored.content_version,
                "answered_spec_id": answered.spec_id,
                "answered_content_version": answered.content_version,
                "answered_frame_file_digest": artifact_digest,
                "canonical_digest": stored.canonical.artifact_digest,
                "frame_file_digest": stored.frame_file.artifact_digest,
            }
        },
    )


def _run_warnings(computed: Computed | ComputedFacts) -> RunWarnings | None:
    """The warnings of `computed` under the overlap policy it evaluated with, or `None` when it
    raised none and settles none. A run that checked what its sums count twice settles
    `places_or_donors_overlap` for its frame. Any other run leaves the one stored
    (`RunWarnings.undecided`). Where none is, it stores its own if that names a member two places or
    parties are known to share, which no read that failed can change, and else its warning is of
    its answer alone.

    Raises:
        RunWarningsRefused: The warnings break a bound of a stored warning row
            (`recipe_store.run_warnings_breach`), checked here so the run stores nothing.
    """
    warnings = analysis_warnings(computed.evaluation, computed.roots)
    overlap = frozenset({PLACES_OR_DONORS_OVERLAP})
    checked = computed.overlap_check == "made"
    settled, undecided = (overlap, frozenset()) if checked else (frozenset(), overlap)
    if not checked and ((found := surest_overlap(computed.evaluation)) is None or not found.member):
        warnings = [warning for warning in warnings if warning.code != PLACES_OR_DONORS_OVERLAP]
    if not warnings:
        return (
            RunWarnings(
                policy_key=overlap_policy_key(computed.overlapping),
                overlapping_reporters=computed.overlapping,
                summed_reporters=frozenset(),
                warnings=(),
                settled=settled,
            )
            if settled
            else None
        )
    dumped = tuple(warning.model_dump(mode="json") for warning in warnings)
    if (constraint := run_warnings_breach(dumped)) is not None:
        ref = computed.evaluation.ref
        raise RunWarningsRefused(
            spec_id=ref.spec_id, content_version=ref.content_version, constraint=constraint
        )
    evidence = (
        pa.array(
            [REPORTER_SEPARATOR.join(sorted(framed_reporters(computed.evaluation)))], pa.string()
        )
        if warnings[0].code == REPORTERS_COMBINED
        else summed_evidence(computed.evaluation, computed.roots)
    )
    return RunWarnings(
        policy_key=overlap_policy_key(computed.overlapping),
        overlapping_reporters=computed.overlapping,
        summed_reporters=stored_summed_reporters(evidence),
        warnings=dumped,
        settled=settled,
        undecided=undecided,
    )


def _log_divergence(
    refused: Refusal,
    recipe: Recipe,
    stores: AnalysisStores,
    *,
    spec_id: str,
    content_version: str,
) -> None:
    """Log a store's refusal of a run's frame or recipe with the run's identity and the stored
    one."""
    stored = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    logger.error(
        "an analysis run diverges from the frame stored under its pair spec_id=%s "
        "content_version=%s constraint_id=%s run_normal_form_hash=%s run_replay_key=%s "
        "stored_normal_form_hash=%s stored_replay_key=%s detail=%s",
        spec_id,
        content_version,
        getattr(refused, "constraint_id", None),
        recipe.normal_form_hash,
        recipe.replay_key,
        None if stored is None else stored.normal_form_hash,
        None if stored is None else stored.replay_key,
        refused,
    )


def _replayed(
    facts: ComputedFacts, recipe: Recipe, stores: AnalysisStores, *, permit: Permit
) -> tuple[FrameRef, str, str] | None:
    """The pair a recipe of `recipe`'s replay key is stored under, its servable frame file's
    digest and its frame's `cv_`, for a run whose pair has no frame file. The replay key
    identifies the computation over its root versions, and the pair also hashes the root frames'
    pairs, which differ for one computation when a stored run named a root's pair under an
    earlier derivation of `analysis_roots.frame_ref_for`, as dfo-ai's data-mcp does.

    A pair that serves no frame file, has no frame hash to name its frame by, or has a frame
    whose output digest differs from the run's, as a frame computed from root frames of another
    render format does (`versions.RENDER_FORMAT`) under a replay key that names the same root
    versions, gives up the key (`RecipeStore.supersede_replay`) and answers `None`, so the run
    publishes at its pair, whose recipe then takes the key. The output digest compares the
    frames, since their bytes differ where a minting step's rows name its pair. Both facts
    come from one read of the pair's stored frame (`_stored_frame_facts`), under a reservation
    taken separately, with no active reservation. A pair with a frame file gives up its key only after
    that comparison completes. A read refused for capacity compares nothing, raises as it does
    and leaves the key with its pair: a read past the caller's class cap, bytes not free, or a
    pair whose only stored frame copy is a frame1 document past this process's decode bound
    (`render.Frame1PastDecodeBound`), which `backfill-frame1` converts. The run then publishes
    nothing, since its pair cannot take a key assigned to another pair
    (`recipe_store.ReplayKeyHeld`). A pair whose recorded frame hash names the run's `cv_`
    serves the same frame, so it answers from that record and reads no frame.

    Raises:
        SnapshotRevoked: The replayed pair is taken down.
        CapacityOverCeiling: `bytes`, the read passes the caller's class cap, or the pair's
            only stored frame copy is a frame1 document past the decode bound
            (`render.Frame1PastDecodeBound`).
        MintBackpressure: The read's bytes are not free.
        StoredFrameUnreadable: As `_read_stored`.
    """
    replayed = stores.recipe_store.read_replay(replay_key=recipe.replay_key)
    if replayed is None:
        return None
    ref = FrameRef(spec_id=replayed.spec_id, content_version=replayed.content_version)
    if ref == facts.evaluation.ref:
        return None
    held = _held_file(stores, ref)
    run_cv = facts.frame_content_version
    if held is not None and held.recorded_content_version == run_cv:
        return ref, held.artifact_digest, run_cv
    if held is not None:
        frame_content_version, digest = _stored_frame_facts(
            stores,
            ref,
            permit=permit,
            recorded=held.recorded_frame_sha256,
            facts=facts,
            same_as=run_cv,
        )
        if frame_content_version is not None and (
            frame_content_version == run_cv or digest == facts.output_digest
        ):
            return ref, held.artifact_digest, frame_content_version
    stores.recipe_store.supersede_replay(
        replay_key=recipe.replay_key, spec_id=ref.spec_id, content_version=ref.content_version
    )
    return None


# --- The run -------------------------------------------------------------------------------------


_DEFAULT_BOUNDS = AnalysisBounds()


def plan_roots(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    stores_answer: bool = False,
    pinned_records: bool = False,
) -> tuple[dict[str, Any], list[PlannedRoot]]:
    """The working tree of `request` and its roots, derived roots expanded, each request root
    that states no `groupby` with the words the steps over it name (`PlannedRoot`).
    `stores_answer` is whether the run stores its answer (`prepare_analysis`), so it expands a
    derived root, at any depth, when its recipe is `Replayable`, and when it is `Settleable`
    only with `bounds.refuse_unmigrated_recipes` off (`_recipe_roots`). A run
    storing nothing, as `maintenance diff-recipes` and `verify` compute, reads any recipe whose
    roots it reads and none of whose roots states a scope, and with `pinned_records`, as
    archived replay reads it, pins each of those roots to the file its record names.

    Raises:
        SeveralMembers: A ref input has several members.
        FrameUnavailable: A derived root's recipe is not stored, or reads a root in a rendering
            the runner does not reproduce.
        RecipeNotMigrated, RecipeFrozen: As `_recipe_roots` raises them.
        AnalysisTooLarge: The tree has more than `bounds.max_nodes` nodes.
    """
    tree, plan = _planned_request(
        request,
        source=source,
        bounds=bounds,
        stores_answer=stores_answer,
        pinned_records=pinned_records,
    )
    return tree, plan.planned()


def _planned_request(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    stores_answer: bool,
    pinned_records: bool = False,
) -> tuple[dict[str, Any], _Plan]:
    """The working tree of `request` and the plan that walked it, as `plan_roots` plans
    them."""
    plan = _Plan(
        max_nodes=bounds.max_nodes,
        rolling_tree=request.rolling == "tree",
        stores_answer=stores_answer,
        refuse_unmigrated_recipes=bounds.refuse_unmigrated_recipes,
        sum_selected_codes=bounds.sum_selected_codes,
        pinned_records=pinned_records,
    )
    top = request.tree
    verb = top.verb if isinstance(top, StepNode) else ""
    tree = _plan_node(top, plan, source=source, verb=verb, side="data", selection={})
    if request.anchor_roots is not None:
        tree[_ANCHOR_ROOTS] = [plan.root(root) for root in request.anchor_roots]
    return tree, plan


def resolve_roots(
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    latest: Latest,
    trace_id: str | None,
) -> list[ResolvedRoot]:
    """Every root at the version it is read at. Every root is resolved before a root that
    cannot be read yet answers, so each head to settle is named, and each rebuild a run waits
    on is submitted, at once. Unsettled heads answer first, then the pending ones, then a root
    needing a frame read, so a run that waits on a rebuild does not take any analysis thread to render;
    a refusal answers as soon as its root meets it.

    Raises:
        HeadsUnsettled: Newest roots' heads need settling, every one named.
        AnalysisPending: A root's dataset is still building.
        RenderNeeded: A root is keyed only once a frame is read, the first one met.
    """
    resolved: list[ResolvedRoot] = []
    pending: list[AnalysisPending] = []
    unsettled: dict[str, str] = {}
    needed: RenderNeeded | None = None
    for planned in roots:
        try:
            resolved.append(_resolve(planned, source=source, latest=latest, trace_id=trace_id))
        except AnalysisPending as waiting:
            pending.append(waiting)
        except HeadsUnsettled as heads:
            for served, posted in heads.heads.items():
                unsettled.setdefault(served, posted)
        except RenderNeeded as render:
            needed = needed or render
    if unsettled:
        raise HeadsUnsettled(unsettled)
    if pending:
        raise AnalysisPending(
            # Roots of one dataset wait on one rebuild, named once.
            operations=list(
                dict.fromkeys(operation for waiting in pending for operation in waiting.operations)
            ),
            retry_after_s=max(waiting.retry_after_s for waiting in pending),
        )
    if needed is not None:
        raise needed
    return resolved


def _resolve(
    planned: PlannedRoot, *, source: RootSource, latest: Latest, trace_id: str | None
) -> ResolvedRoot:
    """`planned` resolved, its path words passed only when it has them, and marked when they
    name `stat_var`."""
    if planned.path_words is None:
        return source.resolve(planned.root, latest=latest, trace_id=trace_id)
    if planned.codes is None:
        resolved = source.resolve(
            planned.root, latest=latest, trace_id=trace_id, path_words=planned.path_words
        )
    else:
        resolved = source.resolve(
            planned.root,
            latest=latest,
            trace_id=trace_id,
            path_words=planned.path_words,
            codes=planned.codes,
        )
    return _marked(planned, resolved)


def _marked(planned: PlannedRoot, resolved: ResolvedRoot) -> ResolvedRoot:
    """`resolved`, marked when `planned`'s path words name `stat_var`."""
    if planned.path_words is not None and STAT_VAR_WORD in planned.path_words:
        return replace(resolved, stat_var_named=True)
    return resolved


def merged_roots[R: ResolvedRoot](
    working: dict[str, Any], resolved: Sequence[R]
) -> tuple[dict[str, Any], list[R]]:
    """`working` and `resolved` with the roots that are one root (`_merge_key`) made one,
    numbered by first reach. The record gives the frame read, its dataset version and its
    mint options, so two roots containing one record and pinning one file, or none, read one
    frame: one request root reached under two sets of path words (`_Plan.root`) whose words
    imply one rendering, as they do for a root of one `StatVar`, two request roots listing the
    same `columns` or `groupby.by` in another order, a sum read for the steps beside the same
    sum stated, a stated rendering beside a stored recipe's root, or a Spec root beside the
    version it reads. The recipe, its ids and the rows read are then those of a tree naming
    the root once, however the request spells it. A pinned and an unpinned root of one record
    stay two, so the pin refuses a replaced file and keys the answer (`request_key`). A
    merged root keeps the
    first `sum_refused` among those it merges, with the `by` it is logged with
    (`sum_refused_by`), the first stored head any of them resolved to (`ResolvedRoot.head`),
    and names `stat_var` when any of them did (`ResolvedRoot.stat_var_named`)."""
    index: dict[int, int] = {}
    kept: list[R] = []
    first: dict[bytes, int] = {}
    for at, root in enumerate(resolved):
        key = _merge_key(root)
        if key not in first:
            first[key] = len(kept)
            kept.append(root)
        else:
            held = kept[first[key]]
            kept[first[key]] = replace(
                held,
                sum_refused=held.sum_refused or root.sum_refused,
                sum_refused_by=held.sum_refused_by or root.sum_refused_by,
                stat_var_named=held.stat_var_named or root.stat_var_named,
                head=held.head or root.head,
            )
        index[at] = first[key]
    if len(kept) == len(resolved):
        return working, list(resolved)
    return with_root_index(working, index), kept


def _merge_key(root: ResolvedRoot) -> bytes:
    """What `merged_roots` makes one root by: the record `root` resolved to and the file it
    pins (`recipe_store.root_merge_key`), the identity a stored recipe's roots are merged by."""
    return root_merge_key(
        root.record, pin=None if root.pinned is None else root.pinned.artifact_digest
    )


def locate_roots(
    resolved: Sequence[ResolvedRoot], *, source: RootSource, cap: int
) -> list[LocatedRoot]:
    """`resolved`, each located (`RootSource.locate`), once the rows their versions record
    are summed against `cap`. A run calls this right before it takes its ledger reservation,
    so the refusals the records decide come before any wait, and a stored answer, keyed
    before, reads no frame location.

    Raises:
        AnalysisTooLarge: The roots' versions record more than `cap` rows.
        FrameUnavailable, OverCeilingError: As `RootSource.locate`.
    """
    recorded = sum(root.rows or 0 for root in resolved)
    if recorded > cap:
        raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=recorded, cap=cap)
    return [source.locate(root) for root in resolved]


def _input_rows(node: Any, rows: Sequence[int | None] | None) -> int | None:
    """The most rows the working subtree `node` writes as records bound them: the rows of
    each root under it (`rows`, by root index) added up, `None` when any is unknown or
    `rows` is `None`. No engine verb writes more rows than its inputs contain in total: a filter,
    rank, growth or aggregate at most its input's, a paired verb at most a row a paired key,
    and a join at most twice its smaller side's (`pricing.join_output_rows`)."""
    if rows is None:
        return None
    total = 0
    for index in _roots_under(node):
        held = rows[index] if index < len(rows) else None
        if held is None:
            return None
        total += held
    return total


def tree_steps(node: Any, rows: Sequence[int | None] | None = None) -> list[pricing.Step]:
    """The verb of each step of the working tree `node`, as pricing reads it: a request's step
    (`StepNode`) or a stored op-spec, with whether it keeps periods apart (`per_period`) and
    the greatest row count for each input (`_input_rows`) from `rows`, each root's recorded rows by
    its index, `None` where the caller has none."""
    if not isinstance(node, Mapping) or "root" in node:
        return []
    inputs = node.get("inputs", {})
    input_rows = tuple(_input_rows(child, rows) for child in inputs.values())
    steps: list[pricing.Step] = []
    if "step" in node:
        step: StepNode = node["step"]
        steps.append(
            pricing.Step(
                step.verb,
                per_period=step.arguments.get("per_period") is True,
                input_rows=input_rows,
            )
        )
    elif "op_spec" in node:
        op_spec = node["op_spec"]
        parameters = op_spec.get("parameters") or {}
        steps.append(
            pricing.Step(
                Verb(op_spec["verb"]),
                per_period=parameters.get("per_period") is True,
                input_rows=input_rows,
            )
        )
    for child in inputs.values():
        steps.extend(tree_steps(child, rows))
    for anchor in node.get(_ANCHOR_ROOTS, ()):
        steps.extend(tree_steps(anchor, rows))
    return steps


def root_reads(located: Sequence[LocatedRoot]) -> list[pricing.RootRead]:
    """The contents of each item in `located` once read, as a run's price reads it: its recorded rows,
    its read (`LocatedRoot.read_bytes`, else priced by its rows) and its recorded groups."""
    reads = []
    for root in located:
        rows = root.rows or 0
        held = (
            pricing.root_read_bytes(None, rows=rows) if root.read_bytes is None else root.read_bytes
        )
        reads.append(pricing.RootRead(rows=rows, held=held, groups=root.groups))
    return reads


def run_price(
    working: Mapping[str, Any],
    located: Sequence[LocatedRoot],
    *,
    bounds: AnalysisBounds,
    ledger: ByteLedger | None,
) -> Price:
    """The price of a run of the working tree `working` over `located` (`pricing.analysis`),
    computed from records before any root is read.

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class
            (`pricing.class_cap`).
    """
    return pricing.analysis(
        roots=root_reads(located),
        steps=tree_steps(working, [root.rows for root in located]),
        max_join_rows=bounds.max_join_rows,
        cap=pricing.class_cap(ledger),
    )


type Permit = Callable[[Price], AbstractContextManager[object]]
"""What holds a run's ledger reservation of the price it is given while it reads, computes
and stores (`doors.analysis.analysis_permit`); `nullcontext` where no ledger bounds it."""


@dataclass(frozen=True, kw_only=True)
class Computed:
    """A tree computed and not stored: the engine's evaluation, the roots it read in the
    recipe's order, the `stat_var` values of each root's frame by its index in the tree, the
    output digest of its frame, the overlapping reporters the engine's policy read
    (`overlapping_reporters`), the facts basis its stored answer keeps (`facts_basis`), and
    whether the check of what its sums count twice was made or failed, `None` where the run makes
    none (`counted_twice.OverlapReads.outcome`)."""

    evaluation: Evaluation
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str
    overlapping: frozenset[str]
    facts_basis: Mapping[str, Any] | None = None
    overlap_check: OverlapCheck | None = None


@dataclass(frozen=True, kw_only=True)
class ComputedFacts:
    """What a run or a verification keeps of a `Computed` once its frame is freed: the facts
    of its evaluation, its roots without their read handles, the `stat_var` values of each
    root's frame by its index in the tree, the output digest of its frame, the overlapping
    reporters the engine's policy read, the facts basis its stored answer keeps
    (`facts_basis`), and how the check of what its sums count twice went."""

    evaluation: EvaluationFacts
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str
    overlapping: frozenset[str]
    facts_basis: Mapping[str, Any] | None = None
    overlap_check: OverlapCheck | None = None

    @classmethod
    def of(cls, computed: Computed) -> ComputedFacts:
        return cls(
            evaluation=EvaluationFacts.of(computed.evaluation),
            roots=computed.roots,
            root_variables=computed.root_variables,
            output_digest=computed.output_digest,
            overlapping=computed.overlapping,
            facts_basis=computed.facts_basis,
            overlap_check=computed.overlap_check,
        )

    @property
    def frame_content_version(self) -> str:
        """The frame-grammar `cv_` of the computed frame."""
        return self.evaluation.shape.frame_content_version


def _read_roots(resolved: Sequence[LocatedRoot], *, source: RootSource, cap: int) -> list[Frame]:
    """The frames of `resolved`, read in turn. `locate_roots` summed the rows the roots'
    versions record, and the rows read so far are summed after each read, so a run over `cap`
    root rows refuses before it reads past it.

    Raises:
        AnalysisTooLarge: The roots have more than `cap` rows.
    """
    frames: list[Frame] = []
    read = 0
    for root in resolved:
        frame = source.read(root)
        read += frame.num_rows
        if read > cap:
            raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=read, cap=cap)
        frames.append(frame)
    return frames


def _evaluated(
    working: dict[str, Any],
    resolved: Sequence[LocatedRoot],
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    latest: bool,
    enrichment: EnrichmentLookup | None = None,
) -> Computed:
    """Read the resolved roots and evaluate the working tree over them. The caller has the
    run's ledger reservation. With `enrichment`, each step that adds values states the places or
    parties it counts twice (`counted_twice.run_memberships`).

    Raises:
        AnalysisTooLarge: The roots pass `bounds.max_root_rows`, or the frame passes the rows
            the publish door stores (`PUBLISH_MAX_ROWS`), refused before it is digested.
    """
    frames = _read_roots(resolved, source=source, cap=bounds.max_root_rows)
    computed = _evaluated_frames(
        working,
        resolved,
        frames,
        bounds=bounds,
        latest=latest,
        codes=source.code_index,
        enrichment=enrichment,
    )
    if source.code_index is None:
        return computed
    summary = _with_unmatched_codes(computed.evaluation.summary, source.code_index)
    return replace(computed, evaluation=replace(computed.evaluation, summary=summary))


def _with_unmatched_codes(summary: Mapping[str, Any], codes: CodeIndex) -> dict[str, Any]:
    """Add `codes` to each `unmatched_breakdown_values` entry as `[{dcid, label}]` for
    each recorded `labels` value that is a code dcid on that entry's axis."""
    result = summary.get(BOUNDED_MEMBER)
    unmatched = result.get("unmatched_breakdown_values") if isinstance(result, Mapping) else None
    if not unmatched:
        return dict(summary)
    named: list[dict[str, Any]] = []
    for entry in unmatched:
        axis = str(entry["column"]).removeprefix(STAT_VAR_PREFIX)
        held = (codes.code_by_dcid(value) for value in entry["labels"])
        named.append(
            {
                **entry,
                "codes": [
                    {"dcid": row.dcid, "label": row.label}
                    for row in held
                    if row is not None and row.code_system == axis
                ],
            }
        )
    assert isinstance(result, Mapping)
    return {**summary, BOUNDED_MEMBER: {**result, "unmatched_breakdown_values": named}}


def _evaluated_frames(
    working: dict[str, Any],
    resolved: Sequence[LocatedRoot],
    frames: Sequence[Frame],
    *,
    bounds: AnalysisBounds,
    latest: bool,
    codes: CodeIndex | None,
    enrichment: EnrichmentLookup | None = None,
) -> Computed:
    """Evaluate the working tree over `frames`, the frames of `resolved` in its order, a
    stored op-spec's filter values on a breakdown column matched to them through `codes`
    (`_Engine.matched`). `enrichment` is as `_evaluated` takes it. Times under the `evaluate` phase.

    Raises:
        AnalysisTooLarge: The frame passes the rows the publish door stores
            (`PUBLISH_MAX_ROWS`), refused before it is digested.
    """
    with phase("evaluate"):
        return _evaluated_tree(
            working,
            resolved,
            frames,
            bounds=bounds,
            latest=latest,
            codes=codes,
            enrichment=enrichment,
        )


def _evaluated_tree(
    working: dict[str, Any],
    resolved: Sequence[LocatedRoot],
    frames: Sequence[Frame],
    *,
    bounds: AnalysisBounds,
    latest: bool,
    codes: CodeIndex | None,
    enrichment: EnrichmentLookup | None = None,
) -> Computed:
    """`_evaluated_frames` outside its phase."""
    engine = _Engine(frames=frames, resolved=resolved, codes=codes)
    # One rule places a recipe's anchor roots, on its top node (`recipe_store.canonical_tree`),
    # before the roots are numbered, so a root only a dropped inner anchor read is not kept.
    # They are numbered in record order (`recipe_store.anchors_by_record`), so a request
    # listing them in another order stores the same recipe.
    translated = engine.tree(working)
    placed = anchors_by_record(
        canonical_tree(translated),
        [root.record for root in resolved],
        pins=[None if root.pinned is None else root.pinned.artifact_digest for root in resolved],
    )
    tree, order = _renumbered(dict(placed), len(resolved))
    if _ANCHOR_ROOTS in tree and not translated.get(_ANCHOR_ROOTS):
        # Derived anchor roots, those of a top node stating none or `[]`, are listed in root
        # order, which numbering has only set.
        tree[_ANCHOR_ROOTS] = sorted(tree[_ANCHOR_ROOTS], key=lambda node: node["root"])
    ordered = [resolved[index] for index in order]
    frames = [frames[index] for index in order]
    _fill_populations(tree, [root.record for root in ordered], frames)
    inputs = {
        index: RootFrame(
            ref=root.frame,
            frame=frame,
            carried=root.carried if root.carried is not None else CarriedFacts(),
        )
        for index, (root, frame) in enumerate(zip(ordered, frames, strict=True))
    }
    if engine.lifted:
        anchor = latest_period_of(tree, inputs)
        # A lifted reference sets a rolling overlay, so the tree has a latest period.
        assert anchor is not None
        _fill_literals(tree, anchor.period)
    overlapping = overlapping_reporters(codes)
    overlap_reads = None if enrichment is None else OverlapReads(enrichment=enrichment)
    try:
        evaluation = evaluate(
            tree,
            inputs,
            policy=Policy(
                latest=latest,
                max_frame_rows=bounds.max_join_rows,
                overlapping_reporters=overlapping,
                memberships=None
                if codes is None or overlap_reads is None
                else run_memberships(
                    codes=codes, reads=overlap_reads, roots=ordered, frames=inputs
                ),
                total_members=party_total_members(codes, ordered),
            ),
        )
    except AnalysisRefused as refused:
        reads = (
            ordered
            if refused.roots is None
            else [ordered[index] for index in refused.roots if index < len(ordered)]
        )
        if (named := _with_summed_read(refused.refusal, reads)) is None:
            raise
        raise AnalysisRefused(named, roots=refused.roots) from refused
    if codes is not None and overlap_reads is not None:
        evaluation = named_overlaps(evaluation, codes=codes, reads=overlap_reads)
    rows = evaluation.frame.num_rows
    if rows > PUBLISH_MAX_ROWS:
        raise AnalysisTooLarge(
            ceiling_kind="analysis_output_rows", count=rows, cap=PUBLISH_MAX_ROWS
        )
    root_variables = {index: stat_vars(root.frame) for index, root in inputs.items()}
    names = minted_variable_names(evaluation.tree, root_variables)
    return Computed(
        evaluation=evaluation,
        # Without their read handles, so a computed frame has no root's bytes.
        roots=tuple(replace(root, source=None) for root in ordered),
        root_variables=root_variables,
        output_digest=output_digest(evaluation.frame, names),
        facts_basis=facts_basis(evaluation, order),
        overlapping=overlapping,
        overlap_check=None if codes is None or overlap_reads is None else overlap_reads.outcome,
    )


def facts_basis(evaluation: Evaluation, order: Sequence[int]) -> dict[str, Any] | None:
    """What a stored answer keeps to check the record of its frame's move facts against the
    facts the request's roots include (`_record_stands`), `None` when its summary states none:
    `carry`, how the result's facts were read from its roots' (`Evaluation.carry`); `roots`,
    the position among the request's resolved roots of each root index `carry` names
    (`order`); and `periods`, the result's distinct periods, which its
    `periods.complete_through` reads."""
    if evaluation.shape.move_facts is None:
        return None
    return {
        "carry": evaluation.carry,
        "roots": list(order),
        "periods": distinct(evaluation.frame.table, "time_period"),
    }


def derived_facts_stamp(stamp: str) -> str:
    """The stamp a derived frame's move facts record is written and read under: the serving
    facts stamp `stamp` (`move_facts.facts_stamp`), the answer format and the engine's
    execution identity, so a record retires when the code index, the release coverage, the
    facts' shape or the engine moves."""
    identity = current_execution_identity().canonical_string()
    return f"{stamp}+{ANSWER_FORMAT}+{identity}"


def _record_stands(
    record: RecordRead, basis: Mapping[str, Any] | None, resolved: Sequence[ResolvedRoot]
) -> bool:
    """Whether `record`, a derived frame's move facts as stored for its frame file, stands against
    `resolved`, the request's roots: a record of none stands where the answer's basis says its
    summary stated none, and facts stand where they state what the roots' facts give through
    the steps `basis` keeps (`dfo_analysis_engine.calls.facts_stand`), every fact unknown for a
    root that states none. A record this build cannot read stands, stating none, only where
    the basis says the run that stored the answer read its record back unreadable
    (`UNREADABLE_RECORD`, as when the engine writes facts this build's models do not read)
    and the roots still include what that run's roots copied through the steps, so a repeat
    over it computes nothing; any other unreadable record, as one damaged since, is a miss
    that computes once and writes the record again."""
    if not record.readable:
        if basis is None or UNREADABLE_RECORD not in basis:
            return False
        carried = _carried_result(basis, resolved)
        return carried is not None and asdict(carried) == basis[UNREADABLE_RECORD]
    if record.facts is None or basis is None:
        return record.facts is None and basis is None
    carried = _carried_result(basis, resolved)
    return carried is not None and facts_stand(
        record.facts, carried=carried, periods=basis["periods"]
    )


def _miss_reason(record: RecordRead | None, basis: Mapping[str, Any] | None) -> str:
    """Why a stored answer over `record` missed: `unread` for no record read under the serving
    stamp. `unreadable` for a record this build cannot read that the answer's run did not
    read back so (`UNREADABLE_RECORD`). `moved` for one that differs from the
    roots' facts, an unreadable record its run marked included."""
    if record is None:
        return "unread"
    if not record.readable and (basis is None or UNREADABLE_RECORD not in basis):
        return "unreadable"
    return "moved"


UNREADABLE_RECORD = "unreadable_record"
"""The member of an answer's facts basis a run sets when the record it wrote read back as one
this build cannot read, holding the facts its result carried from its roots
(`calls.CarriedFacts`), which `_record_stands` checks a later request's roots against."""


def _carried_result(
    basis: Mapping[str, Any], resolved: Sequence[ResolvedRoot]
) -> CarriedFacts | None:
    """The facts a result includes from `resolved`, roots in the order `basis["roots"]` places
    them, through the steps `basis` keeps; `None` when a position falls past `resolved`."""
    if any(position >= len(resolved) for position in basis["roots"]):
        return None
    roots = {
        index: resolved[position].carried or CarriedFacts()
        for index, position in enumerate(basis["roots"])
    }
    return carried_through(basis["carry"], roots)


def _with_record(summary: Mapping[str, Any], record: RecordRead | None) -> dict[str, Any]:
    """Replace `summary`'s move facts with the derived frame's record read from its link.
    Omit move facts for an empty or unread record. A minimal envelope stays as it is."""
    if envelope_kind(summary) == "minimal":
        return dict(summary)
    if record is None or record.facts is None:
        return {key: value for key, value in summary.items() if key != "move_facts"}
    # In place, so the summary's members keep their order.
    return {**summary, "move_facts": dict(record.facts)}


SUMMED_READ: Mapping[str, Any] = {"by": ["time_period"], "op": "sum"}
"""The root rendering groupby that sums a reading's StatVars when it is read, keeping its roles
and periods. A summable axis named in `by` beside `time_period` stays apart as
`stat_var_<axis>`."""

_SUMMED_READ_ADVICE = (
    " Read the root summed: name no 'stat_var' in the steps over it, so DFO sums its"
    ' StatVars when it is read, or give it the rendering groupby {"by": ["time_period"],'
    ' "op": "sum"}, adding a summable axis such as crsPurpose to by to keep it apart.'
)
# The advice for a root left unsummed by anything but its steps naming `stat_var`: a filter on
# observations below it, a stored recipe's root, or a stated groupby.
_STATED_SUMMED_READ_ADVICE = (
    ' Read the root summed: give it the rendering groupby {"by": ["time_period"],'
    ' "op": "sum"}, adding a summable axis such as crsPurpose to by to keep it apart.'
)


def _with_summed_read(
    refusal: EngineRefusal, roots: Sequence[ResolvedRoot]
) -> EngineRefusal | None:
    """`refusal`, a `stat_var_unresolved` over several statistical variables of `roots`, the roots the
    refused step reads, with the read that answers it, else `None`. A refusal over no
    statistical variables, as for a window that has no row, names none: a summed read would not answer it.

    When a sum the planner implied for one of `roots` was refused by the datasets door, the
    refusal identifies each such sum in its message and its `fix` as `groupby_refused`
    (`{spec_id, content_version, axis, precondition}`), and does not offer any summed read, which would
    refuse again. Otherwise it names the summed read in its message and `fix["groupby"]`
    (`SUMMED_READ`)."""
    if refusal.code is not EngineRefusalCode.STAT_VAR_UNRESOLVED:
        return None
    if len(refusal.fix.get("distinct_stat_vars") or ()) < 2:
        return None
    sums = [
        {
            "spec_id": root.dataset.spec_id,
            "content_version": root.dataset.content_version,
            **root.sum_refused,
        }
        for root in roots
        if root.sum_refused is not None
    ]
    if sums:
        preconditions = ", ".join(f"{one['axis']}: {one['precondition']}" for one in sums)
        message = (
            f"{refusal.message} DFO could not read it summed: the sum refused "
            f"rollup_not_summable ({preconditions})."
        )
        return replace(refusal, message=message, fix={**refusal.fix, "groupby_refused": sums})
    return replace(
        refusal,
        message=refusal.message
        + (
            _SUMMED_READ_ADVICE
            if any(root.stat_var_named for root in roots)
            else _STATED_SUMMED_READ_ADVICE
        ),
        fix={**refusal.fix, "groupby": copy.deepcopy(dict(SUMMED_READ))},
    )


@overload
def compute_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = ...,
    permit: Permit = ...,
    trace_id: str | None = ...,
) -> Computed: ...


@overload
def compute_analysis[T](
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = ...,
    permit: Permit = ...,
    trace_id: str | None = ...,
    then: Callable[[Computed], T],
) -> T: ...


def compute_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
    then: Callable[[Computed], object] | None = None,
) -> object:
    """Compute `request`'s tree as `run_analysis` does, storing nothing, under `permit` of its
    price, which no class cap bounds (`run_price`). Planning, resolving and locating the roots
    read records and run before `permit` is entered. `maintenance diff-recipes` compares what
    this computes with a stored frame, so an expanded recipe's roots each pin the file their
    record names (`plan_roots`, `pinned_records`).

    `then`, when given, runs on the `Computed` inside `permit` and its value is returned, so a
    caller that keeps only facts of the frame does not return any frame past its reservation. Without
    `then` the `Computed` itself is returned.

    Raises:
        As `run_analysis`.
    """
    working, roots = plan_roots(request, source=source, bounds=bounds, pinned_records=True)
    resolved = resolve_roots(roots, source=source, latest=request.latest, trace_id=trace_id)
    working, resolved = merged_roots(working, resolved)
    located = locate_roots(resolved, source=source, cap=bounds.max_root_rows)
    with permit(run_price(working, located, bounds=bounds, ledger=None)):
        computed = _evaluated(
            working, located, source=source, bounds=bounds, latest=request.latest is True
        )
        if then is None:
            return computed
        facts = then(computed)
        # Freed before `permit` is given back, which a `return` inside it would not do.
        del computed
    return facts


# The format of a stored answer's body (`AnalysisResult.body`), part of every request key, so
# only a body of this format is answered. Raise it whenever the body changes. Format 4 includes
# code dcids in `stat_var_<axis>` cells (`datasets_api.decode`). Format 5 reads a party's kind
# on a declared composite's root rows over the composite's component tables
# (`code_index.types.PartyRow.kinds_over`), so a verb leaves out a party those tables declare a
# total, as it leaves out any total. Format 6 keys no root's move facts and keeps the facts basis
# beside the body (`facts_basis`), whose summary facts are read again under the roots' facts.
# Format 7 states the summary's move facts in their version 2 shape, the calls the engine
# checked in place of each role's rank code (`dfo_analysis_engine.engine.move_facts`).
# Format 8 states the summary's engine result bounded, under `bounded` with the caps it is
# bounded by (`dfo_client_contract.analysis_summary`), in place of the full `result`, so no
# answer stored with a full summary is served, and states `exclusions` null with
# `exclusion_counts` beside a summary in its minimal envelope (`served_exclusions`).
# Format 9 states the unchecked facts of a result past the facts' cell cap or budget
# (`MoveFacts.checked`), where format 8 stated none. Format 10 states the move facts the record
# on the frame file's link has (`derived_facts_stamp`), and a stored body is a hit only while
# that record stands against the request's roots, so every stored answer misses once and its
# recompute writes the record. Format 11 includes `warnings` (`analysis_warnings`) and keys the
# overlap policy of the request's roots (`request_policy`). Format 12 states a summed rank's
# `pooled_parties` (`dfo_analysis_engine.engine.rank.RankResult`). Format 13 states
# `reporters_combined` where the frame sets two or more reporting organisations side by side
# (`framed_reporters`), which no answer of format 12 states. Format 14 states a rank's block and
# partition totals (`ranked_total`, `kept_total`, `negative_count`, `ranked_count`) where its
# engine states `entities_summable` (`dfo_client_contract.analysis_summary`), which no answer
# of format 13 states. Format 15 states `series_points` beside a per-period list's cut
# (`dfo_client_contract.analysis_summary`). On dev, the build at 64c4ca3 also stored format 14
# answers that state them, which a build older than it would serve on a rollback. The format is
# a member of every
# request key and of the derived facts stamp (`derived_facts_stamp`), so every stored answer,
# of every verb, misses once and is computed again, and every derived frame's move facts record
# is written again under the new stamp.
ANSWER_FORMAT = "analysis_answer/15"

OVERLAP_CHECK_FORMAT = 1
"""The format of what an answer states of the amounts its sums count twice
(`datasets_api.counted_twice`). It is a member of the request key of a tree
with a step that adds values (`dfo_analysis_engine.evaluate.may_add`) and of no other, so
raising it computes those answers again and leaves the rest stored."""


def _keyed_tree(node: object) -> object:
    """The working tree with each step node as its verb and arguments, the JSON a key hashes."""
    if isinstance(node, StepNode):
        return node.model_dump(mode="json", exclude={"inputs"})
    if isinstance(node, Mapping):
        return {key: _keyed_tree(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_keyed_tree(value) for value in node]
    return node


def _may_add(node: Mapping[str, Any]) -> bool:
    """Whether a step of the working tree `node` may add values (`may_add`)."""
    if (step := node.get("step")) is not None:
        adds = may_add(step.verb, step.arguments)
    elif (op_spec := node.get("op_spec")) is not None:
        adds = may_add(op_spec["verb"], op_spec["parameters"])
    else:
        return False
    return adds or any(map(_may_add, node["inputs"].values()))


def request_key(
    working: Mapping[str, Any],
    resolved: Sequence[ResolvedRoot],
    *,
    latest: bool,
    overlapping: frozenset[str],
) -> str:
    """The key a run's answer is stored under: the sha256 of the canonical JSON of the working
    tree, each resolved root's record and the version it reads (`ResolvedRoot.version`, with
    the base version a sum read), `latest`, the key of the overlapping reporters the request
    can add (`overlap_policy_key` of `overlapping`, the code index's `request_policy` over the
    roots), the execution identity and `ANSWER_FORMAT`, all a result's numbers read. Two requests under one key compute one frame and answer one body,
    so a body's `derived_roots` names the base each root was read through. The facts each
    root's move facts include (`ResolvedRoot.carried`) decide no number, so they key nothing: a
    stored answer is a hit only while the record of its frame's move facts stands against the
    facts its roots include (`stored_answer`). A release whose code index changes the overlap
    declaration of a dataset the roots read keys the same tree anew, so its request runs again
    and stores the run's warnings under its policy. A change to another dataset's
    declaration keeps the key.
    A `latest: "stored"` request is keyed with `latest` false, over the versions its roots
    resolved to, so it shares its key with a request naming those versions
    (`prepare_analysis`). A request whose roots pin a file (`ResolvedRoot.pinned`) adds each
    root's pin, so it never shares a key with the request that pins none; a request that
    pins nothing has no `pins` member. Nor has a tree with no step that adds values an
    `overlap_check` member (`OVERLAP_CHECK_FORMAT`)."""
    preimage = {
        "answer_format": ANSWER_FORMAT,
        "tree": _keyed_tree(working),
        "roots": [dict(root.record) for root in resolved],
        "versions": [root.version() for root in resolved],
        "latest": latest,
        "overlap_policy": overlap_policy_key(overlapping),
        "execution_identity": current_execution_identity().canonical_string(),
    }
    if _may_add(working):
        preimage["overlap_check"] = OVERLAP_CHECK_FORMAT
    if any(root.pinned is not None for root in resolved):
        preimage["pins"] = [
            None if root.pinned is None else root.pinned.artifact_digest for root in resolved
        ]
    return hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()  # ty: ignore[invalid-argument-type]  # rfc8785 checks values


@dataclass(frozen=True, kw_only=True)
class PreparedAnalysis:
    """A request planned and resolved, no frame read: its working tree, its roots at the
    versions they are read at, and its request key. `latest` is the engine's policy, true only
    for a `latest: true` request: a `"stored"` request runs as a request naming the versions
    it resolved to does."""

    working: dict[str, Any]
    resolved: tuple[ResolvedRoot, ...]
    latest: bool
    key: str


def prepare_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    trace_id: str | None = None,
) -> PreparedAnalysis:
    """Plan `request`'s tree, resolve its roots and take its request key, reading no frame.
    Planning and resolving time under the `resolve_roots` phase, the key under `request_key`.

    Raises:
        AnalysisPending: A root is still building.
        SeveralMembers, FrameUnavailable, RecipeNotMigrated, RecipeFrozen, AnalysisTooLarge:
            As their docstrings say.
    """
    with phase("resolve_roots"):
        working, roots = plan_roots(request, source=source, bounds=bounds, stores_answer=True)
        working, roots = _read_anchors_only(working, roots)
        resolved = resolve_roots(roots, source=source, latest=request.latest, trace_id=trace_id)
        working, resolved = merged_roots(working, resolved)
    latest = request.latest is True
    with phase("request_key"):
        key = request_key(
            working,
            resolved,
            latest=latest,
            overlapping=request_policy(source.code_index, resolved),
        )
    return PreparedAnalysis(working=working, resolved=tuple(resolved), latest=latest, key=key)


def stored_heads(prepared: PreparedAnalysis) -> list[StoredHead]:
    """The stored head of each dataset `prepared`'s roots resolved to under `latest:
    "stored"`, once per dataset, in the order its roots first reach it; empty for any other
    request."""
    heads: dict[str, StoredHead] = {}
    for root in prepared.resolved:
        if root.head is not None:
            heads.setdefault(root.head.spec_id, root.head)
    return list(heads.values())


@dataclass(frozen=True)
class Answered:
    """An answer body and the record of its frame's move facts its summary states, read once,
    so a response embedding the derived manifest states the same record there
    (`doors.analysis._ready`); `None` for a record this build does not read, and for a summary
    cut to its minimal envelope, which states none, whether or not the body has the summary
    (`MINIMAL_SUMMARY`). `recheck` says that a stored answer's check of what its sums count twice
    failed `UNCHECKED_FOR` ago or longer, so a caller runs the tree again, and serves this answer
    where that run cannot start or fails."""

    body: dict[str, Any]
    record: RecordRead | None
    recheck: bool = False


def stored_answer(
    prepared: PreparedAnalysis,
    *,
    stores: AnalysisStores,
    summary: bool = True,
    on_hit: Callable[[str, str, StoredArtifactLocation], None] | None = None,
) -> dict[str, Any] | None:
    """The body of `stored_answered`, else `None`. One due a new check is served as it is.

    Raises:
        As `stored_answered`.
    """
    answered = stored_answered(prepared, stores=stores, summary=summary, on_hit=on_hit)
    return None if answered is None else answered.body


def stored_answered(
    prepared: PreparedAnalysis,
    *,
    stores: AnalysisStores,
    summary: bool = True,
    on_hit: Callable[[str, str, StoredArtifactLocation], None] | None = None,
) -> Answered | None:
    """The body stored under `prepared`'s key, with the record its summary states (`Answered`),
    while its frame file is still served at the digest the body's ref names, its ref names the recipe hashes stored with the pair, and the record
    of the frame's move facts on that file's link, read under the serving stamp
    (`manifest_models.derived_frame_facts`), stands against the request's roots
    (`_record_stands`), else `None`. An answer whose check of what its sums count twice failed says
    so once it is `UNCHECKED_FOR` old (`Answered.recheck`). A record that does not stand, unread or
    read, is a miss with or without the summary, logged with its reason. A hit's summary states the record's
    facts (`_with_record`). With `summary` false the body is read without its `summary`
    (`RecipeStore.read_answer`). A hit calls `on_hit` with the pair the body names and its
    frame file's location, which the door hands to the renewal of a file near the end of its
    working-tier retention (`operations.renewal.renew_if_expiring`). The read, the file check
    and `on_hit` time under the `stored_answer` phase.

    Raises:
        SnapshotRevoked: The pair the body names is taken down.
    """
    with phase("stored_answer"):
        stored = stores.recipe_store.read_answer(request_key=prepared.key, summary=summary)
        if stored is None:
            return None
        basis = dict(stored.facts_basis or {})
        recheck = False
        if basis.pop(OVERLAP_UNCHECKED, False):
            assert stored.recorded_at is not None  # every row read has one
            recheck = stores.now() - stored.recorded_at >= UNCHECKED_FOR
        held = _held_file(
            stores, FrameRef(spec_id=stored.spec_id, content_version=stored.content_version)
        )
        body: dict[str, Any] = dict(stored.body)
        member = body["ref"]["members"][0]
        if held is None or held.artifact_digest != member["artifact"]["digest"]:
            return None
        # A body naming recipe hashes its pair does not contain, as after a rewrite that moved
        # them, would hand out a ref no replay finds, so it is a miss whatever wrote it.
        if stored.recipe is None or dict(member["spec"]["recipe"]) != dict(stored.recipe):
            return None
        record = derived_frame_facts(
            stores.version_writer.read_derived_facts(
                subject_id=stored.spec_id,
                content_version=stored.content_version,
                artifact_digest=held.artifact_digest,
                stamp=stores.facts_stamp,
            ),
            subject_id=stored.spec_id,
            artifact_digest=held.artifact_digest,
        )
        if record is None or not _record_stands(record, basis or None, prepared.resolved):
            logger.info(
                "datasets_analysis_facts_miss reason=%s request_key=%s spec_id=%s "
                "content_version=%s",
                _miss_reason(record, basis or None),
                prepared.key,
                stored.spec_id,
                stored.content_version,
            )
            return None
        if "summary" in body:
            body["summary"] = wire_summary(_with_record(body["summary"], record))
            body |= served_exclusions(body["summary"], body["exclusions"])
        if on_hit is not None:
            on_hit(stored.spec_id, stored.content_version, held.location)
        stated = None if basis.get(MINIMAL_SUMMARY) else record
        return Answered(body=body, record=stated, recheck=recheck)


def run_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> AnalysisResult:
    """Compute and store `prepared`'s tree, write the record of its frame's move facts on the
    frame file's link (`_recorded_facts`), then store its body under `prepared.key` with its
    facts basis (`facts_basis`), which a later request under the key checks the record against
    (`stored_answer`). The result has no frame. A caller answering a request takes
    `answer_prepared`.

    Raises:
        AnalysisRefused: The engine refuses the tree.
        AnalysisTooLarge, AnalysisStoreDiverges: As their docstrings say.
        SnapshotRevoked: The pair the tree computes is taken down.
    """
    result, _ = _run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )
    return result


def answer_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """The body `run_prepared`'s result answers (`AnalysisResult.body`), the one stored under
    its request key.

    Raises:
        As `run_prepared`.
    """
    return answered_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    ).body


def answered_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> Answered:
    """`answer_prepared`'s body with the record its summary states (`AnalysisResult.record`).

    Raises:
        As `run_prepared`.
    """
    result, body = _run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )
    return Answered(body=body, record=None if _states_minimal(body) else result.record)


def _run_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds,
    permit: Permit,
    trace_id: str | None,
) -> tuple[AnalysisResult, dict[str, Any]]:
    """`run_prepared`'s result and its answer body. The run reads its roots, computes and
    stores its frame under `permit` of its price (`run_price`), which refuses past the
    caller's class cap before it reserves, and hands on no frame (`_stored_run`). Every record
    it reads and writes it reads and writes with nothing: the frame and recipe
    (`_record_run`), then the record of the frame's move facts (`_recorded_facts`). The body's
    summary states that record as the link has it after the write, so a response states what
    the link has, also when a concurrent run of the same pair wrote last. It stores the body
    under the request key last, with its facts basis (`_stored_basis`)."""
    with phase("locate_roots"):
        located = locate_roots(prepared.resolved, source=source, cap=bounds.max_root_rows)
    price = run_price(prepared.working, located, bounds=bounds, ledger=stores.ledger)
    with permit(price):
        evaluated = _stored_run(prepared, located, source=source, stores=stores, bounds=bounds)
    stored = _record_run(evaluated, stores, permit=permit, trace_id=trace_id)
    facts = evaluated.facts
    with phase("record_facts"):
        record = _recorded_facts(facts, stored, stores)
    evaluation = replace(
        facts.evaluation,
        ref=stored.ref,
        tree={**facts.evaluation.tree, "frame": pair(stored.ref)},
        shape=facts.evaluation.shape.model_copy(
            update={
                **pair(stored.ref),
                "frame_content_version": stored.frame_content_version,
            }
        ),
        summary={
            **_with_record(facts.evaluation.summary, record),
            **pair(stored.ref),
            "frame_content_version": stored.frame_content_version,
        },
    )
    result = AnalysisResult(
        evaluation=evaluation,
        frame_content_version=stored.frame_content_version,
        output_digest=facts.output_digest,
        artifact_digest=stored.artifact_digest,
        roots=facts.roots,
        resolved_periods=resolved_periods(
            evaluation.tree,
            period=None
            if evaluation.resolved_periods is None
            else evaluation.resolved_periods.period,
            rule=None if evaluation.resolved_periods is None else evaluation.resolved_periods.rule,
        ),
        created=stored.created,
        recipe=stored.recipe,
        record=record,
    )
    body = result.body()
    with phase("write_answer"):
        stores.recipe_store.write_answer(
            AnswerRecord(
                request_key=prepared.key,
                spec_id=stored.ref.spec_id,
                content_version=stored.ref.content_version,
                body=body,
                facts_basis=_stored_basis(facts, record, minimal=_states_minimal(body)),
            )
        )
    return result, body


def _stored_run(
    prepared: PreparedAnalysis,
    located: Sequence[LocatedRoot],
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds,
) -> _Evaluated:
    """Read `located`, compute `prepared`'s tree, take its recipe and step list, and store its
    frame at the evaluated pair as its canonical frame and frame file through a deferred view
    of the artefact store (`doors.publish.store_published_frame`), recording nothing. The
    caller has the run's reservation, and the frames read and computed live only in this
    call, so what it returns has none of them.

    Raises:
        AnalysisRefused: The engine refuses the tree, or `op_spec_invalid` for a tree pinning a
            constant-price unit that names no deflation basis (`_refuse_pins_without_basis`),
            before anything is stored.
        AnalysisTooLarge: As `_evaluated` and `_recipe`.
    """
    computed = _evaluated(
        prepared.working,
        located,
        source=source,
        bounds=bounds,
        latest=prepared.latest,
        enrichment=stores.enrichment,
    )
    evaluation, roots = computed.evaluation, computed.roots
    _refuse_pins_without_basis(evaluation.tree)
    recipe = _recipe(evaluation, roots)
    steps = described_steps(evaluation, roots)
    run_warnings = _run_warnings(computed)
    with phase("store_frame"):
        stored = store_published_frame(
            frame=evaluation.frame,
            spec_id=evaluation.ref.spec_id,
            content_version=evaluation.ref.content_version,
            artifact_store=stores.artifact_store,
            site=stores.site,
            prepared_at=stores.now(),
        )
    return _Evaluated(
        facts=ComputedFacts.of(computed),
        recipe=recipe,
        steps=steps,
        stored=stored,
        run_warnings=run_warnings,
    )


MINIMAL_SUMMARY = "minimal_summary"
"""The member of an answer's facts basis a run sets when the answer's summary is cut to its
minimal envelope, which states no move facts, so a hit read without its summary embeds a
derived manifest stating none as one read with it does (`Answered`)."""


OVERLAP_UNCHECKED = "overlap_unchecked"
"""The member of an answer's facts basis a run sets when its check of what its sums count twice
failed, as when the graph did not answer. It is the one member of the basis of an answer whose
summary states no move facts."""

UNCHECKED_FOR = timedelta(minutes=15)
"""How long an answer marked `OVERLAP_UNCHECKED` is served before a request runs its tree again
(`Answered.recheck`)."""


def _states_minimal(body: Mapping[str, Any]) -> bool:
    """Whether `body`, an answer as computed, contains a summary reduced to its minimal envelope."""
    return envelope_kind(body["summary"]) == "minimal"


def _stored_basis(
    computed: ComputedFacts, record: RecordRead | None, *, minimal: bool
) -> Mapping[str, Any] | None:
    """`computed`'s facts basis, marked `OVERLAP_UNCHECKED` when its check failed,
    `MINIMAL_SUMMARY` when `minimal`, and
    `UNREADABLE_RECORD` with what its result copied from its roots when `record`, its
    record read back, is one this build cannot read."""
    unchecked = {OVERLAP_UNCHECKED: True} if computed.overlap_check == "failed" else {}
    basis = computed.facts_basis
    if basis is None:
        return unchecked or None
    marked = {**basis, **unchecked, **({MINIMAL_SUMMARY: True} if minimal else {})}
    if record is None or record.readable:
        return marked
    carried = carried_through(
        basis["carry"],
        {index: root.carried or CarriedFacts() for index, root in enumerate(computed.roots)},
    )
    return {**marked, UNREADABLE_RECORD: asdict(carried)}


def _recorded_facts(
    computed: ComputedFacts, stored: _StoredFrame, stores: AnalysisStores
) -> RecordRead | None:
    """Write the record of the move facts of `computed`'s frame, its top step's summary facts,
    for the frame file `stored` names, under the derived stamp, in place of the record under
    that stamp, a read of none for a result stating none
    (`VersionRecordWriter.store_derived_facts`). Return the record as stored after the write
    (`manifest_models.derived_frame_facts`), `None` when none stands this build reads. The
    last run to write under a stamp wins. Logs one `datasets_analysis_facts_record` line: `weak`,
    with `unread`, the roots with no facts whose file a later run may yet read
    (`ResolvedRoot.facts_unread`): a listed bare frame-layout Parquet file with no move facts
    row under the serving key (`move_facts_refill.refill_due`), or a rendering's file with
    none (`analysis_roots._linked_facts`); `full` when there is none; and
    `unwritten` when the version links no such file, so the next request of the answer does not find a
    record and may compute again.

    A failed write is logged and returns `None`: the frame stands and the answer states no
    move facts. The file keeps the record it had, which may be an older run's under the same
    stamp, which the derived manifest route then states; the next request of the answer checks
    that record against its roots (`_record_stands`) and computes again when it does not stand.
    """
    ref = stored.ref
    try:
        write = stores.version_writer.store_derived_facts(
            subject_id=ref.spec_id,
            content_version=ref.content_version,
            artifact_digest=stored.artifact_digest,
            move_facts=facts_row(
                artifact_digest=stored.artifact_digest,
                key=FactsKey(stamp=stores.facts_stamp, judged=DERIVED_JUDGED),
                facts=computed.evaluation.summary.get("move_facts"),
            ),
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "datasets_analysis_facts_record_failed spec_id=%s content_version=%s",
            ref.spec_id,
            ref.content_version,
            exc_info=True,
        )
        return None
    unread = sum(1 for root in computed.roots if root.facts_unread)
    outcome = "unwritten" if write.updated == 0 else "weak" if unread else "full"
    logger.info(
        "datasets_analysis_facts_record outcome=%s spec_id=%s content_version=%s unread=%d",
        outcome,
        ref.spec_id,
        ref.content_version,
        unread,
        extra={
            JSON_FIELDS_ATTR: {
                "event": "datasets_analysis_facts_record",
                "outcome": outcome,
                "spec_id": ref.spec_id,
                "content_version": ref.content_version,
                "unread": unread,
            }
        },
    )
    return derived_frame_facts(
        write.stored,
        subject_id=ref.spec_id,
        artifact_digest=stored.artifact_digest,
        written=True,
    )


def run_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> AnalysisResult:
    """Prepare, compute and store `request`'s tree. See the module docstring.

    Raises:
        AnalysisRefused: The engine refuses the tree.
        AnalysisPending: A root is still building.
        SeveralMembers, FrameUnavailable, AnalysisTooLarge: As their docstrings say.
    """
    prepared = prepare_analysis(request, source=source, bounds=bounds, trace_id=trace_id)
    return run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )


# --- Verification --------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class UnavailableRoot:
    """A root a verification cannot read at the version it names: the Datasets code a run
    refuses it with (`artifact_expired` once its stored frame or file has aged out,
    `snapshot_revoked` once its version is taken down), and why. A root that pins a file
    includes `pinned`, the file it pins, and the refusal's `fix`: the one a `FrameUnavailable`
    names, and for a version taken down the `newest` advice (`pin_fix`), since no fetch of the
    version it names answers. Both are `None` for a root that pins none."""

    spec_id: str
    content_version: str
    code: str
    reason: str
    fix: Mapping[str, Any] | None = None
    pinned: str | None = None

    @classmethod
    def of(
        cls, refused: FrameUnavailable | SnapshotRevoked, *, pinned: str | None
    ) -> UnavailableRoot:
        """The root `refused` names, whose request root pins the file `pinned`."""
        if isinstance(refused, SnapshotRevoked):
            return cls(
                spec_id=refused.id,
                content_version=refused.content_version,
                code=refused.code,
                reason=str(refused),
                fix=None
                if pinned is None
                else pin_fix(refused.id, refused.content_version, "newest"),
                pinned=pinned,
            )
        return cls(
            spec_id=refused.spec_id,
            content_version=refused.content_version,
            code=refused.code,
            reason=refused.reason,
            fix=None if pinned is None else refused.fix,
            pinned=pinned,
        )


type VerifyOutcome = Literal[
    "same", "rendering_unproven", "different", "not_stored", "roots_unavailable"
]


@dataclass(frozen=True, kw_only=True)
class Verification:
    """What `verify_analysis` found. `frame` and `frame_content_version` are the pair the
    computation named and its frame's `cv_`, `None` when a root could not be read or the
    computation was refused. `stored` and `stored_frame_content_version` are the pair compared
    with and the `cv_` of the frame stored under it, `None` when no frame file is served there;
    `stored_execution_identity` is the execution identity its recipe records.
    `stored_output_digest` is the stored frame's output digest, read when the two `cv_`s
    differ, else `None`. `execution_identity` is the engine's that computed `frame`.
    `refusal_code` and `refusal_reason` are the refusal the computation met, the engine's code
    or `over_ceiling` with its ceiling kind, else `None`. `unproven_roots` are the dataset
    pairs of the roots an expanded recipe marks `RENDERING_SHARED`, whatever the outcome, empty
    when the tree could not be planned. See `verify_analysis` for the outcome."""

    outcome: VerifyOutcome
    frame: FrameRef | None
    frame_content_version: str | None
    output_digest: str | None
    stored: FrameRef | None
    stored_frame_content_version: str | None
    stored_output_digest: str | None
    stored_execution_identity: str | None
    execution_identity: dict[str, str]
    refusal_code: str | None
    refusal_reason: str | None
    unavailable_roots: tuple[UnavailableRoot, ...]
    unproven_roots: tuple[tuple[str, str], ...]

    def body(self) -> dict[str, Any]:
        """The 200 body of `POST /api/datasets/analysis` with `verify` set
        (`doors.analysis.AnalysisVerified`)."""
        return {
            "status": "verified",
            "outcome": self.outcome,
            "frame": None if self.frame is None else pair(self.frame),
            "frame_content_version": self.frame_content_version,
            "output_digest": self.output_digest,
            "stored": None if self.stored is None else pair(self.stored),
            "stored_frame_content_version": self.stored_frame_content_version,
            "stored_output_digest": self.stored_output_digest,
            "stored_execution_identity": self.stored_execution_identity,
            "execution_identity": self.execution_identity,
            "refusal_code": self.refusal_code,
            "refusal_reason": self.refusal_reason,
            "unavailable_roots": [
                {
                    "spec_id": root.spec_id,
                    "content_version": root.content_version,
                    "code": root.code,
                    "reason": root.reason,
                    **({} if root.fix is None else {"fix": dict(root.fix)}),
                }
                for root in self.unavailable_roots
            ],
            "unproven_roots": [
                {"spec_id": spec_id, "content_version": content_version}
                for spec_id, content_version in self.unproven_roots
            ],
        }


class _Unavailable:
    """Every root a verification cannot read, each named once by its pair and the file it pins,
    in the order met."""

    def __init__(self) -> None:
        self._roots: dict[tuple[str, str, str | None], UnavailableRoot] = {}

    def add(self, refused: FrameUnavailable | SnapshotRevoked, *, pinned: str | None) -> None:
        """Name the root `refused` names, whose request root pins the file `pinned`."""
        root = UnavailableRoot.of(refused, pinned=pinned)
        self._roots.setdefault((root.spec_id, root.content_version, root.pinned), root)

    def __bool__(self) -> bool:
        return bool(self._roots)

    def roots(self) -> tuple[UnavailableRoot, ...]:
        return tuple(self._roots.values())


type _Staged = tuple[PlannedRoot, LocatedRoot | RenderNeeded]
"""A planned root of a verification, located from records, or beside the `RenderNeeded` that
resolves it reading a column or rendering (`_staged_roots`)."""


def _needed_key(needed: RenderNeeded, planned: PlannedRoot) -> tuple[object, ...]:
    """What makes two roots a render resolves one root of the run: the rendering of the
    version they render and the file their request roots pin, which make one record a run
    merges (`_merge_key`), however the request roots spell it. A rendering is made in memory
    once per key (`_made_in_memory`), so it is counted and priced once, at the largest `rows`
    a root under the key names (`_bounded`). Roots whose options wait on their version's
    statistical variables (`StatVarsNeeded`) are keyed by the version, their options before
    any implied sum and the pin. Each names the fewest rows the records say it can be read
    with (`StatVarsNeeded.rows`), so the bound before any column is read refuses no tree the
    run computes. `_computed_again` bounds them again under exact keys once their `stat_var`
    columns are read (`_stat_vars_read`), before any frame is read (`_computed_under`)."""
    pin = planned.root.artifact_digest
    if isinstance(needed, StatVarsNeeded):
        return (
            "stat_vars",
            needed.spec_id,
            needed.content_version,
            rfc8785.dumps(needed.options),
            pin,
        )
    return ("render", needed.spec_id, needed.content_version, rfc8785.dumps(needed.options), pin)


def _bounded(staged: Sequence[_Staged], *, cap: int) -> None:
    """Refuse `staged` when its roots will contain more than `cap` rows: a located root's recorded
    rows, once for the roots `merged_roots` makes one (`_merge_key`), and the roots a column
    read or render resolves, once per `_needed_key`, at the largest rows a `RenderNeeded` under
    the key names.

    Raises:
        AnalysisTooLarge: The roots will have more than `cap` rows.
    """
    rows: dict[tuple[object, ...], int] = {}
    for planned, held in staged:
        if isinstance(held, RenderNeeded):
            key = _needed_key(held, planned)
            rows[key] = max(rows.get(key, 0), held.rows)
        else:
            rows.setdefault((_merge_key(held),), held.rows or 0)
    recorded = sum(rows.values())
    if recorded > cap:
        raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=recorded, cap=cap)


@dataclass(frozen=True, kw_only=True)
class VerificationCharge:
    """How a verification prices its reservations (`verify_analysis`). `cap` is the most its
    caller's class may reserve (`pricing.class_cap`), `None` where no ledger bounds it. `reserve`
    takes a reservation of the price it is given."""

    cap: int | None
    reserve: Callable[[Price], AbstractContextManager[object]]


UNPRICED = VerificationCharge(cap=None, reserve=lambda _price: nullcontext())
"""A verification charge for a caller with no ledger: it reserves nothing."""


def _verification_ask(
    working: Mapping[str, Any],
    staged: Sequence[_Staged],
    *,
    bounds: AnalysisBounds,
    charge: VerificationCharge,
) -> Price:
    """The price of a verification's computation of `working` over `staged`, its roots
    located or planned once their statistical variables are read, priced as a run's (`pricing.analysis`):
    each located root's read, once per root the run reads (`_merge_key`), and each in-memory
    rendering at its charge (`RenderNeeded.charge`) once per rendering (`_needed_key`),
    the most when two roots share one, since every root is alive while the tree computes,
    with the engine term over their rows (`RenderNeeded.rows`).

    Raises:
        CapacityOverCeiling: `bytes`, when the price passes `charge.cap`.
    """
    reads: dict[tuple[object, ...], pricing.RootRead] = {}
    for planned, held in staged:
        if isinstance(held, RenderNeeded):
            assert not isinstance(held, StatVarsNeeded), "StatVars are read before pricing"
            key = _needed_key(held, planned)
            read = pricing.RootRead(rows=held.rows, held=held.charge)
            known = reads.get(key)
            if known is None or (known.held, known.rows) < (read.held, read.rows):
                reads[key] = read
        else:
            reads.setdefault((_merge_key(held),), *root_reads([held]))
    return pricing.analysis(
        roots=list(reads.values()),
        steps=tree_steps(working, _staged_rows(working, staged)),
        max_join_rows=bounds.max_join_rows,
        cap=charge.cap,
        kind=pricing.PriceKind.verification,
    )


def _staged_rows(working: Mapping[str, Any], staged: Sequence[_Staged]) -> list[int | None] | None:
    """The most rows each root of `working` is read with, by its index: a root a render
    resolves at its `RenderNeeded.rows`, a located root at its recorded rows. `None`
    when `staged` leaves a root of `working` out, as it does a root found unavailable, since
    its entries then differ from the tree's root indices."""
    roots = set(_roots_under(working)) if working else set()
    if len(staged) != len(roots):
        return None
    return [held.rows for _, held in staged]


def _staged_roots(
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    trace_id: str | None,
    unavailable: _Unavailable,
    cap: int,
) -> list[_Staged]:
    """Each root resolved at the version it names with renders deferred and located, reading
    no frame, in `roots`' order, beside the root it was planned as: a root whose options or
    version are known only once a column is read or a rendering made stays as the
    `RenderNeeded` that resolves it (`_stat_vars_read`, `_made_in_memory`). A root that
    cannot be read
    (`ROOT_UNAVAILABLE`) is added to `unavailable` and the rest are still resolved. The
    refusals the records decide come here, before any reservation: the source's (a
    rendering's stored render plan, a frame1 document past its decode bound) and the root-row
    bound (`_bounded`).

    Raises:
        AnalysisTooLarge: The roots will have more than `cap` rows.
        OverCeilingError: As `RootSource.locate`, or a deferred rendering's bounds.
    """
    staged: list[_Staged] = []
    for root in roots:
        try:
            located = source.locate(_resolve(root, source=source, latest=False, trace_id=trace_id))
        except RenderNeeded as needed:
            staged.append((root, needed))
            continue
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused, pinned=root.root.artifact_digest)
            continue
        staged.append((root, located))
    _bounded(staged, cap=cap)
    return staged


def _stat_vars_read(
    staged: Sequence[_Staged], *, source: RootSource, unavailable: _Unavailable
) -> list[_Staged]:
    """`staged` with each root waiting on its version's statistical variables resolved, in order: its
    `stat_var` column read under a separate reservation (`StatVarsNeeded.read`,
    `pricing.stat_var_read`), and the root resolved again from records with nothing, then
    located, or left as the `RenderNeeded` its statistical variables name, whose plan its records gave. A
    root that cannot be read is added to `unavailable`.

    Raises:
        CapacityOverCeiling: `bytes`, a column read's price passes the caller's class cap.
        MintBackpressure: A column read's reservation cannot be taken now.
        OverCeilingError: As the column read's bounds and a deferred rendering's.
    """
    counted: list[_Staged] = []
    for planned, held in staged:
        if isinstance(held, StatVarsNeeded):
            again = _read_needed(planned, held, source=source, unavailable=unavailable)
            if again is not None:
                counted.append((planned, again))
        else:
            counted.append((planned, held))
    return counted


class _ResolveAgain(Exception):
    """An in-memory rendering's fold refused the sum the planner implied for its root, which
    its source keeps (`RenderNeeded.read`), so the verification resolves its roots again from
    records, reading that root unsummed. Each time one source keeps one more refused sum, and
    a root whose sum is refused implies none, so a verification resolves again at most once
    per implied sum."""


def _made_in_memory(
    staged: Sequence[_Staged], *, source: RootSource, unavailable: _Unavailable
) -> list[tuple[PlannedRoot, LocatedRoot]]:
    """`staged`, each root a rendering resolves made in memory from the plan its records gave
    (`RenderNeeded.read`) and located, reading no record, each beside the root it was planned
    as, in order. Roots of one rendering and pin (`_needed_key`) share the rendering made for
    the first of them. The caller has the verification's reservation, which prices each
    rendering once. A root that cannot be read is added to `unavailable`.

    Raises:
        _ResolveAgain: A rendering's fold refused the sum the planner implied.
        AssertionError: A rendering made still needs a render, which a source rendering in
            memory never asks for.
    """
    located: list[tuple[PlannedRoot, LocatedRoot]] = []
    made_once: dict[tuple[object, ...], ResolvedRoot] = {}
    for planned, held in staged:
        if not isinstance(held, RenderNeeded):
            located.append((planned, held))
            continue
        assert held.read is not None, "a source that defers a rendering says how to make it"
        try:
            key = _needed_key(held, planned)
            made = made_once.get(key)
            if made is None:
                made = held.read()
                if made is None:
                    raise _ResolveAgain()
                made_once[key] = made
            located.append((planned, source.locate(_marked(planned, made))))
        except RenderNeeded:
            raise AssertionError(
                f"root {held.spec_id} {held.content_version} still needs a render once rendered"
            ) from None
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused, pinned=planned.root.artifact_digest)
    return located


def _read_needed(
    planned: PlannedRoot, needed: StatVarsNeeded, *, source: RootSource, unavailable: _Unavailable
) -> LocatedRoot | RenderNeeded | None:
    """`needed` resolved through its `read` and located, the `RenderNeeded` that read names in
    its place, or `None` once the root is added to `unavailable`."""
    assert needed.read is not None, "a source that defers a read says how to resolve it"
    try:
        resolved = needed.read()
        assert resolved is not None, "a StatVars read resolves its root or names its rendering"
        return source.locate(_marked(planned, resolved))
    except RenderNeeded as rendering:
        return rendering
    except ROOT_UNAVAILABLE as refused:
        unavailable.add(refused, pinned=planned.root.artifact_digest)
        return None


def _distinct_roots(located: Sequence[tuple[PlannedRoot, LocatedRoot]]) -> list[LocatedRoot]:
    """`located`, the roots `merged_roots` makes one read once, in the order first met."""
    first: dict[bytes, LocatedRoot] = {}
    for _, root in located:
        first.setdefault(_merge_key(root), root)
    return list(first.values())


def _read_every_root(
    located: Sequence[LocatedRoot], *, source: RootSource, cap: int, unavailable: _Unavailable
) -> list[Frame]:
    """The frames of `located`, read in turn, as `_read_roots` reads them. A root whose frame
    is gone is added to `unavailable` and the rest are still read, so each is named. Once
    `unavailable` names a root, from this read or from resolving, no frame is kept, since
    nothing is computed: each frame read is dropped before the next read.

    Raises:
        AnalysisTooLarge: The roots read have more than `cap` rows.
    """
    frames: list[Frame] = []
    read = 0
    for root in located:
        try:
            frame = source.read(root)
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(
                refused, pinned=None if root.pinned is None else root.pinned.artifact_digest
            )
            frames.clear()
            continue
        read += frame.num_rows
        if read > cap:
            raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=read, cap=cap)
        if not unavailable:
            frames.append(frame)
        del frame
    return frames


def matched_root_variables(
    records: Sequence[Mapping[str, Any]], computed: Computed | ComputedFacts
) -> dict[int, frozenset[str]] | None:
    """The `stat_var` values of each root of a stored recipe, by its index in the stored tree,
    taken from the root the computation read under the same record, or `None` when a record
    has no such root. The run numbers its roots in its order (`_renumbered`), which need
    not be the stored one, and verification and the recipe replay
    (`recipe_replay.replay_recipe`) both match by this. Records are matched without their
    `frame` pair, which a stored run may have named under an earlier derivation of
    `analysis_roots.frame_ref_for`.

    A record matches the root read under the identity roots are merged by
    (`recipe_store.root_merge_key`), else the first read under the members the runner records
    (`recipe_store.ROOT_RECORD_MEMBERS`). Archived replay reads the stored records themselves,
    so each stored root matches the root read under its record, and two copies of one
    record naming two files each match theirs. A run of the route records only the members
    the runner writes, so a stored root with the `read_options` the recipe sweep recorded
    (`root_options.READ_OPTIONS`) or a copied `artifact_digest` matches the root read under its
    runner members. Members neither identity has, such as a mint record's `stat_var_count`,
    name how a root was judged and are left out."""

    def unnamed(record: Mapping[str, Any]) -> bytes:
        return root_merge_key({key: value for key, value in record.items() if key != "frame"})

    def recorded(record: Mapping[str, Any]) -> bytes:
        return unnamed({key: record[key] for key in ROOT_RECORD_MEMBERS if key in record})

    read = [(unnamed(root.record), recorded(root.record)) for root in computed.roots]
    variables: dict[int, frozenset[str]] = {}
    for index, record in enumerate(records):
        exact, runner = unnamed(record), recorded(record)
        at = next((at for at, (held, _) in enumerate(read) if held == exact), None)
        if at is None:
            at = next((at for at, (_, held) in enumerate(read) if held == runner), None)
        if at is None:
            return None
        variables[index] = computed.root_variables[at]
    return variables


def _stored_minted_names(
    stores: AnalysisStores, ref: FrameRef, computed: Computed | ComputedFacts
) -> Mapping[str, str] | None:
    """The minted variables of the frame stored under the pair `ref`, named by its stored
    recipe's tree over the variables of the roots `computed` read
    (`output_digest.minted_variable_names`), or `None` when the pair has no recipe or a
    recipe root matches no root read. Reads records only."""
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    if recipe is None:
        return None
    body: Mapping[str, Any] = recipe.body
    variables = matched_root_variables(body["roots"], computed)
    if variables is None:
        return None
    return minted_variable_names(body["tree"], variables)


def _recorded_execution_identity(stores: AnalysisStores, ref: FrameRef) -> str | None:
    """The execution identity the recipe stored under the pair `ref` records, `None` when it
    records none."""
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    identity = None if recipe is None else recipe.body.get("execution_identity")
    return identity if isinstance(identity, str) else None


def _refusal_of(
    refused: AnalysisRefused | AnalysisTooLarge | OverCeilingError,
) -> tuple[str, str]:
    """The code and reason a verification records for a refused computation."""
    if isinstance(refused, AnalysisTooLarge | OverCeilingError):
        return refused.code, f"{refused.ceiling_kind}: {refused}"
    return refused.refusal.code.value, refused.refusal.message


def verify_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    charge: VerificationCharge = UNPRICED,
    trace_id: str | None = None,
) -> Verification:
    """Compute `request`'s tree again at the versions its roots name, past any stored answer,
    and compare it with the frame stored under the pair compared with: the tree's pair when
    the tree is a derived root, else the pair the computation names, or failing a frame there
    the pair a recipe of its replay key is stored under. Writes nothing: no frame, recipe,
    answer, version record or rendering (`analysis_roots.LiveRootSource` with `render` false).

    It runs in phases, and has at most one reservation at a time, each priced from records
    for one phase's peak, and nothing between them (`_computed_again`):

    1. With nothing, the tree is planned and its roots resolve with renders deferred and are
       located from records (`_staged_roots`), so every refusal the records decide comes first:
       a rendering's stored render plan, a frame1 document past its decode bound, and the rows
       the roots record past `bounds.max_root_rows`, a root whose options wait on its version's
       statistical variables counted once per request root and version.
    2. The `stat_var` column of each such version is read, each under a separate reservation
       (`pricing.stat_var_read`), and the root resolved again from records with nothing,
       its rendering planned (`_stat_vars_read`). The roots are bounded again with exact keys.
    3. With nothing, the computation is priced as a run's (`_verification_ask`): the base,
       each root read from a file, each rendering made in memory at its charge
       (`current.plan_unstored`), and the engine and join terms over their rows. A price past
       `charge.cap` raises `over_ceiling` (`bytes`) before any read.
    4. Under one reservation of that price (`charge.reserve`), taken only if any root will be
       read, each rendering is made in memory from its plan, reading no record
       (`_made_in_memory`), the roots are read and the tree is computed. The reservation hands
       on the computation's facts and no frame. A rendering whose fold refuses the sum the
       planner implied ends the reservation, and the roots resolve again from phase 1, that
       root unsummed (`_ResolveAgain`).
    5. With nothing, every root is resolved again from records (`_still_served`). A root
       taken down or aged out since it was staged makes the verification `roots_unavailable`,
       and the computed facts are dropped.
    6. With nothing, the records of the pair compared with are read, and the stored frames
       to compare with are planned: the pair's stored frame, read only for a pair recording no frame
       hash or when the `cv_`s differ and the output digest decides, and the replayed pair's
       when the computation's pair may serve no frame. They are read one after the other
       under one reservation priced on their links for the larger
       (`pricing.stored_frame_compare`) (`_verified`).

    Records can change between phases, as a root's frame ages out after its plan, and the later
    phase finds what it reads then: the root is unavailable, or the read refuses. Phase 5 finds
    a root taken down while the roots were read. A reservation that cannot be taken raises as
    it does, so a verification answers no outcome without the reservation its reads need, and
    one refused between phases discards only its computation, since it writes nothing.

    A refusal for capacity is no verdict on the computation, so it raises and the verification
    answers no outcome: a price past the class cap, a frame1 document past the decode bound,
    which the process derives from its flat charge (`render.Frame1PastDecodeBound`), and a
    frame past the fold ceiling, which it derives from its outside class's cap
    (`render.FoldPastCeiling`), each a `ledger.CapacityOverCeiling`, or a `MintBackpressure`. Only a refusal the computation's
    content decides becomes an outcome: the engine's, and the bounds the settings fix alike
    for every instance, never from its memory: `bounds.max_nodes`, `bounds.max_root_rows` and
    the rows the publish door stores.

    The outcome is:

    - `same`: the frame `cv_`s match, or the output digests do, and no expanded recipe marks
      a root `RENDERING_SHARED`. A stored run that named a root under an earlier derivation of
      `analysis_roots.frame_ref_for` wrote its minting steps' rows under other `ops_` ids, so
      its bytes differ from a reproducing computation's while its output digest, which names
      those variables by what was computed, matches.
    - `rendering_unproven`: they match as for `same`, but an expanded recipe marks a root
      `RENDERING_SHARED`, so its recorded options may be another request's, and which rendering
      the stored frame was computed from cannot be proved. Those roots are named in
      `unproven_roots`, and the comparison is kept in the `cv_` and digest fields. It does not
      sign the frame off as reproducing.
    - `different`: neither matches, or the computation is refused (the engine's refusal, or
      `over_ceiling` for roots or an output past their bounds, neither a capacity refusal)
      while a frame is stored under the pair compared with. The refusal is recorded in
      `refusal_code` and `refusal_reason`.
    - `roots_unavailable`: a root cannot be read at its version, its stored frame or file
      aged out or its version taken down, and nothing is computed. Every root is still
      resolved and read, the frames read dropped, so every such root is named in
      `unavailable_roots`, until the roots pass `bounds.max_root_rows`. Then `refusal_code` is
      `over_ceiling` and the roots past the bound are neither read nor named.
    - `not_stored`: no frame file is served at the pair compared with.

    Raises:
        SeveralMembers: As its docstring says.
        AnalysisTooLarge: The tree has more than `bounds.max_nodes` nodes.
        FrameUnavailable: A derived root has no stored recipe, or names a rendering this
            runner does not read.
        RecipeFrozen, RecipeNotMigrated: A derived root's recipe is one whose verdict refuses a
            run storing nothing (`_recipe_roots`): a body that is no recipe the runner reads,
            or one with a root that states a scope.
        SnapshotRevoked: The pair compared with is taken down.
        CapacityOverCeiling: `bytes` or `rows`, a refusal for capacity, as above,
            `render.Frame1PastDecodeBound` and `render.FoldPastCeiling` among them.
        MintBackpressure: A reservation cannot be taken now.
    """
    identity = asdict(current_execution_identity())
    named = (
        FrameRef(spec_id=request.tree.spec_id, content_version=request.tree.content_version)
        if isinstance(request.tree, DerivedRoot)
        else None
    )
    unavailable = _Unavailable()
    refusal: tuple[str, str] | None = None
    facts: ComputedFacts | None = None
    unproven: tuple[tuple[str, str], ...] = ()
    try:
        # Planning resolves filter values, so a label naming several codes refuses here
        # (`breakdown_label_ambiguous`).
        working, plan = _planned_request(request, source=source, bounds=bounds, stores_answer=False)
    except AnalysisRefused as refused:
        refusal = _refusal_of(refused)
    else:
        roots = plan.planned()
        unproven = tuple(plan.shared)
        while True:
            unavailable = _Unavailable()
            try:
                facts = _computed_again(
                    working,
                    roots,
                    source=source,
                    bounds=bounds,
                    charge=charge,
                    unavailable=unavailable,
                    trace_id=trace_id,
                )
            except _ResolveAgain:
                continue
            except CapacityOverCeiling:
                raise
            except (AnalysisRefused, AnalysisTooLarge, OverCeilingError) as refused:
                refusal = _refusal_of(refused)
            break
    return _verified(
        facts,
        named=named,
        stores=stores,
        permit=charge.reserve,
        unavailable=unavailable,
        refusal=refusal,
        identity=identity,
        unproven=unproven,
    )


def _computed_again(
    working: dict[str, Any],
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    charge: VerificationCharge,
    unavailable: _Unavailable,
    trace_id: str | None,
) -> ComputedFacts | None:
    """The facts of the tree `working` computed again over `roots`, or `None` when a root
    cannot be read, by phases 1 to 5 of `verify_analysis`: the roots staged from records
    with nothing (`_staged_roots`), their statistical variables read each under a separate reservation
    (`_stat_vars_read`), the computation priced from records with nothing
    (`_verification_ask`), computed under one reservation of that price (`_computed_under`),
    and every root resolved again from records with nothing (`_still_served`).

    Raises:
        _ResolveAgain: As `_made_in_memory`.
        As `_staged_roots`, `_stat_vars_read`, `_verification_ask`, `_computed_under` and
        `RootSource.resolve`.
    """
    staged = _staged_roots(
        roots, source=source, trace_id=trace_id, unavailable=unavailable, cap=bounds.max_root_rows
    )
    staged = _stat_vars_read(staged, source=source, unavailable=unavailable)
    _bounded(staged, cap=bounds.max_root_rows)
    if not staged:
        return None
    with charge.reserve(_verification_ask(working, staged, bounds=bounds, charge=charge)):
        facts = _computed_under(
            working, staged, source=source, bounds=bounds, unavailable=unavailable
        )
    if facts is None:
        return None
    _still_served(roots, source=source, trace_id=trace_id, unavailable=unavailable)
    return None if unavailable else facts


def _still_served(
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    trace_id: str | None,
    unavailable: _Unavailable,
) -> None:
    """Add to `unavailable` each of `roots` that cannot resolve from records at the
    version it names, read with nothing once the computation's reservation is given back.
    A root's version taken down or its file aged out while the roots were read (`ROOT_UNAVAILABLE`)
    is found here whether it was read from a file or made in memory, so a verdict never
    reports data unavailable from its roots. A root that resolves with a render deferred is
    still served, and nothing is read or rendered.
    """
    for root in roots:
        try:
            source.locate(_resolve(root, source=source, latest=False, trace_id=trace_id))
        except RenderNeeded:
            continue
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused, pinned=root.root.artifact_digest)


def _computed_under(
    working: dict[str, Any],
    staged: Sequence[_Staged],
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    unavailable: _Unavailable,
) -> ComputedFacts | None:
    """The facts of the tree `working` computed over `staged`, or `None` when a root cannot
    be read. The caller has the verification's reservation: each rendering is made in memory
    from its plan (`_made_in_memory`) and every frame is read under it, reading no record. The
    located roots, with any rendering made in memory, the root frames and the computed frame
    live only in this call, so what it returns has none of them.

    Raises:
        As `_made_in_memory`, `_read_every_root` and `_evaluated_frames`.
    """
    located = _made_in_memory(staged, source=source, unavailable=unavailable)
    if unavailable:
        # Nothing is computed, so the roots are read only to name every one that cannot be,
        # each merged root once, as the run reads it.
        _read_every_root(
            _distinct_roots(located),
            source=source,
            cap=bounds.max_root_rows,
            unavailable=unavailable,
        )
        return None
    working, merged = merged_roots(working, [root for _, root in located])
    frames = _read_every_root(
        merged, source=source, cap=bounds.max_root_rows, unavailable=unavailable
    )
    if unavailable:
        return None
    return ComputedFacts.of(
        _evaluated_frames(
            working, merged, frames, bounds=bounds, latest=False, codes=source.code_index
        )
    )


def _verified(
    facts: ComputedFacts | None,
    *,
    named: FrameRef | None,
    stores: AnalysisStores,
    permit: Permit,
    unavailable: _Unavailable,
    refusal: tuple[str, str] | None,
    identity: dict[str, str],
    unproven: tuple[tuple[str, str], ...],
) -> Verification:
    """The verification of the computation whose `facts` are given, or of none, against the
    frame stored under `named`, else the pair the computation names, else the pair a recipe
    of its replay key is stored under (`verify_analysis`). It has nothing: its records are
    read with nothing, and each pair compared with is read at most once, its frame hash and
    its output digest taken from that one read (`_compared_from_records`, `_decided`). The
    reads are planned from records before any is made and made one after the other under one
    reservation priced for the larger, so a computed pair recording no frame hash and the
    replayed pair read in its place have no more than either would alone. The output digest is
    taken only when the `cv_`s differ. With no computation, only `named` is compared with, by
    its frame `cv_` alone. A match answers `rendering_unproven` when `unproven` names a root an
    expanded recipe marks `RENDERING_SHARED`.

    Raises:
        SnapshotRevoked: The pair compared with is taken down.
        StoredFrameUnreadable: As `_read_stored`.
        OverCeilingError, MintBackpressure: The stored frame's read cannot be reserved, or its
            only readable copy is a frame1 document past the decode cap
            (`render.Frame1PastDecodeBound`).
    """
    frame_content_version = None if facts is None else facts.frame_content_version

    def compared_from_records(ref: FrameRef) -> _Compared:
        held = _held_file(stores, ref)
        if held is None:
            return None, None
        return _compared_from_records(
            stores,
            ref,
            recorded=held.recorded_frame_sha256,
            facts=facts,
            same_as=frame_content_version,
        )

    compared = named if named is not None or facts is None else facts.evaluation.ref
    own: _Compared = (None, None) if compared is None else compared_from_records(compared)
    replayed: tuple[FrameRef, _Compared] | None = None
    if facts is not None and named is None and (isinstance(own, _StoredRead) or own[0] is None):
        record = stores.recipe_store.read_replay(
            replay_key=_recipe_hashes(facts.evaluation, facts.roots)["replay_key"]
        )
        ref = (
            None
            if record is None
            else FrameRef(spec_id=record.spec_id, content_version=record.content_version)
        )
        if ref is not None and ref != compared:
            replayed = ref, compared_from_records(ref)
    reads = [
        planned
        for planned in (own, None if replayed is None else replayed[1])
        if isinstance(planned, _StoredRead)
    ]
    with (
        nullcontext()
        if not reads
        else permit(max((read.price for read in reads), key=lambda price: price.bytes))
    ):
        stored_cv, stored_digest = _decided(stores, own)
        if stored_cv is None and replayed is not None:
            compared = replayed[0]
            stored_cv, stored_digest = _decided(stores, replayed[1])
    stored_identity = None if compared is None else _recorded_execution_identity(stores, compared)
    outcome: VerifyOutcome
    if facts is None:
        if unavailable:
            outcome = "roots_unavailable"
        else:
            outcome = "not_stored" if stored_cv is None else "different"
        return Verification(
            outcome=outcome,
            frame=None,
            frame_content_version=None,
            output_digest=None,
            stored=named,
            stored_frame_content_version=stored_cv,
            stored_output_digest=None,
            stored_execution_identity=stored_identity,
            execution_identity=identity,
            refusal_code=None if refusal is None else refusal[0],
            refusal_reason=None if refusal is None else refusal[1],
            unavailable_roots=unavailable.roots(),
            unproven_roots=unproven,
        )
    if stored_cv is None:
        outcome = "not_stored"
    elif stored_cv == frame_content_version or stored_digest == facts.output_digest:
        outcome = "rendering_unproven" if unproven else "same"
    else:
        outcome = "different"
    return Verification(
        outcome=outcome,
        frame=facts.evaluation.ref,
        frame_content_version=frame_content_version,
        output_digest=facts.output_digest,
        stored=compared,
        stored_frame_content_version=stored_cv,
        stored_output_digest=stored_digest,
        stored_execution_identity=stored_identity,
        execution_identity=asdict(facts.evaluation.execution_identity),
        refusal_code=None,
        refusal_reason=None,
        unavailable_roots=(),
        unproven_roots=unproven,
    )


# --- The anchor ----------------------------------------------------------------------------------


class AnchorRequest(BaseModel):
    """`POST /api/datasets/analysis/anchor`: the roots and populations a latest period is
    taken over."""

    model_config = ConfigDict(extra="forbid")

    roots: list[
        Annotated[
            Annotated[SpecRoot, Tag("spec")] | Annotated[DatasetRoot, Tag("dataset")],
            Discriminator(_node_kind),
        ]
    ] = Field(min_length=1, max_length=DEFAULT_MAX_NODES)
    populations: list[dict[str, JsonValue]] = Field(min_length=1)
    latest: Latest = Field(
        default=False,
        description='as the analysis request\'s: false, true or "stored"',
    )


def parsed_populations(request: AnchorRequest) -> Populations:
    """The populations `request`'s rolling step counts over, parsed. A door parses them before
    it resolves any root (`run_anchor` parses them again), so a request they refuse reads no
    head and settles none.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for populations that do not parse.
    """
    try:
        return _POPULATIONS.validate_python(canonical_populations(request.populations))
    except (ValidationError, ValueError, KeyError, TypeError) as exc:
        raise AnalysisRefused(EngineRefusal.op_spec_invalid(detail=f"populations: {exc}")) from exc


def run_anchor(
    request: AnchorRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = _DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    ledger: ByteLedger | None = None,
    trace_id: str | None = None,
) -> tuple[ResolvedPeriods, list[ResolvedRoot]]:
    """The latest period of `request`'s roots over its populations, storing nothing. The roots
    are read under the root-row bound a run reads its roots under (`bounds.max_root_rows`),
    and under `permit` of what their reads have (`run_price` of a tree of no verb), refused
    past the cap of the caller's class on `ledger`.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved`, `rolling_grain_unsupported`, or
            `op_spec_invalid` for populations that do not parse.
        AnalysisPending: A root is still building.
        AnalysisTooLarge: The roots have more than `bounds.max_root_rows` rows.
    """
    parsed = parsed_populations(request)
    resolved = resolve_roots(
        [PlannedRoot(root=root) for root in request.roots],
        source=source,
        latest=request.latest,
        trace_id=trace_id,
    )
    located = locate_roots(resolved, source=source, cap=bounds.max_root_rows)
    with permit(run_price({}, located, bounds=bounds, ledger=ledger)):
        anchor = _anchor_over(parsed, resolved, located, source=source, cap=bounds.max_root_rows)
    return anchor, resolved


def _anchor_over(
    populations: Populations,
    resolved: Sequence[ResolvedRoot],
    located: Sequence[LocatedRoot],
    *,
    source: RootSource,
    cap: int,
) -> ResolvedPeriods:
    """The latest period of `populations` over the frames of `located`, read here under the
    caller's reservation, so they are freed when this returns, before it is given back."""
    frames = _read_roots(located, source=source, cap=cap)
    return latest_period(
        populations,
        [
            (root.frame.spec_id, admit(frame, content_version=root.frame.content_version))
            for root, frame in zip(resolved, frames, strict=True)
        ],
    )


__all__ = [
    "ANSWER_FORMAT",
    "PIN_ADVICE",
    "ROOT_MINT_OPTIONS",
    "ROOT_UNAVAILABLE",
    "STORED",
    "UNPRICED",
    "AnalysisBounds",
    "AnalysisPending",
    "AnalysisRecipeInvalid",
    "AnalysisRequest",
    "AnalysisResult",
    "AnalysisStoreDiverges",
    "AnalysisStores",
    "AnalysisTooLarge",
    "AnchorRequest",
    "Answered",
    "Computed",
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
    "PlannedRoot",
    "PreparedAnalysis",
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
    "UnavailableRoot",
    "Verification",
    "VerificationCharge",
    "answer_prepared",
    "answered_prepared",
    "column_for",
    "compute_analysis",
    "described_steps",
    "left_out_of",
    "matched_root_variables",
    "merged_roots",
    "overlap_policy_key",
    "parsed_populations",
    "plan_roots",
    "prepare_analysis",
    "request_key",
    "resolve_roots",
    "resolved_periods",
    "role_columns",
    "run_analysis",
    "run_anchor",
    "run_prepared",
    "stored_answer",
    "stored_answered",
    "stored_heads",
    "verify_analysis",
]
