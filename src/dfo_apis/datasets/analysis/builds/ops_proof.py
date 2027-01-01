"""The proof that a legacy `ops_` recipe computes an identity version 2 derived dataset, and
the run that writes it (`stores.database.ops_proofs`).

A recipe is proven by its normal form, since many `ops_` ids share one. Its roots are mapped
first: each root names a dataset version (`replay_verdict.Replayable`), and its dataset maps to
the version 2 dataset `datasets.id_map` gives it with kind `spec_v1`, or to itself when the
registry records it at identity version 2. A bare old id maps to the dataset that keeps the group
totals of the parties it opens, so a root that asked for none maps to that dataset's definition with
`party_totals` `left_out` (`_parent`). Each mapped dataset must have a head that is fresh
under the release the proof runs on (`staleness.holds_under`), read for the lines its definition
gives (`stored_inputs.input_lines`) and the columns of its frame as the derived build reads it, summed
over its slots as `tree.calculation_plan` states: its role columns (`planning.role_columns`),
which name each column a step states, and every column, which a rolling population binds.

Two checks follow, and both must pass:

1. Structure (`ops_decompile.structural_proof`): the decompiled definition, compiled again,
   has the legacy tree's engine normal form with each root and rolling population re-pointed,
   so a later release counts the latest period over the same observation groups on both.
2. Rows (`rows_digests`): the legacy tree read live (`live_recipe`) and the definition's tree
   are computed by the analysis runner (`computing.compute_analysis`) over the mapped datasets'
   heads, and their output digests (`out_`), less the columns no version stores, must be equal
   on this release. Each tree runs as its own service runs it. The legacy tree reads the
   columns each of its roots asked for and no other (`_RecipeSource`), and sums flow parties by
   version 1's rule. It reads a root without its group totals only where the root asked for that.
   The definition's tree reads the columns the derived build supplies for its
   steps (`StoredVersions.reading`), sums by the build's rule, and counts the years without a
   row that the build counts as zero (`absent_years`). So a recipe whose
   version 1 figures the build would change is unproven. This covers what check 1 leaves out:
   the roots' columns and enrichment and the order of the anchor roots.

`live_recipe` reads the legacy recipe as live mode does: every root and rolling population
re-pointed, and every literal period a rolling reference governs left out for a `latest` run
to fill from the heads, so a recipe recorded on an earlier latest period computes on today's
heads as a v2 `latest` build does.

A normal form leaves out what makes one stored recipe eligible and its sibling not: whether it
replays at all (`replay_verdict`), and the versions its roots read. So each stored recipe is
checked first (`ineligible`): a recipe that does not replay or does not decompile
(`ops_decompile.decompile`, which also refuses two root records naming one dataset at two
versions, anchor roots included) is unproven with its reason. Check 1 then runs on every
recipe, with this run's inputs.

A proof binds its identity (`proof_identity`): the checks, the normal form, the root map, the
target dataset, the head each mapped dataset was read at, the graph release and the live mode.
`OpsProver` remembers a proof by that identity within one run, so recipes of one normal form
over unchanged heads share one rows check, and a head that moves within the run gives another
identity and another rows check. No proof is reused across runs: each run checks rows again.

`OpsProver` registers each proven definition and writes one `datasets.ops_proof` row per normal
form, an insert-only ledger that the normal form was once proven to that dataset, which
`ops_proofs.insert_proven_mapping` joins on. A stored row naming another dataset than the one
proven now stands, and the recipe is unproven as `proof_target_moved` with nothing registered,
so an operator sees it. An `ops_` id is proven when every stored recipe of its frames is proven
to one dataset. A recipe the runner or the grouping refuses (a root rendering it does not
reproduce, a missing, unsettled or frozen root recipe, a sum that sums nothing, a reshape
refusal, or a tree, read or output past a ceiling) is unproven with its reason, and the run
goes on.

`write_redirects` writes the `ops` mapping of each proven `ops_` id in the run that proved it:
it locks the id's recipes, confirms they are the ones the run proved (`recipes_identity`), and
writes the mapping (`ops_proofs.insert_proven_mapping`). Nothing else writes an `ops` mapping.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

import rfc8785
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UnitCell
from dfo_spec_kit.identity import IdentityError

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.evaluate import data_roots
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.recipe import (
    derived_nodes,
    normal_form,
    normal_form_hash,
    rolling_places,
)
from dfo_analysis_engine.verbs.leave_out import with_coverage
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, enrichment_role, type_column
from dfo_apis.datasets.analysis.builds.inputs_again import read_inputs_again
from dfo_apis.datasets.analysis.builds.ops_decompile import (
    Held,
    HeldReason,
    MappedRoot,
    Proven,
    both_sides,
    decompile,
    structural_proof,
)
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, compute_plan
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, input_lines
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.summed_frames import grouped_frame
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.builds.version_frames import without_columns
from dfo_apis.datasets.analysis.recipes.forms import PINNED_FILE
from dfo_apis.datasets.analysis.recipes.output_digest import minted_variable_names, output_digest
from dfo_apis.datasets.analysis.recipes.replay_verdict import Replayable, replay_verdict
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import leave_out_entries, role_columns
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    AnalysisTooLarge,
    DerivedRoot,
    LocatedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    ResolvedRoot,
    RootRecipeMissing,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.serving.builds.staleness import ServingRelease, holds_under
from dfo_apis.datasets.serving.builds.unstated_parties import parties_read_with_totals
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import ops_proofs, v2_versions
from dfo_apis.stores.database.ops_proofs import OpsProof, StoredRecipe
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import IdMapping
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.registry import V2Stored, store_v2_definition
from dfo_apis.stores.specs.v2 import IdentityRules, prepare_definition
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.materialise.output.reshape import ColumnUnknownError, RollupNotSummableError
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError

PROOF_CHECKS = "18"
"""The version of the checks `OpsProver` runs, part of each proof's identity
(`proof_identity`) and written into the `admin prove-ops` report (`proof_checks`). It changes
whenever a check does: "2" compares rolling populations, holds inputs that map together, and
checks each stored recipe before its normal form's proof counts; "3" states the identity of
the recipes each `ops_` id was proven by; "4" reads the legacy recipe live (`live_recipe`),
checks every root record's version, anchor roots included, and keys each proof by its
identity within one run; "5" computes both trees over the columns the derived build supplies
(`StoredVersions.reading`); "6" computes the legacy tree over the columns its own roots asked
for; "7" refuses the definition's sum over places or parties that share
amounts; "8" computes that sum, so the definition's rows compare with the legacy tree's; "9"
reads a rank that states no aggregation as the sum or mean of each line's one value; "10" reads a
legacy root without its group totals only where the root asked for that, and the definition's as the
derived build does; "11" reads a rank that states no window and no aggregation as the rank of the one
year its input has, and holds it where that is not known; "13" reads a root that states the sum of
its statistical variables as one that states none; "14" reads a filter on a level of place; "15" reads
a sum that leaves members out, by what each covers on this release; "16" counts a year without a
row as zero in the definition's rows, as the derived build does; "17" writes a call that does what
several steps of a definition do as those steps; "18" maps a root read without its group totals to
the dataset that leaves them out, and writes a rank, a growth or a pairing of two lines over the sum
that it reads."""

PROOF_MODE = "live"
"""The mode a proof's rows check reads its inputs in: each at its dataset's head, every rolling
literal filled from them, as a v2 `latest` build reads them."""


class ProofReason(StrEnum):
    """Why a recipe or an `ops_` id is not proven, beside the structural `HeldReason`s."""

    RECIPE_MISSING = "recipe_missing"
    NOT_REPLAYABLE = "not_replayable"
    NORMAL_FORM_MISMATCH = "normal_form_mismatch"
    INPUT_UNBUILT = "input_unbuilt"
    INPUT_UNREADABLE = "input_unreadable"
    RUN_REFUSED = "run_refused"
    ROOT_RENDERING_UNREADABLE = "root_rendering_unreadable"
    ROOT_RECIPE_MISSING = "root_recipe_missing"
    RECIPE_NOT_MIGRATED = "recipe_not_migrated"
    RECIPE_FROZEN = "recipe_frozen"
    DEFINITION_NOT_BUILDABLE = "definition_not_buildable"
    RESHAPE_REFUSED = "reshape_refused"
    ROWS_DIFFER = "rows_differ"
    OVER_CEILING = "over_ceiling"
    TARGET_COLLIDED = "target_collided"
    PROOF_TARGET_MOVED = "proof_target_moved"
    SEVERAL_TARGETS = "several_targets"


class Redirect(StrEnum):
    """What `admin prove-ops --map` did for one proven `ops_` id: what `write_redirects`
    wrote, or, for an id the rehearsal leaves unmapped, which it does not write, `held`, and
    `held_mapped` when the map already has an `ops` redirect of it."""

    LOADED = "loaded"
    ALREADY_PRESENT = "already_present"
    RECIPES_CHANGED = "recipes_changed"
    UNPROVEN = "unproven"
    CONFLICTING = "conflicting"
    HELD = "held"
    HELD_MAPPED = "held_mapped"


REFUSED = frozenset(
    {Redirect.RECIPES_CHANGED, Redirect.UNPROVEN, Redirect.CONFLICTING, Redirect.HELD_MAPPED}
)
"""The `Redirect` outcomes after which `admin prove-ops --map` exits 1: a write refused for a
proven `ops_` id the rehearsal maps, or an id the rehearsal leaves unmapped that an earlier
run's redirect still names (`held_mapped`), which stays, since a redirect is kept as written,
for an operator to judge."""


# The runner's and the grouping's refusals of one recipe, with the reason each leaves it
# unproven. An engine refusal is `RUN_REFUSED`.
_REFUSALS: dict[type[Exception], ProofReason] = {
    RootRenderingUnreadable: ProofReason.ROOT_RENDERING_UNREADABLE,
    RootRecipeMissing: ProofReason.ROOT_RECIPE_MISSING,
    RecipeNotMigrated: ProofReason.RECIPE_NOT_MIGRATED,
    RecipeFrozen: ProofReason.RECIPE_FROZEN,
    DefinitionNotBuildable: ProofReason.DEFINITION_NOT_BUILDABLE,
    RollupNotSummableError: ProofReason.RESHAPE_REFUSED,
    ColumnUnknownError: ProofReason.RESHAPE_REFUSED,
    QueryOptionsInvalid: ProofReason.RESHAPE_REFUSED,
    CapabilityUnavailable: ProofReason.RESHAPE_REFUSED,
    AnalysisTooLarge: ProofReason.OVER_CEILING,
    OverCeilingError: ProofReason.OVER_CEILING,
    # A type the graph did not give tells nothing of the recipe, so `OpsProver.prove` reads it again.
    GraphReadError: ProofReason.INPUT_UNREADABLE,
}
_REFUSED = tuple(_REFUSALS)


class _TargetMoved(Exception):
    """The normal form's stored proof names another dataset than the one proven now, raised
    to roll back the registration."""


def _refusal_reason(exc: Exception) -> ProofReason:
    return next(reason for kind, reason in _REFUSALS.items() if isinstance(exc, kind))


@dataclass(frozen=True, slots=True)
class Unproven:
    """A recipe, or an `ops_` id, with no proof: `reason` (a `HeldReason` or a
    `ProofReason`), found at `at`."""

    reason: str
    at: str


def _is_unread(proof: object) -> bool:
    return isinstance(proof, Unproven) and proof.reason == ProofReason.INPUT_UNREADABLE


@dataclass(frozen=True, slots=True)
class Inputs:
    """What a recipe's roots map to: each legacy root dataset's `MappedRoot`, and the head
    version of each mapped dataset."""

    roots: Mapping[str, MappedRoot]
    heads: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class OpsOutcome:
    """The outcome of one `ops_` id: the dataset its recipes are proven to and the identity of
    those recipes (`recipes_identity`), or why not."""

    ops_id: str
    dataset_id: str | None = None
    unproven: Unproven | None = None
    recipes: str | None = None


@dataclass(kw_only=True)
class _RecipeSource:
    """`RootSource` over `source`, whose one stored recipe is `body`. Its frames have the
    enrichment columns the root's record asked for, and its group totals unless the record left them
    out (`StoredVersions.asked_for`), as version 1 read them."""

    source: StoredVersions
    body: Mapping[str, Any]

    @property
    def code_index(self) -> Any:
        return self.source.code_index

    def resolve(self, root: Any, **options: Any) -> ResolvedRoot:
        return self.source.resolve(root, **options)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return self.source.locate(root)

    def read(self, root: LocatedRoot) -> Frame:
        """The frame of `root` as its record asked for it.

        Raises:
            RootRenderingUnreadable: No record reads the dataset, or two read it with different
                columns or group totals.
        """
        asked = {
            (
                frozenset(record["options"].get("columns") or ()),
                bool(record["options"].get("without_party_totals")),
            )
            for record in self.body["roots"]
            if record["dataset"] == root.dataset.model_dump()
        }
        if len(asked) != 1:
            raise RootRenderingUnreadable(
                spec_id=root.dataset.spec_id,
                content_version=root.dataset.content_version,
                reason="the recipe reads this dataset with two sets of columns or parties"
                if asked
                else "no root of the recipe reads this dataset",
            )
        [(columns, without_party_totals)] = asked
        return self.source.asked_for(root, columns, without_party_totals=without_party_totals)

    def recipe(self, **_: object) -> Mapping[str, Any]:
        return self.body

    def is_ratio(self, unit: UnitCell) -> bool:
        """False: version 1 stored recipes that add the years of a ratio."""
        return False

    def rules(self) -> None:
        """None: version 1 computed its recipes by the cells of their frames."""


type Compute = Callable[[AnalysisRequest | CalculationPlan, Any], str]
"""What computes an old recipe, or a definition's plan, over a source, and gives its output digest."""


def _computed_digest(request: AnalysisRequest | CalculationPlan, source: Any) -> str:
    """The output digest of `request`'s frame less the enrichment columns, which no version
    stores. Only a derived build's source gives the members of the party totals, and no digest reads
    what the values count twice, so nothing is checked."""
    computed = (
        compute_plan(request, source=source, memberships=replace(source.memberships, check=False))
        if isinstance(request, CalculationPlan)
        else compute_analysis(request, source=source)
    )
    frame = computed.evaluation.frame
    described = [
        name for name in frame.columns if enrichment_role(name, roles=TYPED_ROLES) is not None
    ]
    if not described:
        return computed.output_digest
    names = minted_variable_names(computed.evaluation.tree, computed.root_variables)
    return output_digest(without_columns(frame, described), names)


def ineligible(recipe: StoredRecipe) -> Unproven | None:
    """Why the stored `recipe` cannot share its normal form's proof, or `None` when it can:
    it does not replay (`replay_verdict`), its stored `normal_form_hash` is not the hash of its
    body's normal form, or it does not decompile (`decompile`), such as a recipe reading one
    dataset at two versions. The memo of a proof (`proof_identity`) is keyed by the stored
    hash, so a body the hash does not name must not share it."""
    at = f"{recipe.subject_id}@{recipe.content_version}"
    if not isinstance(replay_verdict(recipe.body), Replayable):
        return Unproven(ProofReason.NOT_REPLAYABLE, at=at)
    try:
        hashed = normal_form_hash(normal_form(recipe.body["tree"], recipe.body["roots"]))
    except (LookupError, TypeError):
        return Unproven(ProofReason.NOT_REPLAYABLE, at=at)
    if hashed != recipe.normal_form_hash:
        return Unproven(ProofReason.NORMAL_FORM_MISMATCH, at=at)
    # The year a root's window is, if it is one, is read with the root's definition. Any year here
    # holds what is held whatever the windows are.
    years = {record["dataset"]["spec_id"]: 2000 for record in recipe.body["roots"]}
    if isinstance(held := decompile(recipe.body, years=years), Held):
        return Unproven(held.reason, at=held.at)
    return None


_OF_THE_READ = frozenset({"frame", PINNED_FILE, "enrichment_stamp"})
"""The members of a root's record that name one read of it."""


def _with_left_out(body: dict[str, Any], *, source: StoredVersions) -> dict[str, Any]:
    """The live recipe `body` with what each name of a `leave_out` covers in the versions its roots
    name, as the build of the definition reads it."""
    nodes = [
        node
        for node in derived_nodes(body["tree"])
        if leave_out_entries(node["op_spec"]["parameters"])
    ]
    if not nodes:
        return body
    roots = []
    for record in body["roots"]:
        pair = FrameRef(**record["dataset"])
        roots.append(
            ResolvedRoot(
                frame=pair, dataset=pair, record=record, rendering={}, source=pair.content_version
            )
        )
    if (covers := source.covers(roots)) is None:
        return body
    for node in nodes:
        parameters = node["op_spec"]["parameters"]
        parameters["leave_out"] = with_coverage(
            parameters["leave_out"], covers(data_roots(node)), grouped=parameters["group_by"]
        )
    return body


def live_recipe(body: Mapping[str, Any], inputs: Inputs) -> dict[str, Any]:
    """The recipe `body` as live mode reads it: each root naming its mapped dataset at that
    dataset's head, each rolling population naming the mapped dataset, and each literal period
    a rolling reference governs left out, the stored form a `latest` run fills from the latest
    period of the data it reads (`op_spec.latest_fills`). A root's frame pair, pinned file and
    enrichment stamp name the legacy read, and what a `leave_out` covered is of its data, so all are
    left out too. Two bodies of one normal form, eligible both
    (`ineligible`), give one live recipe over one `inputs`, whether a literal was stored or
    already left out. `ineligible` has refused a body whose rolling entries the engine does
    not parse (`replay_verdict`), so `rolling_places` reads every entry here."""
    to = {old: mapped.dataset_id for old, mapped in inputs.roots.items()}
    roots = []
    for record in body["roots"]:
        dataset_id = to[record["dataset"]["spec_id"]]
        kept = {key: value for key, value in record.items() if key not in _OF_THE_READ}
        kept["dataset"] = {"spec_id": dataset_id, "content_version": inputs.heads[dataset_id]}
        roots.append(kept)
    tree = _repointed_node(body["tree"], to)
    for node in derived_nodes(tree):
        for holder, key, _ in list(rolling_places(node["op_spec"]["parameters"])):
            holder.pop(key, None)
        for entry in leave_out_entries(node["op_spec"]["parameters"]):
            entry.pop("covered", None)
    return {**body, "tree": tree, "roots": roots}


def _repointed_node(node: Any, to: Mapping[str, str]) -> Any:
    if isinstance(node, Mapping):
        if "op_spec" in node:
            # The name of a result's variable counts the sides, so each is named here too.
            node = {**node, "inputs": both_sides(node["op_spec"]["verb"], node["inputs"])}
        return {
            key: (
                to.get(value, value)
                if key == "spec_id" and isinstance(value, str)
                else _repointed_node(value, to)
            )
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_repointed_node(item, to) for item in node]
    return node


def rows_digests(
    pair: DerivedRoot,
    body: Mapping[str, Any],
    definition: Mapping[str, Any],
    *,
    inputs: Inputs,
    source: StoredVersions,
    compute: Compute = _computed_digest,
) -> tuple[str, str]:
    """Check 2's two output digests: the legacy recipe `body` of the frame `pair` read live
    (`live_recipe`) by a `latest` run, and the canonical `definition`'s tree, each input at its
    dataset's head. `source` reads each root at the version it names: for the recipe with the
    columns its roots asked for, and for the definition as its build reads it.

    Raises:
        AnalysisRefused: The engine refuses either tree.
        As `compute_analysis`.
    """
    legacy = compute(
        AnalysisRequest(tree=pair, latest=True),
        _RecipeSource(source=source, body=_with_left_out(live_recipe(body, inputs), source=source)),
    )
    lines = {mapped.dataset_id: mapped.lines for mapped in inputs.roots.values()}
    versions = {
        name: InputVersion(dataset_id=dataset_id, version_id=inputs.heads[dataset_id])
        for name, dataset_id in definition["inputs"].items()
    }
    by_name = {name: lines[dataset_id] for name, dataset_id in definition["inputs"].items()}
    plan = calculation_plan(
        definition,
        versions=versions,
        lines=by_name,
    )
    # A recipe counts its latest period without the names a definition lists.
    reading = source.reading(definition, lines=by_name)
    reading.latest_asked = None
    read_inputs_again(reading, definition, versions)
    return legacy, compute(plan, reading)


@dataclass(kw_only=True)
class OpsProver:
    """Proves the recipes of `ops_` ids over `store`, reading input frames through `source`,
    on the graph release `release`, which `serving` judges the heads by, under the identity
    `rules`."""

    store: DatasetStore
    source: StoredVersions
    release: str
    serving: ServingRelease
    rules: IdentityRules
    compute: Compute = _computed_digest
    proven: dict[str, OpsProof | Unproven] = field(default_factory=dict)
    read_columns: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(default_factory=dict)

    def prove(self, ops_ids: Iterable[str]) -> list[OpsOutcome]:
        """The outcome of each of `ops_ids`, in order, storing a proof per normal form it
        proves. One whose inputs could not be read is proven once more after the others, since a
        read that failed can pass a second time."""
        ids = list(dict.fromkeys(ops_ids))
        with self.store.transaction() as tx:
            recipes = ops_proofs.recipes_of(tx, ids)
        by_id: dict[str, list[StoredRecipe]] = {}
        for recipe in recipes:
            by_id.setdefault(recipe.subject_id, []).append(recipe)
        found = {ops_id: self._outcome(ops_id, by_id.get(ops_id, [])) for ops_id in ids}
        self.proven = {key: proof for key, proof in self.proven.items() if not _is_unread(proof)}
        for ops_id in ids:
            if _is_unread(found[ops_id].unproven):
                found[ops_id] = self._outcome(ops_id, by_id[ops_id])
        return [found[ops_id] for ops_id in ids]

    def _outcome(self, ops_id: str, recipes: Sequence[StoredRecipe]) -> OpsOutcome:
        if not recipes:
            return OpsOutcome(
                ops_id=ops_id, unproven=Unproven(ProofReason.RECIPE_MISSING, at=ops_id)
            )
        targets: set[str] = set()
        for recipe in recipes:
            proof = self.recipe_proof(recipe)
            if isinstance(proof, Unproven):
                return OpsOutcome(ops_id=ops_id, unproven=proof)
            targets.add(proof.dataset_id)
        if len(targets) > 1:
            return OpsOutcome(
                ops_id=ops_id, unproven=Unproven(ProofReason.SEVERAL_TARGETS, at=ops_id)
            )
        return OpsOutcome(
            ops_id=ops_id, dataset_id=targets.pop(), recipes=recipes_identity(recipes)
        )

    def recipe_proof(self, recipe: StoredRecipe) -> OpsProof | Unproven:
        """Why `recipe` is unproven when it is ineligible (`ineligible`), an input has no
        head that holds under the release, or check 1 refuses it, else its proof under this
        run's inputs: the one this run already made under the same identity (`proof_identity`),
        or one made now by check 2, or why none."""
        if (refused := ineligible(recipe)) is not None:
            return refused
        at = f"{recipe.subject_id}@{recipe.content_version}"
        inputs = self.inputs(recipe.body)
        if isinstance(inputs, Unproven):
            return inputs
        structure = structural_proof(recipe.body, inputs.roots, rules=self.rules)
        if isinstance(structure, Held):
            return Unproven(structure.reason, at=structure.at)
        try:
            dataset_id, _ = prepare_definition(structure.definition, rules=self.rules)
        except IdentityError:
            return Unproven(HeldReason.DEFINITION_INVALID, at=at)
        key = proof_identity(
            normal_form_hash=recipe.normal_form_hash,
            inputs=inputs,
            dataset_id=dataset_id,
            release=self.release,
        )
        if key not in self.proven:
            proof = self._rows_proof(recipe, structure, inputs, at=at)
            self.proven[key] = (
                proof if isinstance(proof, Unproven) else self._stored(proof, structure, at=at)
            )
        return self.proven[key]

    def _rows_proof(
        self, recipe: StoredRecipe, structure: Proven, inputs: Inputs, *, at: str
    ) -> OpsProof | Unproven:
        definition = structure.definition
        pair = DerivedRoot(spec_id=recipe.subject_id, content_version=recipe.content_version)
        try:
            legacy, candidate = rows_digests(
                pair,
                recipe.body,
                definition,
                inputs=inputs,
                source=self.source,
                compute=self.compute,
            )
        except InputUnreadable:
            return Unproven(ProofReason.INPUT_UNREADABLE, at=at)
        except AnalysisRefused:
            return Unproven(ProofReason.RUN_REFUSED, at=at)
        except _REFUSED as exc:
            return Unproven(_refusal_reason(exc), at=at)
        if legacy != candidate:
            return Unproven(ProofReason.ROWS_DIFFER, at=at)
        dataset_id, _ = prepare_definition(definition, rules=self.rules)
        return OpsProof(
            normal_form_hash=recipe.normal_form_hash,
            dataset_id=dataset_id,
            release=self.release,
            out_digest=legacy,
            input_versions={
                name: inputs.heads[dataset] for name, dataset in definition["inputs"].items()
            },
        )

    def _stored(self, proof: OpsProof, structure: Proven, *, at: str) -> OpsProof | Unproven:
        """Register the proven definition and store `proof`, in one transaction, and give
        `proof`. When the normal form already has a row, that row stands, and the definition is
        registered only when the row names it: a row naming another dataset, such as one proven
        under other identity rules whose dataset row the daily delete removed, leaves the
        recipe unproven as `proof_target_moved`, with nothing registered, since a stored row is
        never rewritten."""
        try:
            dataset_id, canonical = prepare_definition(structure.definition, rules=self.rules)
        except IdentityError:
            return Unproven(HeldReason.DEFINITION_INVALID, at=at)
        try:
            with self.store.transaction() as tx:
                held = ops_proofs.get_proof(tx, proof.normal_form_hash)
                if held is not None and held.dataset_id != dataset_id:
                    raise _TargetMoved
                stored = store_v2_definition(
                    tx, dataset_id=dataset_id, canonical=canonical, schema_version=SCHEMA_VERSION
                )
                if stored is V2Stored.COLLIDED:
                    return Unproven(ProofReason.TARGET_COLLIDED, at=at)
                if not ops_proofs.insert_proof(tx, proof):
                    held = ops_proofs.get_proof(tx, proof.normal_form_hash)
                    assert held is not None
                    if held.dataset_id != dataset_id:
                        raise _TargetMoved
        except _TargetMoved:
            return Unproven(ProofReason.PROOF_TARGET_MOVED, at=at)
        return proof

    def inputs(self, body: Mapping[str, Any]) -> Inputs | Unproven:
        """The mapped dataset, lines, role columns and head of each root of `body`, or why a
        root has none. A head's columns are read once per run
        (`read_columns`, by version):
        its dataset id fixes its lines, and a version's frame never changes."""
        roots: dict[str, MappedRoot] = {}
        heads: dict[str, str] = {}
        cut = _read_without_totals(body)
        for index, record in enumerate(body["roots"]):
            old = record["dataset"]["spec_id"]
            if old in roots:
                continue
            at = f"roots.{index}"
            with self.store.transaction() as tx:
                try:
                    parent = _parent(tx, old, cut=old in cut, rules=self.rules)
                except IdentityError:
                    return Unproven(HeldReason.DEFINITION_INVALID, at=at)
                if parent is None:
                    return Unproven(HeldReason.ROOT_UNMAPPED, at=at)
                dataset_id, document = parent
                head = self._head(tx, dataset_id)
                if head is None:
                    return Unproven(ProofReason.INPUT_UNBUILT, at=at)
                lines = input_lines(
                    tx,
                    {"inputs": {dataset_id: dataset_id}},
                    code_index=self.source.groupby_index,
                )[dataset_id]
            if (read := self.read_columns.get(head.version_id)) is None:
                try:
                    frame = self._frame(head, lines, dataset_id)
                except InputUnreadable:
                    return Unproven(ProofReason.INPUT_UNREADABLE, at=at)
                except _REFUSED as exc:
                    return Unproven(_refusal_reason(exc), at=at)
                # The build supplies the types of the places that a filter keeps a level of.
                types = [type_column(role) for role in TYPED_ROLES if role in frame.columns]
                read = (tuple(role_columns(frame)), (*frame.columns, *types))
                self.read_columns[head.version_id] = read
            roots[old] = MappedRoot(
                dataset_id=dataset_id,
                lines=lines,
                columns=read[0],
                frame_columns=read[1],
                year=_one_year(document.get("window")),
                without_party_totals=not parties_read_with_totals(document),
            )
            heads[dataset_id] = head.version_id
        return Inputs(roots=roots, heads=heads)

    def _head(self, tx: Transaction, dataset_id: str) -> v2_versions.Version | None:
        """The dataset's latest version, where it holds under the release the proof runs on."""
        head = v2_versions.get_head(tx, dataset_id)
        if head is None or head.dataset.latest_version is None:
            return None
        now = v2_versions.database_now(tx)
        if not holds_under(tx, head, serving=self.serving, now=now):
            return None
        return v2_versions.get_version(tx, head.dataset.latest_version)

    def _frame(self, version: v2_versions.Version, lines: Lines, dataset_id: str) -> Frame:
        """`version`'s frame as the derived build reads it: summed over its slots when its
        lines keep any (`tree.calculation_plan`)."""
        frame = self.source.stored_frame(version)
        if lines.slots:
            if self.source.groupby_index is None:
                raise InputUnreadable("a summed root needs the code index")
            groupby = {"by": sorted({TIME_PERIOD_COLUMN, *lines.slots}), "op": "sum"}
            frame = grouped_frame(
                frame, groupby=groupby, code_index=self.source.groupby_index, subject_id=dataset_id
            )
        return frame


def _one_year(window: object) -> int | None:
    """The year a base definition's `window` is, where it is one fixed year."""
    if not isinstance(window, Mapping) or window.get("kind") != "range":
        return None
    start, end = window.get("from"), window.get("to")
    return start if isinstance(start, int) and start == end else None


def _mapped_dataset(tx: Transaction, spec_id: str) -> str | None:
    """The version 2 dataset the legacy root dataset `spec_id` maps to: its `spec_v1`
    mapping, else itself when the registry records it at identity version 2."""
    mapping = v2_versions.get_id_mapping(tx, spec_id)
    if mapping is not None and mapping.kind == "spec_v1":
        return mapping.new_id
    if v2_versions.registered_identity_version(tx, spec_id) == "2":
        return spec_id
    return None


def _read_without_totals(body: Mapping[str, Any]) -> frozenset[str]:
    """The root datasets that every record of `body` naming them reads without group totals."""
    asked: dict[str, bool] = {}
    for record in body["roots"]:
        old = record["dataset"]["spec_id"]
        options = record.get("options") or {}
        asked[old] = asked.get(old, True) and options.get("without_party_totals") is True
    return frozenset(old for old, cut in asked.items() if cut)


def _parent(
    tx: Transaction, old: str, *, cut: bool, rules: IdentityRules
) -> tuple[str, dict[str, Any]] | None:
    """The version 2 dataset a recipe reads for its root dataset `old`, with its definition: the one
    `old` maps to or, where the recipe reads it `cut` and that one keeps the group totals of a party
    it opens, the same definition with them left out. `None` where `old` maps to none that is stored.

    Raises:
        IdentityError: No definition with them left out can be made under `rules`.
    """
    dataset_id = _mapped_dataset(tx, old)
    if dataset_id is None:
        return None
    _, stored = read_stored_definitions(tx, [dataset_id])
    if dataset_id not in stored:
        return None
    document = json.loads(stored[dataset_id].identity_bytes)
    if not cut or not parties_read_with_totals(document):
        return dataset_id, document
    dataset_id, canonical = prepare_definition(
        {**document, "party_totals": "left_out"}, rules=rules
    )
    return dataset_id, json.loads(canonical)


def parents(
    store: DatasetStore, ops_ids: Sequence[str], *, rules: IdentityRules
) -> dict[str, dict[str, Any]]:
    """The definition of each version 2 dataset the replayable recipes of `ops_ids` read, by its id,
    less those that have none under `rules`. A proof reads the head of each, and the registry may have
    no row for one that leaves totals out."""
    found: dict[str, dict[str, Any]] = {}
    with store.transaction() as tx:
        for recipe in ops_proofs.recipes_of(tx, ops_ids):
            if not isinstance(replay_verdict(recipe.body), Replayable):
                continue
            cut = _read_without_totals(recipe.body)
            for old in {record["dataset"]["spec_id"] for record in recipe.body["roots"]}:
                try:
                    parent = _parent(tx, old, cut=old in cut, rules=rules)
                except IdentityError:
                    continue
                if parent is not None:
                    found[parent[0]] = parent[1]
    return found


def proof_identity(*, normal_form_hash: str, inputs: Inputs, dataset_id: str, release: str) -> str:
    """The identity of a proof: the SHA-256 of the RFC 8785 form of the checks
    (`PROOF_CHECKS`), the normal form, the root map (each legacy root dataset to its mapped
    dataset, anchor roots included), the target `dataset_id`, the head each mapped dataset was
    read at, the graph `release` and the mode (`PROOF_MODE`). Each input's lines follow from
    its dataset's definition, so the dataset ids cover them."""
    return hashlib.sha256(
        rfc8785.dumps(
            {
                "checks": PROOF_CHECKS,
                "normal_form_hash": normal_form_hash,
                "root_map": {old: mapped.dataset_id for old, mapped in inputs.roots.items()},
                "dataset_id": dataset_id,
                "inputs": dict(inputs.heads),
                "release": release,
                "mode": PROOF_MODE,
            }
        )
    ).hexdigest()


def write_redirects(store: DatasetStore, outcomes: Iterable[OpsOutcome]) -> dict[str, Redirect]:
    """Write the `ops` mapping of each proven `ops_` id of `outcomes`, which this run proved,
    one transaction per id, and give what each write did, by `ops_` id.

    Each transaction locks the id's recipes (`ops_proofs.recipes_of` with `lock`) and writes
    only when they are the ones the run proved (`recipes_identity` equals
    `OpsOutcome.recipes`), else `recipes_changed`. The mapping is written by
    `ops_proofs.insert_proven_mapping`, `unproven` when it refuses, and an existing mapping
    gives `already_present` when it is this one and `conflicting` when it is another."""
    written: dict[str, Redirect] = {}
    for outcome in outcomes:
        if outcome.dataset_id is not None:
            written[outcome.ops_id] = _redirect(
                store, ops_id=outcome.ops_id, dataset_id=outcome.dataset_id, recipes=outcome.recipes
            )
    return written


def _redirect(
    store: DatasetStore, *, ops_id: str, dataset_id: str, recipes: str | None
) -> Redirect:
    with store.transaction() as tx:
        locked = ops_proofs.recipes_of(tx, [ops_id], lock=True)
        if recipes_identity(locked) != recipes:
            return Redirect.RECIPES_CHANGED
        proven = [recipe.content_version for recipe in locked]
        if ops_proofs.insert_proven_mapping(tx, old_id=ops_id, new_id=dataset_id, proven=proven):
            return Redirect.LOADED
        held = v2_versions.get_id_mapping(tx, ops_id)
    if held is None:
        return Redirect.UNPROVEN
    if held == IdMapping(old_id=ops_id, new_id=dataset_id, kind="ops", support="rows_equal"):
        return Redirect.ALREADY_PRESENT
    return Redirect.CONFLICTING


def recipes_identity(recipes: Iterable[StoredRecipe]) -> str:
    """The identity of a set of stored recipes: the SHA-256 of the RFC 8785 form of each
    recipe's content version, normal form and body digest, sorted. A recipe recorded,
    rewritten or removed after `OpsProver.prove` read the set changes it."""
    entries = sorted(
        [
            recipe.content_version,
            recipe.normal_form_hash,
            hashlib.sha256(rfc8785.dumps(recipe.body)).hexdigest(),
        ]
        for recipe in recipes
    )
    return hashlib.sha256(rfc8785.dumps(entries)).hexdigest()


def rehearsal_outcome(outcome: OpsOutcome) -> dict[str, str]:
    """`outcome` as a rehearsal report gives a reference's (`id_map.reduce_outcomes`)."""
    if outcome.dataset_id is not None:
        return {"status": "publishable", "support": "rows_equal", "candidate": outcome.dataset_id}
    assert outcome.unproven is not None
    return {"status": "held", "reason": str(outcome.unproven.reason)}


def stored_bodies(store: DatasetStore, ops_ids: Sequence[str]) -> list[Mapping[str, Any]]:
    """The first stored recipe body of each of `ops_ids`, in order, `{}` for an id with
    none, which `replay_verdict` reads as unreadable."""
    with store.transaction() as tx:
        recipes = ops_proofs.recipes_of(tx, ops_ids)
    first: dict[str, Mapping[str, Any]] = {}
    for recipe in recipes:
        first.setdefault(recipe.subject_id, recipe.body)
    return [first.get(ops_id, {}) for ops_id in ops_ids]


__all__ = [
    "PROOF_CHECKS",
    "PROOF_MODE",
    "REFUSED",
    "Inputs",
    "OpsOutcome",
    "OpsProver",
    "ProofReason",
    "Redirect",
    "Unproven",
    "ineligible",
    "live_recipe",
    "parents",
    "proof_identity",
    "recipes_identity",
    "rehearsal_outcome",
    "rows_digests",
    "stored_bodies",
    "write_redirects",
]
