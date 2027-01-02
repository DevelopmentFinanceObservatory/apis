"""The proof that a legacy `ops_` recipe computes an identity version 2 derived dataset, and the run
that writes it.

A recipe is proven by its normal form, which leaves out whether it replays and the versions its
roots read, so each stored recipe is first checked on its own (`ineligible`). Both the structure and
the rows on this release must then match. A proof is reused only within one run, and only for one
identity. A stored proof is never rewritten: one naming another dataset stands and the recipe is
unproven. Only `write_redirects` writes an `ops` mapping.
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
    AnalysisTooLarge,
    DatasetRoot,
    DerivedRoot,
    Latest,
    LocatedRoot,
    RecipeFrozen,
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
"""Change it whenever a check does. It is part of each proof's identity and of the report."""

PROOF_MODE = "live"
"""Each input is read at its dataset's head, as a v2 `latest` build reads it."""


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
"""The outcomes after which `admin prove-ops --map` exits 1. `held_mapped` stays for an operator to
judge, since a redirect is kept as written.
"""


# An engine refusal is `RUN_REFUSED`.
_REFUSALS: dict[type[Exception], ProofReason] = {
    RootRenderingUnreadable: ProofReason.ROOT_RENDERING_UNREADABLE,
    RootRecipeMissing: ProofReason.ROOT_RECIPE_MISSING,
    RecipeFrozen: ProofReason.RECIPE_FROZEN,
    DefinitionNotBuildable: ProofReason.DEFINITION_NOT_BUILDABLE,
    RollupNotSummableError: ProofReason.RESHAPE_REFUSED,
    ColumnUnknownError: ProofReason.RESHAPE_REFUSED,
    QueryOptionsInvalid: ProofReason.RESHAPE_REFUSED,
    CapabilityUnavailable: ProofReason.RESHAPE_REFUSED,
    AnalysisTooLarge: ProofReason.OVER_CEILING,
    OverCeilingError: ProofReason.OVER_CEILING,
    # A type the graph did not give says nothing of the recipe, so `OpsProver.prove` reads it again.
    GraphReadError: ProofReason.INPUT_UNREADABLE,
}
_REFUSED = tuple(_REFUSALS)


class _TargetMoved(Exception):
    """Raised to roll back the registration."""


def _refusal_reason(exc: Exception) -> ProofReason:
    return next(reason for kind, reason in _REFUSALS.items() if isinstance(exc, kind))


@dataclass(frozen=True, slots=True)
class Unproven:
    reason: str
    at: str


def _is_unread(proof: object) -> bool:
    return isinstance(proof, Unproven) and proof.reason == ProofReason.INPUT_UNREADABLE


@dataclass(frozen=True, slots=True)
class Inputs:
    roots: Mapping[str, MappedRoot]
    heads: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class OpsOutcome:
    """The dataset an `ops_` id is proven to and its recipes' identity, or why not."""

    ops_id: str
    dataset_id: str | None = None
    unproven: Unproven | None = None
    recipes: str | None = None


@dataclass(kw_only=True)
class _RecipeSource:
    """Reads as version 1 did: the enrichment columns and group totals each root's record asked for."""

    source: StoredVersions
    body: Mapping[str, Any]

    @property
    def code_index(self) -> Any:
        return self.source.code_index

    def resolve(self, root: DatasetRoot, *, latest: Latest) -> ResolvedRoot:
        return self.source.resolve(root, latest=latest)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return self.source.locate(root)

    def read(self, root: LocatedRoot) -> Frame:
        """Raises:
        RootRenderingUnreadable: No record reads the dataset, or two read it differently.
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
        """Always false, because version 1 stored recipes that add the years of a ratio."""
        return False

    def rules(self) -> None:
        """Version 1 computed its recipes by the cells of their frames."""


type Compute = Callable[[DerivedRoot | CalculationPlan, Any], str]


def _computed_digest(asked: DerivedRoot | CalculationPlan, source: Any) -> str:
    """The output digest less the enrichment columns, which no version stores."""
    computed = (
        compute_plan(asked, source=source, memberships=replace(source.memberships, check=False))
        if isinstance(asked, CalculationPlan)
        else compute_analysis(asked, source=source, latest=True)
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
    """Why `recipe` cannot share its normal form's proof, or `None`. The proof memo is keyed by the
    stored normal form hash, so a body the hash does not name must not share it.
    """
    at = f"{recipe.subject_id}@{recipe.content_version}"
    if not isinstance(replay_verdict(recipe.body), Replayable):
        return Unproven(ProofReason.NOT_REPLAYABLE, at=at)
    try:
        hashed = normal_form_hash(normal_form(recipe.body["tree"], recipe.body["roots"]))
    except (LookupError, TypeError):
        return Unproven(ProofReason.NOT_REPLAYABLE, at=at)
    if hashed != recipe.normal_form_hash:
        return Unproven(ProofReason.NORMAL_FORM_MISMATCH, at=at)
    # Any year holds what is held whatever the windows are.
    years = {record["dataset"]["spec_id"]: 2000 for record in recipe.body["roots"]}
    if isinstance(held := decompile(recipe.body, years=years), Held):
        return Unproven(held.reason, at=held.at)
    return None


_OF_THE_READ = frozenset({"frame", PINNED_FILE, "enrichment_stamp"})


def _with_left_out(body: dict[str, Any], *, source: StoredVersions) -> dict[str, Any]:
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
    """The recipe `body` as live mode reads it: roots and populations re-pointed at the mapped
    datasets' heads, and literal periods a rolling reference governs left out for a `latest` run
    to fill.
    """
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
    """Check 2's two output digests: the legacy recipe read live, and `definition`'s tree.

    Raises:
        AnalysisRefused: The engine refuses either tree.
    """
    legacy = compute(
        pair,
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
    store: DatasetStore
    source: StoredVersions
    release: str
    serving: ServingRelease
    rules: IdentityRules
    compute: Compute = _computed_digest
    proven: dict[str, OpsProof | Unproven] = field(default_factory=dict)
    read_columns: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(default_factory=dict)

    def prove(self, ops_ids: Iterable[str]) -> list[OpsOutcome]:
        """A recipe whose inputs could not be read is tried once more after the others."""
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
        """Register the definition and store `proof` in one transaction. An existing row for the
        normal form stands, and one naming another dataset leaves the recipe
        `proof_target_moved`.
        """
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
        """A head's columns are read once per run, since a version's frame never changes."""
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
        head = v2_versions.get_head(tx, dataset_id)
        if head is None or head.dataset.latest_version is None:
            return None
        now = v2_versions.database_now(tx)
        if not holds_under(tx, head, serving=self.serving, now=now):
            return None
        return v2_versions.get_version(tx, head.dataset.latest_version)

    def _frame(self, version: v2_versions.Version, lines: Lines, dataset_id: str) -> Frame:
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
    if not isinstance(window, Mapping) or window.get("kind") != "range":
        return None
    start, end = window.get("from"), window.get("to")
    return start if isinstance(start, int) and start == end else None


def _mapped_dataset(tx: Transaction, spec_id: str) -> str | None:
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
    """The input lines follow from the dataset definitions, so the dataset ids cover them."""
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
    """Write the `ops` mapping of each proven id, one transaction each, which locks the id's recipes
    and writes only if they are still the ones proved.
    """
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
    """Changes when a recipe is recorded, rewritten or removed."""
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
    if outcome.dataset_id is not None:
        return {"status": "publishable", "support": "rows_equal", "candidate": outcome.dataset_id}
    assert outcome.unproven is not None
    return {"status": "held", "reason": str(outcome.unproven.reason)}


def stored_bodies(store: DatasetStore, ops_ids: Sequence[str]) -> list[Mapping[str, Any]]:
    """`{}` for an id with no recipe, which `replay_verdict` reads as unreadable."""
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
