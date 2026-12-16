"""The proof that a legacy `ops_` recipe computes an identity version 2 derived dataset, and
the run that writes it (`stores.database.ops_proofs`).

A recipe is proven by its normal form, since many `ops_` ids share one. Its roots are mapped
first: each root names a dataset version (`replay_verdict.Replayable`), and its dataset maps to
the version 2 dataset `datasets.id_map` gives it with kind `spec_v1`, or to itself when the
registry records it at identity version 2. Each mapped dataset must have a head that is not
stale and was built under the release the proof runs on, read for the lines its definition
gives (`build.input_lines`) and the columns of its frame as the derived build reads it, summed
over its slots as `tree.derived_request` states: its role columns (`planning.role_columns`),
which name each column a step states, and every column, which a rolling population binds.

Two checks follow, and both must pass:

1. Structure (`ops_decompile.structural_proof`): the decompiled definition, compiled again,
   has the legacy tree's engine normal form with each root and rolling population re-pointed,
   so a later release counts the latest period over the same observation groups on both.
2. Rows (`rows_digests`): the legacy tree, its roots and rolling populations re-pointed to the
   mapped datasets' heads, and the definition's tree over the same heads are both computed by
   the analysis runner (`computing.compute_analysis`), and their output digests (`out_`) must be
   equal on this release. This covers what check 1 leaves out: the roots' columns and
   enrichment and the order of the anchor roots.

A proof is stored per normal form, and a normal form leaves out what makes one stored recipe
eligible and its sibling not: whether it replays at all (`replay_verdict`), and the versions
its roots read, so a compare of two versions of one dataset shares the normal form of a compare
of one version with itself. So each stored recipe is checked first (`ineligible`): a recipe
that does not replay or does not decompile (`ops_decompile.decompile`) is unproven with its
reason, whatever proof its normal form has. `admin load-id-map` checks every recipe of an
`ops_` id the same way, under a lock, before it writes the redirect
(`ops_proofs.insert_proven_mapping`).

`prove_ops` runs both checks over the stored recipes of a set of `ops_` ids and stores a proof
per normal form, registering the proven definition first, since a proof names a registered
dataset. Check 1 runs on every run, so a proof stored under other checks counts only for a
recipe that passes this run's; one that does not is unproven with its reason, its outcome is
`held`, and `admin load-id-map`, which maps only what the outcomes call `publishable`, writes
no redirect for it. A stored proof whose dataset row the daily delete removed is proven again, which
registers the definition and writes the row back when the proof names the dataset proven
now. A stored proof naming another dataset stands, and the recipe is unproven as
`proof_target_moved` with nothing registered, so an operator sees it. The run builds nothing and publishes
nothing. An `ops_` id is proven when every stored recipe of its frames is proven to one
dataset. A recipe the runner or the grouping refuses (a root rendering it does not reproduce, a
missing, unsettled or frozen root recipe, a sum that sums nothing, a reshape refusal, or a tree,
read or output past a ceiling) is unproven with its reason, and the run goes on.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import rfc8785
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_spec_kit.identity import IdentityError

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.analysis.builds.build import (
    InputUnreadable,
    StoredVersions,
    grouped_frame,
    input_lines,
)
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.ops_decompile import (
    Held,
    HeldReason,
    MappedRoot,
    Proven,
    decompile,
    structural_proof,
)
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.recipes.forms import PINNED_FILE
from dfo_apis.datasets.analysis.recipes.replay_verdict import Replayable, replay_verdict
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import role_columns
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
    RootSource,
)
from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import ops_proofs, v2_versions
from dfo_apis.stores.database.ops_proofs import OpsProof, StoredRecipe
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.specs.registry import V2Stored, store_v2_definition
from dfo_apis.stores.specs.v2 import IdentityRules, prepare_definition
from dfo_data_tools.materialise.output.reshape import ColumnUnknownError, RollupNotSummableError
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError

PROOF_CHECKS = "3"
"""The version of the checks `OpsProver` runs, which `admin prove-ops` writes into its report
(`proof_checks`) and `admin load-id-map` requires of a report mapping any `ops_` id. It changes
whenever a check does: "2" compares rolling populations, holds inputs that map together, and
checks each stored recipe before its normal form's proof counts; "3" also states, for each
proven `ops_` id, the identity of the recipes it proved (`recipes_identity`)."""


class ProofReason(StrEnum):
    """Why a recipe or an `ops_` id is not proven, beside the structural `HeldReason`s."""

    RECIPE_MISSING = "recipe_missing"
    NOT_REPLAYABLE = "not_replayable"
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


@dataclass(frozen=True, slots=True)
class Inputs:
    """What a recipe's roots map to: each legacy root dataset's `MappedRoot`, and the head
    version of each mapped dataset."""

    roots: Mapping[str, MappedRoot]
    heads: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class OpsOutcome:
    """The outcome of one `ops_` id: the dataset its recipes are proven to, or why not."""

    ops_id: str
    dataset_id: str | None = None
    unproven: Unproven | None = None
    recipes: str | None = None


@dataclass(kw_only=True)
class _RecipeSource:
    """`RootSource` over `source`, whose one stored recipe is `body`."""

    source: RootSource
    body: Mapping[str, Any]

    @property
    def code_index(self) -> Any:
        return self.source.code_index

    def resolve(self, root: Any, **options: Any) -> ResolvedRoot:
        return self.source.resolve(root, **options)

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return self.source.locate(root)

    def read(self, root: LocatedRoot) -> Frame:
        return self.source.read(root)

    def recipe(self, **_: object) -> Mapping[str, Any]:
        return self.body


type Compute = Callable[[AnalysisRequest, RootSource], str]
"""What computes a request over a root source and gives its output digest."""


def _computed_digest(request: AnalysisRequest, source: RootSource) -> str:
    return compute_analysis(request, source=source).output_digest


def ineligible(recipe: StoredRecipe) -> Unproven | None:
    """Why the stored `recipe` cannot share its normal form's proof, or `None` when it can:
    it does not replay (`replay_verdict`), or it does not decompile (`decompile`), such as a
    recipe reading one dataset at two versions."""
    at = f"{recipe.subject_id}@{recipe.content_version}"
    if not isinstance(replay_verdict(recipe.body), Replayable):
        return Unproven(ProofReason.NOT_REPLAYABLE, at=at)
    if isinstance(held := decompile(recipe.body), Held):
        return Unproven(held.reason, at=held.at)
    return None


def repointed_recipe(body: Mapping[str, Any], inputs: Inputs) -> dict[str, Any]:
    """The recipe `body` with each root naming its mapped dataset at that dataset's head, and
    each rolling population naming the mapped dataset. A root's frame pair and pinned file
    name the legacy read, so both are left out."""
    to = {old: mapped.dataset_id for old, mapped in inputs.roots.items()}
    roots = []
    for record in body["roots"]:
        dataset_id = to[record["dataset"]["spec_id"]]
        kept = {key: value for key, value in record.items() if key not in ("frame", PINNED_FILE)}
        kept["dataset"] = {"spec_id": dataset_id, "content_version": inputs.heads[dataset_id]}
        roots.append(kept)
    return {**body, "tree": _repointed_node(body["tree"], to), "roots": roots}


def _repointed_node(node: Any, to: Mapping[str, str]) -> Any:
    if isinstance(node, Mapping):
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
    source: RootSource,
    compute: Compute = _computed_digest,
) -> tuple[str, str]:
    """Check 2's two output digests: the legacy recipe `body` of the frame `pair`, re-pointed
    (`repointed_recipe`), and the canonical `definition`'s tree, each input at its dataset's
    head, both computed over `source`.

    Raises:
        AnalysisRefused: The engine refuses either tree.
        As `compute_analysis`.
    """
    legacy = compute(
        AnalysisRequest(tree=pair),
        _RecipeSource(source=source, body=repointed_recipe(body, inputs)),
    )
    lines = {mapped.dataset_id: mapped.lines for mapped in inputs.roots.values()}
    request = derived_request(
        definition,
        versions={
            name: InputVersion(dataset_id=dataset_id, version_id=inputs.heads[dataset_id])
            for name, dataset_id in definition["inputs"].items()
        },
        lines={name: lines[dataset_id] for name, dataset_id in definition["inputs"].items()},
    )
    return legacy, compute(request, source)


@dataclass(kw_only=True)
class OpsProver:
    """Proves the recipes of `ops_` ids over `store`, reading input frames through `source`,
    on the graph release `release`, under the identity `rules`."""

    store: DatasetStore
    source: StoredVersions
    release: str
    rules: IdentityRules
    compute: Compute = _computed_digest
    proven: dict[str, OpsProof | Unproven] = field(default_factory=dict)

    def prove(self, ops_ids: Iterable[str]) -> list[OpsOutcome]:
        """The outcome of each of `ops_ids`, in order, storing a proof per normal form it
        proves."""
        ids = list(dict.fromkeys(ops_ids))
        with self.store.transaction() as tx:
            recipes = ops_proofs.recipes_of(tx, ids)
        by_id: dict[str, list[StoredRecipe]] = {}
        for recipe in recipes:
            by_id.setdefault(recipe.subject_id, []).append(recipe)
        return [self._outcome(ops_id, by_id.get(ops_id, [])) for ops_id in ids]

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
        """Why `recipe` is unproven when it is ineligible (`ineligible`), else its normal
        form's proof, once check 1 passes on it now: the stored proof when it was made on this
        run's graph release, names the dataset proven now and that dataset's row stands, or
        one written now, or why none."""
        if (refused := ineligible(recipe)) is not None:
            return refused
        key = recipe.normal_form_hash
        if key not in self.proven:
            self.proven[key] = self._proved(recipe)
        return self.proven[key]

    def _proved(self, recipe: StoredRecipe) -> OpsProof | Unproven:
        """Check 1 over `recipe` now, so a proof stored under other checks is reused only
        when this run's checks pass and it was made on this run's graph release, then the
        stored proof (`_reusable`), or check 2 and a proof written now."""
        at = f"{recipe.subject_id}@{recipe.content_version}"
        inputs = self.inputs(recipe.body)
        if isinstance(inputs, Unproven):
            return inputs
        structure = structural_proof(recipe.body, inputs.roots, rules=self.rules)
        if isinstance(structure, Held):
            return Unproven(structure.reason, at=structure.at)
        if (stored := self._reusable(recipe, structure)) is not None:
            return stored
        proof = self._rows_proof(recipe, structure, inputs, at=at)
        if isinstance(proof, Unproven):
            return proof
        return self._stored(proof, structure, at=at)

    def _reusable(self, recipe: StoredRecipe, structure: Proven) -> OpsProof | None:
        """The stored proof of `recipe`'s normal form when it was made on this run's graph
        release, names the dataset `structure` proves and that dataset's row stands, else
        `None`."""
        try:
            dataset_id, _ = prepare_definition(structure.definition, rules=self.rules)
        except IdentityError:
            return None
        with self.store.transaction() as tx:
            stored = ops_proofs.get_proof(tx, recipe.normal_form_hash)
            if stored is None or stored.release != self.release:
                return None
            if stored.dataset_id != dataset_id:
                return None
            if v2_versions.get_dataset(tx, dataset_id) is None:
                return None
        return stored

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
        """Register the proven definition and store `proof`, in one transaction. When the
        normal form already has a proof, that proof stands, and the definition is registered
        only when the proof names it: a proof naming another dataset, such as one proven under
        other identity rules whose dataset row the daily delete removed, leaves the recipe
        unproven as `proof_target_moved`, with nothing registered, since a stored proof is never
        rewritten."""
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
                    return held
        except _TargetMoved:
            return Unproven(ProofReason.PROOF_TARGET_MOVED, at=at)
        return proof

    def inputs(self, body: Mapping[str, Any]) -> Inputs | Unproven:
        """The mapped dataset, lines, role columns and head of each root of `body`, or why a
        root has none."""
        roots: dict[str, MappedRoot] = {}
        heads: dict[str, str] = {}
        for index, record in enumerate(body["roots"]):
            old = record["dataset"]["spec_id"]
            if old in roots:
                continue
            at = f"roots.{index}"
            with self.store.transaction() as tx:
                dataset_id = _mapped_dataset(tx, old)
                if dataset_id is None:
                    return Unproven(HeldReason.ROOT_UNMAPPED, at=at)
                head = self._head(tx, dataset_id)
                if head is None:
                    return Unproven(ProofReason.INPUT_UNBUILT, at=at)
                lines = input_lines(tx, {"inputs": {dataset_id: dataset_id}})[dataset_id]
            try:
                frame = self._frame(head, lines, dataset_id)
            except InputUnreadable:
                return Unproven(ProofReason.INPUT_UNREADABLE, at=at)
            except _REFUSED as exc:
                return Unproven(_refusal_reason(exc), at=at)
            roots[old] = MappedRoot(
                dataset_id=dataset_id,
                lines=lines,
                columns=tuple(role_columns(frame)),
                frame_columns=tuple(frame.columns),
            )
            heads[dataset_id] = head.version_id
        return Inputs(roots=roots, heads=heads)

    def _head(self, tx: Transaction, dataset_id: str) -> v2_versions.Version | None:
        """The dataset's head when it is fresh: not stale, and built under this release."""
        head = v2_versions.get_head(tx, dataset_id)
        if head is None or head.dataset.latest_version is None or head.dataset.stale_at:
            return None
        version = v2_versions.get_version(tx, head.dataset.latest_version)
        if version is None or version.release != self.release:
            return None
        return version

    def _frame(self, version: v2_versions.Version, lines: Lines, dataset_id: str) -> Frame:
        """`version`'s frame as the derived build reads it: summed over its slots when its
        lines keep any (`tree.derived_request`)."""
        frame = self.source.stored_frame(version)
        if lines.slots:
            if self.source.groupby_index is None:
                raise InputUnreadable("a summed root needs the code index")
            groupby = {"by": sorted({TIME_PERIOD_COLUMN, *lines.slots}), "op": "sum"}
            frame = grouped_frame(
                frame, groupby=groupby, code_index=self.source.groupby_index, subject_id=dataset_id
            )
        return frame


def _mapped_dataset(tx: Transaction, spec_id: str) -> str | None:
    """The version 2 dataset the legacy root dataset `spec_id` maps to: its `spec_v1`
    mapping, else itself when the registry records it at identity version 2."""
    mapping = v2_versions.get_id_mapping(tx, spec_id)
    if mapping is not None and mapping.kind == "spec_v1":
        return mapping.new_id
    if v2_versions.registered_identity_version(tx, spec_id) == "2":
        return spec_id
    return None


def recipes_identity(recipes: Iterable[StoredRecipe]) -> str:
    """The identity of a set of stored recipes: the SHA-256 of the RFC 8785 form of each
    recipe's content version, normal form and body digest, sorted. A recipe recorded,
    rewritten or removed after `admin prove-ops` read the set changes it."""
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
    """`outcome` as a rehearsal report gives a reference's (`id_map.reduce_outcomes`), a
    publishable one with the identity of the recipes it proved (`recipes`)."""
    if outcome.dataset_id is not None:
        assert outcome.recipes is not None
        return {
            "status": "publishable",
            "support": "rows_equal",
            "candidate": outcome.dataset_id,
            "recipes": outcome.recipes,
        }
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
    "Inputs",
    "OpsOutcome",
    "OpsProver",
    "ProofReason",
    "Unproven",
    "ineligible",
    "recipes_identity",
    "rehearsal_outcome",
    "repointed_recipe",
    "rows_digests",
    "stored_bodies",
]
