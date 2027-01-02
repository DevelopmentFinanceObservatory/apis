from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from itertools import permutations
from typing import Any, cast, get_args

import rfc8785
from dfo_frame_grammar.grammar import (
    ComposedUnit,
    DeflationBasis,
    UnitCell,
    UnitRequest,
    unit_cell_from_json,
    unit_cell_to_json,
)
from dfo_spec_kit.identity import IdentityError, mint_spec_id
from pydantic import ValidationError

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.op_spec import ParameterInvalid
from dfo_analysis_engine.spec.recipe import check_rolling_entries, derived_nodes
from dfo_analysis_engine.spec.rolling import rolling_roots
from dfo_analysis_engine.vocabulary.place_type import type_column
from dfo_apis.datasets.analysis.recipes.forms import (
    FROZEN_MARK,
    LEGACY_KIND_COLUMN,
    MINT_RECORD_KEY,
    PIN_SLOTS,
    RECIPE_FORM,
    RENDERING_SHARED,
    FormFault,
    canonical_recipe,
    constant_without_basis,
    form_faults,
    merged_recipe,
    recipe_hashes,
    side_without_basis,
    states_scope,
)
from dfo_apis.datasets.analysis.recipes.replay_verdict import walks_tree
from dfo_apis.datasets.analysis.recipes.root_options import (
    READ_OPTIONS,
    UNREADABLE_BODY,
    canonical_options,
    sorted_options,
)
from dfo_apis.datasets.frames.default_enrichment import KIND_COLUMNS, coverage_roles
from dfo_apis.datasets.frames.frame_name import frame_version_for
from dfo_apis.datasets.identities.surgery import apply_scope_surgery
from dfo_apis.datasets.models.manifest import CoverageModel
from dfo_apis.datasets.models.options import Scope
from dfo_apis.datasets.models.recipe import MAX_RECIPE_BYTES, recipe_body_bytes
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.datasets.versions.manifests.description_steps import stored_unit_request
from dfo_apis.datasets.versions.manifests.manifest import stored_series_conversions
from dfo_apis.stores.database.version_facts import ManifestFacts, VersionFactsMissing
from dfo_apis.stores.dataset_records.snapshot import LiveSnapshotReader
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.materialise.rates.recipes import deflation_basis
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.platform.vocabulary.roles import AXIS_LABELS, ROLE_AXES


class RecipeSkip(StrEnum):
    """Why `normalise-recipes` leaves a row at schema version 1, in the order a row with several
    takes its outcome."""

    # A corrupt recipe: a rolling entry, predicate list or tree node that does not parse.
    ROLLING_ENTRY_INVALID = "rolling_entry_invalid"
    # The stored hashes differ from those v1 computed, as when different engine builds computed
    # frames.
    UNREPRODUCIBLE = "unreproducible"
    # A row from before the count whose copied roots have no `stat_var_count`, so cannot be judged.
    COUNT_UNRECORDED = "count_unrecorded"
    # A root whose rewrite needs its version's roles, which the run cannot rewrite.
    ROOT_UNRESOLVED = "root_unresolved"
    # The registered definition with the root's scope applied does not hash to its `spec_id`, or
    # none is registered.
    SCOPE_UNVERIFIED = "scope_unverified"
    # A rolling tree naming no `anchor_roots`, whose rolling roots the engine cannot give.
    ANCHOR_UNDETERMINED = "anchor_undetermined"
    # A constant-price pin whose roots give no basis or several, or cannot tell, with no `--basis`.
    BASIS_UNDETERMINED = "basis_undetermined"
    # The rewrite still falls short of the canonical form, or the row is no recipe it reads.
    FORM_UNREACHED = "form_unreached"
    # A body at the size bound passes it once a pin gains its basis.
    OVER_SIZE = "over_size"
    # Another frame's live recipe has the rewritten replay key.
    REPLAY_KEY_HELD = "replay_key_held"


class RootCause(StrEnum):
    """Why a root whose rewrite needs its version's roles keeps its options
    (`RecipeSkip.ROOT_UNRESOLVED`)."""

    ROLES_UNREAD = "roles_unread"
    RENDERING_UNPARSED = "rendering_unparsed"


class AnchorCause(StrEnum):
    """Why a rolling tree naming no `anchor_roots` gets none
    (`RecipeSkip.ANCHOR_UNDETERMINED`)."""

    ROLLING_ROOTS_REFUSED = "rolling_roots_refused"


class BasisCause(StrEnum):
    """Why a pin's roots give it no one deflation basis (`RecipeSkip.BASIS_UNDETERMINED`)."""

    ROOT_UNREAD = "root_unread"
    NO_SERIES_RECORD = "no_series_record"
    UNKNOWN_RECIPE = "unknown_recipe"
    NO_SINGLE_DEFLATOR_ROLE = "no_single_deflator_role"
    NO_BASIS = "no_basis"
    SEVERAL_BASES = "several_bases"


type _RootRoles = Callable[[str, str], tuple[str, ...] | None]

_KIND_TOKENS = frozenset({LEGACY_KIND_COLUMN, *KIND_COLUMNS})


def _party_roles(roles: Collection[str]) -> list[str]:
    return sorted(role for role in roles if is_party_role(role))


def _upgraded_columns(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns data-mcp's former replay sent for a copied root, which widened every flow root
    whatever its selection. Unlike that replay, type columns follow the flow party roles the
    version has, and a non-flow root gets no kind columns.
    """
    columns = list(options.get("columns") or ())
    if not (parties := _party_roles(roles)):
        return [column for column in columns if column != LEGACY_KIND_COLUMN]
    if options.get("without_party_totals") and columns and set(columns) <= _KIND_TOKENS:
        return list(KIND_COLUMNS)
    selected = [column for column in columns if column not in _KIND_TOKENS]
    additions = (*(type_column(role) for role in parties), *KIND_COLUMNS)
    return [*selected, *(column for column in additions if column not in selected)]


# The role sets a version with unreadable roles may have. The rewrite's additions for several roles
# are those of each alone, so single roles cover every set.
_UNREAD_ROLE_SETS: tuple[tuple[str, ...], ...] = (
    (),
    *((role,) for role in sorted({*AXIS_LABELS, *ROLE_AXES})),
)


def _reads_roles(options: Mapping[str, Any]) -> bool:
    """Whether the column upgrade of `options` depends on the version's roles."""
    stated = set(options.get("columns") or ())
    return any(
        set(_upgraded_columns(options, roles=roles)) != stated for roles in _UNREAD_ROLE_SETS
    )


def _kind_replaced(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    columns = [column for column in options.get("columns") or () if column != LEGACY_KIND_COLUMN]
    if not _party_roles(roles):
        return columns
    return [*columns, *(column for column in KIND_COLUMNS if column not in columns)]


def _with_canonical_roots(
    recipe: Mapping[str, Any], *, root_roles: _RootRoles
) -> tuple[dict[str, Any] | None, list[tuple[str, RootCause]], int]:
    """`recipe` with each root's request rewritten as v1 wrote it, or `None` when none changes, the
    roots it cannot rewrite with the cause, and how many it widens.

    Only `options` changes. A rewritten root records the options found in `READ_OPTIONS`, by which
    archived replay reads its file.
    """
    roots: list[Mapping[str, Any]] = []
    unresolved: list[tuple[str, RootCause]] = []
    widened = 0
    for root in recipe["roots"]:
        # As the runner reads them.
        options = root.get("options")
        if options is None:
            options = {}
        # data-mcp's former replay widened every copied mint record and nothing else.
        widens = _is_copy(root)
        if widens or LEGACY_KIND_COLUMN in (options.get("columns") or ()):
            dataset = root["dataset"]
            spec_id, content_version = str(dataset["spec_id"]), str(dataset["content_version"])
            roles = root_roles(spec_id, content_version)
            if roles is None and (not widens or _reads_roles(options)):
                unresolved.append((f"{spec_id}@{content_version}", RootCause.ROLES_UNREAD))
                roots.append(root)
                continue
            columns = (
                _upgraded_columns(options, roles=roles or ())
                if widens
                else _kind_replaced(options, roles=roles or ())
            )
            stated = set(options.get("columns") or ())
            canonical = canonical_options({**options, "columns": columns})
            if canonical is None and (LEGACY_KIND_COLUMN in stated or set(columns) != stated):
                unresolved.append((f"{spec_id}@{content_version}", RootCause.RENDERING_UNPARSED))
                roots.append(root)
                continue
            widened += LEGACY_KIND_COLUMN not in stated and not set(columns) <= stated
        else:
            canonical = canonical_options(options)
        if canonical is None:
            canonical = sorted_options(options)
        if canonical == options:
            roots.append(root)
        else:
            # The options it found, unless the root already records those it was read with.
            roots.append({READ_OPTIONS: options, **root, "options": canonical})
    if not unresolved and roots == recipe["roots"]:
        return None, [], 0
    return {**recipe, "roots": roots}, unresolved, widened


@dataclass(frozen=True)
class _Anchoring:
    """`periods_moved` compares the latest-period roots with those read before anchors sat on the
    top node alone.
    """

    recipe: Mapping[str, Any]
    cause: AnchorCause | None = None
    filled: bool = False
    hoisted: bool = False
    periods_moved: bool = False


def _with_anchor_roots(recipe: Mapping[str, Any]) -> _Anchoring:
    """`recipe` with its anchor roots on the top node alone and roots numbered as v1 did. With a
    cause, `recipe` is returned unchanged.
    """
    tree = cast(Mapping[str, Any], recipe["tree"])
    try:
        canonical = canonical_recipe(recipe)
        before = _former_period_roots(tree)
    except AnalysisRefused:
        return _Anchoring(recipe=recipe, cause=AnchorCause.ROLLING_ROOTS_REFUSED)
    if canonical is recipe:
        return _Anchoring(recipe=recipe)
    roots = cast(Sequence[Mapping[str, Any]], recipe["roots"])
    # A top node's empty `anchor_roots` names none, as `anchor_roots_of` reads it.
    named = [
        node
        for node in derived_nodes(tree)
        if node.get(_ANCHOR_ROOTS) or (_ANCHOR_ROOTS in node and node is not tree)
    ]
    # Period roots are compared as root records, since the rewrite renumbers.
    after = {
        _root_key(canonical["roots"][node["root"]])
        for node in canonical["tree"].get(_ANCHOR_ROOTS, ())
    }
    return _Anchoring(
        recipe=canonical,
        filled=not named and _ANCHOR_ROOTS in canonical["tree"],
        # An empty `anchor_roots` below the top is removed but has nothing to hoist.
        hoisted=any(node is not tree and node[_ANCHOR_ROOTS] for node in named),
        periods_moved=bool(named) and {_root_key(roots[index]) for index in before} != after,
    )


def _root_key(root: Mapping[str, Any]) -> str:
    return rfc8785.dumps(root).decode()


def _former_period_roots(tree: Mapping[str, Any]) -> set[int]:
    nodes = list(derived_nodes(tree))
    # A tree with no rolling op-spec takes no period, so its predicates are never read here.
    if not any(
        isinstance(node["op_spec"].get("parameters", {}).get(_ROLLING), Mapping) for node in nodes
    ):
        return set()
    named = [root for node in nodes for root in node.get(_ANCHOR_ROOTS, ())]
    return {node["root"] for node in named or rolling_roots(tree)}


_ANCHOR_ROOTS = "anchor_roots"


_ROLLING = "rolling"


# The longest `by` whose every order data-mcp may have named a frame by.
_MAX_PERMUTED_BY = 4


type _RawSingle = Callable[[str, str], bool]


def _rendering_shared(root: Mapping[str, Any], *, raw_single: _RawSingle) -> bool:
    """Whether a copied root's options may be another request's that reached its frame pair first.

    data-mcp once named a summed and an unsummed read of a one-variable version by one pair. Once a
    second `StatVar` contributes, the two differ, and only the frame itself says which it was.
    """
    if MINT_RECORD_KEY not in root:
        return False
    count = root[MINT_RECORD_KEY]
    if isinstance(count, int) and count >= 2:
        return False
    dataset = root["dataset"]
    if not raw_single(str(dataset["spec_id"]), str(dataset["content_version"])):
        return False
    return not names_its_groupby(root)


def names_its_groupby(root: Mapping[str, Any]) -> bool:
    """Whether the frame pair is one data-mcp named with the options' groupby in the preimage. The
    root must be read as stored, before its options are rewritten. A pair that matches none is
    read as naming no groupby, which marks the root shared.
    """
    options, stored_frame = root.get("options"), root.get("frame")
    if not isinstance(options, Mapping) or not isinstance(stored_frame, Mapping):
        return False
    groupby = options.get("groupby")
    if not isinstance(groupby, Mapping) or stored_frame == root.get("dataset"):
        return False
    by = groupby.get("by")
    if not isinstance(by, list) or not all(isinstance(axis, str) for axis in by):
        return False
    orders = dict.fromkeys(
        (
            tuple(sorted(by)),
            tuple(by),
            *(permutations(by) if len(by) <= _MAX_PERMUTED_BY else ()),
        )
    )
    dataset = root["dataset"]
    digests = dict.fromkeys((None, root.get("artifact_digest")))
    frame = {
        "spec_id": stored_frame.get("spec_id"),
        "content_version": stored_frame.get("content_version"),
    }
    columns = list(options.get("columns") or ())
    return any(
        data_mcp_frame(
            spec_id=str(dataset["spec_id"]),
            content_version=str(dataset["content_version"]),
            columns=columns,
            groupby={**groupby, "by": list(order)},
            without_party_totals=options.get("without_party_totals") is True,
            enrichment_stamp=root.get("enrichment_stamp"),
            artifact_digest=digest,
        )
        == frame
        for order in orders
        for digest in digests
    )


def data_mcp_frame(
    *,
    spec_id: str,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any],
    without_party_totals: bool,
    enrichment_stamp: str | None,
    artifact_digest: str | None,
) -> dict[str, str]:
    return {
        "spec_id": spec_id,
        "content_version": frame_version_for(
            content_version=content_version,
            columns=columns,
            groupby=groupby,
            without_party_totals=without_party_totals,
            enrichment_stamp=enrichment_stamp,
            artifact_digest=artifact_digest,
            keep_by_order=True,
        ),
    }


def raw_single_variable(snapshots: LiveSnapshotReader, spec_id: str, content_version: str) -> bool:
    """Whether the version is raw, has fewer than two contributing variables and could include
    another. A version that cannot be read or traces no observations counts as one.
    """
    try:
        version = snapshots.read_version(spec_id, content_version)
    except VersionFactsMissing:
        return True
    if version is None:
        return True
    if version.base_content_version is not None:
        return False
    if not isinstance(version.facts, ManifestFacts):
        return True
    if _pins_one_stat_var(version.facts.definition):
        return False
    trace = version.facts.trace
    if (contributors := recorded_contributors(trace)) is not None:
        return len(contributors) < 2
    return True


def _pins_one_stat_var(definition: Mapping[str, object]) -> bool:
    """A `spec_id` hashes its identity, so every version has the one pinned `StatVar`."""
    identity = definition.get("identity")
    shape = identity.get("shape") if isinstance(identity, Mapping) else None
    return isinstance(shape, Mapping) and shape.get("kind") == "stat_var"


def _with_rendering_marks(
    recipe: Mapping[str, Any], *, raw_single: _RawSingle
) -> tuple[Mapping[str, Any], int, int]:
    """A root already marked keeps its decision, so a second run reads the first's."""
    roots: list[Mapping[str, Any]] = []
    shared = judged = 0
    for root in recipe["roots"]:
        if MINT_RECORD_KEY in root and RENDERING_SHARED not in root:
            mark = _rendering_shared(root, raw_single=raw_single)
            root = {**root, RENDERING_SHARED: mark}
            shared += mark
            judged += 1
        roots.append(root)
    return (recipe if not judged else {**recipe, "roots": roots}), shared, judged


def root_role_columns(
    snapshots: LiveSnapshotReader, spec_id: str, content_version: str
) -> tuple[str, ...] | None:
    """`None` when the version or its facts are missing or its coverage does not validate."""
    try:
        version = snapshots.read_version(spec_id, content_version)
    except VersionFactsMissing:
        return None
    if version is None or not isinstance(version.facts, ManifestFacts):
        return None
    try:
        coverage = CoverageModel.model_validate(version.facts.coverage)
    except ValidationError:
        return None
    return coverage_roles(coverage)


type _ScopeVerified = Callable[[str, str], bool]


def scope_fixed_point(specs: SpecReader, spec_id: str, scope: str) -> bool:
    """Whether applying `scope` to the definition of `spec_id` hashes to `spec_id` again, so that
    the runner, which reads the spec alone, reads the rows the scope kept. False when no
    definition is registered, it is quarantined or the scope is no mint scope.
    """
    try:
        parsed = Scope.model_validate_json(scope)
        stored = specs.read_definition(spec_id)
        if stored is None:
            return False
        scoped = apply_scope_surgery(stored.identity, scope=parsed)
        if stored.identity_version == "2":
            return _v2_fixed_point(stored.identity, scoped, spec_id)
        return recompute_identity(scoped).spec_id == spec_id
    except (ValidationError, IdentityError, IdentityQuarantined):
        return False


def _v2_fixed_point(
    stored: Mapping[str, object], scoped: Mapping[str, object], spec_id: str
) -> bool:
    """A definition stored in public form has no engine shape, so only a scope that leaves it
    unchanged is a fixed point.
    """
    shape = stored.get("shape")
    if not (isinstance(shape, Mapping) and "kind" in shape):
        return scoped == stored
    return mint_spec_id(runtime.engine_bytes(scoped)) == spec_id


def _with_cleared_scopes(
    recipe: Mapping[str, Any], *, scope_verified: _ScopeVerified
) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """Clearing moves no hash. Also returns the roots whose scope is no fixed point, left as stored."""
    roots: list[Mapping[str, Any]] = []
    unverified: list[str] = []
    for root in recipe["roots"]:
        if not states_scope(root):
            roots.append(root)
            continue
        dataset = root["dataset"]
        spec_id = str(dataset["spec_id"])
        scope = root["scope"]
        if isinstance(scope, Mapping) and scope_verified(
            spec_id, json.dumps(scope, sort_keys=True)
        ):
            roots.append({**root, "scope": {}})
        else:
            unverified.append(f"{spec_id}@{dataset['content_version']}")
            roots.append(root)
    if roots == recipe["roots"]:
        return recipe, tuple(unverified)
    return {**recipe, "roots": roots}, tuple(unverified)


def holds_copied_root(recipe: object) -> bool:
    roots = recipe.get("roots") if isinstance(recipe, Mapping) else None
    if not isinstance(roots, list):
        return False
    return any(isinstance(root, Mapping) and MINT_RECORD_KEY in root for root in roots)


def form_of(recipe: object) -> object:
    return recipe.get("schema_version") if isinstance(recipe, Mapping) else None


@dataclass(frozen=True)
class Plan:
    """A stored version 1 row and what the rewrite makes of it. `upgraded` is `None` when a reason
    leaves the row as it is.
    """

    spec_id: str
    content_version: str
    stored: Mapping[str, Any]
    found: Normalised | None
    reasons: tuple[RecipeSkip, ...]
    faults: tuple[FormFault, ...]
    upgraded: dict[str, Any] | None
    error: str | None = None
    shared_used: bool = False
    at: str | None = None

    @property
    def pair(self) -> str:
        return f"{self.spec_id}@{self.content_version}"

    @property
    def periods_moved(self) -> bool:
        return self.found is not None and self.found.anchoring.periods_moved


def rolling_entry_invalid(row: Mapping[str, Any]) -> Plan | None:
    """`None` for any other row. A tree the runner cannot walk is left to `planned` as
    `form_unreached`.
    """
    stored = row["recipe"]
    if not walks_tree(stored):
        return None
    try:
        check_rolling_entries(stored.get("tree"))
    except ParameterInvalid as exc:
        return Plan(
            spec_id=str(row["subject_id"]),
            content_version=str(row["content_version"]),
            stored=stored,
            found=None,
            reasons=(RecipeSkip.ROLLING_ENTRY_INVALID,),
            faults=(),
            upgraded=None,
            at=exc.at,
        )
    return None


def planned(
    row: Mapping[str, Any],
    *,
    runner_since: datetime,
    root_bases: _RootBases,
    root_roles: _RootRoles,
    raw_single: _RawSingle,
    scope_verified: _ScopeVerified,
    bases: _PinBases | None = None,
    shared: bool | None = None,
) -> Plan:
    """`row` and its rewrite. `shared` is the row's `--shared`, which settles `count_unrecorded`. A
    recipe that cannot be read takes `form_unreached`, so one malformed row does not stop the
    others. The written body drops the owner's `FROZEN_MARK`.
    """
    stored = cast(Mapping[str, Any], row["recipe"])
    copied = holds_copied_root(stored)
    uncounted = not copied and cast(datetime, row["recorded_at"]) < runner_since
    shared_used = uncounted and shared is not None
    error: str | None = None
    found: Normalised | None = None
    try:
        source = stored if shared is None or not shared_used else _marked_shared(stored, shared)
        found = normalised_recipe(
            source,
            root_bases=root_bases,
            root_roles=root_roles,
            raw_single=raw_single,
            scope_verified=scope_verified,
            bases=bases,
        )
    except UNREADABLE_BODY as exc:
        error = type(exc).__name__
    reasons: list[RecipeSkip] = []
    try:
        reproduced = recipe_hashes(stored) == (row["normal_form_hash"], row["replay_key"])
    except UNREADABLE_BODY:
        reproduced = False
    if not reproduced:
        reasons.append(RecipeSkip.UNREPRODUCIBLE)
    if uncounted and not shared_used:
        reasons.append(RecipeSkip.COUNT_UNRECORDED)
    if found is not None and found.unresolved:
        reasons.append(RecipeSkip.ROOT_UNRESOLVED)
    if found is not None and found.unverified:
        reasons.append(RecipeSkip.SCOPE_UNVERIFIED)
    if found is not None and found.anchor_cause is not None:
        reasons.append(RecipeSkip.ANCHOR_UNDETERMINED)
    if found is not None and found.undetermined:
        reasons.append(RecipeSkip.BASIS_UNDETERMINED)
    faults: list[FormFault] = []
    upgraded: dict[str, Any] | None = None
    if found is None:
        reasons.append(RecipeSkip.FORM_UNREACHED)
    elif not reasons:
        kept = {key: value for key, value in found.recipe.items() if key != FROZEN_MARK}
        body = {**kept, "schema_version": RECIPE_FORM}
        faults = form_faults(body)
        if faults:
            reasons.append(RecipeSkip.FORM_UNREACHED)
        else:
            # The stored hashes reproduce and the form test passed, so the hashes can read the body.
            normal_hash, key = recipe_hashes(body)
            upgraded = {**body, "normal_form_hash": normal_hash, "replay_key": key}
            if recipe_body_bytes(upgraded) > MAX_RECIPE_BYTES:
                reasons.append(RecipeSkip.OVER_SIZE)
                upgraded = None
    return Plan(
        spec_id=str(row["subject_id"]),
        content_version=str(row["content_version"]),
        stored=stored,
        found=found,
        reasons=tuple(reasons),
        faults=tuple(faults),
        upgraded=upgraded,
        error=error,
        shared_used=shared_used,
    )


def _marked_shared(recipe: Mapping[str, Any], shared: bool) -> Mapping[str, Any]:
    return {**recipe, "roots": [{**root, RENDERING_SHARED: shared} for root in recipe["roots"]]}


def _is_copy(root: Mapping[str, Any]) -> bool:
    """Only a copy has `stat_var_count` or a `RENDERING_SHARED` mark."""
    return MINT_RECORD_KEY in root or RENDERING_SHARED in root


type _RootBases = Callable[[str, str], frozenset[DeflationBasis] | BasisCause]

type _PinBases = Mapping[str | None, DeflationBasis]
"""`None` keys the pair-wide basis, given to every pin its roots cannot settle."""


@dataclass(frozen=True)
class UndeterminedPin:
    """`candidates` are the bases a `--basis` may give: those the readable roots deflated on, and
    every one when they give none.
    """

    pin: str
    roots: tuple[tuple[str, str], ...]
    unread: tuple[tuple[tuple[str, str], BasisCause], ...]
    cause: BasisCause
    candidates: frozenset[DeflationBasis]


@dataclass(frozen=True)
class Normalised:
    recipe: Mapping[str, Any]
    rewritten: bool
    undetermined: tuple[UndeterminedPin, ...]
    unresolved: list[tuple[str, RootCause]]
    anchor_cause: AnchorCause | None
    anchoring: _Anchoring
    widened: int
    shared: int
    judged: int
    pins: frozenset[str] = frozenset()
    applied: frozenset[str] = frozenset()
    wide_used: bool = False
    unverified: tuple[str, ...] = ()

    @property
    def basis_used(self) -> bool:
        return bool(self.applied)


def normalised_recipe(
    recipe: Mapping[str, Any],
    *,
    root_bases: _RootBases,
    root_roles: _RootRoles,
    raw_single: _RawSingle,
    scope_verified: _ScopeVerified,
    bases: _PinBases | None = None,
) -> Normalised:
    """The stored recipe with every rewrite that applies. Copies are judged first, from their
    options as stored. The pair-wide basis settles pins only when it is a candidate of every one.
    """
    marked, shared, judged = _with_rendering_marks(recipe, raw_single=raw_single)
    rooted, unresolved, widened = _with_canonical_roots(marked, root_roles=root_roles)
    cleared, unverified = _with_cleared_scopes(
        marked if rooted is None else rooted, scope_verified=scope_verified
    )
    anchoring = _with_anchor_roots(dict(merged_recipe(cleared)))
    rewritten = dict(anchoring.recipe)
    given = dict(bases or {})
    wide = given.pop(None, None)
    names = pin_names(rewritten["tree"])
    chosen: dict[str, DeflationBasis] = {
        pin: basis for pin, basis in given.items() if pin is not None
    }

    def pinned_with(
        chosen: Mapping[str, DeflationBasis],
    ) -> tuple[Mapping[str, Any], set[str], list[UndeterminedPin]]:
        applied: set[str] = set()
        undetermined: list[UndeterminedPin] = []
        tree = _basis_pinned(
            rewritten["tree"],
            roots=rewritten["roots"],
            root_bases=root_bases,
            chosen=chosen,
            names=names,
            applied=applied,
            undetermined=undetermined,
        )
        return tree, applied, undetermined

    tree, applied, undetermined = pinned_with(chosen)
    wide_used = (
        wide is not None
        and bool(undetermined)
        and all(wide in pin.candidates for pin in undetermined)
    )
    if wide_used:
        tree, applied, undetermined = pinned_with(
            {**chosen, **{pin.pin: cast(DeflationBasis, wide) for pin in undetermined}}
        )
    rewritten["tree"] = tree
    return Normalised(
        recipe=rewritten,
        rewritten=any(rewritten[key] != marked[key] for key in ("tree", "roots")),
        undetermined=tuple(undetermined),
        unresolved=unresolved,
        anchor_cause=anchoring.cause,
        anchoring=anchoring,
        widened=widened,
        shared=shared,
        judged=judged,
        pins=frozenset(names.values()),
        applied=frozenset(applied),
        wide_used=wide_used,
        unverified=unverified,
    )


type _PinPath = tuple[tuple[str, ...], str]


def pin_names(tree: Mapping[str, Any]) -> dict[_PinPath, str]:
    """The parameter, or with the input slots too where several op-specs pin it, so `--basis` names
    one.
    """
    found: list[_PinPath] = []

    def walk(node: Mapping[str, Any], path: tuple[str, ...]) -> None:
        if "root" in node:
            return
        for slot, child in node["inputs"].items():
            walk(child, (*path, slot))
        parameters = node["op_spec"].get("parameters") or {}
        found.extend((path, name) for name in sorted(PIN_SLOTS.keys() & parameters.keys()))

    walk(tree, ())
    repeated = {name for _, name in found if sum(other == name for _, other in found) > 1}
    return {
        (path, name): "/".join((name, *path)) if name in repeated else name for path, name in found
    }


def _basis_pinned(
    node: Mapping[str, Any],
    *,
    roots: Sequence[Mapping[str, Any]],
    root_bases: _RootBases,
    chosen: Mapping[str, DeflationBasis],
    names: Mapping[_PinPath, str],
    applied: set[str],
    undetermined: list[UndeterminedPin],
    path: tuple[str, ...] = (),
) -> Mapping[str, Any]:
    """A pin takes the roots' basis only when all are read and give one, else the `chosen` one if it
    is a candidate, else it joins `undetermined`.
    """
    if "root" in node:
        return node
    inputs: dict[str, Mapping[str, Any]] = {
        slot: _basis_pinned(
            child,
            roots=roots,
            root_bases=root_bases,
            chosen=chosen,
            names=names,
            applied=applied,
            undetermined=undetermined,
            path=(*path, slot),
        )
        for slot, child in node["inputs"].items()
    }
    parameters = node["op_spec"]["parameters"]
    pinned: dict[str, object] = {}
    for name in sorted(PIN_SLOTS.keys() & parameters.keys()):
        pin = unit_cell_from_json(parameters[name])
        if pin is None or not constant_without_basis(pin):
            continue
        slot = PIN_SLOTS[name]
        fed = (
            list(node["inputs"].values())
            if slot is None
            else [node["inputs"].get(slot, node["inputs"]["frame_ref"])]
        )
        datasets = [roots[index]["dataset"] for child in fed for index in _root_indexes(child)]
        fed_roots = sorted(
            {(str(dataset["spec_id"]), str(dataset["content_version"])) for dataset in datasets}
        )
        bases: set[DeflationBasis] = set()
        unread: list[tuple[tuple[str, str], BasisCause]] = []
        for root in fed_roots:
            found = root_bases(*root)
            if isinstance(found, BasisCause):
                unread.append((root, found))
            else:
                bases |= found
        if not unread and len(bases) == 1:
            pinned[name] = unit_cell_to_json(_with_basis(pin, next(iter(bases))))
            continue
        named = names[(path, name)]
        candidates = frozenset(bases) or frozenset(get_args(DeflationBasis))
        if (basis := chosen.get(named)) is not None and basis in candidates:
            pinned[name] = unit_cell_to_json(_with_basis(pin, basis))
            applied.add(named)
            continue
        cause = (
            unread[0][1] if unread else BasisCause.SEVERAL_BASES if bases else BasisCause.NO_BASIS
        )
        undetermined.append(
            UndeterminedPin(
                pin=named,
                roots=tuple(fed_roots),
                unread=tuple(unread),
                cause=cause,
                candidates=candidates,
            )
        )
    if not pinned and all(inputs[slot] is node["inputs"][slot] for slot in inputs):
        return node
    op_spec = node["op_spec"]
    return {
        **node,
        "op_spec": {**op_spec, "parameters": {**parameters, **pinned}},
        "inputs": inputs,
    }


def _root_indexes(node: Mapping[str, Any]) -> Iterator[int]:
    if "root" in node:
        yield node["root"]
        return
    for child in node["inputs"].values():
        yield from _root_indexes(child)


def _with_basis(cell: UnitCell, basis: DeflationBasis) -> UnitCell:
    if isinstance(cell, ComposedUnit):
        return ComposedUnit(
            numerator=_side_with_basis(cell.numerator, basis),
            denominator=_side_with_basis(cell.denominator, basis),
        )
    return _side_with_basis(cell, basis)


def _side_with_basis[T](side: T, basis: DeflationBasis) -> T:
    if isinstance(side, UnitRequest) and side_without_basis(side):
        return replace(side, deflation_basis=basis)
    return side


def root_deflation_bases(
    snapshots: LiveSnapshotReader, spec_id: str, content_version: str
) -> frozenset[DeflationBasis] | BasisCause:
    """The bases the root version deflated on at constant prices, as the conversion labels its
    cells. A derived version reads its base's. Empty without a constant-price request.
    """
    try:
        version = snapshots.read_version(spec_id, content_version)
        if version is not None and version.base_content_version is not None:
            version = snapshots.read_version(spec_id, version.base_content_version)
    except VersionFactsMissing:
        return BasisCause.ROOT_UNREAD
    if version is None or not isinstance(version.facts, ManifestFacts):
        return BasisCause.ROOT_UNREAD
    request = stored_unit_request(version.facts.definition)
    if request is None or request.get("prices") != "constant":
        return frozenset()
    conversions = stored_series_conversions(version.facts)
    if not conversions:
        return BasisCause.NO_SERIES_RECORD
    bases: set[DeflationBasis] = set()
    for (_stat_var, roles), conversion in conversions.items():
        recipe = RECIPE_BODIES.get(conversion.recipe_id)
        if recipe is None:
            return BasisCause.UNKNOWN_RECIPE
        basis = deflation_basis(recipe, role_sets=[tuple(role for role, _ in roles)])
        if basis is None:
            return BasisCause.NO_SINGLE_DEFLATOR_ROLE
        bases.add(basis)
    return frozenset(bases)
