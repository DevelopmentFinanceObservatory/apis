from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import cache, partial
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
    NormalisedRecipe,
    RecipeRecord,
    canonical_recipe,
    constant_without_basis,
    form_faults,
    form_refusal,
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
from dfo_apis.stores.dataset_records.snapshot import LiveSnapshotReader
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts, VersionFactsMissing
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

    # A corrupt recipe (`dfo_analysis_engine.spec.recipe.check_rolling_entries`): a rolling entry
    # or predicate list that does not parse, or a tree node without the object the walk reads.
    ROLLING_ENTRY_INVALID = "rolling_entry_invalid"
    # The stored hashes differ from those the analysis route computes from the stored recipe,
    # as for a tree whose frames different engine builds computed.
    UNREPRODUCIBLE = "unreproducible"
    # A row recorded before the runner first wrote whose roots have no `stat_var_count`: a
    # data-mcp row from before the count, whose copied roots the run cannot judge.
    COUNT_UNRECORDED = "count_unrecorded"
    # A root whose rewrite needs its version's roles, for the legacy `kind` column or a request
    # data-mcp's former replay widened, that the run cannot rewrite (`RootCause`).
    ROOT_UNRESOLVED = "root_unresolved"
    # A root states a scope the run cannot clear: the registered definition of its
    # `dataset.spec_id`, with the scope applied, does not hash to that `spec_id`, or no such
    # definition is registered (`scope_fixed_point`).
    SCOPE_UNVERIFIED = "scope_unverified"
    # A rolling tree naming no `anchor_roots` whose rolling roots the engine cannot give
    # (`AnchorCause`).
    ANCHOR_UNDETERMINED = "anchor_undetermined"
    # A pin of a constant-price unit without its basis whose readable roots do not give any basis or
    # several, or one of whose roots' stored versions cannot tell (`root_deflation_bases`), with no
    # `--basis` settling it (`UndeterminedPin`).
    BASIS_UNDETERMINED = "basis_undetermined"
    # The rewritten recipe still falls short of the canonical form (`recipe_store.form_faults`),
    # or the stored recipe is no recipe the rewrite reads (`root_options.UNREADABLE_BODY`).
    FORM_UNREACHED = "form_unreached"
    # The rewritten body passes `publish_models.MAX_RECIPE_BYTES`, as a body at the bound does
    # once a pin gains its basis.
    OVER_SIZE = "over_size"
    # Another frame's live recipe has the replay key the rewritten recipe computes, and is
    # neither a schema version 2 row of the same recipe nor a row the run moves off the key.
    REPLAY_KEY_HELD = "replay_key_held"


class WriteSkip(StrEnum):
    """Why a write keeps a body stating version 1 as sent where `normalise-recipes` would bring
    its row to version 2 only under a flag (`normalised_record`)."""

    # The rewrite's anchor hoist changes the roots its latest period is taken over
    # (`Plan.periods_moved`), which the run writes only under `--allow-moved-periods`.
    PERIODS_MOVED = "periods_moved"


class RootCause(StrEnum):
    """Why a root whose rewrite needs its version's roles keeps its options
    (`RecipeSkip.ROOT_UNRESOLVED`)."""

    # Its version is missing as a mint result, has no facts, or stores coverage that does not
    # validate, so it cannot say the roles its rewritten columns follow.
    ROLES_UNREAD = "roles_unread"
    # Its options state a member the analysis route's request does not write, or a rendering
    # `root_options.RootRendering` refuses (`root_options.canonical_options`).
    RENDERING_UNPARSED = "rendering_unparsed"


class AnchorCause(StrEnum):
    """Why a rolling tree naming no `anchor_roots` gets none
    (`RecipeSkip.ANCHOR_UNDETERMINED`)."""

    # The engine refuses to give the roots its rolling periods are taken over
    # (`dfo_analysis_engine.spec.rolling.rolling_roots`), as for a predicate that is no object.
    ROLLING_ROOTS_REFUSED = "rolling_roots_refused"


class BasisCause(StrEnum):
    """Why a pin's roots give it no one deflation basis (`RecipeSkip.BASIS_UNDETERMINED`)."""

    # A root's version, or the base version of a derived one, is missing as a mint result or its
    # row has no facts.
    ROOT_UNREAD = "root_unread"
    # A root asks constant prices and stores no per-group conversion record.
    NO_SERIES_RECORD = "no_series_record"
    # A root's record identifies a recipe this build lacks.
    UNKNOWN_RECIPE = "unknown_recipe"
    # The root data have no single deflator role declared by the recipe.
    NO_SINGLE_DEFLATOR_ROLE = "no_single_deflator_role"
    # No root converted at constant prices.
    NO_BASIS = "no_basis"
    # The roots deflated on more than one basis.
    SEVERAL_BASES = "several_bases"


type _RootRoles = Callable[[str, str], tuple[str, ...] | None]
"""The role columns of a root version's frame (`root_role_columns`), by its `spec_id` and
`content_version`, or `None` when its stored version cannot say."""


# The party kind tokens a recorded selection may include, the legacy one among them.
_KIND_TOKENS = frozenset({LEGACY_KIND_COLUMN, *KIND_COLUMNS})


def _party_roles(roles: Collection[str]) -> list[str]:
    """The roles of `roles` that are parties of a flow, sorted, by the mint door's test
    (`dfo_data_tools.materialise.reads.enrichment.is_party_role`): a role on a flow axis, `origin` and
    `destination` among them."""
    return sorted(role for role in roles if is_party_role(role))


def _upgraded_columns(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns data-mcp's former replay sent for a copied root of `options` on a version
    whose frame has `roles` (`data_mcp.frame_materialisation.replayed_mint_options`), a flow
    root being one whose roles have a flow party role (`_party_roles`). That replay widened
    every flow root whatever its selection, a label-only one or one already complete
    included, and this does the same. It differs where that replay's request was refused: the
    type columns are those of the flow party roles the version has, where the replay added
    `financingProvider_type` and `financingRecipient_type` whatever it had, and a non-flow
    root does not take any kind columns, which its version's frame cannot have.

    On a flow root a cut asking for kinds alone (`without_party_totals`) reads the three kind
    columns, and any other request keeps its columns but the kind tokens and adds the type
    column of each flow party role among `roles` and the three kind columns where it lacks
    them. On any other root the legacy `kind` token gives way to the kinds its roles take,
    none."""
    columns = list(options.get("columns") or ())
    if not (parties := _party_roles(roles)):
        return [column for column in columns if column != LEGACY_KIND_COLUMN]
    if options.get("without_party_totals") and columns and set(columns) <= _KIND_TOKENS:
        return list(KIND_COLUMNS)
    selected = [column for column in columns if column not in _KIND_TOKENS]
    additions = (*(type_column(role) for role in parties), *KIND_COLUMNS)
    return [*selected, *(column for column in additions if column not in selected)]


# The role sets a version whose roles the run cannot read may have, for the outcome of its
# rewrite: none on a flow axis, or any one of the flow party roles the mint door admits
# (`dfo_data_tools.materialise.reads.enrichment.is_party_role`): the axis labels and every graph role the spec kit
# places on an axis (`dfo_data_tools.platform.vocabulary.roles.ROLE_AXES`), a closed set. The rewrite adds each present
# party role's type column and the kind columns, so a set of several adds what its members add
# alone, and the single roles cover every set.
_UNREAD_ROLE_SETS: tuple[tuple[str, ...], ...] = (
    (),
    *((role,) for role in sorted({*AXIS_LABELS, *ROLE_AXES})),
)


def _reads_roles(options: Mapping[str, Any]) -> bool:
    """Whether `options` needs the version's roles to upgrade its columns. This is true if
    `_upgraded_columns` changes the set of declared columns for any possible role set
    (`_UNREAD_ROLE_SETS`). The legacy `kind` token changes on every role set."""
    stated = set(options.get("columns") or ())
    return any(
        set(_upgraded_columns(options, roles=roles)) != stated for roles in _UNREAD_ROLE_SETS
    )


def _kind_replaced(options: Mapping[str, Any], *, roles: Collection[str]) -> list[str]:
    """The columns of a root of `options` other than a mint-record copy, on a version whose
    frame has `roles`, with the legacy `kind` token replaced by the kind columns those roles
    take: all three when one is a flow party role (`_party_roles`), none otherwise."""
    columns = [column for column in options.get("columns") or () if column != LEGACY_KIND_COLUMN]
    if not _party_roles(roles):
        return columns
    return [*columns, *(column for column in KIND_COLUMNS if column not in columns)]


def _with_canonical_roots(
    recipe: Mapping[str, Any], *, root_roles: _RootRoles
) -> tuple[dict[str, Any] | None, list[tuple[str, RootCause]], int]:
    """`recipe` with each root's request rewritten as the analysis route writes it today
    (`root_options.stated_options`), or `None` when every root's already is; the
    `spec_id@content_version` of each root it cannot rewrite, with the cause; and how many
    roots naming no `kind` it widens.

    A copied mint record (`_is_copy`) takes the columns data-mcp's former replay sent for it
    (`_upgraded_columns`), whatever its selection, decided by the roles its version's stored
    coverage lists. The legacy `kind` token gives way, and a flow root gains the type column
    of each flow party role its version has and the three kind columns where it lacks them,
    since data-mcp now replays recorded root options as they are.
    Any other request keeps its columns, and a root the runner recorded naming `kind` has it
    replaced by the kind columns its roles take (`_kind_replaced`). A root's request is its
    `options`.
    its reading, the `dataset` version, `frame`, any `enrichment_stamp` and `artifact_digest`,
    and its `scope` stay as stored, since only a mint reads a version again and the normal form
    reads only `spec_id` and `options`, and a root whose `options` it rewrites records the
    options it found in `READ_OPTIONS`, which an archived replay reads its file by
    (`recipe_replay.StoredRootSource`). Any other root whose options the route's request cannot
    say has its columns sorted and listed once and its `groupby.by` sorted, its other members
    as stored (`root_options.sorted_options`). A root whose version cannot say its roles is
    rewritten so when its outcome is the same on every role set it may use (`_reads_roles`).
    A root whose rewrite needs its version's roles when the version cannot say them, or whose
    upgraded options the route's request cannot say, is not rewritten."""
    roots: list[Mapping[str, Any]] = []
    unresolved: list[tuple[str, RootCause]] = []
    widened = 0
    for root in recipe["roots"]:
        # Options left out or `null` read as `{}`, as the runner reads them
        # (`root_options.record_rendering`).
        options = root.get("options")
        if options is None:
            options = {}
        # data-mcp's former replay widened every mint record a recipe copied, and nothing
        # else: the runner reads its roots as they state their rendering.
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
    """What the anchor rewrite makes of a stored recipe: `recipe`, the recipe itself when it
    changes nothing; `cause`, why the engine does not give any anchor roots; `filled`, whether a rolling tree
    naming none gets them; `hoisted`, whether a node below the top names anchor roots the
    rewrite moves to the top; and
    `periods_moved`, whether the roots its latest period is taken over change from those the
    engine read before it placed anchor roots on the top node alone."""

    recipe: Mapping[str, Any]
    cause: AnchorCause | None = None
    filled: bool = False
    hoisted: bool = False
    periods_moved: bool = False


def _with_anchor_roots(recipe: Mapping[str, Any]) -> _Anchoring:
    """`recipe` in the canonical form the analysis route stores
    (`recipe_store.canonical_recipe`): its anchor roots on its top node alone, those of a
    rolling tree naming none derived, those below the top hoisted along each rolling path and
    removed, and its roots numbered as the route numbers them. With the cause, `recipe` itself
    when the engine refuses to give them."""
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
    # The period roots compared as the root records they name, since the rewrite renumbers.
    after = {
        _root_key(canonical["roots"][node["root"]])
        for node in canonical["tree"].get(_ANCHOR_ROOTS, ())
    }
    return _Anchoring(
        recipe=canonical,
        filled=not named and _ANCHOR_ROOTS in canonical["tree"],
        # An empty `anchor_roots` below the top is removed, but names no root to hoist.
        hoisted=any(node is not tree and node[_ANCHOR_ROOTS] for node in named),
        periods_moved=bool(named) and {_root_key(roots[index]) for index in before} != after,
    )


def _root_key(root: Mapping[str, Any]) -> str:
    """The root record `root` as one comparable string."""
    return rfc8785.dumps(root).decode()


def _former_period_roots(tree: Mapping[str, Any]) -> set[int]:
    """The roots the engine took `tree`'s latest period over before it read the top node's
    anchor roots alone: those every node names, else the rolling roots."""
    nodes = list(derived_nodes(tree))
    # A tree with no rolling op-spec does not take any period, as `anchor_roots_of` reads it, so its
    # predicates are never read here.
    if not any(
        isinstance(node["op_spec"].get("parameters", {}).get(_ROLLING), Mapping) for node in nodes
    ):
        return set()
    named = [root for node in nodes for root in node.get(_ANCHOR_ROOTS, ())]
    return {node["root"] for node in named or rolling_roots(tree)}


_ANCHOR_ROOTS = "anchor_roots"


_ROLLING = "rolling"


# The longest `by` whose every order data-mcp may have named a frame by
# (`data_mcp.frame_materialisation.named_groupbys`).
_MAX_PERMUTED_BY = 4


type _RawSingle = Callable[[str, str], bool]
"""Whether a root's dataset version is raw and holds fewer than two contributing StatVars, or
cannot be read (`raw_single_variable`), by its `spec_id` and `content_version`."""


def _rendering_shared(root: Mapping[str, Any], *, raw_single: _RawSingle) -> bool:
    """Whether `root`, as stored, is a mint-record copy whose options may be those of another
    request that reached its frame pair first: it includes `stat_var_count`, that count is not
    two or more, its dataset version is raw with fewer than two contributing statistical variables or cannot
    be read (`raw_single`), and its pair does not name its groupby (`names_its_groupby`).

    Before data-mcp named a groupby in a frame's pair, a summed and an unsummed request over a
    version one `StatVar` contributes to reached one pair, and the mint record copied into the
    recipe is the first request's. Once a second `StatVar` contributes, the two renderings
    differ, and only such a root's frame says which it was. A runner record states its
    rendering and is never marked."""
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
    """Whether `root`'s frame pair is one data-mcp named with its options' groupby in the
    preimage (`common.materialisation.frame_name.frame_ref_for`): `frame_ref_under` with no
    render format and no sum rule, with `by` in the sorted order, the recorded order or, for a
    `by` of at most `_MAX_PERMUTED_BY` axes, any order, and with or without the root's
    `artifact_digest`.

    The root is read as stored, before the task rewrites its options. A sha256 match names the
    pair's preimage, so a match is never a coincidence; a root whose pair matches none is read
    as naming no groupby, which marks it shared, as is a root missing its `options` or `frame`."""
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
    """The pair data-mcp names a frame of these options by
    (`common.materialisation.frame_name.frame_ref_for` with `keep_by_order`):
    `frame_name.frame_version_for` with `groupby.by` in the order given, and an
    `artifact_digest` member when one is given."""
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
    """Whether the dataset version `spec_id`, `content_version` is raw (no
    `base_content_version`), has fewer than two contributing statistical variables, as
    `analysis_roots.LiveRootSource` reads them from its trace (`recorded_contributors`), and
    could include another variable. Its definition does not pin one `StatVar` (`_pins_one_stat_var`). A
    version missing as a mint result counts as one, as does one whose row has no facts
    (`VersionFactsMissing`), and so does one whose trace counts no observations, since only its
    stored frame, which this task does not read, then names its contributors."""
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
    """Whether the stored `definition` pins its one `StatVar`: its identity's `shape` is the
    pinned arm (`kind` `stat_var`), which resolves to that `StatVar` alone
    (`adapter.resolve_definition_members`). A `spec_id` is the hash of its identity, so every
    version of the spec has that `StatVar` and no other, and a summed and an unsummed read of
    it are one rendering for good. A composite cannot pin a `StatVar`
    (`dfo_data_tools.indexes.code_index.model.composites.component_identities`)."""
    identity = definition.get("identity")
    shape = identity.get("shape") if isinstance(identity, Mapping) else None
    return isinstance(shape, Mapping) and shape.get("kind") == "stat_var"


def _with_rendering_marks(
    recipe: Mapping[str, Any], *, raw_single: _RawSingle
) -> tuple[Mapping[str, Any], int, int]:
    """`recipe` with `RENDERING_SHARED` written on each mint-record copy (it includes
    `stat_var_count`) that has no such member, judged from the root as stored
    (`_rendering_shared`); how many it marks true, and how many it judges. A root that
    includes the member was judged by an earlier run, from the options stored at that time, so a
    second run reads the first's decision."""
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
    """The role columns of the frame of the root version `spec_id`, `content_version`, from the
    coverage its version stores (`default_enrichment.coverage_roles`), or `None` when the
    version is missing as a mint result, its row has no facts (`VersionFactsMissing`), or its
    coverage does not validate."""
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
"""Whether a root's recorded scope, as its sorted JSON, is a fixed point of the registered
definition of the root's `dataset.spec_id` (`scope_fixed_point`), by that `spec_id`."""


def scope_fixed_point(specs: SpecReader, spec_id: str, scope: str) -> bool:
    """Whether the scope `scope`, a root's recorded `scope` as JSON, leaves the registered
    definition of `spec_id` as it is: that definition with the scope applied as a mint applies
    it (`surgery.apply_scope_surgery`) hashes to `spec_id` again. data-mcp records a scoped
    root's `dataset.spec_id` as the identity the mint served after applying the scope, which
    such a definition is, so the root's spec identifies the scoped definition and the runner,
    which reads the spec alone, reads the rows the scope kept. False when no definition is
    registered under `spec_id`, it is quarantined, or the scope is no mint scope
    (`mint_models.Scope`). An identity version 2 definition is compared with no alias table
    (`_v2_fixed_point`); a spec1 definition is recomputed."""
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
    """Whether `scoped`, the stored identity version 2 definition `stored` of `spec_id` with a
    scope applied, is that definition. It is canonicalised (`runtime.engine_bytes`), which
    sorts and NFC-normalises its refs and folds its defaults as a mint does, and its id
    compared. A stored definition holds first names, which no alias row renames. A definition
    stored in public form, a derived one or one the engine projection cannot hold, has no
    engine shape a scope applies to, so only a scope that leaves it unchanged is a fixed
    point."""
    shape = stored.get("shape")
    if not (isinstance(shape, Mapping) and "kind" in shape):
        return scoped == stored
    return mint_spec_id(runtime.engine_bytes(scoped)) == spec_id


def _with_cleared_scopes(
    recipe: Mapping[str, Any], *, scope_verified: _ScopeVerified
) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """`recipe` with the `scope` of each root that states one (`recipe_store.states_scope`)
    cleared to `{}`, as the analysis runner records a root, where the scope is a fixed point of
    its spec (`scope_verified`), and the `spec_id@content_version` of each root whose scope is
    not, left as stored. The normal form reads a root's `spec_id` and `options` alone, so
    clearing moves no hash."""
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
    """Whether a root of the stored recipe `recipe` was copied from a data-mcp mint record: it
    includes `stat_var_count`."""
    roots = recipe.get("roots") if isinstance(recipe, Mapping) else None
    if not isinstance(roots, list):
        return False
    return any(isinstance(root, Mapping) and MINT_RECORD_KEY in root for root in roots)


def form_of(recipe: object) -> object:
    """The `schema_version` a stored recipe body states."""
    return recipe.get("schema_version") if isinstance(recipe, Mapping) else None


@dataclass(frozen=True)
class Plan:
    """A stored row at schema version 1 and what the rewrite makes of it, read before the run's
    transaction: `found`, the rewrite, `None` when the stored recipe is no recipe the rewrite
    reads, and `error`, the class of what reading it raised; `reasons`, the applicable skip
    reasons except `replay_key_held`; `faults`, how a rewrite that reached no other reason falls
    short of the canonical form; `upgraded`, the body the run writes, at `RECIPE_FORM` with its
    new hashes, `None` when a reason leaves the row as it is; `shared_used`, whether a
    `--shared` settled its `count_unrecorded`; and `at`, where a `rolling_entry_invalid` row's
    tree does not parse."""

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
        """Whether the rewrite's anchor hoist changes the roots its latest period is taken
        over."""
        return self.found is not None and self.found.anchoring.periods_moved


def rolling_entry_invalid(row: Mapping[str, Any]) -> Plan | None:
    """The plan of a stored row whose tree's rolling entries do not parse
    (`check_rolling_entries`): `rolling_entry_invalid` alone, naming where, and no rewrite.
    `None` for any other row, which `planned` plans. A row whose recipe is no tree the runner
    walks (`replay_verdict.walks_tree`) is among them and stays `form_unreached`."""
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
    """`row` and its rewrite (`normalised_recipe`), with the reasons that leave it at schema
    version 1 and, where none does, the body the run writes. `shared` is the `--shared` given
    for the row: a `count_unrecorded` row it names has its roots marked so and taken as copies
    of data-mcp mint records. A stored recipe the rewrite cannot read takes `form_unreached`,
    with the class of what reading it raised, so one malformed row leaves the others to run.
    The body the run writes drops any owner's mark (`recipe_store.FROZEN_MARK`), so acceptance
    lets a row proceed as soon as it settles."""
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
            # The stored hashes reproduce and the form test passed, so the hashes read the body.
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


def normalised_record(
    record: RecipeRecord, *, snapshots: LiveSnapshotReader, specs: SpecReader
) -> NormalisedRecipe:
    """`record` as `normalise-recipes` would write it: a body stating schema version 1 brought
    to the canonical form `RECIPE_FORM` names by the sweep's rewrite (`planned`), with
    each rewritten root's former options in `READ_OPTIONS`, its hashes recomputed and version
    2 stated, reading root versions through `snapshots` and the registered definitions a
    scoped root's scope is proved against through `specs`. A body stating `RECIPE_FORM` is
    returned as it is once it passes `form_refusal`.

    A body the sweep would leave at version 1 is returned as sent, with the `RecipeSkip`
    values that leave it there in `NormalisedRecipe.skipped`, since no flag settles it at
    write time: the sweep reads its row as one written after `--runner-since`, so a root
    copied from a mint record must include `stat_var_count`. A body whose rewrite hoists anchor
    roots that change the roots its latest period is taken over, which the sweep writes only
    under `--allow-moved-periods`, is returned as sent with `WriteSkip.PERIODS_MOVED`. A later
    `normalise-recipes` run brings such a row to version 2 once it can settle it.

    Raises:
        RecipeFormRefused: The body states `RECIPE_FORM` outside the canonical form or under
            hashes it does not give.
    """
    body = cast(Mapping[str, Any], record.body)
    if form_of(body) == RECIPE_FORM:
        if (refused := form_refusal(record)) is not None:
            raise refused
        return NormalisedRecipe(record=record)
    row = {
        "subject_id": record.spec_id,
        "content_version": record.content_version,
        "normal_form_hash": record.normal_form_hash,
        "replay_key": record.replay_key,
        "recipe": body,
        "recorded_at": _WRITTEN_NOW,
    }
    plan = rolling_entry_invalid(row) or planned(
        row,
        runner_since=_WRITTEN_NOW,
        root_bases=cache(partial(root_deflation_bases, snapshots)),
        root_roles=cache(partial(root_role_columns, snapshots)),
        raw_single=cache(partial(raw_single_variable, snapshots)),
        scope_verified=cache(partial(scope_fixed_point, specs)),
    )
    if plan.upgraded is None:
        return NormalisedRecipe(record=record, skipped=tuple(plan.reasons))
    if plan.periods_moved:
        return NormalisedRecipe(record=record, skipped=(WriteSkip.PERIODS_MOVED,))
    return NormalisedRecipe(
        record=RecipeRecord(
            spec_id=record.spec_id,
            content_version=record.content_version,
            normal_form_hash=plan.upgraded["normal_form_hash"],
            replay_key=plan.upgraded["replay_key"],
            body=plan.upgraded,
        )
    )


# The time `normalised_record` gives a written recipe's row: any time not before
# `--runner-since`, so a root copied from a mint record is judged by its `stat_var_count`.
_WRITTEN_NOW = datetime.min.replace(tzinfo=UTC)


def _marked_shared(recipe: Mapping[str, Any], shared: bool) -> Mapping[str, Any]:
    """`recipe` with `RENDERING_SHARED` written as `shared` on each of its roots, as a
    `--shared` gives a `count_unrecorded` row's copies."""
    return {**recipe, "roots": [{**root, RENDERING_SHARED: shared} for root in recipe["roots"]]}


def _is_copy(root: Mapping[str, Any]) -> bool:
    """Whether `root` was copied from a data-mcp mint record: it includes `stat_var_count`, or
    a `RENDERING_SHARED` mark, which only a copy is given. The runner records its roots
    with neither."""
    return MINT_RECORD_KEY in root or RENDERING_SHARED in root


type _RootBases = Callable[[str, str], frozenset[DeflationBasis] | BasisCause]
"""The bases a root version's constant-price conversion deflated on (`root_deflation_bases`), by its
`spec_id` and `content_version`, or why its stored version cannot tell."""


type _PinBases = Mapping[str | None, DeflationBasis]
"""The `--basis` flags of one row: the basis of each pin by its name (`pin_names`), and under
`None` the basis the pair-wide form gives every pin its roots cannot settle."""


@dataclass(frozen=True)
class UndeterminedPin:
    """A pin of a constant-price unit without its basis that the run cannot give one.

    `pin` is its name (`pin_names`). `roots` the `(spec_id, content_version)` of every root
    feeding it; `unread` those whose stored version cannot tell, each with its `BasisCause`;
    `cause` why, the first unread root's cause, else `SEVERAL_BASES` or `NO_BASIS`; and
    `candidates` the bases a `--basis` may give it: those its readable roots deflated on, and
    every `DeflationBasis` when they give none."""

    pin: str
    roots: tuple[tuple[str, str], ...]
    unread: tuple[tuple[tuple[str, str], BasisCause], ...]
    cause: BasisCause
    candidates: frozenset[DeflationBasis]


@dataclass(frozen=True)
class Normalised:
    """What `normalised_recipe` makes of one stored recipe.

    `recipe` is the stored recipe with its mint-record copies judged and every rewrite that
    applies made, and `rewritten` whether a rewrite beyond the marks changes it. `undetermined`
    has each pin whose basis the run cannot give, `pins` the name of every unit pin of its
    tree, `applied` the pins a `--basis` settled and `wide_used` whether the pair-wide form
    did. `unresolved` is every root whose rewrite needs its version's roles that it cannot
    rewrite, with the cause, `anchor_cause` why a rolling tree naming no `anchor_roots` gets
    none, `anchoring` what the anchor rewrite makes of its tree, `widened` how many roots
    naming no `kind` it gives the flow enrichment, `shared` how many roots it marks
    `RENDERING_SHARED` true, and `judged` how many roots it writes `RENDERING_SHARED` on.
    `unverified` is every root whose scope the run cannot clear (`_with_cleared_scopes`)."""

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
        """Whether a `--basis` settled a pin."""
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
    """`recipe` with each mint-record copy judged (`_with_rendering_marks`), read from its
    options as stored, then each root's request rewritten as the analysis route writes it
    (`_with_canonical_roots`), each scope that is a fixed point of its root's spec cleared
    (`_with_cleared_scopes`), the roots that are then one root made one
    (`recipe_store.merged_recipe`), its tree given the canonical form (`_with_anchor_roots`), and
    each pin of a constant-price unit without its basis given its roots' basis, or the basis
    `bases` names for it where they cannot (`_basis_pinned`). The pair-wide basis in `bases`
    settles the pins no named basis settles only when it is a candidate of every one."""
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
"""Where a unit pin sits: the input slots from the top node to its op-spec, and the parameter."""


def pin_names(tree: Mapping[str, Any]) -> dict[_PinPath, str]:
    """The name of each unit pin (`recipe_store.PIN_SLOTS`) of `tree` by where it sits: its
    parameter, or where the tree pins that parameter on several op-specs, the parameter and the
    input slots from the top node to its op-spec, as `unit/frame_ref/right_frame_ref`, so a
    `--basis` names one pin."""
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
    """`node` with each op-spec pin of a constant-price unit without its basis given the basis
    of the roots feeding that parameter (`recipe_store.PIN_SLOTS`), on every constant-price
    side without one. Every root feeding a pin is read. A pin whose readable roots give one
    basis and none of whose roots is unread takes it. Any other pin takes the basis `chosen`
    names for it when that basis is one of its candidates, which `applied` gains, and is
    otherwise left as it is and added to `undetermined` (`UndeterminedPin`). `node` itself
    when no pin under it changes."""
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
    """The `roots` index of every root under `node`."""
    if "root" in node:
        yield node["root"]
        return
    for child in node["inputs"].values():
        yield from _root_indexes(child)


def _with_basis(cell: UnitCell, basis: DeflationBasis) -> UnitCell:
    """`cell` with `basis` on it, or on each side of it when composed, that is a converted
    unit at constant prices naming no basis."""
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
    """The bases the root version `spec_id`, `content_version` deflated its observation groups on at
    constant prices, from the recipe and declared roles its version stores per observation group
    (`stored_series_conversions`), as the conversion labels each converted cell
    (`dfo_data_tools.materialise.rates.recipes.deflation_basis`). A derived version reads its base's. Empty for a
    version without a constant-price request. Return a `BasisCause` if the version or its
    base cannot be read with its facts (`VersionFactsMissing`), has no conversion record,
    refers to an unknown recipe, or has a group without a single deflator role."""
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
