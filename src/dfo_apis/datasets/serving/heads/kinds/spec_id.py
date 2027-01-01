"""Reads and materialises a registered definition, or registers a supplied sidecar first.

A miss requires a sidecar. Member resolution may refuse `member_not_resolvable`,
`spec_not_exportable`, `over_ceiling`, or `role_signature_incompatible`. Scope roles and
reproducibility are checked before the sidecar hash and registry write, so refusals do not write a
    row. Hash mismatches raise `SpecIdMismatch`. A registry hit serves stored data. The kind checks
supplied sidecars for hash consistency. Missing definitions raise `SpecNotFound`.

Members are a function of the identity, the graph and the code index. No request field adds or
names one. A described arm's walk reads the whole filtered reverse set, up to
`DatasetsBuildSettings.member_subject_ceiling` subjects, when its first page truncates without a
confirmed root (`adapter.member_read_bounds`). The mint serves the antichain-minimal members.
Every mint resolves through `resolve_members` before a registry write, so a refusal does not write a
    row. Scope surgery replaces supplied members, preserves the rest, and rehashes the document.
`scope.facets` can bind the provenance that names a family's dataset, so members resolve under
the facets the scope installs. Invalid roles refuse as `InvalidRoleRef` or `RoleIncompatible`
before a write. A role-bearing window longer than a role read lists refuses `WindowOverCap`
(`check_served_window`, the rule Search's role routes read by) before any registry write,
here and wherever a sidecar is admitted, as does a flow-role entity whose kind its role does
not take (`check_entity_kinds`, the rule Search's role routes refuse by). The mint then serves the
identity in canonical form (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`): each slot an invariant
of the dataset the identity names fixes binds the invariant's value, so definitions naming one
dataset that differ only in whether they bind an invariant or leave it unbound serve and
report one `spec_id`. An identity that names no dataset keeps the bindings it was posted with. An unchanged identity reuses its record.

`resolve_served_definition` is the one place a definition becomes its served definition, and
every door that reads or writes subject state calls it. The mint serves the served
definition's current version through `current.serve_current`: a current head with the
requested rendering answers with no SDMX call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, cast

from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.admission.admission import (
    elected_provenances,
    identity_role_keys,
    refuse_excel_over_estimate,
    sync_estimate,
    within_sync_budget,
    xlsx_splits_totals,
)
from dfo_apis.datasets.identities.adapter import (
    MemberReadBounds,
    build_identity_document,
    check_reproducible,
    identity_composite,
    member_read_bounds,
    resolve_definition_members,
    to_materialisation_request,
    verify_sidecar_definition,
    window_to_identity,
)
from dfo_apis.datasets.identities.shape import StatVarShape
from dfo_apis.datasets.identities.surgery import apply_scope_surgery, open_roles_left_open
from dfo_apis.datasets.models.definition import CanonicalDefinition
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import MintOptions, Scope
from dfo_apis.datasets.render.bundle import linked_under
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.heads.current import serve_current, serve_current_head
from dfo_apis.datasets.serving.heads.head_freshness import REVOKED, SCOPE_UNSETTLED
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.submit import submit_over_budget
from dfo_apis.datasets.serving.reads.other_amounts import refuse_relabelled
from dfo_apis.datasets.wire.codes.materialise import (
    CompositeUnservable,
    CompositeWindowUnsupported,
    CurrencyRoleUndeclared,
    DefinitionNotReproducible,
    MalformedSidecarIdentity,
    MemberNotResolvable,
    SpecNotFound,
)
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.role_kinds import RoleKindRefused, check_role_kinds, graph_types
from dfo_apis.search.models.terms.scope_window import WindowTooLong, role_read_years
from dfo_apis.stores.specs.errors import (
    SpecIdMismatch,
)
from dfo_apis.stores.specs.identity import (
    RecomputedIdentity,
    posted_identity,
    recompute_identity,
)
from dfo_apis.stores.specs.reader import SpecReader, StoredDefinition
from dfo_apis.stores.specs.registry import (
    SpecRegistry,
)
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.indexes.code_index.views.members import MemberQuery, canonical_identity
from dfo_data_tools.indexes.series_coverage.schema import YearHorizon
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import FacetNotAvailableError
from dfo_data_tools.platform.wire.problem import Refusal

_POINTER = "/input/spec_id"
_STAT_VAR_PREFIX = "dcid:"


class MemberResolutionDeps(Protocol):
    """The graph reads sidecar admission makes, the settings that bound its member walk, the
    request's deadline, and the coverage whose horizon bounds a role-bearing window
    (`check_served_window`). `MintDeps` and the definition door's `DefinitionDeps` both include
    them."""

    graph: GraphReader
    enumerator: MemberEnumerator
    code_index: CodeIndex
    settings: DatasetsBuildSettings
    deadline: float | None
    coverage: ServedCoverage


class SidecarRegistrationDeps(MemberResolutionDeps, Protocol):
    """`MemberResolutionDeps` plus the registry a sidecar registration writes and the reader
    that reads it back."""

    registry: SpecRegistry
    spec_reader: SpecReader


def _walk_bounds(deps: MemberResolutionDeps) -> MemberReadBounds:
    """The bounds of a request's member walks, counted from now."""
    return member_read_bounds(deps.settings, request_deadline=deps.deadline)


def resolve_members(
    identity: Mapping[str, object],
    *,
    spec_id: str,
    graph: GraphReader,
    enumerator: MemberEnumerator,
    code_index: CodeIndex,
    bounds: MemberReadBounds,
    scope: Scope | None = None,
) -> tuple[StatVarShape, ...]:
    """Resolves an identity and attaches `/input/spec_id` to `MemberNotResolvable` and to the
    composite refusals (`CompositeUnservable`, `CompositeWindowUnsupported`, and the
    off-side `FacetNotAvailableError` of `adapter.composite_components`).

    Accepts a registered identity or an unregistered sidecar. A `scope` that supplies `facets`
    replaces the identity's before resolution, as scope surgery does, and one that supplies
    `entities` supplies the role keys the role class is elected under, and the open roles
    the scope leaves open (`open_roles_left_open`), so the family is the one the surgered
    identity resolves. A composite identity takes the whole scope before resolution, since
    its components bind its entities and window (`adapter.composite_components`), so each
    shape's component reads the surgered identity. `bounds` bounds the graph walk
    (`adapter.resolve_definition_members`). Returns the antichain-minimal shapes.
    """
    if scope is not None and scope.facets is not None:
        identity = apply_scope_surgery(
            identity, scope=scope.model_copy(update={"entities": None, "window": None})
        )
    if scope is not None and binds_composite(identity):
        identity = apply_scope_surgery(identity, scope=scope)
    try:
        resolved = resolve_definition_members(
            MemberQuery(identity),
            spec_id=spec_id,
            graph=graph,
            enumerator=enumerator,
            code_index=code_index,
            bounds=bounds,
            role_keys=(
                frozenset(scope.entities)
                if scope is not None and scope.entities is not None
                else None
            ),
            open_role_keys=(
                open_roles_left_open(identity, scope.entities)
                if scope is not None and scope.entities is not None
                else None
            ),
        )
    except MemberNotResolvable as exc:
        exc.issue_pointer = _POINTER
        raise
    except (CompositeUnservable, CompositeWindowUnsupported) as exc:
        exc.pointer = _POINTER
        raise
    except FacetNotAvailableError as exc:
        # Only the composite's off-side refusal includes issues. `adapter._resolve_index_members`'s
        # refusal of a provenance outside the five-tuple's publishers keeps its facet pointer.
        if exc.issues is not None:
            exc.pointer = _POINTER
        raise
    return resolved.shapes


def check_own_roles(
    identity: Mapping[str, object],
    *,
    spec_id: str,
    scope: Scope | None,
    shapes: Sequence[StatVarShape],
    deps: MemberResolutionDeps,
    bounds: MemberReadBounds,
) -> None:
    """Checks `identity`'s bound and open roles against the shape `identity` resolves to
    (`check_reproducible`).

    `shapes` are the request's, resolved under `scope`. A scope that elects under other bound
    or open role keys (`resolve_members`) can elect another role class, so when the
    identity's roles fail against `shapes` under such a scope, the identity resolves again
    under its role keys and the scope's facets, and is checked against that shape. An
    identity whose roles match `shapes` resolves once. The second resolution runs
    under the same `bounds`."""
    try:
        check_reproducible(MemberQuery(identity), spec_id=spec_id, shape=shapes[0])
    except DefinitionNotReproducible:
        if scope is None or scope.entities is None:
            raise
        own_keys = (
            frozenset(cast("Mapping[str, object]", identity.get("entities", {}))),
            frozenset(cast("Sequence[str]", identity.get("open_roles", ()))),
        )
        scoped_keys = (
            frozenset(scope.entities),
            frozenset(open_roles_left_open(identity, scope.entities)),
        )
        if scoped_keys == own_keys:
            raise
    else:
        return
    facets_only = scope.model_copy(update={"entities": None, "window": None})
    try:
        own = resolve_definition_members(
            MemberQuery(
                apply_scope_surgery(identity, scope=facets_only)
                if scope.facets is not None
                else identity
            ),
            spec_id=spec_id,
            graph=deps.graph,
            enumerator=deps.enumerator,
            code_index=deps.code_index,
            bounds=bounds,
        )
    except MemberNotResolvable as exc:
        exc.issue_pointer = _POINTER
        raise
    check_reproducible(MemberQuery(identity), spec_id=spec_id, shape=own.shapes[0])


class WindowOverCap(Refusal):
    """A role-bearing mint's window lists more years than a role read includes
    (`dfo_apis.search.models.terms.scope_window.role_read_years`), which Search's resubmit of the minted identity
    would refuse as `scope_too_broad`. Wire mapping: `request_invalid`, 400, `pointer` naming
    the window's body path. The message states the cap and the years the window reads, and
    names the years asked beside them where the floor or the coverage horizon moved a bound,
    as in "1900 to 2060 reads 1960 to 2060, which is 101 years"."""

    code = "request_invalid"

    def __init__(
        self, *, pointer: str, start_year: int | None, end_year: int | None, too_long: WindowTooLong
    ) -> None:
        self.pointer = pointer
        read = too_long.read
        assert read.start_year is not None and read.end_year is not None  # a listed read
        if start_year is not None and end_year is not None:
            asked = f"{start_year} to {end_year}"
        elif start_year is not None:
            asked = f"from {start_year}"
        else:
            asked = f"up to {end_year}"
        limit = f"A window reads at most {too_long.cap} years of data"
        if (start_year, end_year) == (read.start_year, read.end_year):
            super().__init__(f"{limit}; {asked} is {too_long.years} years.")
            return
        read_years = f"{read.start_year} to {read.end_year}"
        super().__init__(f"{limit}; {asked} reads {read_years}, which is {too_long.years} years.")


def check_window_span(
    window: Mapping[str, object],
    *,
    shapes: Sequence[StatVarShape],
    horizon: YearHorizon,
    pointer: str,
) -> None:
    """Refuse a range `window` a role read of `shapes` could not list.

    A shape declaring a role besides the subject (`observationAbout`) reads its years as
    Search's role routes do (`dfo_apis.search.models.terms.scope_window.role_read_years`, over the coverage
    `horizon`), so a window admitted here resolves when Search resubmits the minted identity.
    A subject-only shape reads every year the window names. Raises `WindowOverCap`."""
    if window.get("kind") != "range":
        return
    if all(shape.declared_roles == ("observationAbout",) for shape in shapes):
        return
    start_year = cast("int | None", window.get("start_year"))
    end_year = cast("int | None", window.get("end_year"))
    try:
        role_read_years(
            TimeWindow(start_year=start_year, end_year=end_year),
            horizon=horizon,
            clock_year=None,
        )
    except WindowTooLong as too_long:
        raise WindowOverCap(
            pointer=pointer, start_year=start_year, end_year=end_year, too_long=too_long
        ) from too_long


def check_served_window(
    identity: Mapping[str, object],
    *,
    scope: Scope | None,
    shapes: Sequence[StatVarShape],
    coverage: ServedCoverage,
    identity_pointer: str,
) -> None:
    """Run `check_window_span` over the coverage horizon before any write. Use `scope.window`
    when supplied and report refusals at `/input/scope/window`. Otherwise validate the
    identity's `requested_window` and report refusals at `identity_pointer`."""
    if scope is not None and scope.window is not None:
        window, pointer = window_to_identity(scope.window), "/input/scope/window"
    else:
        window = cast("Mapping[str, object]", identity.get("requested_window", {"kind": "all"}))
        pointer = identity_pointer
    check_window_span(
        window, shapes=shapes, horizon=coverage.snapshot().index.horizon, pointer=pointer
    )


class EntityKindRefused(Refusal):
    """A role-bearing mint binds an entity under a flow role whose kind the role does not take
    (`dfo_apis.search.models.terms.role_kinds.check_role_kinds`), which Search's role routes refuse by the same rule.
    Wire mapping: `invalid_role_ref`, 422, `pointer` naming the role's entities in the body.
    The message identifies the entity's kind and the kinds the role takes."""

    code = "invalid_role_ref"

    def __init__(self, *, pointer: str, refused: RoleKindRefused) -> None:
        self.pointer = pointer
        super().__init__(str(refused))


def check_entity_kinds(
    identity: Mapping[str, object],
    *,
    scope: Scope | None,
    shapes: Sequence[StatVarShape],
    deps: MemberResolutionDeps,
    entities_pointer: str | None,
) -> None:
    """Refuse an entity a mint of `identity` under `scope` binds under a flow role of a
    role-bearing shape when its kind the role does not take (`check_role_kinds`), before any
    write: `scope.entities` when given, which replaces the identity's entities and is refused at
    `/input/scope/entities/<role>`, otherwise the identity's `entities`, refused at
    `entities_pointer`'s `<role>`, or at `/input/spec_id` for a registered identity
    (`entities_pointer` `None`). The refusal identifies the role in the wording of the shapes' flow
    family (`dfo_data_tools.indexes.code_index.views.flow_family.flow_family`). Raises `EntityKindRefused`."""
    if all(shape.declared_roles == ("observationAbout",) for shape in shapes):
        return
    if scope is not None and scope.entities is not None:
        entities, prefix = scope.entities, "/input/scope/entities"
    else:
        entities = cast("Mapping[str, Sequence[str]]", identity.get("entities", {}))
        prefix = entities_pointer
    try:
        check_role_kinds(
            entities,
            read_types=graph_types(deps.graph),
            code_index=deps.code_index,
            family=flow_family(
                index=deps.code_index,
                population_type=shapes[0].population_type,
                stat_vars=[shape.stat_var.removeprefix(_STAT_VAR_PREFIX) for shape in shapes],
                members=[
                    {prop: value for prop, value in shape.slots if value is not None}
                    for shape in shapes
                ],
            ),
        )
    except RoleKindRefused as refused:
        pointer = _POINTER if prefix is None else f"{prefix}/{refused.role}"
        raise EntityKindRefused(pointer=pointer, refused=refused) from refused


def admit_sidecar(
    definition: CanonicalDefinition,
    *,
    spec_id: str,
    scope: Scope | None,
    deps: MemberResolutionDeps,
    definition_pointer: str = "/input/definition",
) -> tuple[RecomputedIdentity, tuple[StatVarShape, ...]]:
    """Checks an unregistered sidecar and returns its recomputed identity (the canonical
    document, its bytes and digest) and resolved shapes.

    `posted_identity` canonicalises the posted identity once. Member resolution, the scope
    role check and the reproducibility check read that canonical document, the one a
    registration stores, so a mint of one sidecar resolves and materialises the same identity
    whichever spelling the caller posted. Its member walks share one set of bounds counted from
    this call (`_walk_bounds`). Nothing is written.

    Raises `MalformedSidecarIdentity` for an identity the identity core refuses, each member
    resolution refusal, `InvalidRoleRef` or `RoleIncompatible` for a scope role, `SpecIdMismatch`
    when the identity does not hash to `spec_id`, `DefinitionNotReproducible`,
    and `WindowOverCap` for a role-bearing window a role read cannot list
    (`check_served_window`, at `definition_pointer`'s `/identity/requested_window` when the
    sidecar's window is at fault), in that order.
    """
    bounds = _walk_bounds(deps)
    try:
        recomputed = posted_identity(definition.identity)
        identity = recomputed.identity
        shapes = resolve_members(
            identity,
            spec_id=spec_id,
            graph=deps.graph,
            enumerator=deps.enumerator,
            code_index=deps.code_index,
            bounds=bounds,
            scope=scope,
        )
    except IdentityError as exc:
        raise MalformedSidecarIdentity(detail=str(exc), pointer=_POINTER) from exc
    if scope is not None and scope.entities is not None:
        for shape in shapes:
            build_identity_document(shape, scope=scope, graph=deps.graph)
    if recomputed.spec_id != spec_id:
        raise SpecIdMismatch(supplied=spec_id, computed=recomputed.spec_id)
    check_own_roles(identity, spec_id=spec_id, scope=scope, shapes=shapes, deps=deps, bounds=bounds)
    check_served_window(
        identity,
        scope=scope,
        shapes=shapes,
        coverage=deps.coverage,
        identity_pointer=f"{definition_pointer}/identity/requested_window",
    )
    return recomputed, shapes


def register_sidecar(
    definition: CanonicalDefinition,
    *,
    spec_id: str,
    scope: Scope | None,
    deps: SidecarRegistrationDeps,
    trace_id: str | None,
    definition_pointer: str = "/input/definition",
) -> tuple[StoredDefinition, tuple[StatVarShape, ...]]:
    """Admit the sidecar `definition` for the unregistered `spec_id` (`admit_sidecar`), register
    it, and read it back. Returns the stored definition and the shapes admission resolved.

    Admission and the kind check of its flow-role entities (`check_entity_kinds`) run before
    the registry write, so their refusals do not leave any registry row; `definition_pointer` is the
    body path of the posted definition their refusals name. The
    registry write is read back before the caller serves anything.
    """
    recomputed, shapes = admit_sidecar(
        definition,
        spec_id=spec_id,
        scope=scope,
        deps=deps,
        definition_pointer=definition_pointer,
    )
    check_entity_kinds(
        recomputed.identity,
        scope=scope,
        shapes=shapes,
        deps=deps,
        entities_pointer=f"{definition_pointer}/identity/entities",
    )
    deps.registry.register_definition(
        identity_definition=definition.identity,
        schema_version=definition.schema_version,
        supplied_spec_id=spec_id,
        trace_id=trace_id,
    )
    stored = deps.spec_reader.read_definition(spec_id)
    assert stored is not None, "definition missing immediately after its own registration"
    return stored, shapes


def served_identity(
    identity: Mapping[str, object], *, scope: Scope | None, code_index: CodeIndex
) -> RecomputedIdentity | None:
    """The identity a mint of `identity` under `scope` serves, recomputed: surgered by `scope`
    (`apply_scope_surgery`), then in canonical form (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`).
    `None` when that is `identity` itself."""
    served = identity if scope is None else apply_scope_surgery(identity, scope=scope)
    if served.get("identity_version") != 2:
        served = canonical_identity(code_index, served)
    return None if served is identity else recompute_identity(served)


def served_spec_id(stored: StoredDefinition, *, code_index: CodeIndex) -> str:
    """The id `resolve_served_definition` resolves the registered definition `stored` to with
    no scope, under `dfo_data_tools.indexes.code_index`, from memory alone: it reads, registers and binds nothing. A
    stored read keys the head it serves on this id."""
    served = served_identity(stored.identity, scope=None, code_index=code_index)
    return stored.spec_id if served is None else served.spec_id


def resolve_served_definition(
    stored: StoredDefinition,
    *,
    code_index: CodeIndex,
    registry: SpecRegistry,
    scope: Scope | None = None,
    trace_id: str | None = None,
) -> StoredDefinition:
    """The served definition of the registered definition `stored`: surgered by `scope` when a
    mint supplies one, then in canonical form (`served_identity`).

    One registry transaction reads the served definition, registers it when absent and, with
    no `scope`, binds its id to `stored`'s (`SpecRegistry.register_served_definition`).
    `stored`'s id stays registered and resolves to the served one through this function,
    so every door keys heads, versions, operations and references on the served `spec_id`.
    Canonical form is a function of the code index, so the served id of one posted id can
    change with an index export. Each call resolves the served id under the index it is
    given, and the bindings keep every served id a posted id has resolved to, which is what a
    version-addressed read under the posted id reads (`subject_ids.served_subject_ids`). A
    scoped served id stays unbound: a mint with a scope hands out links naming the served id.
    Raises `IdentityQuarantined` when the served id, `stored`'s id or a served id already
    bound to it is quarantined, and `IdentityCollision` when the registry has other
    identity bytes under the served id. A `stored` that is its served definition is
    returned with no registry call: the read that produced it (`SpecReader.read_definition`)
    refuses a quarantined id and a quarantined served id bound to it.
    """
    served = served_identity(stored.identity, scope=scope, code_index=code_index)
    if served is None or served.spec_id == stored.spec_id:
        return stored
    return registry.register_served_definition(
        served=served,
        schema_version=stored.schema_version,
        posted_spec_id=stored.spec_id if scope is None else None,
        trace_id=trace_id,
    )


def mint_spec_id(
    spec_id: str,
    *,
    definition: CanonicalDefinition | None,
    scope: Scope | None,
    options: MintOptions,
    deps: MintDeps,
    trace_id: str | None = None,
) -> Manifest:
    """Mint the definition `spec_id` names, registering a supplied sidecar first, and serve its
    current version (`current.serve_current`).

    Members resolve before any write, under the facets and entities `scope` installs. The
    served definition (`resolve_served_definition`) keys every state write, and `serve_mint`
    serves it. With no `scope` the served id is the canonical form of `spec_id`, and the mint
    names `spec_id`: a head honours revocations under both ids, and the links name `spec_id`.
    With a `scope` the links name the served id. The served window is checked against the
    resolved shapes (`check_served_window`), and the kind of every flow-role entity
    (`check_entity_kinds`), inside `register_sidecar` for a sidecar, before any registry write.
    """
    with phase("resolve"):
        stored = deps.spec_reader.read_definition(spec_id)
        if stored is None:
            if definition is None:
                raise SpecNotFound(subject_id=spec_id, pointer="/input/spec_id")
            stored, shapes = register_sidecar(
                definition, spec_id=spec_id, scope=scope, deps=deps, trace_id=trace_id
            )
        else:
            if definition is not None:
                # The registered identity supplies members. Verify the sidecar for consistency.
                try:
                    verify_sidecar_definition(definition, spec_id=spec_id)
                except IdentityError as exc:
                    raise MalformedSidecarIdentity(detail=str(exc), pointer=_POINTER) from exc
            bounds = _walk_bounds(deps)
            shapes = resolve_members(
                stored.identity,
                spec_id=stored.spec_id,
                graph=deps.graph,
                enumerator=deps.enumerator,
                code_index=deps.code_index,
                bounds=bounds,
                scope=scope,
            )
            check_own_roles(
                stored.identity,
                spec_id=stored.spec_id,
                scope=scope,
                shapes=shapes,
                deps=deps,
                bounds=bounds,
            )
            if scope is not None and scope.entities is not None:
                for shape in shapes:
                    build_identity_document(shape, scope=scope, graph=deps.graph)
            check_served_window(
                stored.identity,
                scope=scope,
                shapes=shapes,
                coverage=deps.coverage,
                identity_pointer=_POINTER,
            )
            check_entity_kinds(
                stored.identity, scope=scope, shapes=shapes, deps=deps, entities_pointer=None
            )

        stored = resolve_served_definition(
            stored,
            code_index=deps.code_index,
            registry=deps.registry,
            scope=scope,
            trace_id=trace_id,
        )
        try:
            requests = tuple(
                to_materialisation_request(
                    MemberQuery(stored.identity), shape=shape, code_index=deps.code_index
                )
                for shape in shapes
            )
        except CurrencyRoleUndeclared as exc:
            exc.pointer = _POINTER
            raise
    if scope is not None:
        # Scope surgery makes a served id no click on `spec_id` resolves to, so the links name
        # the served id.
        return serve_mint(stored, requests=requests, options=options, deps=deps, trace_id=trace_id)
    # The served id is the canonical form of `spec_id`. The mint names `spec_id`, so it honours
    # revocations under both ids and its links name `spec_id` (`render.linked_under`).
    manifest = serve_mint(
        stored,
        requests=requests,
        options=options,
        deps=deps,
        trace_id=trace_id,
        revoked_under=(spec_id,),
    )
    return linked_under(manifest, spec_id)


def serve_mint(
    stored: StoredDefinition,
    *,
    requests: Sequence[MaterialisationRequest],
    options: MintOptions,
    deps: MintDeps,
    trace_id: str | None,
    revoked_under: Sequence[str] = (),
) -> Manifest:
    """Serve a mint of the served definition `stored` over its resolved `requests`. A head
    answers under `current.load_stored`'s `revoked_under`.

    A current head that links the requested rendering answers first
    (`current.serve_current_head`). Otherwise admission runs once here. It refuses an Excel
    request over the row cap, submits work over the sync budget as an operation unless a takedown
    blocks the dataset (`BuildBlocked`), and serves
    the current version (`current.serve_current`) under the admitted estimate, starting from
    the head and verdict `serve_current_head` reached, so the head is read once. A submission
    the operation backlog refuses reads the head again and answers from it when it now links
    the rendering, as it does when another submission's run completed in between.
    A repair of a head's place scope is admitted by `serve_current`, once it knows whether that
    head answers the mint, and so is the rebuild of a head on a revoked version, which it spaces
    a recheck window apart.

    One coverage snapshot serves the head check, the estimate, the budget decision and the
    fetch.
    """
    definition_deps = deps.to_definition_deps()

    with phase("coverage"):
        coverage_snapshot = deps.coverage.snapshot()
    # Keep the estimate and fetch on the same coverage index and stamp.
    served = serve_current_head(
        stored,
        requests=requests,
        options=options,
        trigger="mint",
        deps=definition_deps,
        trace_id=trace_id,
        coverage_snapshot=coverage_snapshot,
        revoked_under=revoked_under,
    )
    if isinstance(served, Manifest):
        return served
    if served.verdict is not None and served.verdict.rebuild_reason in (
        REVOKED,
        SCOPE_UNSETTLED,
    ):
        # A short head may answer whatever refuses its repair, so `serve_current` decides that
        # before it admits the repair by the checks below (`current._admitted_ceiling`). It
        # admits the rebuild of a revoked head too, whose failed row restarts once a window.
        return serve_current(
            stored,
            resolve_requests=lambda: requests,
            options=options,
            trigger="mint",
            deps=definition_deps,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            head_read=served,
            revoked_under=revoked_under,
        )
    with phase("estimate"):
        estimate = sync_estimate(
            requests,
            index=coverage_snapshot.index,
            member_concurrency=deps.member_concurrency,
            composite=identity_composite(
                MemberQuery(stored.identity), code_index=definition_deps.code_index
            ),
        )
        refuse_excel_over_estimate(
            estimate,
            format=options.format,
            splits_totals=xlsx_splits_totals(
                options,
                identity=stored.identity,
                role_columns=identity_role_keys(stored.identity),
                parties=definition_deps.code_index.parties,
                datasets=elected_provenances(requests),
            ),
        )
    within_budget = within_sync_budget(
        estimate,
        sync_budget_rows=deps.settings.sync_budget_rows,
        sync_budget_requests=deps.settings.sync_budget_requests,
    )
    if not within_budget:
        # Work within the budget meets the same refusal as it starts (`materialise_and_record`).
        with phase("block_read"):
            definition_deps.version_writer.refuse_blocked(stored.spec_id)
        if served.head is None:
            refuse_relabelled(stored, requests)
    try:
        submit_over_budget(
            subject_id=stored.spec_id,
            options=options,
            estimate=estimate,
            coverage_stamp=coverage_snapshot.stamp,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            within_budget=within_budget,
            async_max_rows=deps.settings.async_max_rows,
            async_max_requests=deps.settings.async_max_requests,
            members=[request.stat_var for request in requests],
        )
    except OperationBacklogFull:
        # The refusal stands only on a head read that follows it.
        served = serve_current_head(
            stored,
            requests=requests,
            options=options,
            trigger="mint",
            deps=definition_deps,
            trace_id=trace_id,
            coverage_snapshot=coverage_snapshot,
            revoked_under=revoked_under,
        )
        if isinstance(served, Manifest):
            return served
        raise
    return serve_current(
        stored,
        resolve_requests=lambda: requests,
        options=options,
        trigger="mint",
        deps=definition_deps,
        trace_id=trace_id,
        admitted=estimate,
        coverage_snapshot=coverage_snapshot,
        head_read=served,
        revoked_under=revoked_under,
    )
