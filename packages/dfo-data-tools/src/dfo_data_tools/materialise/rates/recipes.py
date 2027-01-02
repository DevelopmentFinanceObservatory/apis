"""Resolve conversion recipes, validate convertibility, and map currencies and roles.

Conversion needs a `CurrencyUnit` facet unit, a `Nominal` `StatVar`, a recipe, and a population type
the recipe converts.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from dfo_frame_grammar import DeflationBasis

from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.source_facts.member_folds import dataset_recipe_id, members_of
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES, ConversionRecipe
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationError, UpstreamResponseError
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.vocabulary.declared_roles import declared_roles, roles_by_axis
from dfo_data_tools.platform.vocabulary.roles import SpecRole as SpecRole
from dfo_data_tools.platform.wire.named import cut
from dfo_data_tools.platform.wire.problem import Cause

logger = logging.getLogger(__name__)

MAX_NAMED_ENTITIES = 10
_CURRENCY_UNIT_TYPE = "CurrencyUnit"
_NOMINAL_QUALIFIER = "Nominal"

DATASET_RECIPE_PROPERTIES: tuple[str, ...] = ("conversionRecipe",)
_MEMBER_RECIPE_PROPERTIES: tuple[str, ...] = ("conversionRecipe", "isPartOf", "typeOf")
"""`typeOf` keeps every live node from coming back with no arcs."""
_CURRENCY_NODE_PROPERTIES: tuple[str, ...] = ("typeOf",)
_OBSERVATION_PROPERTIES: tuple[str, ...] = ("observationProperties",)

_NATIONAL_CURRENCY_OF = "nationalCurrencyOf"
# A place with more than one currency refuses, so room for a second is enough.
_MAX_ENTITY_CURRENCIES = 2
ENTITY_CURRENCY_READS_MAX = 16
"""Matches the graph client's default per-call arc concurrency, inside its connection pool."""

CONVERSION_NODE_PROPERTIES: tuple[str, ...] = (
    "measurementQualifier",
    "populationType",
    "conversionRecipe",
    "isPartOf",
    "typeOf",
)
"""`typeOf` also stops a live node coming back with no arcs, which a multi-node read retries."""

CONVERSION_DECISION_PROPERTIES: frozenset[str] = frozenset(
    (*CONVERSION_NODE_PROPERTIES, _NATIONAL_CURRENCY_OF)
)
"""None changes within a request, so a request may memoise them."""

type NodeArcs = Mapping[str, tuple[str, ...]] | None
"""`None` for a node the graph lacks."""


def _values(arcs: NodeArcs, prop: str) -> tuple[str, ...]:
    return arcs.get(prop, ()) if arcs is not None else ()


class RecipeNotDeclaredError(MaterialisationError):
    """422 `recipe_not_declared`; causes are `nominal_undeclared`,
    `recipe_undeclared`, `role_undeclared`, `stock_unsupported`, and
    `recipes_conflict`. Role-axis errors subclass this error.
    """

    code = "recipe_not_declared"
    status = 422

    def __init__(
        self, *args: object, cause: str, facet_pointer: str | None = None, detail: str | None = None
    ) -> None:
        super().__init__(*args, facet_pointer=facet_pointer, detail=detail)
        self.cause = cause


class RateCoverageGapError(MaterialisationError):
    """422 `rate_coverage_gap` for `currency_unmapped`, `rate_missing`,
    `deflator_missing`, or `base_year_projected`. `entities` preserves the
    affected dcids/keys in order, capped at `MAX_NAMED_ENTITIES`; truncation
    sets `entities_truncated`.
    """

    code = "rate_coverage_gap"
    status = 422

    def __init__(
        self,
        *args: object,
        cause: str,
        entities: Sequence[str] = (),
        facet_pointer: str | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(*args, facet_pointer=facet_pointer, detail=detail)
        self.cause = cause
        capped = tuple(entities)
        self.entities_truncated = len(capped) > MAX_NAMED_ENTITIES
        self.entities = capped[:MAX_NAMED_ENTITIES]


class NonCurrencyUnitError(MaterialisationError):
    """422 `facet_binding_unsupported` for a noncurrency unit. Only
    `recipe_not_declared` and `rate_coverage_gap` include a cause.
    """

    code = "facet_binding_unsupported"
    status = 422

    def __init__(self, *args: object, unit: str, facet_pointer: str | None = None) -> None:
        super().__init__(*args, facet_pointer=facet_pointer)
        self.unit = unit


def cause_from_recipe_error(exc: RecipeNotDeclaredError | RateCoverageGapError) -> Cause:
    if isinstance(exc, RateCoverageGapError):
        return Cause(code=exc.cause, entities=list(exc.entities), truncated=exc.entities_truncated)
    return Cause(code=exc.cause)


def resolve_recipe(
    graph: GraphReader,
    *,
    provenance_id: str,
    provenance_arcs: NodeArcs,
    deadline: float | None = None,
) -> ConversionRecipe:
    """As `elect_recipe`, reading Datasets only when the node declares none.

    A declared dataset whose node elects none takes the recipe every member elects; members that
    differ leave it `recipe_undeclared`.
    """
    try:
        return _elected_recipe(
            graph, provenance_id=provenance_id, provenance_arcs=provenance_arcs, deadline=deadline
        )
    except RecipeNotDeclaredError:
        members = [member for member in members_of(provenance_id) if member != provenance_id]
        if not members:
            raise
    member_arcs = graph.node_arcs_many(
        members, properties=_MEMBER_RECIPE_PROPERTIES, deadline=deadline
    )
    parents = list(
        dict.fromkeys(p for member in members for p in recipe_datasets(member_arcs.get(member)))
    )
    parent_arcs = (
        graph.node_arcs_many(parents, properties=DATASET_RECIPE_PROPERTIES, deadline=deadline)
        if parents
        else {}
    )

    def member_recipe(member: str) -> str | None:
        if member == provenance_id:
            return None
        try:
            return elect_recipe(
                provenance_id=member,
                provenance_arcs=member_arcs.get(member),
                dataset_arcs=parent_arcs,
            ).recipe_id
        except RecipeNotDeclaredError:
            return None

    recipe_id = dataset_recipe_id(provenance_id, recipe_of=member_recipe)
    if recipe_id is None:
        raise RecipeNotDeclaredError(
            f"no conversionRecipe declared on dataset {provenance_id!r}, and its member "
            f"provenances {members!r} do not all elect the same one",
            cause="recipe_undeclared",
        )
    return RECIPE_BODIES[recipe_id]


def _elected_recipe(
    graph: GraphReader,
    *,
    provenance_id: str,
    provenance_arcs: NodeArcs,
    deadline: float | None,
) -> ConversionRecipe:
    dataset_ids = recipe_datasets(provenance_arcs)
    dataset_arcs = (
        graph.node_arcs_many(dataset_ids, properties=DATASET_RECIPE_PROPERTIES, deadline=deadline)
        if dataset_ids
        else {}
    )
    return elect_recipe(
        provenance_id=provenance_id, provenance_arcs=provenance_arcs, dataset_arcs=dataset_arcs
    )


def recipe_datasets(provenance_arcs: NodeArcs) -> tuple[str, ...]:
    if _values(provenance_arcs, "conversionRecipe"):
        return ()
    return _values(provenance_arcs, "isPartOf")


def elect_recipe(
    *,
    provenance_id: str,
    provenance_arcs: NodeArcs,
    dataset_arcs: Mapping[str, NodeArcs],
) -> ConversionRecipe:
    """The Provenance's recipe, else that of the first of its Datasets that declares one.

    Raises `RecipeNotDeclaredError` for none, and `UpstreamResponseError` for several ids or one
    without a body.
    """
    recipe_ids = _values(provenance_arcs, "conversionRecipe") or next(
        (
            found
            for dataset_id in recipe_datasets(provenance_arcs)
            if (found := _values(dataset_arcs.get(dataset_id), "conversionRecipe"))
        ),
        (),
    )
    if not recipe_ids:
        raise RecipeNotDeclaredError(
            f"no conversionRecipe declared on provenance {provenance_id!r} or its dataset",
            cause="recipe_undeclared",
        )
    if len(recipe_ids) > 1:
        raise UpstreamResponseError(
            f"provenance {provenance_id!r} resolves to more than one conversionRecipe: "
            f"{recipe_ids!r}"
        )
    recipe_id = recipe_ids[0]
    recipe = RECIPE_BODIES.get(recipe_id)
    if recipe is None:
        raise UpstreamResponseError(
            f"conversionRecipe {recipe_id!r} is declared but this deployment carries no body for it"
        )
    return recipe


def resolve_convertible_recipe(
    graph: GraphReader,
    *,
    stat_var: str,
    stat_var_arcs: NodeArcs,
    provenance_id: str,
    provenance_arcs: NodeArcs,
    deadline: float | None = None,
) -> ConversionRecipe:
    """The recipe, after checking the `StatVar` is `Nominal` and of a converted population type.

    Raises `RecipeNotDeclaredError`.
    """
    check_nominal(stat_var_arcs, stat_var=stat_var)
    recipe = resolve_recipe(
        graph, provenance_id=provenance_id, provenance_arcs=provenance_arcs, deadline=deadline
    )
    check_flow_population_type(stat_var_arcs, stat_var=stat_var, recipe=recipe)
    return recipe


def check_nominal(stat_var_arcs: NodeArcs, *, stat_var: str) -> None:
    """Raises `RecipeNotDeclaredError` without a `Nominal` qualifier."""
    qualifiers = _values(stat_var_arcs, "measurementQualifier")
    if _NOMINAL_QUALIFIER in qualifiers:
        return
    if qualifiers:
        raise RecipeNotDeclaredError(
            f"StatVar {stat_var!r} carries measurementQualifier {qualifiers!r}, never convertible",
            cause="nominal_undeclared",
        )
    raise RecipeNotDeclaredError(
        f"StatVar {stat_var!r} declares no measurementQualifier", cause="nominal_undeclared"
    )


def check_nominal_natively_satisfied(stat_var_arcs: NodeArcs, *, stat_var: str) -> None:
    """An absent qualifier also passes, as no arithmetic runs."""
    qualifiers = _values(stat_var_arcs, "measurementQualifier")
    if not qualifiers or _NOMINAL_QUALIFIER in qualifiers:
        return
    raise RecipeNotDeclaredError(
        f"StatVar {stat_var!r} carries measurementQualifier {qualifiers!r}, never convertible",
        cause="nominal_undeclared",
    )


def check_flow_population_type(
    stat_var_arcs: NodeArcs, *, stat_var: str, recipe: ConversionRecipe
) -> None:
    """A missing population type also refuses, since period-average rates are wrong for a stock."""
    population_types = _values(stat_var_arcs, "populationType")
    if any(population_type in recipe.flow_population_types for population_type in population_types):
        return
    raise RecipeNotDeclaredError(
        f"StatVar {stat_var!r} has populationType {population_types!r}; conversionRecipe "
        f"{recipe.recipe_id!r} converts only {sorted(recipe.flow_population_types)!r}",
        cause="stock_unsupported",
    )


def read_declared_roles(graph: GraphReader, stat_var: str) -> tuple[str, ...]:
    arcs_by_id = graph.node_arcs_many([stat_var], properties=_OBSERVATION_PROPERTIES)
    stat_var_arcs = arcs_by_id.get(stat_var)
    observation_properties = (
        stat_var_arcs.get("observationProperties", ()) if stat_var_arcs is not None else ()
    )
    return declared_roles(observation_properties)


def resolve_deflator_role(recipe: ConversionRecipe, *, declared_roles: tuple[str, ...]) -> str:
    """Raises `RecipeNotDeclaredError` unless exactly one declared role is a deflator role."""
    matches = [role for role in declared_roles if role in recipe.deflator_entity_roles]
    if len(matches) != 1:
        raise RecipeNotDeclaredError(
            f"declared roles {declared_roles!r} match {len(matches)} of conversionRecipe "
            f"{recipe.recipe_id!r}'s deflatorEntityRole set "
            f"{sorted(recipe.deflator_entity_roles)!r}; exactly one match is required",
            cause="role_undeclared",
        )
    return matches[0]


def deflation_basis(
    recipe: ConversionRecipe, *, role_sets: Iterable[tuple[str, ...]]
) -> DeflationBasis | None:
    """`None` when a `StatVar` has no single deflator role or their bases differ."""
    bases: set[DeflationBasis] = set()
    for roles in role_sets:
        try:
            role = resolve_deflator_role(recipe, declared_roles=roles)
            bases.add(recipe.deflator_entity_roles[role])
        except RecipeNotDeclaredError:
            return None
    return bases.pop() if len(bases) == 1 else None


class RoleAxisNotDeclaredError(RecipeNotDeclaredError):
    """Raised when declared roles have no role on the requested axis.
    This subclass preserves adapter handling as `request_invalid`. Callers
    can catch it to distinguish it from other `role_undeclared` errors.
    """

    def __init__(
        self, *args: object, facet_pointer: str | None = None, detail: str | None = None
    ) -> None:
        super().__init__(*args, cause="role_undeclared", facet_pointer=facet_pointer, detail=detail)


class RoleAxisConflictError(RecipeNotDeclaredError):
    """Raised when multiple declared roles map to one requested flow axis.
    This is distinct from `RoleAxisNotDeclaredError`, though both share the
    wire cause `role_undeclared`. It remains a `RecipeNotDeclaredError` so
    adapters map the refusal to `request_invalid`. Callers distinguish it
    by class.
    """

    def __init__(
        self, *args: object, facet_pointer: str | None = None, detail: str | None = None
    ) -> None:
        super().__init__(*args, cause="role_undeclared", facet_pointer=facet_pointer, detail=detail)


def graph_role_for_spec_role(*, spec_role: SpecRole, declared_roles: tuple[str, ...]) -> str:
    """The `StatVar`'s declared graph role for a request role key.

    Checks each `StatVar`, even when the whole spec passes. Raises `RoleAxisNotDeclaredError`,
    `RoleAxisConflictError` or, for an invalid key, `ValueError`.
    """
    if spec_role == "observationAbout":
        if "observationAbout" not in declared_roles:
            raise RoleAxisNotDeclaredError(
                f"declared roles {declared_roles!r} do not include observationAbout"
            )
        return "observationAbout"
    if spec_role not in ("origin", "destination"):
        raise ValueError(f"spec_role {spec_role!r} is outside the closed SpecRole vocabulary")
    try:
        graph_role = roles_by_axis(declared_roles).get(spec_role)
    except ValueError as exc:
        raise RoleAxisConflictError(str(exc)) from exc
    if graph_role is None:
        raise RoleAxisNotDeclaredError(
            f"declared roles {declared_roles!r} name no role on the {spec_role!r} axis"
        )
    return graph_role


def require_currency_unit(arcs: NodeArcs, *, currency: str) -> str:
    """The type check fences out base Data Commons nodes such as `USDollar`. Raises
    `NonCurrencyUnitError`.
    """
    if _CURRENCY_UNIT_TYPE not in _values(arcs, "typeOf"):
        raise NonCurrencyUnitError(f"{cut(currency)!r} is not a CurrencyUnit node", unit=currency)
    return currency


@dataclass(frozen=True)
class EntityCurrencies:
    """`unmapped` keeps input order."""

    currency_by_entity: Mapping[str, str]
    unmapped: tuple[str, ...]


def resolve_entity_currencies(
    graph: GraphReader, *, entities: Sequence[str], deadline: float | None = None
) -> EntityCurrencies:
    """Map each entity to the one currency whose `nationalCurrencyOf` names it.

    The graph enforces no cardinality, so several currencies or a truncated read leave the entity
    unmapped and log a warning. Reads run concurrently under one `deadline`. Raises
    `NonCurrencyUnitError` for a currency not typed `CurrencyUnit`.
    """
    unique = list(dict.fromkeys(entities))
    pages = _entity_currency_pages(graph, unique, deadline=deadline)
    currency_by_entity: dict[str, str] = {}
    unmapped: list[str] = []
    for entity, page in zip(unique, pages, strict=True):
        if len(page.dcids) == 1 and not page.truncated:
            currency_by_entity[entity] = page.dcids[0]
            continue
        unmapped.append(entity)
        if len(page.dcids) > 1 or page.truncated:
            logger.warning(
                "entity %r is named by currencies %r through nationalCurrencyOf "
                "(read truncated: %r); it is unmapped",
                entity,
                page.dcids,
                page.truncated,
            )
    _require_currency_units(
        graph, list(dict.fromkeys(currency_by_entity.values())), deadline=deadline
    )
    return EntityCurrencies(currency_by_entity=currency_by_entity, unmapped=tuple(unmapped))


def currency_unmapped_error(entities: Iterable[str]) -> RateCoverageGapError:
    named = sorted(set(entities))
    return RateCoverageGapError(
        f"{len(named)} entities are named by no single currency through nationalCurrencyOf, "
        "and no row of the request names a mapped entity",
        cause="currency_unmapped",
        entities=named,
    )


def deflator_missing_error(omitted: Iterable[tuple[str, int]]) -> RateCoverageGapError:
    keys = sorted({f"{entity}@{year}" for entity, year in omitted})
    return RateCoverageGapError(
        f"the deflator table holds no value for {len(keys)} entity-year key(s), "
        "and no row of the request converts",
        cause="deflator_missing",
        entities=keys,
    )


def _entity_currency_pages(
    graph: GraphReader, entities: Sequence[str], *, deadline: float | None
) -> list[SubjectPage]:
    """The first failed read cancels those not yet started and raises."""

    def read(entity: str) -> SubjectPage:
        return graph.node_subjects(
            entity,
            property=_NATIONAL_CURRENCY_OF,
            max_results=_MAX_ENTITY_CURRENCIES,
            deadline=deadline,
        )

    if len(entities) <= 1:
        return [read(entity) for entity in entities]
    with ThreadPoolExecutor(max_workers=min(ENTITY_CURRENCY_READS_MAX, len(entities))) as pool:
        futures = [submit_with_context(pool, read, entity) for entity in entities]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def _require_currency_units(
    graph: GraphReader, currencies: Sequence[str], *, deadline: float | None
) -> None:
    if not currencies:
        return
    arcs_by_id = graph.node_arcs_many(
        currencies, properties=_CURRENCY_NODE_PROPERTIES, deadline=deadline
    )
    for currency in currencies:
        require_currency_unit(arcs_by_id.get(currency), currency=currency)
