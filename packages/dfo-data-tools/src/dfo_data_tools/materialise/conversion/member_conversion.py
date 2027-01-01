"""Resolve, plan and apply each member's requested unit conversion.

Planning runs before observation fetches, but role-shaped targets load their tables after it, once
entity currencies resolve. Their unmapped entities' rows are dropped before a `latest` window picks
a period. A request left with no row refuses only after every member has run.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.materialise.conversion.convert import (
    ConversionRecord,
    ResolvedUnitRequest,
    RoleShapedTarget,
    RowMarkers,
    UniformTarget,
    convert_member_marked,
    require_conversion_coverage,
    split_record,
)
from dfo_data_tools.materialise.facets.candidates import UnitRequest, nominal_currency
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.frames.facet_collapse import (
    FacetRank,
    collapse_duplicate_identity_facets_table,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTable, RateTableCache, load_table
from dfo_data_tools.materialise.rates.recipe_bodies import ConversionRecipe
from dfo_data_tools.materialise.rates.recipes import (
    CONVERSION_DECISION_PROPERTIES,
    CONVERSION_NODE_PROPERTIES,
    EntityCurrencies,
    RecipeNotDeclaredError,
    SpecRole,
    check_nominal_natively_satisfied,
    currency_unmapped_error,
    deflator_missing_error,
    graph_role_for_spec_role,
    require_currency_unit,
    resolve_convertible_recipe,
    resolve_deflator_role,
    resolve_entity_currencies,
)
from dfo_data_tools.materialise.reads.arc_memo import MemoGraphReader
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError

if TYPE_CHECKING:
    # A runtime import would cycle through `pipeline.py`.
    from dfo_data_tools.materialise.run.request import MaterialisationRequest

_UNIT_COLUMN = "unit"

# A local copy, so this module does not use `convert`'s private constant.
_UNIT_STRUCT_TYPE = pa.struct(
    [("currency", pa.string()), ("prices", pa.string()), ("base_year", pa.int64())]
)

_STAT_VAR_REF_PREFIX = "dcid:"


def _is_iso_currency(currency: str) -> bool:
    """Independent copy of `facets.is_iso_currency`."""
    return len(currency) == 3 and currency.isalpha() and currency.isupper()


def _natively_satisfied(unit_request: UnitRequest, *, native_iso: str | None) -> bool:
    return (
        unit_request.prices == "current"
        and _is_iso_currency(unit_request.currency)
        and unit_request.currency == native_iso
    )


def request_conversion_reader(graph: GraphReader) -> GraphReader:
    """One per request: it remembers every conversion-decision read."""
    return MemoGraphReader(graph, properties=CONVERSION_DECISION_PROPERTIES)


def conversion_graph_reader(graph: GraphReader, *, stat_vars: Sequence[str]) -> GraphReader:
    """A `MemoGraphReader` whose first decision read naming a `StatVar` fetches
    `CONVERSION_NODE_PROPERTIES` for all of `stat_vars` at once.
    """
    return MemoGraphReader(
        graph,
        properties=CONVERSION_DECISION_PROPERTIES,
        batch=[stat_var.removeprefix(_STAT_VAR_REF_PREFIX) for stat_var in stat_vars],
        batch_properties=CONVERSION_NODE_PROPERTIES,
    )


@dataclass(frozen=True)
class MemberConversionDecision:
    """Exactly one of `natively_satisfied`, `uniform_target` and `spec_role` is set. `recipe` is
    absent only for native satisfaction.
    """

    unit_request: UnitRequest
    recipe: ConversionRecipe | None
    native_currency: str
    native_unit_ref: str
    declared_roles: tuple[str, ...]
    natively_satisfied: bool
    uniform_target: UniformTarget | None
    spec_role: SpecRole | None
    graph_role: str | None
    deflator_role: str | None

    def __post_init__(self) -> None:
        shapes = (
            self.natively_satisfied,
            self.uniform_target is not None,
            self.spec_role is not None,
        )
        if sum(shapes) != 1:
            raise MaterialisationUsageError(
                "MemberConversionDecision must carry exactly one of natively_satisfied, "
                "uniform_target, or spec_role"
            )
        if (self.recipe is None) != self.natively_satisfied:
            raise MaterialisationUsageError(
                "MemberConversionDecision.recipe must be None exactly for a natively "
                "satisfied decision"
            )


def decide_member_conversion(
    *,
    request: MaterialisationRequest,
    selections: Mapping[str, FacetSelection],
    graph: GraphReader,
    deadline: float | None = None,
) -> MemberConversionDecision | None:
    """Resolve a member's unit request without loading tables, `None` for a ref or unbound unit.

    A `USDollar` facet converts as `CurrencyUSD`. A currency the rate table lacks refuses later.

    Raises:
        NonCurrencyUnitError: a native or target currency is no `CurrencyUnit`.
        RecipeNotDeclaredError: the conversion is undeclared or unsupported.
    """
    return _decide(
        stat_var=request.stat_var,
        declared_roles=request.declared_roles,
        selections=selections,
        graph=graph,
        deadline=deadline,
    )


def _decide(
    *,
    stat_var: str,
    declared_roles: tuple[str, ...],
    selections: Mapping[str, FacetSelection],
    graph: GraphReader,
    deadline: float | None = None,
) -> MemberConversionDecision | None:
    unit_selection = selections["unit"]
    unit_request = unit_selection.request
    if unit_request is None:
        return None

    native_unit_ref = unit_selection.ref
    native_iso = nominal_currency(native_unit_ref)
    assert native_unit_ref is not None and native_iso is not None
    provenance_id = selections["provenance"].ref
    bare_stat_var = stat_var.removeprefix(_STAT_VAR_REF_PREFIX)
    # The unit ref `USDollar` is a base node, but its rates key on `CurrencyUSD`.
    native_node = f"Currency{native_iso}"
    target_node = (
        f"Currency{unit_request.currency}" if _is_iso_currency(unit_request.currency) else None
    )
    satisfied = _natively_satisfied(unit_request, native_iso=native_iso)
    nodes = [bare_stat_var, native_node]
    if not satisfied:
        # A facet with no provenance has no recipe.
        if provenance_id is None:
            raise RecipeNotDeclaredError(
                f"the facet serving {bare_stat_var!r} carries no provenance, so no "
                "conversionRecipe is declared for it",
                cause="recipe_undeclared",
            )
        nodes += [provenance_id, *([target_node] if target_node else [])]
    arcs = graph.node_arcs_many(
        list(dict.fromkeys(nodes)), properties=CONVERSION_NODE_PROPERTIES, deadline=deadline
    )

    native_currency = require_currency_unit(arcs.get(native_node), currency=native_node)

    if satisfied:
        # Bare `StatVar`s pass here because this path does no arithmetic.
        check_nominal_natively_satisfied(arcs.get(bare_stat_var), stat_var=bare_stat_var)
        return MemberConversionDecision(
            unit_request=unit_request,
            recipe=None,
            native_currency=native_currency,
            native_unit_ref=native_unit_ref,
            declared_roles=declared_roles,
            natively_satisfied=True,
            uniform_target=None,
            spec_role=None,
            graph_role=None,
            deflator_role=None,
        )

    assert provenance_id is not None  # A conversion without one is refused above.
    recipe = resolve_convertible_recipe(
        graph,
        stat_var=bare_stat_var,
        stat_var_arcs=arcs.get(bare_stat_var),
        provenance_id=provenance_id,
        provenance_arcs=arcs.get(provenance_id),
        deadline=deadline,
    )

    if target_node is None:
        spec_role = cast(SpecRole, unit_request.currency)
        graph_role = graph_role_for_spec_role(spec_role=spec_role, declared_roles=declared_roles)
        deflator_role: str | None = None
        if unit_request.prices == "constant":
            deflator_role = resolve_deflator_role(recipe, declared_roles=declared_roles)
        return MemberConversionDecision(
            unit_request=unit_request,
            recipe=recipe,
            native_currency=native_currency,
            native_unit_ref=native_unit_ref,
            declared_roles=declared_roles,
            natively_satisfied=False,
            uniform_target=None,
            spec_role=spec_role,
            graph_role=graph_role,
            deflator_role=deflator_role,
        )

    target_currency = require_currency_unit(arcs.get(target_node), currency=target_node)
    deflator_role = None
    if unit_request.prices == "constant":
        deflator_role = resolve_deflator_role(recipe, declared_roles=declared_roles)
    return MemberConversionDecision(
        unit_request=unit_request,
        recipe=recipe,
        native_currency=native_currency,
        native_unit_ref=native_unit_ref,
        declared_roles=declared_roles,
        natively_satisfied=False,
        uniform_target=UniformTarget(target_currency),
        spec_role=None,
        graph_role=None,
        deflator_role=deflator_role,
    )


@dataclass(frozen=True)
class MemberConversionPlan:
    unit_request: UnitRequest
    recipe: ConversionRecipe | None
    native_currency: str
    native_unit_ref: str
    declared_roles: tuple[str, ...]
    natively_satisfied: bool
    uniform_target: UniformTarget | None
    spec_role: SpecRole | None
    graph_role: str | None
    deflator_role: str | None
    exchange_rate_table: RateTable | None
    deflator_table: RateTable | None
    graph: GraphReader
    sdmx: SdmxClient
    rate_cache: RateTableCache
    deadline: float | None = None
    leave_out_missing_rates: bool = False

    def __post_init__(self) -> None:
        shapes = (
            self.natively_satisfied,
            self.uniform_target is not None,
            self.spec_role is not None,
        )
        if sum(shapes) != 1:
            raise MaterialisationUsageError(
                "MemberConversionPlan must carry exactly one of natively_satisfied, "
                "uniform_target, or spec_role"
            )
        if (self.recipe is None) != self.natively_satisfied:
            raise MaterialisationUsageError(
                "MemberConversionPlan.recipe must be None exactly for a natively satisfied plan"
            )


def plan_member_conversion(
    *,
    request: MaterialisationRequest,
    selections: Mapping[str, FacetSelection],
    graph: GraphReader,
    sdmx: SdmxClient,
    rate_cache: RateTableCache,
    deadline: float | None = None,
) -> MemberConversionPlan | None:
    """`None` for a ref or unbound unit. May raise `RateTableInvalidError` or
    `UpstreamVersionChangedError`.
    """
    decision = decide_member_conversion(
        request=request, selections=selections, graph=graph, deadline=deadline
    )
    if decision is None:
        return None

    exchange_rate_table: RateTable | None = None
    deflator_table: RateTable | None = None
    if decision.uniform_target is not None:
        assert decision.recipe is not None  # non-native: `MemberConversionDecision` guarantees it
        exchange_rate_table, deflator_table = load_tables(
            recipe=decision.recipe,
            prices=decision.unit_request.prices,
            graph=graph,
            sdmx=sdmx,
            rate_cache=rate_cache,
            deadline=deadline,
        )

    return MemberConversionPlan(
        unit_request=decision.unit_request,
        recipe=decision.recipe,
        native_currency=decision.native_currency,
        native_unit_ref=decision.native_unit_ref,
        declared_roles=decision.declared_roles,
        natively_satisfied=decision.natively_satisfied,
        uniform_target=decision.uniform_target,
        spec_role=decision.spec_role,
        graph_role=decision.graph_role,
        deflator_role=decision.deflator_role,
        exchange_rate_table=exchange_rate_table,
        deflator_table=deflator_table,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
        leave_out_missing_rates=request.leave_out_missing_rates,
    )


def load_tables(
    *,
    recipe: ConversionRecipe,
    prices: str,
    graph: GraphReader,
    sdmx: SdmxClient,
    rate_cache: RateTableCache,
    deadline: float | None,
) -> tuple[RateTable, RateTable | None]:
    """Whole tables, so one load covers any native, target, deflator or fallback entity."""
    exchange_rate_table = load_table(
        kind="exchange_rate",
        stat_var=recipe.exchange_rate_variable,
        provenance_id=recipe.table_provenance,
        sdmx=sdmx,
        graph=graph,
        cache=rate_cache,
        deadline=deadline,
    )
    if prices != "constant":
        return exchange_rate_table, None
    deflator_table = load_table(
        kind="deflator",
        stat_var=recipe.deflator_variable,
        provenance_id=recipe.table_provenance,
        sdmx=sdmx,
        graph=graph,
        cache=rate_cache,
        deadline=deadline,
    )
    return exchange_rate_table, deflator_table


def _require_string_unit_column(table: pa.Table) -> None:
    """Collapse reads `unit` as a string."""
    if pa.types.is_struct(table.schema.field(_UNIT_COLUMN).type):
        raise MaterialisationUsageError(
            "apply_member_conversion: table's own unit column is already struct-typed; "
            "collapse_duplicate_identity_facets_table reads it as a string"
        )


def omit_unmapped_rows(
    plan: MemberConversionPlan | None,
    table: pa.Table,
    *,
    served: pa.Table,
    entities: Iterable[str] = (),
) -> tuple[pa.Table, EntityCurrencies | None]:
    """Drop rows bound to an entity no single currency names, returning the rows kept and the
    currencies.

    Only entities in `served` and `entities` are resolved; others' rows stay for the caller's
    filters.
    """
    if plan is None or plan.spec_role is None:
        return table, None
    graph_role = plan.graph_role
    assert graph_role is not None  # `MemberConversionDecision`: set with `spec_role`
    currencies = _role_currencies(
        plan.graph,
        entities=[*served[graph_role].to_pylist(), *entities],
        deadline=plan.deadline,
    )
    return without_unmapped(plan, table, currencies), currencies


def without_unmapped(
    plan: MemberConversionPlan | None, table: pa.Table, currencies: EntityCurrencies | None
) -> pa.Table:
    if plan is None or plan.graph_role is None or currencies is None or not currencies.unmapped:
        return table
    unmapped = pa.array(currencies.unmapped, type=pa.string())
    return table.filter(pc.invert(pc.is_in(table[plan.graph_role], value_set=unmapped)))


def apply_member_conversion(
    plan: MemberConversionPlan | None,
    table: pa.Table,
    *,
    declared_roles: Sequence[str],
    currencies: EntityCurrencies | None = None,
    ranks: Mapping[str | None, FacetRank] | None = None,
) -> tuple[pa.Table, ConversionRecord | None]:
    """Collapse duplicate identity facets, then convert or relabel. `None` record for no plan or
    native satisfaction.

    A role-shaped plan needs the `currencies` from `omit_unmapped_rows`. Row order is kept.

    Raises:
        MaterialisationUsageError: no `currencies`, or `declared_roles` differ from the plan's.
    """
    converted, record, _markers = _apply(
        plan,
        table,
        declared_roles=declared_roles,
        currencies=currencies,
        rank_within_series=False,
        ranks=ranks,
    )
    return converted, record


def apply_member_conversion_by_series(
    plan: MemberConversionPlan | None,
    table: pa.Table,
    *,
    declared_roles: Sequence[str],
    currencies: EntityCurrencies | None = None,
) -> tuple[pa.Table, ConversionRecord | None, dict[tuple[str, ...], ConversionRecord]]:
    """`apply_member_conversion` as if each series were applied alone, with a record per series."""
    converted, record, markers = _apply(
        plan,
        table,
        declared_roles=declared_roles,
        currencies=currencies,
        rank_within_series=True,
    )
    if record is None or not declared_roles:
        return converted, record, {}
    assert markers is not None  # `_apply`: `None` only beside a `None` record
    row_keys = list(zip(*(converted[role].to_pylist() for role in declared_roles), strict=True))
    return converted, record, split_record(record, markers, row_keys=row_keys)


def _apply(
    plan: MemberConversionPlan | None,
    table: pa.Table,
    *,
    declared_roles: Sequence[str],
    currencies: EntityCurrencies | None,
    rank_within_series: bool,
    ranks: Mapping[str | None, FacetRank] | None = None,
) -> tuple[pa.Table, ConversionRecord | None, RowMarkers | None]:
    _require_string_unit_column(table)
    if plan is not None and tuple(declared_roles) != plan.declared_roles:
        raise MaterialisationUsageError(
            f"apply_member_conversion: declared_roles {tuple(declared_roles)!r} disagrees "
            f"with plan.declared_roles {plan.declared_roles!r}"
        )
    collapsed = collapse_duplicate_identity_facets_table(
        table, declared_roles=declared_roles, rank_within_series=rank_within_series, ranks=ranks
    )
    if plan is None:
        return collapsed, None, None

    if plan.natively_satisfied:
        return _apply_native_satisfaction(plan, collapsed), None, None

    if plan.uniform_target is not None:
        assert plan.exchange_rate_table is not None
        assert plan.recipe is not None  # `__post_init__`: `None` only when natively satisfied
        return convert_member_marked(
            rows=collapsed,
            unit_request=ResolvedUnitRequest(
                prices=plan.unit_request.prices,
                target=plan.uniform_target,
                base_year=plan.unit_request.base_year,
            ),
            recipe=plan.recipe,
            native_currency=plan.native_currency,
            native_unit_ref=plan.native_unit_ref,
            declared_roles=plan.declared_roles,
            exchange_rate_table=plan.exchange_rate_table,
            deflator_table=plan.deflator_table,
            leave_out_missing_rates=plan.leave_out_missing_rates,
        )

    assert plan.spec_role is not None
    if currencies is None:
        raise MaterialisationUsageError(
            "apply_member_conversion: a role-shaped plan converts the rows and currencies "
            "omit_unmapped_rows returned"
        )
    return _apply_role_shaped(plan, collapsed, currencies)


def _apply_native_satisfaction(plan: MemberConversionPlan, table: pa.Table) -> pa.Table:
    cell = {
        "currency": plan.unit_request.currency,
        "prices": plan.unit_request.prices,
        "base_year": plan.unit_request.base_year,
    }
    unit_array = pa.array([cell] * table.num_rows, type=_UNIT_STRUCT_TYPE)
    return table.set_column(table.schema.get_field_index(_UNIT_COLUMN), _UNIT_COLUMN, unit_array)


def _apply_role_shaped(
    plan: MemberConversionPlan, table: pa.Table, currencies: EntityCurrencies
) -> tuple[pa.Table, ConversionRecord, RowMarkers]:
    spec_role = plan.spec_role
    assert spec_role is not None
    recipe = plan.recipe
    assert recipe is not None  # `__post_init__`: `None` only when natively satisfied
    target = RoleShapedTarget(
        spec_role=spec_role, currency_by_entity=dict(currencies.currency_by_entity)
    )

    exchange_rate_table, deflator_table = load_tables(
        recipe=recipe,
        prices=plan.unit_request.prices,
        graph=plan.graph,
        sdmx=plan.sdmx,
        rate_cache=plan.rate_cache,
        deadline=plan.deadline,
    )

    converted, record, markers = convert_member_marked(
        rows=table,
        unit_request=ResolvedUnitRequest(
            prices=plan.unit_request.prices, target=target, base_year=plan.unit_request.base_year
        ),
        recipe=recipe,
        native_currency=plan.native_currency,
        native_unit_ref=plan.native_unit_ref,
        declared_roles=plan.declared_roles,
        exchange_rate_table=exchange_rate_table,
        deflator_table=deflator_table,
        leave_out_missing_rates=plan.leave_out_missing_rates,
    )
    return converted, replace(record, omitted_entities=currencies.unmapped), markers


def _role_currencies(
    graph: GraphReader, *, entities: Iterable[str | None], deadline: float | None
) -> EntityCurrencies:
    served = sorted({entity for entity in entities if entity is not None})
    return resolve_entity_currencies(graph, entities=served, deadline=deadline)


def refuse_if_every_row_omitted(
    *, served_rows: int, records: Iterable[ConversionRecord | None]
) -> None:
    """Raise when a request serves no row and its conversion omitted some. Rows omitted for a
    missing rate are `compose_components`' to settle.

    Raises:
        RateCoverageGapError: `currency_unmapped` or `deflator_missing`.
    """
    if served_rows:
        return
    converted = [record for record in records if record is not None]
    if any(record.rate_omitted for record in converted):
        return
    omitted = {entity for record in converted for entity in record.omitted_entities}
    if omitted:
        raise currency_unmapped_error(omitted)
    deflated = [
        (entity, year)
        for record in converted
        for entity, years in record.deflator_omitted
        for year in years
    ]
    if deflated:
        raise deflator_missing_error(deflated)


@dataclass(frozen=True)
class ServedBlock:
    """Rows a read will serve in `year`. With several dcids per role the pairing is unrecorded, so
    it has at most their product.
    """

    year: int
    entities: tuple[tuple[str, frozenset[str]], ...]


def served_block(year: int, entities: Mapping[str, Iterable[str]]) -> ServedBlock:
    by_role = {role: frozenset(dcids) for role, dcids in entities.items()}
    return ServedBlock(
        year=year, entities=tuple(sorted((role, dcids) for role, dcids in by_role.items() if dcids))
    )


def coverage_decision(
    *,
    stat_var: str,
    declared_roles: tuple[str, ...],
    selections: Mapping[str, FacetSelection],
    graph: GraphReader,
    deadline: float | None = None,
) -> MemberConversionDecision | None:
    """The decision a coverage check runs, `None` when no table is needed. Members with equal
    decisions need one check.
    """
    unit = selections["unit"]
    if unit.request is None or _natively_satisfied(
        unit.request, native_iso=nominal_currency(unit.ref)
    ):
        return None
    decision = _decide(
        stat_var=stat_var,
        declared_roles=declared_roles,
        selections=selections,
        graph=graph,
        deadline=deadline,
    )
    if decision is None or decision.natively_satisfied:
        return None
    return decision


def _block_terms(entities: Mapping[str, Sequence[str]]) -> Iterator[Mapping[str, str]]:
    """Pairs dcids cyclically, so each meets the year without listing the roles' product."""
    width = max(len(dcids) for dcids in entities.values())
    for i in range(width):
        yield {role: dcids[i % len(dcids)] for role, dcids in entities.items()}


@dataclass(frozen=True)
class DecisionCoverage:
    """What a conversion of the served rows would keep and omit."""

    survives: bool
    omitted_entities: tuple[str, ...] = ()
    deflator_omitted: tuple[tuple[str, int], ...] = ()


def require_decision_coverage(
    decision: MemberConversionDecision,
    *,
    served: Iterable[ServedBlock],
    graph: GraphReader,
    sdmx: SdmxClient,
    rate_cache: RateTableCache | None,
    deadline: float | None = None,
) -> DecisionCoverage:
    """Raise the refusal converting `served` would raise, before any row is read, or return what it
    keeps.

    Tables load whenever any block was served, as a read loads them. A block with several rows can
    over-check, and one binding no entity on a role the conversion reads is skipped.
    """
    recipe = decision.recipe
    assert recipe is not None  # non-native: `MemberConversionDecision` guarantees it
    if rate_cache is None:
        raise MaterialisationUsageError(
            "require_decision_coverage: converting a member needs a rate_cache"
        )
    needed = [role for role in (decision.graph_role, decision.deflator_role) if role is not None]
    blocks: list[tuple[int, dict[str, frozenset[str]]]] = []
    unchecked = 0
    for block in served:
        entities = dict(block.entities)
        if all(role in entities for role in needed):
            blocks.append((block.year, entities))
        else:
            unchecked += 1
    served_any = bool(blocks) or unchecked > 0
    omitted: tuple[str, ...] = ()
    mapped: Mapping[str, str] = {}
    graph_role = decision.graph_role
    if decision.uniform_target is None and blocks:
        assert graph_role is not None
        currencies = _role_currencies(
            graph,
            entities=(entity for _year, entities in blocks for entity in entities[graph_role]),
            deadline=deadline,
        )
        omitted = currencies.unmapped
        mapped = currencies.currency_by_entity
        blocks = [
            (year, {**entities, graph_role: kept})
            for year, entities in blocks
            if (kept := entities[graph_role] & mapped.keys())
        ]
    coverage = DecisionCoverage(survives=bool(blocks) or unchecked > 0, omitted_entities=omitted)
    if not served_any:
        return coverage
    exchange_rate_table, deflator_table = load_tables(
        recipe=recipe,
        prices=decision.unit_request.prices,
        graph=graph,
        sdmx=sdmx,
        rate_cache=rate_cache,
        deadline=deadline,
    )
    if not blocks:
        return coverage
    terms = [
        (year, term)
        for year, entities in blocks
        for term in _block_terms({role: sorted(dcids) for role, dcids in entities.items()})
    ]
    if decision.uniform_target is not None:
        targets = [decision.uniform_target.currency] * len(terms)
    else:
        assert graph_role is not None
        targets = [mapped[term[graph_role]] for _year, term in terms]
    deflator_role = decision.deflator_role
    dropped = require_conversion_coverage(
        prices=decision.unit_request.prices,
        base_year=decision.unit_request.base_year,
        recipe=recipe,
        native_currency=decision.native_currency,
        target_currencies=targets,
        deflator_entities=(
            [term[deflator_role] for _year, term in terms] if deflator_role is not None else None
        ),
        years=[year for year, _term in terms],
        exchange_rate_table=exchange_rate_table,
        deflator_table=deflator_table,
    )
    if not dropped:
        return coverage
    assert deflator_role is not None  # a missing deflator reads the deflator role
    return replace(
        coverage,
        survives=unchecked > 0 or len(dropped) < len(terms),
        deflator_omitted=tuple(
            sorted({(terms[i][1][deflator_role], terms[i][0]) for i in dropped})
        ),
    )
