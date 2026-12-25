"""The years a plan's rows convert under a unit request, read from the conversion tables
in memory.

The region door narrows an answer to the period its conversion covers
(`convertibility.unit_request_period`), and an answer states the years its series hold
data in under the request (`ResolvedSpec.years_with_data`, `request_rate_years`). Both read
one builder, `converted_years`, which needs the plan and the catalogue alone.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Literal, Self

from dfo_apis.search.models.terms.identity import (
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    plan_roles,
    read_years,
    served_role_entities,
)
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    ConversionAvailability,
    ConvertedYears,
    YearRun,
    converting_window,
    settled_base_year,
    year_span,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogue
from dfo_apis.search.runtime.errors import RateGap
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.materialise.rates.recipes import (
    RecipeNotDeclaredError,
    graph_role_for_spec_role,
    resolve_deflator_role,
)

type FacetKey = tuple[str | None, str | None]
"""A served facet's unit and provenance axis value (`elected_dataset.provenance_axis`, the
declared dataset's id), the two axes a conversion decision reads."""


def served_keys(plan: ReadPlan) -> dict[str, tuple[FacetKey, ...]]:
    """Each StatVar's facet keys `plan` serves rows under, in plan order and, within a
    StatVar, in the order its series' groups name them. The door's period and conversion
    decisions (`convertibility._served_keys`) and an answer's years with data
    (`request_rate_years`) all read these keys.

    A per-series read keys each served series' group facets, and under `latest` only the
    series whose read's one period has a year (`PairPlan.series_dates`). A bulk read keys
    its served members under the lead's unit and provenance, which every facet its group's
    selection serves (`BulkPlan.selected`) and every facet continuing the lead share."""
    if isinstance(plan, BulkPlan):
        best = plan.elected
        if best is None:
            return {}
        key: FacetKey = (best.unit, provenance_axis(best))
        return dict.fromkeys(plan.served_members, (key,))
    by_sv: dict[str, dict[FacetKey, None]] = {}
    for series in plan.served:
        if plan.years == "latest":
            dates = plan.series_dates(series)
            if dates is None or year_of(dates[1]) is None:
                continue
        by_sv.setdefault(series.stat_var, {}).update(
            dict.fromkeys((f.unit, provenance_axis(f)) for f in series.group)
        )
    return {sv: tuple(keys) for sv, keys in by_sv.items()}


def converted_years(
    plan: ReadPlan,
    unit_request: IdentityUnitRequest,
    reads_tables: Callable[[str, FacetKey], bool],
    *,
    years: frozenset[int] | None,
    declared_roles: tuple[str, ...],
    catalogue: ConversionCatalogue,
) -> ConvertedYears | None:
    """The years of `years`, every year the recipe's tables hold when None, whose rows of
    `plan` convert under `unit_request` (`unit.conversion.ConversionAvailability`). The rows
    are those of each StatVar's served facet keys (`served_keys`) that `reads_tables` says
    read the tables: they convert from their facets' currencies into the target currency,
    or into each currency the role's served entities are named by, and at constant prices
    through each entity the plan serves on the recipe's deflator role, in the request's
    base year. The period a unit request shows (`convertibility.unit_request_period`) and
    the years an answer's series hold data in (`request_rate_years`) both read it.

    None where the rows' availability is unknown (`_request_availability`)."""
    found = _request_availability(
        plan, unit_request, reads_tables, declared_roles=declared_roles, catalogue=catalogue
    )
    if found is None:
        return None
    return found.availability.converted_years(
        years=found.availability.tables.years if years is None else years,
        targets=found.targets,
        prices=unit_request.prices,
        base_year=unit_request.base_year,
    )


def request_base_years(
    plan: ReadPlan,
    unit_request: IdentityUnitRequest,
    reads_tables: Callable[[str, FacetKey], bool],
    *,
    whole: bool,
    declared_roles: tuple[str, ...],
    catalogue: ConversionCatalogue,
) -> tuple[int, ...] | None:
    """The base years at which the constant-price `unit_request` converts the rows a read of
    `plan` finds, whatever base year it names (`ConversionAvailability.accepted_base_years`),
    `reads_tables` and the rest as `converted_years` takes them. None where the rows'
    availability is unknown (`_request_availability`).

    `whole` is whether the answer reads every year of its plan (`read_years`), as a stored
    definition does. One without a native rate then refuses at every base year. Any other
    answer is narrowed to the run converting most (`conversion.conversion_period`), but
    for `latest`, whose years no window states."""
    found = _request_availability(
        plan, unit_request, reads_tables, declared_roles=declared_roles, catalogue=catalogue
    )
    if found is None:
        return None
    years = _RequestYears.of(plan, found.availability, whole=whole)
    return years.accepted(found)


def request_rate_gap(
    plan: ReadPlan,
    unit_request: IdentityUnitRequest,
    reads_tables: Callable[[str, FacetKey], bool],
    *,
    whole: bool,
    declared_roles: tuple[str, ...],
    catalogue: ConversionCatalogue,
    years: frozenset[int] | None = None,
) -> RateGap | None:
    """What the tables lack for the refused `unit_request` over `plan`, and what converts
    instead (`RateGap`), the arguments and None as in `request_base_years`. `years` are those
    the answer has rows in where `plan` reads others, as for a composite."""
    found = _request_availability(
        plan, unit_request, reads_tables, declared_roles=declared_roles, catalogue=catalogue
    )
    if found is None:
        return None
    availability, asked = found.availability, unit_request.base_year
    constant = unit_request.prices == "constant"
    asked_years = _RequestYears.of(plan, availability, whole=whole, read=years)
    converted = availability.converted_years(
        years=asked_years.read,
        targets=() if constant else found.targets,
        prices=unit_request.prices,
        base_year=None,
    )
    run = converting_window(asked_years.read, asked_years.read - converted.years)
    # An answer narrowed to a run that converts reads no year without a native rate.
    rows = asked_years.read if asked_years.whole or run is None else frozenset[int]()
    base_year = frozenset(() if asked is None else (asked,))
    held = availability.tables.rate_years
    lacking: dict[str, frozenset[int]] = {}
    for codes, needed in (
        (found.natives, rows),
        (found.targets, base_year if constant else rows),
    ):
        for code in codes:
            missing = needed - held.get(code, frozenset())
            if missing:
                lacking[code] = lacking.get(code, frozenset()) | missing
    gap = RateGap(
        unrated={code: tuple(sorted(missing)) for code, missing in sorted(lacking.items())},
        asked=asked if constant else None,
        # The base year asked is the one refused, whatever another entity's deflators hold.
        accepted=tuple(year for year in asked_years.accepted(found) if year != asked)
        if constant
        else None,
    )
    if gap.accepted or not lacking or not whole or plan.years == "latest" or run is None:
        return gap
    if not constant:
        return replace(gap, window=run)
    over = availability.accepted_base_years(targets=found.targets, years=year_span(run))
    if asked is None or (named := settled_base_year(over, asked)) is None:
        return gap
    return replace(gap, window=run, window_base_year=None if named == asked else named)


@dataclass(frozen=True)
class _RequestYears:
    """The years a refused or settled constant-price request reads: `read`, those a read finds
    rows in, `whole`, whether the answer reads every one, and `constant_run`, the longest run
    of their span that converts."""

    read: frozenset[int]
    whole: bool
    constant_run: YearRun | None

    @classmethod
    def of(
        cls,
        plan: ReadPlan,
        availability: ConversionAvailability,
        *,
        whole: bool,
        read: frozenset[int] | None = None,
    ) -> Self:
        read = read or read_years(plan) or availability.tables.years
        return cls(
            read=read,
            whole=whole or plan.years == "latest",
            constant_run=availability.constant_run(_hull(read)),
        )

    def accepted(self, found: _RequestAvailability) -> tuple[int, ...]:
        """The base years at which the rows read convert (`request_base_years`)."""
        availability = found.availability
        if self.whole:
            native = availability.native_years
            if native is not None and not self.read <= native:
                return ()
            years: Collection[int] = self.read
        elif self.constant_run is None:
            return ()
        else:
            years = year_span(self.constant_run)
        return availability.accepted_base_years(targets=found.targets, years=years)


def _hull(years: frozenset[int]) -> frozenset[int]:
    return frozenset(range(min(years), max(years) + 1)) if years else years


@dataclass(frozen=True)
class _RequestAvailability:
    """The availability of the rows a unit request converts, the currencies they convert from
    (`natives`) and those it converts them into (`targets`)."""

    availability: ConversionAvailability
    natives: frozenset[str]
    targets: frozenset[str]


def _request_availability(
    plan: ReadPlan,
    unit_request: IdentityUnitRequest,
    reads_tables: Callable[[str, FacetKey], bool],
    *,
    declared_roles: tuple[str, ...],
    catalogue: ConversionCatalogue,
) -> _RequestAvailability | None:
    """The availability of the rows of `plan` that `reads_tables` says read the tables, and the
    currencies `unit_request` converts them into.

    None when no served row reads the tables, their facets name no single recipe or a unit
    outside a currency, the plan's roles place no deflator role or no role the target
    names, or the request names no target currency the tables can be read for."""
    keys = {
        key for sv, by_key in served_keys(plan).items() for key in by_key if reads_tables(sv, key)
    }
    if not keys:
        return None
    recipes = {catalogue.recipe(provenance) if provenance else None for _unit, provenance in keys}
    natives = {nominal_currency(unit) for unit, _provenance in keys}
    recipe = next(iter(recipes)) if len(recipes) == 1 else None
    if recipe is None or None in natives:
        return None
    tables = catalogue.tables[recipe.recipe_id]
    deflator_entities: frozenset[str] = frozenset()
    try:
        targets = target_currencies(plan, unit_request, declared_roles, catalogue)
        if unit_request.prices == "constant":
            role = resolve_deflator_role(recipe, declared_roles=declared_roles)
            deflator_entities = served_role_entities(plan, role)
    except RecipeNotDeclaredError:
        return None
    if not targets:
        return None
    codes = frozenset(code for code in natives if code is not None)
    availability = ConversionAvailability.of(
        tables, recipe, natives=codes, deflator_entities=deflator_entities
    )
    return _RequestAvailability(availability=availability, natives=codes, targets=targets)


def request_rate_years(
    plan: ReadPlan,
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    catalogue: ConversionCatalogue | None,
) -> frozenset[int] | Literal["undecided"] | None:
    """The years in which the exchange-rate table holds every rate the unit request among
    the identity's `facets` converts `plan`'s rows with (`converted_years`,
    `ConvertedYears.rates`), as the door narrows an answer by them
    (`convertibility.unit_request_period`).

    This reads the identity's request, where the door reads its own election. A row reads
    the tables unless the request is for current prices in its facet's own currency, and
    the roles are the plan's (`plan_roles`), where the door reads the elected selections
    (`convertibility.facet_selections`) and the survivors' declared roles. The key set read
    here holds every key the door converts, so a difference adds a native currency or a
    second recipe, or leaves a role the target names undeclared, and each of those states
    fewer years or none.

    None when no row reads the tables, that is with no unit request or one every served
    facet satisfies natively. `UNDECIDED` when no catalogue is loaded or `converted_years` cannot read the
    conversion."""
    binding = (facets or {}).get("unit")
    if not isinstance(binding, IdentityFacetValueRequest):
        return None
    request: IdentityUnitRequest = binding.request

    def reads_tables(_sv: str, key: FacetKey) -> bool:
        return not (request.prices == "current" and request.currency == nominal_currency(key[0]))

    if not any(reads_tables(sv, key) for sv, keys in served_keys(plan).items() for key in keys):
        return None
    if catalogue is None:
        return UNDECIDED
    converted = converted_years(
        plan,
        request,
        reads_tables,
        years=None,
        declared_roles=plan_roles(plan),
        catalogue=catalogue,
    )
    return UNDECIDED if converted is None else converted.rates


def target_currencies(
    plan: ReadPlan,
    unit_request: IdentityUnitRequest,
    declared_roles: tuple[str, ...],
    catalogue: ConversionCatalogue,
) -> frozenset[str]:
    """The currencies `unit_request` converts the plan's rows into: its ISO code, or each
    national currency of the entities the plan serves on the role it names
    (`graph_role_for_spec_role`), leaving out an entity no single currency names, whose
    rows the conversion omits. Raises `RecipeNotDeclaredError` for a role the members do
    not declare."""
    currency = unit_request.currency
    if isinstance(currency, str):
        return frozenset({currency})
    role = graph_role_for_spec_role(spec_role=currency.role, declared_roles=declared_roles)
    return frozenset(
        code
        for entity in served_role_entities(plan, role)
        if (code := catalogue.national_currencies.get(entity)) is not None
    )
