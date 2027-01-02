"""The unit conversions an answer offers, and the years a unit request converts.

Offers, counts and the conversion read the same rate terms, so an offer never names a year or base
year the conversion refuses. A missing rate refuses the conversion; a missing deflator leaves out
only its entity's rows. Everything is read from the loaded `ConversionCatalogue` and the read plans,
with no network read.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Final, Literal, Self

from dfo_frame_grammar import DeflationBasis

from dfo_apis.search.binding.price_bases import with_price_bases
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import UNIT_CONVERSION_UNAVAILABLE
from dfo_apis.search.models.spec.resolved_facts import (
    ConversionCurrency,
    UnitConversion,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    plan_roles,
    read_years,
    served_facet_keys,
    served_role_entities,
    served_units,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    conversion_catalogue_unavailable,
    current_conversion_catalogue,
)
from dfo_apis.search.retrieval.units.departures import served_datasets
from dfo_data_tools.indexes.code_index.model.composites import binds_composite
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.materialise.conversion.convert import TermKey, row_terms
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.materialise.rates.recipe_bodies import ConversionRecipe
from dfo_data_tools.materialise.rates.recipes import (
    RecipeNotDeclaredError,
    deflation_basis,
    graph_role_for_spec_role,
    resolve_deflator_role,
)

type PriceBasis = Literal["current", "constant"]
type YearRun = tuple[int, int]
type ConversionTable = Literal["exchange_rates", "deflators"]
_NOMINAL = "Nominal"


@dataclass(frozen=True)
class ConvertedYears:
    """The years whose rows convert, by the table that has their terms. `deflators` needs only one
    entity's rows.
    """

    rates: frozenset[int]
    deflators: frozenset[int]

    @property
    def years(self) -> frozenset[int]:
        return self.rates & self.deflators


def _kept_deflator_years(held: frozenset[int], base_year: int | None) -> frozenset[int]:
    """All of `held`, or none when it lacks `base_year`, as `convert` leaves out every row of such
    an entity.
    """
    return held if base_year is None or base_year in held else frozenset()


_NOTHING = ConvertedYears(rates=frozenset(), deflators=frozenset())


@dataclass(frozen=True)
class ConversionAvailability:
    """Which years convert for rows in `natives` deflated through `deflator_entities`.

    `native_years` is None when no native currency is named, which then bounds no year. A year
    converts while any entity's deflator has it.
    """

    tables: RecipeTables
    native_years: frozenset[int] | None
    deflator_years: Mapping[str, frozenset[int]]

    @classmethod
    def of(
        cls,
        tables: RecipeTables,
        recipe: ConversionRecipe,
        *,
        natives: Collection[str],
        deflator_entities: Collection[str],
    ) -> Self:
        """An empty collection bounds nothing."""
        return cls(
            tables=tables,
            native_years=_every(tables.rate_years.get(code, frozenset()) for code in natives),
            deflator_years={
                entity: tables.deflator_years_of(entity, fallback=recipe.fallback_entity)
                for entity in deflator_entities
            },
        )

    def entity_years(self, entity: str, *, base_year: int | None) -> frozenset[int]:
        """The years whose rows of `entity` keep their deflator terms. None `base_year` leaves that
        term unread.
        """
        return _kept_deflator_years(self.deflator_years.get(entity, frozenset()), base_year)

    def converted_years(
        self,
        *,
        years: frozenset[int],
        targets: Collection[str],
        prices: PriceBasis,
        base_year: int | None,
    ) -> ConvertedYears:
        """The years of `years` whose rows convert into `targets` at `prices`.

        None `base_year` leaves the base-year terms unread. Empty `targets` bound nothing.
        """
        held = self._rates_held(targets)
        rates = years
        deflators = years
        for term in row_terms(prices):
            if term.table == "deflator":
                continue
            term_years = held[term.key]
            if term_years is None:
                continue
            if term.at_base_year:
                if base_year is not None and base_year not in term_years:
                    return _NOTHING
            else:
                rates = rates & term_years
        if prices == "constant" and self.deflator_years:
            kept = self._deflated
            if base_year is not None:
                kept = frozenset[int]().union(
                    *(self.entity_years(each, base_year=base_year) for each in self.deflator_years)
                )
            deflators = years & kept
        return ConvertedYears(rates=rates, deflators=deflators)

    def base_years(self, *, over: Collection[int] | None = None) -> frozenset[int]:
        """The base years a constant-price conversion accepts before a target's rate is read. With
        `over`, only entities with a deflator in those years count.
        """
        accepted = self.tables.years
        if self.deflator_years:
            accepted &= self._deflated if over is None else self._deflators_over(over)
        first, last = self.tables.base_year_min, self.tables.base_year_max
        return frozenset(year for year in accepted if first <= year <= last)

    def rated_base_years(
        self, base_years: frozenset[int], *, targets: Collection[str]
    ) -> tuple[int, ...]:
        """The `base_years` in which every target has a rate."""
        held = self._rates_held(targets)
        for term in row_terms("constant"):
            term_years = held.get(term.key)
            if term.at_base_year and term.table == "exchange_rate" and term_years is not None:
                base_years &= term_years
        return tuple(sorted(base_years))

    def constant_run(self, years: frozenset[int]) -> YearRun | None:
        converted = self.converted_years(years=years, targets=(), prices="constant", base_year=None)
        return longest_run(converted.years)

    def accepted_base_years(
        self, *, targets: Collection[str], years: Collection[int]
    ) -> tuple[int, ...]:
        """The base years at which a build converts rows of `years` into `targets`.

        A base year only entities without rows there have is left out, since a build refuses it.
        """
        return self.rated_base_years(self.base_years(over=years), targets=targets)

    def lacking_at(self, base_year: int, *, run: YearRun | None) -> ConversionTable:
        """Which table keeps `base_year` from converting rows of `run`."""
        actual = self.tables.base_year_min <= base_year <= self.tables.base_year_max
        deflated = not self.deflator_years or (
            run is not None and base_year in self._deflators_over(year_span(run))
        )
        return "exchange_rates" if actual and deflated else "deflators"

    @cached_property
    def _deflated(self) -> frozenset[int]:
        return frozenset[int]().union(*self.deflator_years.values())

    def _deflators_over(self, years: Collection[int]) -> frozenset[int]:
        shown = frozenset(years)
        return frozenset[int]().union(
            *(held for held in self.deflator_years.values() if held & shown)
        )

    def _rates_held(self, targets: Collection[str]) -> Mapping[TermKey, frozenset[int] | None]:
        return {
            "native": self.native_years,
            "target": _every(self.tables.rate_years.get(code, frozenset()) for code in targets),
        }


def nearest_base_years(accepted: Sequence[int], year: int) -> tuple[int, ...]:
    """The accepted base years either side of `year`, or `year` alone when accepted."""
    if year in accepted:
        return (year,)
    before = [held for held in accepted if held < year]
    after = [held for held in accepted if held > year]
    return (*([max(before)] if before else []), *([min(after)] if after else []))


def settled_base_year(accepted: Sequence[int], default: int) -> int | None:
    """The base year for a request naming none: `default` if accepted, else the nearest before, else
    after.
    """
    return next(iter(nearest_base_years(accepted, default)), None)


def _every(year_sets: Iterable[frozenset[int]]) -> frozenset[int] | None:
    sets = list(year_sets)
    return frozenset.intersection(*sets) if sets else None


UNDECIDED: Final = "undecided"


@dataclass(frozen=True)
class CountedConversion:
    """The rows a unit request's conversion keeps for each counted observation group.

    Rates leave no row out, since the shown period already drops years without one. A missing
    deflator or an entity with no single currency does. Rows with another unit facet can convert
    under rules outside this count.
    """

    tables: RecipeTables
    recipe: ConversionRecipe
    natives: frozenset[str]
    base_year: int | None
    deflator_role: str | None
    target_role: str | None
    named: Collection[str]

    def kept_years(self, entities: Mapping[str, str]) -> frozenset[int] | None:
        """Years kept for a group: empty when a bound target lacks a single currency, None when the
        deflator role is unbound.
        """
        target = entities.get(self.target_role) if self.target_role is not None else None
        if target is not None and target not in self.named:
            return frozenset()
        entity = entities.get(self.deflator_role) if self.deflator_role is not None else None
        if entity is None:
            return None
        return _kept_deflator_years(
            self.tables.deflator_years_of(entity, fallback=self.recipe.fallback_entity),
            self.base_year,
        )

    def converts(self, unit: str | None) -> bool:
        return nominal_currency(unit) in self.natives


type CountConversion = CountedConversion | Literal["undecided"] | None
"""The rows a conversion keeps, `UNDECIDED` when memory cannot say, or None when nothing converts.
"""


def pins_facets(facets: Mapping[str, IdentityFacetBinding] | None) -> bool:
    """Whether `facets` bind anything but a unit request, which a count does not apply."""
    return any(
        not isinstance(binding, IdentityFacetValueRequest) for binding in (facets or {}).values()
    )


def counted_conversion(
    plan: ReadPlan | None,
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    catalogue: ConversionCatalogue | None,
) -> CountConversion:
    """How the identity's unit request changes the answer's counts.

    None without a request or when served facets satisfy it natively. `UNDECIDED` where a count
    cannot follow the conversion.
    """
    binding = (facets or {}).get("unit")
    if plan is None or not isinstance(binding, IdentityFacetValueRequest):
        return None
    request: IdentityUnitRequest = binding.request
    keys = served_facet_keys(plan)
    natives = {nominal_currency(unit) for unit, _provenance in keys}
    natively = isinstance(request.currency, str) and natives == {request.currency}
    if not keys or (request.prices == "current" and natively):
        return None
    recipes = {catalogue.recipe(p) if p else None for _u, p in keys} if catalogue else {None}
    recipe = next(iter(recipes)) if len(recipes) == 1 else None
    if catalogue is None or recipe is None or None in natives:
        return UNDECIDED
    return recipe_conversion(
        request,
        recipe,
        roles=plan_roles(plan),
        natives=frozenset(code for code in natives if code is not None),
        catalogue=catalogue,
    )


def recipe_conversion(
    request: IdentityUnitRequest,
    recipe: ConversionRecipe,
    *,
    roles: tuple[str, ...],
    natives: frozenset[str],
    catalogue: ConversionCatalogue,
) -> CountedConversion | Literal["undecided"]:
    try:
        deflator_role = (
            resolve_deflator_role(recipe, declared_roles=roles)
            if request.prices == "constant"
            else None
        )
        target_role = (
            None
            if isinstance(request.currency, str)
            else graph_role_for_spec_role(spec_role=request.currency.role, declared_roles=roles)
        )
    except RecipeNotDeclaredError:
        return UNDECIDED
    return CountedConversion(
        tables=catalogue.tables[recipe.recipe_id],
        recipe=recipe,
        natives=natives,
        base_year=request.base_year,
        deflator_role=deflator_role,
        target_role=target_role,
        named=catalogue.national_currencies.keys(),
    )


def merged_conversion(conversions: Sequence[CountConversion]) -> CountConversion:
    """The one conversion counting answers merged into one."""
    first = conversions[0] if conversions else None
    if all(conversion == first for conversion in conversions):
        return first
    if not isinstance(first, CountedConversion) or not all(
        isinstance(c, CountedConversion) and replace(c, natives=first.natives) == first
        for c in conversions
    ):
        return UNDECIDED
    natives = frozenset[str]().union(
        *(c.natives for c in conversions if isinstance(c, CountedConversion))
    )
    return replace(first, natives=natives)


def counted_exact(
    exact: bool, conversion: CountConversion, *, units: Iterable[str | None] = ()
) -> bool:
    """Whether a count stays exact under `conversion`."""
    if conversion == UNDECIDED:
        return False
    if isinstance(conversion, CountedConversion):
        return exact and all(conversion.converts(unit) for unit in units)
    return exact


def with_unit_conversion(
    spec: Spec, *, members: Sequence[MemberFacts], plans: Sequence[ReadPlan]
) -> Spec:
    """A copy of `spec` with its offered conversions and price bases; neither without a loaded
    catalogue.
    """
    catalogue = current_conversion_catalogue()
    offer = unit_conversion(spec, members=members, plans=plans, catalogue=catalogue)
    if offer is not None:
        resolved = spec.resolved.model_copy(update={"unit_conversion": offer})
        spec = spec.model_copy(update={"resolved": resolved})
    return spec if catalogue is None else with_price_bases(spec)


def conversion_unavailable_warning(spec: Spec) -> Warning | None:
    """`unit_conversion_unavailable` for a currency or converted answer served without a loaded
    catalogue.
    """
    if not conversion_catalogue_unavailable() or not _states_currency(spec):
        return None
    return Warning(
        code=UNIT_CONVERSION_UNAVAILABLE,
        severity="degraded",
        message=(
            "currency conversion offers are unavailable because the conversion tables have "
            "not loaded; this answer may still convert, so try again shortly."
        ),
    ).losing("currency")


def unit_conversion(
    spec: Spec,
    *,
    members: Sequence[MemberFacts],
    plans: Sequence[ReadPlan],
    catalogue: ConversionCatalogue | None,
) -> UnitConversion | None:
    """The conversions `spec` offers, or None when nothing converts its served members.

    Args:
        plans: one read plan per answer a same-shape merge joins.
        catalogue: None offers nothing.
    """
    if catalogue is None or not members or not _states_currency(spec):
        return None
    five_tuples = [member.read_five_tuple() for member in members]
    if any(five.measurement_qualifier != _NOMINAL for five in five_tuples):
        return None
    recipe = _served_recipe(spec, catalogue)
    natives = _natives(spec, plans)
    if (
        recipe is None
        or natives is None
        or any(five.population_type not in recipe.flow_population_types for five in five_tuples)
    ):
        return None
    tables = catalogue.tables[recipe.recipe_id]
    stated = _stated_years(spec)
    served = tables.years if stated is None else stated
    # With no stated window the years a build reads are unknown, so none is said to lack a rate.
    read = frozenset() if stated is None else stated - _rowless_years(spec, plans)
    deflator_entities = _deflator_entities(recipe, members, plans)
    availability = ConversionAvailability.of(
        tables, recipe, natives=natives, deflator_entities=deflator_entities or ()
    )
    constant = availability.constant_run(served) if deflator_entities is not None else None
    deflated = availability.converted_years(
        years=read, targets=(), prices="constant", base_year=None
    )
    constant_shown = constant if stated is None else converting_window(read, read - deflated.years)
    # A target's rate is read in the base year alone, so the native rates decide the years lacking.
    constant_unrated = sorted(read - deflated.rates)
    base_years = availability.base_years()
    shown = constant_shown or constant
    shown_base_years = (
        availability.base_years(over=year_span(shown)) if shown is not None else frozenset[int]()
    )
    currencies = [
        currency
        for code in tables.currencies
        if (
            currency := _currency(
                code,
                availability,
                # Rows in `code` itself read no table at current prices.
                converts=natives != {code},
                served=served,
                read=read,
                states_years=stated is not None,
                constant=constant,
                constant_shown=constant_shown,
                constant_unrated=constant_unrated,
                base_years=base_years,
                shown_base_years=shown_base_years,
            )
        )
        is not None
    ]
    if not currencies:
        return None
    offered = {currency.code for currency in currencies}
    return UnitConversion(
        currencies=currencies,
        default_base_year=catalogue.default_base_year,
        role_currencies=_role_currencies(spec, catalogue, currencies=offered),
        deflation_basis=_deflated_by(recipe, members),
        default_year_lacks=availability.lacking_at(catalogue.default_base_year, run=constant),
    )


def longest_run(years: Iterable[int]) -> YearRun | None:
    """The longest run of consecutive years, the latest on a tie."""
    runs: list[YearRun] = []
    for year in sorted(set(years)):
        if runs and year == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], year)
        else:
            runs.append((year, year))
    if not runs:
        return None
    return max(reversed(runs), key=lambda run: run[1] - run[0])


def converting_window(rows: Collection[int], lacking: Collection[int]) -> YearRun | None:
    """The first and last of the most `rows` with no `lacking` year between them, the latest on a
    tie.

    A year without a row reads no rate, so it neither breaks nor bounds the window.
    """
    runs: list[list[int]] = [[]]
    for year in sorted(set(rows)):
        if year in lacking:
            runs.append([])
        else:
            runs[-1].append(year)
    best = max(reversed(runs), key=len)
    return (best[0], best[-1]) if best else None


@dataclass(frozen=True)
class ConversionPeriod:
    """The years a unit request shows when some served years do not convert, and the table that
    limits them.
    """

    served: YearRun
    years: YearRun
    limited_by: ConversionTable

    @property
    def window(self) -> TimeWindow:
        return TimeWindow(start_year=self.years[0], end_year=self.years[1])


def conversion_period(
    *, served: YearRun, rows: frozenset[int], converted: ConvertedYears
) -> ConversionPeriod | None:
    """The period a unit request shows, or None when every row converts or none does.

    Every year in it needs its rates, since another component of a composite can have a row where
    `rows` has none.
    """
    needed = frozenset(year_span(served))
    unrated = needed - converted.rates
    window = converting_window(rows | unrated, unrated | (rows - converted.deflators))
    if window is None or window == served:
        return None
    first, last = window
    covered = needed & converted.years
    while first - 1 in covered:
        first -= 1
    while last + 1 in covered:
        last += 1
    limited_by: ConversionTable = "deflators" if needed <= converted.rates else "exchange_rates"
    return ConversionPeriod(served=served, years=(first, last), limited_by=limited_by)


def served_prices(spec: Spec) -> PriceBasis | None:
    return bound_prices(spec.definition.identity.facets)


def bound_prices(facets: Mapping[str, IdentityFacetBinding] | None) -> PriceBasis | None:
    unit = (facets or {}).get("unit")
    return unit.request.prices if isinstance(unit, IdentityFacetValueRequest) else None


def _unit_requested(spec: Spec) -> bool:
    return served_prices(spec) is not None


def _states_currency(spec: Spec) -> bool:
    unit = spec.resolved.facets.get("unit")
    return _unit_requested(spec) or bool(unit and unit.currency)


def _natives(spec: Spec, plans: Sequence[ReadPlan]) -> frozenset[str] | None:
    """The native currency codes of the served rows, or None when unknown or not a currency, which
    offers nothing.
    """
    units = frozenset[str | None]().union(*(served_units(plan) for plan in plans))
    if units:
        codes = {nominal_currency(unit) for unit in units}
        return None if None in codes else frozenset(code for code in codes if code is not None)
    unit = spec.resolved.facets.get("unit")
    if _unit_requested(spec) or unit is None or unit.currency is None:
        return None
    return frozenset({unit.currency})


def year_span(run: YearRun) -> range:
    return range(run[0], run[1] + 1)


def _stated_years(spec: Spec) -> frozenset[int] | None:
    """None when the answer states no window, which then bounds no run."""
    download = spec.resolved.download
    window = download.window if download is not None else None
    if window is None or window.start_year is None or window.end_year is None:
        return None
    return frozenset(year_span((window.start_year, window.end_year)))


def _rowless_years(spec: Spec, plans: Sequence[ReadPlan]) -> frozenset[int]:
    """Years inside the read span with no row. None for a composite, whose components have rows
    these plans do not read.
    """
    if binds_composite(spec.definition.identity.model_dump(mode="json", include={"facets"})):
        return frozenset()
    read = frozenset[int]().union(*(read_years(plan) for plan in plans))
    rowless = frozenset(range(min(read), max(read) + 1)) - read if read else frozenset[int]()
    held = spec.resolved.years_with_data
    if held is not None and held.gap_years and not _unit_requested(spec):
        rowless |= frozenset(held.gap_years)
    return rowless


def _served_recipe(spec: Spec, catalogue: ConversionCatalogue) -> ConversionRecipe | None:
    return catalogue.served_recipe(served_datasets(spec))


def _deflator_roles(
    recipe: ConversionRecipe, members: Sequence[MemberFacts]
) -> frozenset[str] | None:
    """The deflator role of each member, None when any declares no single one."""
    try:
        return frozenset(
            resolve_deflator_role(recipe, declared_roles=member.read_declared_roles())
            for member in members
        )
    except RecipeNotDeclaredError:
        return None


def _deflated_by(recipe: ConversionRecipe, members: Sequence[MemberFacts]) -> DeflationBasis | None:
    return deflation_basis(recipe, role_sets=(member.read_declared_roles() for member in members))


def _deflator_entities(
    recipe: ConversionRecipe, members: Sequence[MemberFacts], plans: Sequence[ReadPlan]
) -> frozenset[str] | None:
    roles = _deflator_roles(recipe, members)
    if roles is None:
        return None
    return frozenset[str]().union(
        *(served_role_entities(plan, role) for plan in plans for role in roles)
    )


def _currency(
    code: str,
    availability: ConversionAvailability,
    *,
    converts: bool,
    served: frozenset[int],
    read: frozenset[int],
    states_years: bool,
    constant: YearRun | None,
    constant_shown: YearRun | None,
    constant_unrated: list[int],
    base_years: frozenset[int],
    shown_base_years: frozenset[int],
) -> ConversionCurrency | None:
    """`code`'s offer entry, or None when neither price basis converts a year.

    Where the answer states no years (`states_years`), the entry shows the runs the tables convert.
    """
    run: list[int] = []
    for year in reversed(availability.rated_base_years(base_years, targets=(code,))):
        if run and year != run[-1] - 1:
            break
        run.append(year)
    current = availability.converted_years(
        years=served, targets=(code,), prices="current", base_year=None
    )
    current_run = longest_run(current.years)
    constant = constant if run else None
    current_unrated: list[int] = []
    if converts:
        rated = availability.converted_years(
            years=read, targets=(code,), prices="current", base_year=None
        )
        current_unrated = sorted(read - rated.rates)
    if current_run is None and constant is None:
        return None
    return ConversionCurrency(
        code=code,
        noun=currency_noun(code, label=None),
        current_years=_window(current_run),
        constant_years=_window(constant),
        base_year_min=run[-1] if run else None,
        base_year_max=run[0] if run else None,
        base_years=list(availability.rated_base_years(shown_base_years, targets=(code,)))
        if constant is not None
        else [],
        current_shown=_window(
            converting_window(read, current_unrated) if states_years else current_run
        ),
        constant_shown=_window(constant_shown) if constant is not None else None,
        current_unrated=current_unrated,
        constant_unrated=constant_unrated,
    )


def _window(run: YearRun | None) -> TimeWindow | None:
    return TimeWindow(start_year=run[0], end_year=run[1]) if run is not None else None


def _role_currencies(
    spec: Spec, catalogue: ConversionCatalogue, *, currencies: set[str]
) -> dict[EntityRoleKey, str]:
    by_role: dict[EntityRoleKey, set[str]] = {}
    for entity in spec.resolved.entities:
        by_role.setdefault(entity.role, set()).add(entity.ref)
    offered: dict[EntityRoleKey, str] = {}
    for role, dcids in by_role.items():
        code = catalogue.national_currencies.get(next(iter(dcids))) if len(dcids) == 1 else None
        if code is not None and code in currencies:
            offered[role] = code
    return offered
