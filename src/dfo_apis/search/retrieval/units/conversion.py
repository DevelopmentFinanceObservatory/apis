"""The unit conversions an answer offers (`ResolvedSpec.unit_conversion`), and the years a
unit request converts (`conversion_period`).

An answer converts when its served members share one conversion recipe: every member is
in nominal prices with a population type the recipe converts, and every served
provenance identifies the recipe. The answer's unit is a currency, or a unit request already
converted it.

`ConversionAvailability` decides which years convert, for an answer and a target
(currencies, price basis, base year). A row converts only when the tables have every term
`dfo_data_tools.materialise.conversion.convert` reads for it (`dfo_data_tools.materialise.conversion.convert.row_terms`): the native
currency's rate in the row's year, and at current prices the target currency's rate in that
year, or at constant prices the deflator of the row's entity on the recipe's deflator role
in that year and in the base year, and the target's rate in the base year. The deflator
key follows the recipe's fallback rule (`RecipeTables.deflator_years_of`). A missing rate
refuses the conversion, so the rates bound the years of every row. A missing deflator
leaves out only the rows of its entity, so the deflators bound a year only when no
entity's deflator contains it, and an entity whose deflator lacks the base year loses its
rows and bounds no base year. The offers, the period a unit request shows
(`convertibility.unit_request_period`), the rows each count keeps (`CountedConversion`) and
the conversion itself read those terms, so an offer never names a year or base year the
conversion refuses, and a count states the rows the conversion writes.

The answer's native currencies are those of the facets its read plans serve
(`read_plan.served_units`), whatever unit request the answer includes: a request served
natively, such as current US dollars for a dollar-denominated group, leaves the rows in their native
currency, and a later conversion still divides by its rates. Its deflator entities are the
entities its plans serve on the recipe's deflator role (`read_plan.served_role_entities`),
read from the plan and the coverage index in memory. The same applies to an open role, such
as the providers of `"humanitarian aid from donors to Kenya"`. A provider whose deflator starts
late loses its earlier rows and shortens no other provider's run. The answer names it
(`convertibility.deflator_omissions`).

The offer lists each currency the recipe's exchange-rate table lists with the years each
price basis converts: the longest run of consecutive years, inside the years the answer
serves (`download.window`), whose rows convert (`longest_run`). A unit request whose tables
convert only part of the answer shows the run with the most rows that convert
(`conversion_period`). The offer also states the base years the tables accept for every served entity
and declare (`RecipeTables.base_year_min` to `base_year_max`), and the national currency of
each role bound to one entity, among the offered currencies.

Every fact comes from the request's `ConversionCatalogue`, loaded once at app startup, and
the answer's read plans, so the offer does not make any network read. With no catalogue loaded, an
answer offers nothing, and a currency answer includes `unit_conversion_unavailable`
(`conversion_unavailable_warning`) so that null does not read as "cannot convert".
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
"""The first and last years of a run of consecutive years."""
type ConversionTable = Literal["exchange_rates", "deflators"]
"""The conversion table that leaves a year out: the exchange rates or the deflators."""

_NOMINAL = "Nominal"


@dataclass(frozen=True)
class ConvertedYears:
    """The years of a set whose rows convert, split by the table that has their terms:
    `rates`, in which the exchange-rate table has every rate a row reads, and
    `deflators`, in which the deflator table has the deflators of at least one entity's
    rows."""

    rates: frozenset[int]
    deflators: frozenset[int]

    @property
    def years(self) -> frozenset[int]:
        """The years whose rows convert: those both tables cover."""
        return self.rates & self.deflators


def _kept_deflator_years(held: frozenset[int], base_year: int | None) -> frozenset[int]:
    """The years whose rows keep their deflator terms, given the years `held` the deflator
    table has for their key: all of them, or none when they lack `base_year`
    (`dfo_data_tools.materialise.conversion.convert` leaves out every row of such an entity). None leaves the
    base-year term unread. The offers (`ConversionAvailability.entity_years`) and the counts
    (`CountedConversion.kept_years`) both read this rule."""
    return held if base_year is None or base_year in held else frozenset()


_NOTHING = ConvertedYears(rates=frozenset(), deflators=frozenset())


@dataclass(frozen=True)
class ConversionAvailability:
    """Which years convert for rows in `natives` deflated through `deflator_entities` under
    one recipe's tables, read only from the tables in memory.

    `native_years` has the years the exchange-rate table has a rate for every native
    currency, None when it names no currency, which then bounds no year. `deflator_years`
    contains, for each deflator entity, the years with a value for its key
    (`RecipeTables.deflator_years_of`). A missing rate refuses every row of its year, so the
    rates bound the years for all rows. A missing deflator leaves out only its entity's rows
    (`dfo_data_tools.materialise.conversion.convert`), so a year converts while any entity's deflator contains it. Build
    one with `of`.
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
        """The availability of rows whose native currency is one of `natives` and whose
        entity on the recipe's deflator role is one of `deflator_entities`. A collection
        left empty bounds nothing: no native currency is known, or no deflator entity."""
        return cls(
            tables=tables,
            native_years=_every(tables.rate_years.get(code, frozenset()) for code in natives),
            deflator_years={
                entity: tables.deflator_years_of(entity, fallback=recipe.fallback_entity)
                for entity in deflator_entities
            },
        )

    def entity_years(self, entity: str, *, base_year: int | None) -> frozenset[int]:
        """The years whose rows of `entity`, on the deflator role, keep their deflator terms:
        those the deflator table has for its key, and none when it lacks `base_year`. None
        leaves the base-year term unread."""
        return _kept_deflator_years(self.deflator_years.get(entity, frozenset()), base_year)

    def converted_years(
        self,
        *,
        years: frozenset[int],
        targets: Collection[str],
        prices: PriceBasis,
        base_year: int | None,
    ) -> ConvertedYears:
        """The years of `years` whose rows convert into `targets` at `prices`: each year in
        which the tables have every rate term of `dfo_data_tools.materialise.conversion.convert.row_terms(prices)` for
        every native currency and target, and at constant prices the deflator terms of at
        least one deflator entity (`entity_years`). A target's rate the tables miss in
        `base_year` does not leave any year; None leaves the base-year terms unread, as an offer
        states its years before a base year is picked. Empty `targets` bound nothing, as for
        a role-shaped target with no mapped entity."""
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
        """The base years a constant-price conversion accepts before a target's rate is read:
        those within the years the deflator table holds actual values for, in which at least
        one deflator entity has a deflator. An entity whose deflator lacks the base year loses
        its rows, so it bounds no base year. With `over`, only the entities with a deflator in
        a year of `over` count. They are the same for every target, so an offer reads them
        once (`rated_base_years` adds a target's rates)."""
        accepted = self.tables.years
        if self.deflator_years:
            accepted &= self._deflated if over is None else self._deflators_over(over)
        first, last = self.tables.base_year_min, self.tables.base_year_max
        return frozenset(year for year in accepted if first <= year <= last)

    def rated_base_years(
        self, base_years: frozenset[int], *, targets: Collection[str]
    ) -> tuple[int, ...]:
        """The years of `base_years`, in order, in which the tables have every target's rate
        (the rate base-year term of
        `dfo_data_tools.materialise.conversion.convert.row_terms("constant")`)."""
        held = self._rates_held(targets)
        for term in row_terms("constant"):
            term_years = held.get(term.key)
            if term.at_base_year and term.table == "exchange_rate" and term_years is not None:
                base_years &= term_years
        return tuple(sorted(base_years))

    def constant_run(self, years: frozenset[int]) -> YearRun | None:
        """The run of `years` a constant-price conversion shows, before a base year is picked."""
        converted = self.converted_years(years=years, targets=(), prices="constant", base_year=None)
        return longest_run(converted.years)

    def accepted_base_years(
        self, *, targets: Collection[str], years: Collection[int]
    ) -> tuple[int, ...]:
        """The base years, in order, at which a build converts rows of `years`, each with a
        native rate, into `targets` at constant prices: those of `base_years` in which a
        deflator entity with a deflator in `years` has one and every target has a rate. A base
        year only other entities hold leaves no row, which a build refuses.

        The menus of `/v2`, the base year a question takes (`settled_base_year`) and the ones
        a refusal names all read this."""
        return self.rated_base_years(self.base_years(over=years), targets=targets)

    def lacking_at(self, base_year: int, *, run: YearRun | None) -> ConversionTable:
        """The table that keeps `base_year` from converting rows of the years `run`: the
        deflators where no entity with a row there has an actual value in it, else the
        exchange rates."""
        actual = self.tables.base_year_min <= base_year <= self.tables.base_year_max
        deflated = not self.deflator_years or (
            run is not None and base_year in self._deflators_over(year_span(run))
        )
        return "exchange_rates" if actual and deflated else "deflators"

    @cached_property
    def _deflated(self) -> frozenset[int]:
        """The years with a deflator of any deflator entity."""
        return frozenset[int]().union(*self.deflator_years.values())

    def _deflators_over(self, years: Collection[int]) -> frozenset[int]:
        """The years with a deflator of an entity that also has one in a year of `years`."""
        shown = frozenset(years)
        return frozenset[int]().union(
            *(held for held in self.deflator_years.values() if held & shown)
        )

    def _rates_held(self, targets: Collection[str]) -> Mapping[TermKey, frozenset[int] | None]:
        """The years the exchange-rate table contains every key of each rate term key, None for
        no key."""
        return {
            "native": self.native_years,
            "target": _every(self.tables.rate_years.get(code, frozenset()) for code in targets),
        }


def nearest_base_years(accepted: Sequence[int], year: int) -> tuple[int, ...]:
    """The base years of `accepted` nearest to `year`: the latest at or before it, then the
    first after it, each where there is one. `year` alone when `accepted` holds it."""
    if year in accepted:
        return (year,)
    before = [held for held in accepted if held < year]
    after = [held for held in accepted if held > year]
    return (*([max(before)] if before else []), *([min(after)] if after else []))


def settled_base_year(accepted: Sequence[int], default: int) -> int | None:
    """The base year a constant-price request that names none takes: `default` where
    `accepted` holds it, else the latest before it, else the first after it. None where no
    base year converts."""
    return next(iter(nearest_base_years(accepted, default)), None)


def _every(year_sets: Iterable[frozenset[int]]) -> frozenset[int] | None:
    """The years every set has, None for no set."""
    sets = list(year_sets)
    return frozenset.intersection(*sets) if sets else None


UNDECIDED: Final = "undecided"
"""A unit request whose effect on a count cannot be decided in memory (`counted_conversion`)."""


@dataclass(frozen=True)
class CountedConversion:
    """The rows a unit request's conversion retains for each observation group an answer counts.

    A rate the tables lack refuses the conversion, and the period a unit request shows
    (`conversion_period`) already leaves out the years without one, so rates do not leave any row
    out of a count. A deflator the tables lack leaves out its entity's rows
    (`dfo_data_tools.materialise.conversion.convert`): at constant prices a group retains the years its entity on
    `deflator_role` has a deflator in, and none when that entity's deflator lacks
    `base_year` (`ConversionAvailability.entity_years`). A conversion into each entity's
    currency (`target_role`) leaves out every row of an entity no single currency
    names. `natives` are the ISO codes of the currencies the counted rows convert from. Rows with another unit facet can convert under rules outside this count."""

    tables: RecipeTables
    recipe: ConversionRecipe
    natives: frozenset[str]
    base_year: int | None
    deflator_role: str | None
    target_role: str | None
    named: Collection[str]

    def kept_years(self, entities: Mapping[str, str]) -> frozenset[int] | None:
        """Years kept for an observation group, given its entities by graph role.
        Return an empty set when a bound target lacks a single currency, or None
        when the deflator role is unbound."""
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
        """Whether rows in a facet of `unit` convert under the rules this count read."""
        return nominal_currency(unit) in self.natives


type CountConversion = CountedConversion | Literal["undecided"] | None
"""How a unit request changes an answer's counts: the rows its conversion keeps, `UNDECIDED`
when that cannot be read in memory, or None for an answer no conversion changes."""


def pins_facets(facets: Mapping[str, IdentityFacetBinding] | None) -> bool:
    """Whether the identity's `facets` bind a facet value a count does not apply: any
    binding but a unit request, whose effect a count reads (`counted_conversion`)."""
    return any(
        not isinstance(binding, IdentityFacetValueRequest) for binding in (facets or {}).values()
    )


def counted_conversion(
    plan: ReadPlan | None,
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    catalogue: ConversionCatalogue | None,
) -> CountConversion:
    """How the unit request among the identity's `facets` changes the counts of the answer
    `plan` serves, read from `catalogue` and the plan in memory.

    None without a unit request, or for one every served facet satisfies natively (a
    current-price request in their currency). `UNDECIDED` when no catalogue is loaded,
    the served facets name a unit that is no currency or more or fewer than one recipe, or
    the plan's roles place no single deflator role or no role the target names. Each of
    those conversions refuses or reads tables per member, so a count cannot follow it."""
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
    """The rows `request` keeps of rows with graph roles `roles` that `recipe` converts from
    `natives`. `UNDECIDED` when `roles` place no single deflator role or no role the target
    names."""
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
    """The conversion of answers merged into one, whose counts read each answer's: the one
    they share, that one reading every answer's native currencies when only those differ,
    or `UNDECIDED` when they differ otherwise."""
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
    """Whether a count is exact under `conversion`: `exact`, the count's exactness over
    the rows the conversion keeps, unless the conversion is `UNDECIDED` or converts rows in
    a facet of one of `units` under rules it did not read (`CountedConversion.converts`).
    `download.rows`, a slot option's and a measure alternative's `served_rows` all state
    their exactness here."""
    if conversion == UNDECIDED:
        return False
    if isinstance(conversion, CountedConversion):
        return exact and all(conversion.converts(unit) for unit in units)
    return exact


def with_unit_conversion(
    spec: Spec, *, members: Sequence[MemberFacts], plans: Sequence[ReadPlan]
) -> Spec:
    """A copy of `spec` stating the conversions it offers under the request's catalogue
    (`current_conversion_catalogue`), and the price bases its part serves with them
    (`price_bases.with_price_bases`). With no catalogue bound it states neither."""
    catalogue = current_conversion_catalogue()
    offer = unit_conversion(spec, members=members, plans=plans, catalogue=catalogue)
    if offer is not None:
        resolved = spec.resolved.model_copy(update={"unit_conversion": offer})
        spec = spec.model_copy(update={"resolved": resolved})
    # A loaded catalogue identifies what the conversion serves, so the bases are stated only
    # where one is bound.
    return spec if catalogue is None else with_price_bases(spec)


def conversion_unavailable_warning(spec: Spec) -> Warning | None:
    """`unit_conversion_unavailable` for an answer in a currency, or converted by a unit
    request, served while the request's scope binds no loaded catalogue
    (`conversion_catalogue_unavailable`). None otherwise."""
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
        spec: the built answer; its unit facet, unit request, provenances, entities, and
            download window are read.
        members: the served members' facts, whose five-tuples have their population type
            and `measurementQualifier`, and whose declared roles place the recipe's
            deflator role (`resolve_deflator_role`).
        plans: the read plans whose rows the answer states, one per answer a same-shape
            merge joins. Their served facets give the native currencies
            (`read_plan.served_units`) and their served entities the deflator entities
            (`read_plan.served_role_entities`).
        catalogue: the loaded conversion catalogue. None offers nothing.

    The offer also states whose prices its constant-price conversion deflates by, from the
    recipe and the roles the members declare (`_deflated_by`).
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
    # A target's rate is read in the base year alone, so the native currencies' rates decide
    # the years constant prices lack.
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
    """The longest run of consecutive years in `years`, the latest of equally long runs, or
    None when `years` is empty."""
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
    """The window a dataset with a row in each year of `rows` converts over when it cannot in
    those `lacking`: the first and last years of the most `rows` with none `lacking` between
    them, the latest of equally many, or None when every one is `lacking`. A year without a
    row reads no rate, so it neither breaks the window nor starts or ends it.

    A menu's edit, a refusal and the period a unit request shows all read this window
    (`_currency`, `rate_years.request_rate_gap`, `conversion_period`)."""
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
    """The years a unit request shows of an answer whose conversion tables leave some of
    its served years out: `years`, the run of years inside `served` that converts the most
    years with a row, and `limited_by`, the table that leaves the other years out (the exchange
    rates whenever they do)."""

    served: YearRun
    years: YearRun
    limited_by: ConversionTable

    @property
    def window(self) -> TimeWindow:
        """`years` as the window the answer reads."""
        return TimeWindow(start_year=self.years[0], end_year=self.years[1])


def conversion_period(
    *, served: YearRun, rows: frozenset[int], converted: ConvertedYears
) -> ConversionPeriod | None:
    """The period a unit request shows of an answer serving `served` with a row in each year
    of `rows`, given the years whose rows convert (`ConversionAvailability.converted_years`):
    the window of the most `rows` that convert (`converting_window`), with the years beside
    it both tables cover. A missing deflator only leaves rows out, so a year without a row
    needs none. Every year needs its rates, since another component of a composite can have a
    row where `rows` has none. None when every row converts, or none does, which the
    conversion then refuses."""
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
    """The price basis of the unit request the answer's identity binds its unit through,
    served natively or converted. None when no unit request binds it."""
    return bound_prices(spec.definition.identity.facets)


def bound_prices(facets: Mapping[str, IdentityFacetBinding] | None) -> PriceBasis | None:
    """The price basis of the unit request identity `facets` bind the unit through, None
    when no unit request binds it."""
    unit = (facets or {}).get("unit")
    return unit.request.prices if isinstance(unit, IdentityFacetValueRequest) else None


def _unit_requested(spec: Spec) -> bool:
    """Whether the answer's identity binds its unit through a unit request, served natively
    or converted."""
    return served_prices(spec) is not None


def _states_currency(spec: Spec) -> bool:
    """Whether the answer's unit is a currency or a unit request bound it."""
    unit = spec.resolved.facets.get("unit")
    return _unit_requested(spec) or bool(unit and unit.currency)


def _natives(spec: Spec, plans: Sequence[ReadPlan]) -> frozenset[str] | None:
    """The ISO codes of the native currencies of the rows the answer serves: those of the
    facets its plans serve (`served_units`), whether or not a unit request converted them.
    With no served facet, the answer's unit currency, unless a unit request bound it,
    which leaves the native currency unknown. None when a served unit or the answer's unit
    is no currency, or the native currency is unknown; such an answer offers nothing."""
    units = frozenset[str | None]().union(*(served_units(plan) for plan in plans))
    if units:
        codes = {nominal_currency(unit) for unit in units}
        return None if None in codes else frozenset(code for code in codes if code is not None)
    unit = spec.resolved.facets.get("unit")
    if _unit_requested(spec) or unit is None or unit.currency is None:
        return None
    return frozenset({unit.currency})


def year_span(run: YearRun) -> range:
    """Every year of `run`."""
    return range(run[0], run[1] + 1)


def _stated_years(spec: Spec) -> frozenset[int] | None:
    """Every year from the first to the last the answer's download serves. None when the
    answer states no window (it has no read plan, or its rows are unknown), which then
    bounds no run."""
    download = spec.resolved.download
    window = download.window if download is not None else None
    if window is None or window.start_year is None or window.end_year is None:
        return None
    return frozenset(year_span((window.start_year, window.end_year)))


def _rowless_years(spec: Spec, plans: Sequence[ReadPlan]) -> frozenset[int]:
    """The years between the first and the last that `plans` read in which no series they serve
    has a row (`read_years`), so a build of `spec` converts none there. With no unit request,
    those its series are known to lack too (`YearsWithData.gap_years`), which a request states
    less the rows its own conversion leaves out. None for a composite, whose components have
    rows the plans of its table do not read."""
    if binds_composite(spec.definition.identity.model_dump(mode="json", include={"facets"})):
        return frozenset()
    read = frozenset[int]().union(*(read_years(plan) for plan in plans))
    rowless = frozenset(range(min(read), max(read) + 1)) - read if read else frozenset[int]()
    held = spec.resolved.years_with_data
    if held is not None and held.gap_years and not _unit_requested(spec):
        rowless |= frozenset(held.gap_years)
    return rowless


def _served_recipe(spec: Spec, catalogue: ConversionCatalogue) -> ConversionRecipe | None:
    """The one recipe the provenances `spec` is served from (`departures.served_datasets`)
    name in `catalogue`, None when they name none or several."""
    return catalogue.served_recipe(served_datasets(spec))


def _deflator_roles(
    recipe: ConversionRecipe, members: Sequence[MemberFacts]
) -> frozenset[str] | None:
    """The recipe's deflator role each member declares (`resolve_deflator_role`), None when
    a member declares no single one, so a constant-price conversion refuses it
    (`role_undeclared`)."""
    try:
        return frozenset(
            resolve_deflator_role(recipe, declared_roles=member.read_declared_roles())
            for member in members
        )
    except RecipeNotDeclaredError:
        return None


def _deflated_by(recipe: ConversionRecipe, members: Sequence[MemberFacts]) -> DeflationBasis | None:
    """Whose prices `recipe` deflates `members` by at constant prices, from the roles each
    declares (`dfo_data_tools.materialise.rates.recipes.deflation_basis`)."""
    return deflation_basis(recipe, role_sets=(member.read_declared_roles() for member in members))


def _deflator_entities(
    recipe: ConversionRecipe, members: Sequence[MemberFacts], plans: Sequence[ReadPlan]
) -> frozenset[str] | None:
    """The entities the answer's plans serve on the recipe's deflator role, placed through
    each member's declared roles (`_deflator_roles`), bound or open alike. None when a
    member declares no single deflator role."""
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
    """`code`'s entry: the years a current-price request converts, and its base years, the
    run of consecutive years ending at the latest one of `base_years` with a rate for `code`,
    with `constant` as its constant-price years when it has any. `constant_shown` is the
    window a build at constant prices reads (`converting_window`), and `shown_base_years` the
    base years that convert rows of it. Both sets come from `ConversionAvailability.base_years`.
    `read` is every year a build of the dataset reads, and the entry names those a rate is
    missing in at each price basis, `constant_unrated` at constant prices. Where the answer
    does not say its years (`states_years`), the entry shows the runs the tables convert.
    Current prices read none unless the dataset `converts`, which it does where a row is in
    another currency than `code`. None when neither price basis converts a year."""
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
    """The ISO code of each role's one bound entity's national currency, for a role bound
    to exactly one entity whose currency is among ``currencies``."""
    by_role: dict[EntityRoleKey, set[str]] = {}
    for entity in spec.resolved.entities:
        by_role.setdefault(entity.role, set()).add(entity.ref)
    offered: dict[EntityRoleKey, str] = {}
    for role, dcids in by_role.items():
        code = catalogue.national_currencies.get(next(iter(dcids))) if len(dcids) == 1 else None
        if code is not None and code in currencies:
            offered[role] = code
    return offered
