"""The price basis of a stored version's native currency units, read from the facts stored with
the version, so every reader that names its units gives them the words its build gave."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.identities.adapter import shape_measurement_qualifier
from dfo_apis.datasets.render.bundle import native_price_basis
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.datasets.versions.manifests.manifest import source_refs_of
from dfo_apis.datasets.wire.warnings import (
    UNIT_CONVERSION_UNAVAILABLE,
    UNIT_CONVERSION_UNAVAILABLE_SEVERITY,
)
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    RateCurrency,
    SeriesAmount,
    SeriesPrices,
    declared_amount,
    in_current_dollars,
    rate_currency,
)
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power, is_unnamed_currency
from dfo_data_tools.materialise.output.projection import PriceBasis
from dfo_data_tools.materialise.rates.recipes import RecipeNotDeclaredError
from dfo_data_tools.materialise.run.request import MaterialisationRequest

QUOTIENT_PRICES = "quotient_prices"
"""The member of a derived version's facts with the prices of the native units its quotients
divide, which no route serves. Its rows state the two units and not their prices."""


def version_price_basis(
    version: Version | None, code_index: CodeIndex | None
) -> Callable[[object], PriceBasis | None]:
    """The price basis a build of `version` gives its native units (`native_price_basis`), read
    from the manifest facts stored with it. A derived version's build gives none, and neither
    does a row with no manifest or rows of no version (`None`)."""
    if version is None or version.inputs or version.manifest is None:
        return lambda _stat_var: None
    definition = cast("Mapping[str, object]", version.manifest.get("definition") or {})
    trace = cast("Mapping[str, object]", version.manifest.get("trace") or {})
    return native_price_basis(
        code_index,
        resolved_stat_var_refs=refs_from_resolved_stat_vars(
            cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
        ),
        shape_qualifier=shape_measurement_qualifier(
            cast("Mapping[str, object]", definition.get("identity") or {})
        ),
    )


@dataclass(frozen=True, slots=True)
class NativePrices:
    """What is known of the native units of money under a frame: the `prices` they are at, `None` for
    prices that are not known, the `series` they are of, what is declared for each of those
    (`amounts`), the series of its measure in current US dollars (`in_dollars`, `None` where none is
    served), the one place each holds (`places`, `None` for several), and whether one of them has no
    unit at all (`unnamed`) or is an amount served in per cent (`in_percent`). `unsaid` are the series of which nothing says
    that they are money or not. `rates` are the native units of no money, each with the currency
    that the exchange rate in it converts into, `None` for any other series."""

    prices: frozenset[PriceBasis | None] = frozenset()
    series: frozenset[Hashable] = frozenset()
    amounts: frozenset[SeriesAmount | None] = frozenset()
    in_dollars: frozenset[str | None] = frozenset()
    places: frozenset[str | None] = frozenset()
    unnamed: bool = False
    in_percent: bool = False
    unsaid: frozenset[Hashable] = frozenset()
    rates: frozenset[tuple[str | None, RateCurrency | None]] = frozenset()

    def __or__(self, other: NativePrices) -> NativePrices:
        return NativePrices(
            prices=self.prices | other.prices,
            series=self.series | other.series,
            amounts=self.amounts | other.amounts,
            in_dollars=self.in_dollars | other.in_dollars,
            places=self.places | other.places,
            unnamed=self.unnamed or other.unnamed,
            in_percent=self.in_percent or other.in_percent,
            unsaid=self.unsaid | other.unsaid,
            rates=self.rates | other.rates,
        )

    @property
    def one(self) -> PriceBasis | None:
        """The prices of every native unit, `None` where they are several or not known."""
        return next(iter(self.prices)) if len(self.prices) == 1 else None

    def rate_in(self, unit: str | None) -> RateCurrency | None:
        """The currency that the exchange rate in the native `unit` converts into, `None` where a
        series in that unit is no such rate."""
        found = {currency for each, currency in self.rates if each == unit}
        return next(iter(found)) if len(found) == 1 else None

    @property
    def amount(self) -> SeriesAmount | None:
        """What is declared for every series, `None` where they differ in it or one has nothing."""
        return next(iter(self.amounts)) if len(self.amounts) == 1 else None

    @property
    def dollars(self) -> str | None:
        """The one series in current US dollars of every series' measure."""
        return next(iter(self.in_dollars)) if len(self.in_dollars) == 1 else None

    @property
    def place(self) -> str | None:
        """The one place of every series, `None` where they are of several."""
        return next(iter(self.places)) if len(self.places) == 1 else None

    @property
    def shared(self) -> Hashable | None:
        """What two amounts of one currency have in common where a part of their unit is not known:
        the collection of every series, else the series itself. `None` where they are of several,
        or at several prices."""
        if len(self.prices) > 1:
            return None
        if self.amount is not None and self.amount.collection is not None:
            return self.amount
        series = self.series or self.unsaid
        return next(iter(series)) if len(series) == 1 else None


def native_prices(version: Version, code_index: CodeIndex | None) -> NativePrices:
    """What the facts stored with a base `version` say of its native units of money. A version with
    no manifest has prices that are not known. A series is the name it is declared by, whose
    variables are the breakdowns of one indicator, or else its statistical variables, from their
    sources. Two datasets of one series are at the same prices, whichever they are."""
    if version.manifest is None:
        return NativePrices(prices=frozenset({None}), series=frozenset({version.dataset_id}))
    definition = cast("Mapping[str, object]", version.manifest.get("definition") or {})
    trace = cast("Mapping[str, object]", version.manifest.get("trace") or {})
    refs = refs_from_resolved_stat_vars(
        cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
    )
    sources = frozenset(source_refs_of(trace))
    units = {
        cast("str | None", entry["ref"])
        for entry in cast("list[Mapping[str, object]]", trace.get("facets") or [])
        if entry["axis"] == "unit"
    }
    named = {unit for unit in units if unit is not None}
    identity = cast("Mapping[str, object]", definition.get("identity") or {})
    shape = cast("Mapping[str, object]", identity.get("shape") or {})
    named_by = {ref: _names([ref] if ref else [], shape) for ref in refs or [""]}
    series: Hashable = version.dataset_id
    # The unit of one amount of aid per person is per cent in the graph.
    in_percent = named == {"Percent"} and all(map(_series, named_by.values()))
    into = {
        next((to for name in names if (to := rate_currency(name))), None)
        for names in named_by.values()
    }
    rates = frozenset(
        (None if unit is None else bare_dcid(unit), to) for unit in units for to in into
    )
    places = frozenset({_one_place(identity)})
    if units and units == named and not in_percent and not any(map(_is_money, named)):
        return NativePrices(rates=rates, places=places if into != {None} else frozenset())
    if refs:
        series = (frozenset(_series(names) or ref for ref, names in named_by.items()), sources)
    stated = series_prices(refs, shape=shape, code_index=code_index)
    amounts = {declared_amount(names) for names in named_by.values()}
    if units == {None} and stated == {None}:
        return NativePrices(
            unsaid=frozenset({series}),
            rates=rates,
            places=places if into != {None} else frozenset(),
        )
    return NativePrices(
        prices=frozenset(None if each == "not_known" else each for each in stated),
        series=frozenset({series}),
        amounts=frozenset(amounts),
        in_dollars=frozenset(
            in_current_dollars(_series(names) or "") for names in named_by.values()
        ),
        places=places,
        unnamed=None in units and any(amounts),
        in_percent=in_percent,
    )


def series_prices(
    refs: Sequence[str], *, shape: Mapping[str, object], code_index: CodeIndex | None
) -> set[SeriesPrices | None]:
    """The prices of the statistical variables `refs` of a definition with `shape`: those that each
    variable states, else those the shape states, else those declared for the series
    (`declared_amount`). `None` for a variable of which none of them says anything."""
    of_shape = PRICES_BY_QUALIFIER.get(_member(shape, "measurement_qualifier"))
    found: set[SeriesPrices | None] = set()
    for ref in refs or [""]:
        row = None if code_index is None else code_index.statvar_by_dcid(bare_dcid(ref))
        qualifier = "" if row is None else row.measurement_qualifier or ""
        prices: SeriesPrices | None = PRICES_BY_QUALIFIER.get(qualifier, of_shape)
        if prices is None and (declared := declared_amount(_names([ref] if ref else [], shape))):
            prices = declared.prices
        found.add(prices)
    return found


@dataclass(frozen=True, slots=True)
class _OtherAmounts:
    """A `series` asked for in a unit that no definition converts it to: what its figures `are`, and
    the series of its measure in current US dollars, `None` where none is served."""

    series: str
    are: str
    in_dollars: str | None


def _other_amounts(requests: Iterable[MaterialisationRequest]) -> _OtherAmounts | None:
    """The first of `requests` that asks for a unit of a series declared in purchasing-power dollars
    or at constant prices. No recipe converts either, and the graph serves some of them in the unit
    of current US dollars, so the request only renames their figures."""
    for request in requests:
        series = bare_dcid(request.stat_var)
        binding = request.facet_bindings.get("unit")
        declared = declared_amount([series])
        if binding is None or binding.request is None or declared is None:
            continue
        if declared.currency != "international" and declared.prices != "constant":
            continue
        kind = "purchasing-power dollars" if declared.currency == "international" else "amounts"
        prices = "constant" if declared.prices == "constant" else "current"
        return _OtherAmounts(series, f"{kind} at {prices} prices", in_current_dollars(series))
    return None


def refuse_other_amounts(requests: Iterable[MaterialisationRequest]) -> None:
    """Refuse a unit that would only rename the figures of a series (`_other_amounts`).

    Raises:
        RecipeNotDeclaredError: `nominal_undeclared`, for the first such series.
    """
    if (found := _other_amounts(requests)) is None:
        return
    other = f", or read {found.in_dollars} for current US dollars" if found.in_dollars else ""
    raise RecipeNotDeclaredError(
        f"{found.series} is in {found.are}, which no definition converts. Leave out the unit{other}.",
        cause="nominal_undeclared",
    )


def other_amounts_caution(
    requests: Iterable[MaterialisationRequest],
) -> dict[str, object] | None:
    """The warning of a version whose definition `refuse_other_amounts` refuses to a new dataset."""
    if (found := _other_amounts(requests)) is None:
        return None
    other = f" For current US dollars, read {found.in_dollars}." if found.in_dollars else ""
    return {
        "code": UNIT_CONVERSION_UNAVAILABLE,
        "severity": UNIT_CONVERSION_UNAVAILABLE_SEVERITY,
        "detail": f"The figures are in {found.are}, not in the unit they are labelled with, and "
        f"nothing converts them to it.{other}",
    }


def _is_money(unit: str) -> bool:
    return unit_currency(unit) is not None or is_purchasing_power(unit) or is_unnamed_currency(unit)


def _names(refs: Sequence[str], shape: Mapping[str, object]) -> list[str]:
    """The names a series can be declared by (`declared_amount`)."""
    five_tuple = [_member(shape, name) for name in FIVE_TUPLE_FIELDS]
    population, measure, *_ = five_tuple
    return [*map(bare_dcid, refs), population, measure, "|".join(five_tuple)]


def _series(names: Sequence[str]) -> str | None:
    """The indicator that a series is declared as, by its variable, its population type or its
    measure. `None` for one that is declared by a five-tuple, which holds unlike series."""
    return next((name for name in names if "|" not in name and declared_amount([name])), None)


def _one_place(identity: Mapping[str, object]) -> str | None:
    """The one place that the definition with `identity` holds, `None` for several or for all."""
    bound = cast("Mapping[str, object]", identity.get("entities") or identity.get("roles") or {})
    places = cast("Sequence[str]", bound.get("observationAbout") or bound.get("place") or ())
    return bare_dcid(places[0]) if len(places) == 1 else None


def _member(shape: Mapping[str, object], name: str) -> str:
    """A member of the five-tuple of `shape` as a definition or a manifest states it."""
    value = shape.get(name) or (shape.get("measure") if name == "measured_property" else None)
    if isinstance(value, Mapping):
        value = value.get("ref")
    return value if isinstance(value, str) else ""


def quotient_prices(version: Version | None) -> PriceBasis | None:
    """The prices that the native sides of a quotient in `version` are at, as its build recorded
    them (`QUOTIENT_PRICES`)."""
    found = None if version is None else version.facts.get(QUOTIENT_PRICES)
    return cast("PriceBasis", found) if found in ("current", "constant") else None


__all__ = [
    "QUOTIENT_PRICES",
    "NativePrices",
    "native_prices",
    "other_amounts_caution",
    "quotient_prices",
    "refuse_other_amounts",
    "series_prices",
    "version_price_basis",
]
