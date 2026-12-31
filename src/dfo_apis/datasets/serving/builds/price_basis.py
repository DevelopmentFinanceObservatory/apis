"""What is known of the native currency units of a version's rows beyond their cells.

The build of a base version works it out from the definition and the trace (`native_prices`), and
that of a calculation from what its inputs state (`frame_facts`). Both store it
(`stored_amounts`), so a calculation over the version, a card that states its units and the label
of a unit that the build stored no words for read it from the version's own row (`version_prices`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast

from dfo_frame_grammar import unit_cell_from_json

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.identities.adapter import shape_measurement_qualifier
from dfo_apis.datasets.render.bundle import native_price_basis
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.builds.native_units import PERSON, NativeBasis, stated_unit
from dfo_apis.datasets.serving.reads.other_amounts import (
    declared_names,
    shape_member,
)
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.datasets.versions.manifests.description_facts import measurement_denominator
from dfo_apis.stores.database.stored_facts import (
    AmountsFacts,
    DeclaredFacts,
    DivisorFacts,
    RateFacts,
    SeriesFacts,
    StatedFacts,
    build_facts,
)
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    RateCurrency,
    SeriesAmount,
    SeriesPrices,
    base_year_not_checked,
    declared_amount,
    in_constant_dollars,
    in_current_dollars,
    no_one_base_year,
    rate_currency,
)
from dfo_data_tools.indexes.unit_words.unit_class import (
    denominator_noun,
    is_per_head_denominator,
    is_purchasing_power,
    is_unnamed_currency,
)
from dfo_data_tools.materialise.facets.other_amounts import declared_series
from dfo_data_tools.materialise.output.projection import PriceBasis

_DATASET = "spec_"
UNDIVIDED: frozenset[tuple[str | None, str | None]] = frozenset({(None, None)})
"""The `NativePrices.per` of a frame of undivided amounts."""


@dataclass(frozen=True, slots=True)
class NativePrices:
    """What is known of the native units of money under a frame.

    `prices` are those the units are at, `None` for prices that are not known. `series` are the
    series they are of, and `amounts` what is declared for each of those. `in_dollars` has the
    series of its measure in current US dollars, `None` where none is served, and
    `in_constant_dollars` the one in constant dollars. `places` has the one place of each series,
    `None` for several. `unnamed` says that one of the series has no unit at all, and `in_percent`
    that one is an amount served in per cent. A series is its name (`_series_name`) and its sources,
    or its dataset where no variable is known. `unsaid` are the series of which nothing says that
    they are money or not. `rates` are the native units of no money, each with the currency that the
    exchange rate in it converts into, `None` for any other series. `by_variable` has what is
    declared for the series of each statistical variable. It also has this for each dataset of one
    series, under which the dataset's sums are written. `unsure_at` are the places at which it
    cannot be checked whether one of the series has the base year of others of its collection
    (`base_year_not_checked`). `not_amounts` is what the steps under the frame give that is no
    amount of what their inputs are amounts of, each by the word that
    `analysis.builds.stored_kinds.not_amounts` has for it. Where there is one, a value with no unit
    is not known to be money. `per` has the word for what the values of each variable are divided by
    (`NativeBasis.per`), `None` for an amount, and under `None` that of the variables of a base
    version that it does not list. `stated` has the prices that the variables of a base version state:
    first the prices they share, then each variable that states others, with its own. It names the
    units of that version's rows alone, so a union does not keep it."""

    prices: frozenset[PriceBasis | None] = frozenset()
    series: frozenset[Hashable] = frozenset()
    amounts: frozenset[SeriesAmount | None] = frozenset()
    in_dollars: frozenset[str | None] = frozenset()
    in_constant_dollars: frozenset[str | None] = frozenset()
    places: frozenset[str | None] = frozenset()
    unnamed: bool = False
    in_percent: bool = False
    unsaid: frozenset[Hashable] = frozenset()
    rates: frozenset[tuple[str | None, RateCurrency | None]] = frozenset()
    by_variable: frozenset[tuple[str, SeriesAmount]] = frozenset()
    unsure_at: frozenset[str] = frozenset()
    not_amounts: frozenset[str] = frozenset()
    per: frozenset[tuple[str | None, str | None]] = UNDIVIDED
    stated: tuple[PriceBasis | None, frozenset[tuple[str, PriceBasis | None]]] | None = None

    def __or__(self, other: NativePrices) -> NativePrices:
        return NativePrices(
            prices=self.prices | other.prices,
            series=self.series | other.series,
            amounts=self.amounts | other.amounts,
            in_dollars=self.in_dollars | other.in_dollars,
            in_constant_dollars=self.in_constant_dollars | other.in_constant_dollars,
            places=self.places | other.places,
            unnamed=self.unnamed or other.unnamed,
            in_percent=self.in_percent or other.in_percent,
            unsaid=self.unsaid | other.unsaid,
            rates=self.rates | other.rates,
            by_variable=self.by_variable | other.by_variable,
            unsure_at=self.unsure_at | other.unsure_at,
            not_amounts=self.not_amounts | other.not_amounts,
            per=self.per | other.per,
        )

    @property
    def one(self) -> PriceBasis | None:
        """The prices of every native unit, `None` where they are several or not known."""
        return next(iter(self.prices)) if len(self.prices) == 1 else None

    @property
    def of_currency(self) -> PriceBasis | None:
        """The prices of an amount whose native unit names a currency, `None` where they are
        several or not known. Also `None` where a series is declared in purchasing-power dollars,
        since some of those are served in the unit of US dollars."""
        if any(each is not None and each.currency == "international" for each in self.amounts):
            return None
        return self.one

    @property
    def base_year(self) -> int | None:
        """The base year of the constant prices of every series, `None` where they are several, not
        known, or of each place."""
        return self.amount.base_year if self.one == "constant" and self.amount else None

    @property
    def basis(self) -> NativeBasis | None:
        """What the native units of the rows are at, `None` where neither their prices nor their
        currency is known. A cell with no unit is money where every series is declared in one
        currency, US dollars or purchasing-power ones."""
        declared = {None if each is None else each.currency for each in self.amounts}
        currency = next(iter(declared)) if len(declared) == 1 else None
        prices = self.one if currency == "international" else self.of_currency
        if prices is None and currency != "international":
            return None
        every_one = not (self.unsaid or self.rates or self.in_percent or self.not_amounts)
        return NativeBasis(
            prices,
            base_year=self.base_year,
            currency=currency,
            unnamed=self.unnamed and every_one and currency in ("USD", "international"),
        )

    def basis_of(self, stat_var: object) -> NativeBasis | None:
        """What the native units of a row of `stat_var` are at. Where the series differ, what is
        declared for the row's own, else `basis`."""
        if len(self.amounts) < 2 or not isinstance(stat_var, str):
            return self.basis
        ref = bare_dcid(stat_var)
        # A sum of one measure of a dataset is under `spec_....<variable>`.
        dataset, _, variable = ref.partition(".")
        if dataset.startswith(_DATASET) and variable:
            ref = variable
        own = {amount for each, amount in self.by_variable if each == ref}
        if len(own) != 1:
            return self.basis
        [amount] = own
        return NativeBasis(
            None if amount.prices == "not_known" else amount.prices,
            base_year=amount.base_year,
            currency=amount.currency,
            unnamed=self.unnamed
            and not self.not_amounts
            and amount.currency in ("USD", "international"),
        )

    def named_basis(self) -> Callable[[object], NativeBasis | None]:
        """What the native units of a row are named at, by its `stat_var`: `basis_of`, or the prices
        that the variable itself states where they are others (`stated`), with what its values are
        divided by (`divisor_of`)."""
        basis_of = self._stated_basis()
        if all(word is None for _, word in self.per):
            return basis_of

        def divided(stat_var: object) -> NativeBasis | None:
            basis = basis_of(stat_var)
            word = self.divisor_of(stat_var)
            return basis if word is None else replace(basis or NativeBasis(None), per=word)

        return divided

    def divisor_of(self, stat_var: object) -> str | None:
        """What the values of `stat_var` are divided by (`per`), those of the variables without a
        name of their own for one that `per` does not list. `None` for an amount, and where it is
        not known."""
        ref = bare_dcid(stat_var) if isinstance(stat_var, str) else None
        found = {word for each, word in self.per if each == ref}
        found = found or {word for each, word in self.per if each is None}
        return next(iter(found)) if len(found) == 1 else None

    def _stated_basis(self) -> Callable[[object], NativeBasis | None]:
        if self.stated is None:
            return self.basis_of
        shared, listed = self.stated
        by_variable: dict[object, PriceBasis | None] = dict(listed)

        def of_row(stat_var: object) -> NativeBasis | None:
            own, basis = by_variable.get(stat_var, shared), self.basis_of(stat_var)
            if own is None or (basis is not None and own == basis.prices):
                return basis
            return NativeBasis(own)

        return of_row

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
    def declared(self) -> SeriesAmount | None:
        """`amount`, `None` where the variables of the series state other prices than it does."""
        if self.amount is None:
            return None
        prices = None if self.amount.prices == "not_known" else self.amount.prices
        return self.amount if self.one == prices else None

    @property
    def dollars(self) -> str | None:
        """The one series in current US dollars of every series' measure."""
        return next(iter(self.in_dollars)) if len(self.in_dollars) == 1 else None

    @property
    def constant_dollars(self) -> str | None:
        """The one series in constant US dollars of every series' measure."""
        return next(iter(self.in_constant_dollars)) if len(self.in_constant_dollars) == 1 else None

    @property
    def apart_at(self) -> frozenset[str]:
        """The places at which one of the series has no one base year with others of its collection
        (`no_one_base_year`)."""
        return frozenset().union(
            *(no_one_base_year(each) for each in self.amounts if each is not None)
        )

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


def stored_amounts(prices: NativePrices) -> AmountsFacts:
    """`prices` as a version stores them."""
    declared: dict[SeriesAmount, list[str]] = {}
    for variable, amount in sorted(prices.by_variable, key=repr):
        declared.setdefault(amount, []).append(variable)
    stated = None
    if prices.stated is not None:
        shared, listed = prices.stated
        stated = StatedFacts(prices=shared, variables=dict(sorted(listed)))
    return AmountsFacts(
        prices=_sorted(prices.prices),
        series=_stored_series(prices.series),
        amounts=_sorted(prices.amounts),
        in_dollars=_sorted(prices.in_dollars),
        in_constant_dollars=_sorted(prices.in_constant_dollars),
        places=_sorted(prices.places),
        unnamed=prices.unnamed,
        in_percent=prices.in_percent,
        unsaid=_stored_series(prices.unsaid),
        rates=_sorted(RateFacts(unit=unit, into=into) for unit, into in prices.rates),
        by_variable=_sorted(
            DeclaredFacts(variables=tuple(variables), amount=amount)
            for amount, variables in declared.items()
        ),
        unsure_at=_sorted(prices.unsure_at),
        not_amounts=_sorted(prices.not_amounts),
        per=()
        if prices.per == UNDIVIDED
        else tuple(
            DivisorFacts(
                word=word, variables=_sorted(ref for ref, each in prices.per if each == word)
            )
            for word in _sorted({word for _, word in prices.per})
        ),
        stated=stated,
    )


def version_prices(version: Version) -> NativePrices:
    """What is known of the native units of money of the rows of `version`, as its build stored it:
    those of its `amounts`, with the amount of each variable that a calculation wrote."""
    stored = build_facts(version.facts)
    return with_written(
        read_amounts(stored.amounts, dataset_id=version.dataset_id), stored.written_amounts
    )


def version_price_basis(version: Version | None) -> Callable[[object], NativeBasis | None]:
    """The basis that the native units of a row of `version` are named at, by its `stat_var`
    (`NativePrices.named_basis`), `None` for each row of no version."""
    return (lambda _stat_var: None) if version is None else version_prices(version).named_basis()


def quotient_prices(version: Version | None) -> PriceBasis | None:
    """The prices that the native sides of a quotient that a calculation gave are at, `None` where
    they are several or not known. The rows state the two units and not their prices."""
    return version_prices(version).one if version is not None and version.inputs else None


def with_written(prices: NativePrices, written: Mapping[str, SeriesAmount]) -> NativePrices:
    """`prices` with what each variable that a calculation wrote is an amount in."""
    return replace(prices, by_variable=prices.by_variable | frozenset(written.items()))


def read_amounts(stored: AmountsFacts | None, *, dataset_id: str) -> NativePrices:
    """What `stored_amounts` stored for a version of `dataset_id`. The prices and the currency of a
    version that stores none are not known, and its dataset is the one name of its series."""
    if stored is None:
        return NativePrices(
            prices=frozenset({None}),
            series=frozenset({dataset_id}),
            amounts=frozenset({None}),
        )
    return NativePrices(
        prices=frozenset(stored.prices),
        series=_read_series(stored.series),
        amounts=frozenset(stored.amounts),
        in_dollars=frozenset(stored.in_dollars),
        in_constant_dollars=frozenset(stored.in_constant_dollars),
        places=frozenset(stored.places),
        unnamed=stored.unnamed,
        in_percent=stored.in_percent,
        unsaid=_read_series(stored.unsaid),
        rates=frozenset((each.unit, each.into) for each in stored.rates),
        by_variable=frozenset(
            (variable, each.amount) for each in stored.by_variable for variable in each.variables
        ),
        unsure_at=frozenset(stored.unsure_at),
        not_amounts=frozenset(stored.not_amounts),
        per=frozenset((ref, each.word) for each in stored.per for ref in each.variables)
        or UNDIVIDED,
        stated=None
        if stored.stated is None
        else (stored.stated.prices, frozenset(stored.stated.variables.items())),
    )


def _sorted[T](values: Iterable[T]) -> tuple[T, ...]:
    """`values` in one order, whichever of them are `None`."""
    return tuple(sorted(values, key=repr))


def priced_unit(
    unit: object, stat_var: object, *, prices: NativePrices
) -> dict[str, object] | str | None:
    """The `unit` of a drawn row of `stat_var` as its card states it (`stated_unit`). `unit` is a
    ref or the JSON form of a cell. `None` for one that is stated as it is."""
    if isinstance(unit, str):
        unit = bare_dcid(unit)
    elif unit is not None:
        unit = unit_cell_from_json(unit)
    return stated_unit(unit, prices.basis_of(stat_var))


def _stored_series(series: frozenset[Hashable]) -> tuple[SeriesFacts | str, ...]:
    return _sorted(
        each if isinstance(each, str) else SeriesFacts(name=each[0], sources=_sorted(each[1]))
        for each in cast("frozenset[str | tuple[str, frozenset[str]]]", series)
    )


def _read_series(stored: Sequence[SeriesFacts | str]) -> frozenset[Hashable]:
    return frozenset(
        each if isinstance(each, str) else (each.name, frozenset(each.sources)) for each in stored
    )


def native_prices(
    dataset_id: str,
    *,
    identity: Mapping[str, object],
    trace: Mapping[str, object],
    code_index: CodeIndex | None,
) -> NativePrices:
    """What is known of the native units of money of a base version of `dataset_id`, whose definition
    has `identity` and whose build read what `trace` says. A series is the name it is declared by,
    whose variables are the breakdowns of one indicator, or else its statistical variables, from
    their sources. Two datasets of one series are at the same prices, whichever they are."""
    refs = refs_from_resolved_stat_vars(
        cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
    )
    found = _of_series(dataset_id, refs, identity=identity, trace=trace, code_index=code_index)
    of_variable = native_price_basis(
        code_index,
        resolved_stat_var_refs=refs,
        shape_qualifier=shape_measurement_qualifier(identity),
    )
    shared = of_variable(None)
    own = frozenset((ref, prices) for ref in refs if (prices := of_variable(ref)) != shared)
    divisor = divided_by_word(measurement_denominator(identity, trace))
    # Every variable of a base version has the one divisor. Those of a divided one are listed, so that
    # a join tells them from the amounts beside them.
    named = () if divisor is None else map(bare_dcid, refs)
    return replace(
        found,
        per=frozenset((ref, divisor) for ref in (None, *named)),
        stated=(shared, own) if shared or own else None,
    )


def divided_by_word(denominator: str | None) -> str | None:
    """The word for the total that a measure over `denominator` is divided by (`NativeBasis.per`),
    `None` for an undivided one and for a total with no noun."""
    return PERSON if is_per_head_denominator(denominator) else denominator_noun(denominator)


def _series_name(variables: Collection[str]) -> str:
    """The one name of the series of `variables`: the variable, or a digest of several,
    since a dataset can have thousands and only their sameness is read."""
    names = sorted(variables)
    if len(names) == 1:
        return names[0]
    return f"sha256:{hashlib.sha256(json.dumps(names).encode()).hexdigest()}"


def _of_series(
    dataset_id: str,
    refs: Sequence[str],
    *,
    identity: Mapping[str, object],
    trace: Mapping[str, object],
    code_index: CodeIndex | None,
) -> NativePrices:
    sources = frozenset(source_refs_of(trace))
    units = {
        cast("str | None", entry["ref"])
        for entry in cast("list[Mapping[str, object]]", trace.get("facets") or [])
        if entry["axis"] == "unit"
    }
    named = {unit for unit in units if unit is not None}
    shape = cast("Mapping[str, object]", identity.get("shape") or {})
    named_by = {ref: declared_names([ref] if ref else [], shape) for ref in refs or [""]}
    series: Hashable = dataset_id
    # The unit of one amount of aid per person is per cent in the graph.
    in_percent = named == {"Percent"} and all(map(declared_series, named_by.values()))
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
        series = (
            _series_name({declared_series(names) or ref for ref, names in named_by.items()}),
            sources,
        )
    of_ref = {
        bare_dcid(ref): series_prices(
            [ref] if ref else [], shape=shape, code_index=code_index
        ).pop()
        for ref in named_by
    }
    stated = set(of_ref.values())
    of_each = {bare_dcid(ref): declared_amount(names) for ref, names in named_by.items()}
    amounts = set(of_each.values())
    # A variable can state other prices than are declared for its series.
    by_variable = {
        ref: amount
        for ref, amount in of_each.items()
        if amount is not None and amount.prices == of_ref[ref]
    }
    if len(amounts) == 1 and by_variable.keys() == of_each.keys():
        by_variable[dataset_id] = next(iter(by_variable.values()))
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
            in_current_dollars(declared_series(names) or "") for names in named_by.values()
        ),
        in_constant_dollars=frozenset(
            in_constant_dollars(declared_series(names) or "") for names in named_by.values()
        ),
        places=places,
        unnamed=None in units and any(amounts),
        in_percent=in_percent,
        by_variable=frozenset(by_variable.items()),
        unsure_at=frozenset[str]().union(*map(base_year_not_checked, named_by.values())),
    )


def series_prices(
    refs: Sequence[str], *, shape: Mapping[str, object], code_index: CodeIndex | None
) -> set[SeriesPrices | None]:
    """The prices of the statistical variables `refs` of a definition with `shape`: those that each
    variable states, else those the shape states, else those declared for the series
    (`declared_amount`). `None` for a variable of which none of them says anything."""
    of_shape = PRICES_BY_QUALIFIER.get(shape_member(shape, "measurement_qualifier"))
    found: set[SeriesPrices | None] = set()
    for ref in refs or [""]:
        row = None if code_index is None else code_index.statvar_by_dcid(bare_dcid(ref))
        qualifier = "" if row is None else row.measurement_qualifier or ""
        prices: SeriesPrices | None = PRICES_BY_QUALIFIER.get(qualifier, of_shape)
        if prices is None and (
            declared := declared_amount(declared_names([ref] if ref else [], shape))
        ):
            prices = declared.prices
        found.add(prices)
    return found


def _is_money(unit: str) -> bool:
    return unit_currency(unit) is not None or is_purchasing_power(unit) or is_unnamed_currency(unit)


def _one_place(identity: Mapping[str, object]) -> str | None:
    """The one place that the definition with `identity` holds, `None` for several or for all."""
    bound = cast("Mapping[str, object]", identity.get("entities") or identity.get("roles") or {})
    places = cast("Sequence[str]", bound.get("observationAbout") or bound.get("place") or ())
    return bare_dcid(places[0]) if len(places) == 1 else None


__all__ = [
    "NativePrices",
    "divided_by_word",
    "native_prices",
    "priced_unit",
    "quotient_prices",
    "read_amounts",
    "series_prices",
    "stored_amounts",
    "version_price_basis",
    "version_prices",
    "with_written",
]
