"""The price basis of a stored version's native currency units, read from the facts stored with
the version, so every reader that names its units gives them the words its build gave."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, cast

from dfo_frame_grammar import unit_cell_from_json

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.identities.adapter import shape_measurement_qualifier
from dfo_apis.datasets.render.bundle import native_price_basis
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.builds.native_units import NativeBasis, stated_unit
from dfo_apis.datasets.serving.reads.other_amounts import (
    declared_names,
    declared_series,
    shape_member,
)
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.datasets.versions.manifests.manifest import source_refs_of
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import Described, Version, described_under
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
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power, is_unnamed_currency
from dfo_data_tools.materialise.output.projection import PriceBasis

QUOTIENT_PRICES = "quotient_prices"
"""The member of a derived version's facts with the prices of the native units its quotients
divide, which no route serves. Its rows state the two units and not their prices."""

WRITTEN_AMOUNTS = "written_amounts"
"""The member of a derived version's facts with what each variable that a calculation wrote is an
amount in, by the id of the variable, which no route serves. The id names no series."""

_DATASET: Final = "spec_"

KEEPS_AMOUNTS = "keeps_amounts"
"""The member of a derived version's facts that says that every step of it and under it gives
amounts of what its inputs are amounts of, which no route serves. Without it a value with no unit
can be a ratio, a count or a position."""

DERIVE_DEPTH: Final = 3
"""The most levels of versions under a derived one, the contract's `derive_depth` bound."""

MOST_DESCRIBED: Final = 200
"""The most versions under a derived one whose descriptions one read of its prices takes."""


def version_price_basis(
    version: Version | Described | None,
    code_index: CodeIndex | None,
    *,
    datasets: DatasetStore | None = None,
    deadline: float | None = None,
    prices: NativePrices | None = None,
) -> Callable[[object], NativeBasis | None]:
    """The basis a build of `version` gives the native units of a row, by its `stat_var`
    (`NativePrices.basis_of`), from `prices` where the caller has read them. A row of a base version whose
    variable states other prices (`native_price_basis`) has those. `None` for a row whose prices are
    not known, for rows of no version (`None`), and for a derived version with no store to read."""
    if version is None or (not version.inputs and version.manifest is None):
        return lambda _stat_var: None
    if prices is None:
        prices = version_prices(version, code_index, datasets=datasets, deadline=deadline)
    if version.inputs or version.manifest is None:
        return prices.basis_of
    definition = cast("Mapping[str, object]", version.manifest.get("definition") or {})
    trace = cast("Mapping[str, object]", version.manifest.get("trace") or {})
    of_variable = native_price_basis(
        code_index,
        resolved_stat_var_refs=refs_from_resolved_stat_vars(
            cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
        ),
        shape_qualifier=shape_measurement_qualifier(
            cast("Mapping[str, object]", definition.get("identity") or {})
        ),
    )

    def of_row(stat_var: object) -> NativeBasis | None:
        own, basis = of_variable(stat_var), prices.basis_of(stat_var)
        if own is None or (basis is not None and own == basis.prices):
            return basis
        return NativeBasis(own)

    return of_row


@dataclass(frozen=True, slots=True)
class NativePrices:
    """What is known of the native units of money under a frame: the `prices` they are at, `None` for
    prices that are not known, the `series` they are of, what is declared for each of those
    (`amounts`), the series of its measure in current US dollars (`in_dollars`, `None` where none is
    served) and in constant ones (`in_constant_dollars`), the one place each holds (`places`, `None` for several), and whether one of them has no
    unit at all (`unnamed`) or is an amount served in per cent (`in_percent`). `unsaid` are the series of which nothing says
    that they are money or not. `rates` are the native units of no money, each with the currency
    that the exchange rate in it converts into, `None` for any other series. `by_variable` has what
    is declared for the series of each statistical variable, and of each dataset of one series, which
    its sums are written under. `unsure_at` are the places at which it cannot be checked whether one
    of the series has the base year of others of its collection (`base_year_not_checked`)."""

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
        )

    @property
    def one(self) -> PriceBasis | None:
        """The prices of every native unit, `None` where they are several or not known."""
        return next(iter(self.prices)) if len(self.prices) == 1 else None

    @property
    def of_currency(self) -> PriceBasis | None:
        """The prices of an amount whose native unit names a currency, `None` where they are
        several or not known, or where a series is declared in purchasing-power dollars, some of
        which are served in the unit of US dollars."""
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
        every_one = not (self.unsaid or self.rates or self.in_percent)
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
            unnamed=self.unnamed and amount.currency in ("USD", "international"),
        )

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


def versions_under[V: (Version, Described)](
    version_ids: Iterable[str], *, read: Callable[[Sequence[str]], Mapping[str, V]]
) -> dict[str, V | None]:
    """`version_ids` and every version under them, by id, `None` for one that `read` does not
    give. `read` is called once per level."""
    found: dict[str, V | None] = {}
    unread = sorted(set(version_ids))
    while unread:
        rows = read(unread)
        found |= {each: rows.get(each) for each in unread}
        below = {each for row in rows.values() for each in row.inputs.values()}
        unread = sorted(below - found.keys())
    return found


def prices_of(
    versions: Iterable[Version | Described | None], code_index: CodeIndex | None
) -> NativePrices:
    """What is known of the native units of money of the base versions among `versions`. Nothing is
    known of the prices or the currency of a version that has no row (`None`)."""
    prices = NativePrices()
    for version in versions:
        if version is None:
            prices |= NativePrices(prices=frozenset({None}), amounts=frozenset({None}))
        elif not version.inputs:
            prices |= native_prices(version, code_index)
    return prices


def version_prices(
    version: Version | Described,
    code_index: CodeIndex | None,
    *,
    datasets: DatasetStore | None,
    deadline: float | None = None,
) -> NativePrices:
    """What is known of the native units of money of `version`: a base version's from its own
    manifest, with no read, and a derived one's from every base version under it, in one read of
    `datasets` by `deadline`. Nothing is known of the prices of a version that has no row, is
    withdrawn, or is more than `DERIVE_DEPTH` levels down, nor of any over more than
    `MOST_DESCRIBED` versions or with no store to read. An
    expired version keeps the prices it states. A derived version whose steps do not all keep
    amounts (`KEEPS_AMOUNTS`) has no `unnamed` ones."""
    if not version.inputs:
        return prices_of([version], code_index)
    if datasets is None:
        return NativePrices()
    ids = sorted(set(version.inputs.values()))
    with datasets.transaction(deadline=deadline) as tx:
        rows = described_under(tx, ids, levels=DERIVE_DEPTH, most=MOST_DESCRIBED)
    prices = prices_of(versions_under(ids, read=lambda _level: rows).values(), code_index)
    if isinstance(version, Version):
        prices = with_written(prices, written_amounts(version))
    keeps = isinstance(version, Version) and version.facts.get(KEEPS_AMOUNTS) is True
    return prices if keeps else replace(prices, unnamed=False)


def written_amounts(version: Version) -> dict[str, SeriesAmount]:
    """What the variables that calculations wrote in `version` are amounts in, by id, as its build
    recorded them (`WRITTEN_AMOUNTS`)."""
    found = cast("Mapping[str, Mapping[str, Any]]", version.facts.get(WRITTEN_AMOUNTS) or {})
    return {ref: SeriesAmount(**amount) for ref, amount in found.items()}


def with_written(prices: NativePrices, written: Mapping[str, SeriesAmount]) -> NativePrices:
    """`prices` with what each variable that a calculation wrote is an amount in."""
    return replace(prices, by_variable=prices.by_variable | frozenset(written.items()))


def priced_unit(
    unit: object, stat_var: object, *, prices: NativePrices
) -> dict[str, object] | str | None:
    """The `unit` of a drawn row of `stat_var`, a ref or the JSON form of a cell, as its card states it
    (`stated_unit`). `None` for one that is stated as it is."""
    if isinstance(unit, str):
        unit = bare_dcid(unit)
    elif unit is not None:
        unit = unit_cell_from_json(unit)
    return stated_unit(unit, prices.basis_of(stat_var))


def native_prices(version: Version | Described, code_index: CodeIndex | None) -> NativePrices:
    """What the facts stored with a base `version` say of its native units of money. A version with
    no manifest has prices and a currency that are not known. A series is the name it is declared by, whose
    variables are the breakdowns of one indicator, or else its statistical variables, from their
    sources. Two datasets of one series are at the same prices, whichever they are."""
    if version.manifest is None:
        return NativePrices(
            prices=frozenset({None}),
            series=frozenset({version.dataset_id}),
            amounts=frozenset({None}),
        )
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
    named_by = {ref: declared_names([ref] if ref else [], shape) for ref in refs or [""]}
    series: Hashable = version.dataset_id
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
            frozenset(declared_series(names) or ref for ref, names in named_by.items()),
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
        by_variable[version.dataset_id] = next(iter(by_variable.values()))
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


def quotient_prices(version: Version | None) -> PriceBasis | None:
    """The prices that the native sides of a quotient in `version` are at, as its build recorded
    them (`QUOTIENT_PRICES`)."""
    found = None if version is None else version.facts.get(QUOTIENT_PRICES)
    return cast("PriceBasis", found) if found in ("current", "constant") else None


__all__ = [
    "DERIVE_DEPTH",
    "KEEPS_AMOUNTS",
    "MOST_DESCRIBED",
    "QUOTIENT_PRICES",
    "WRITTEN_AMOUNTS",
    "NativePrices",
    "native_prices",
    "priced_unit",
    "prices_of",
    "quotient_prices",
    "series_prices",
    "version_price_basis",
    "version_prices",
    "versions_under",
    "with_written",
    "written_amounts",
]
