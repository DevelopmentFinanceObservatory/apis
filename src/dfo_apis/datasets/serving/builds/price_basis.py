"""The price basis of a stored version's native currency units, read from the facts stored with
the version, so every reader that names its units gives them the words its build gave."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.identities.adapter import shape_measurement_qualifier
from dfo_apis.datasets.render.bundle import native_price_basis
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.datasets.versions.manifests.manifest import source_refs_of
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesPrices,
    declared_prices,
)
from dfo_data_tools.indexes.unit_words.unit_class import is_purchasing_power, is_unnamed_currency
from dfo_data_tools.materialise.output.projection import PriceBasis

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
    prices that are not known, the `series` they are of, and whether one of those has no unit at
    all (`unnamed`). `unsaid` are the series of which nothing says that they are money or not."""

    prices: frozenset[PriceBasis | None] = frozenset()
    series: frozenset[Hashable] = frozenset()
    unnamed: bool = False
    unsaid: frozenset[Hashable] = frozenset()

    def __or__(self, other: NativePrices) -> NativePrices:
        return NativePrices(
            prices=self.prices | other.prices,
            series=self.series | other.series,
            unnamed=self.unnamed or other.unnamed,
            unsaid=self.unsaid | other.unsaid,
        )

    @property
    def one(self) -> PriceBasis | None:
        """The prices of every native unit, `None` where they are several or not known."""
        return next(iter(self.prices)) if len(self.prices) == 1 else None

    @property
    def one_series(self) -> Hashable | None:
        """The series that every native unit is of, `None` where they are of several, or of one
        at several prices."""
        series = self.series or self.unsaid
        return next(iter(series)) if len(series) == 1 and len(self.prices) < 2 else None


def native_prices(version: Version, code_index: CodeIndex | None) -> NativePrices:
    """What the facts stored with a base `version` say of its native units of money. A version with
    no manifest has prices that are not known. A series is its statistical variables from their
    sources, so two datasets of one series are at the same prices, whichever they are."""
    if version.manifest is None:
        return NativePrices(prices=frozenset({None}), series=frozenset({version.dataset_id}))
    definition = cast("Mapping[str, object]", version.manifest.get("definition") or {})
    trace = cast("Mapping[str, object]", version.manifest.get("trace") or {})
    refs = refs_from_resolved_stat_vars(
        cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])
    )
    sources = frozenset(source_refs_of(trace))
    series: Hashable = (frozenset(refs), sources) if refs else version.dataset_id
    units = {
        cast("str | None", entry["ref"])
        for entry in cast("list[Mapping[str, object]]", trace.get("facets") or [])
        if entry["axis"] == "unit"
    }
    named = {unit for unit in units if unit is not None}
    if units and units == named and not any(map(_is_money, named)):
        return NativePrices()
    identity = cast("Mapping[str, object]", definition.get("identity") or {})
    shape = cast("Mapping[str, object]", identity.get("shape") or {})
    stated = series_prices(refs, shape=shape, code_index=code_index)
    if units == {None} and stated == {None}:
        return NativePrices(unsaid=frozenset({series}))
    return NativePrices(
        prices=frozenset(None if each == "not_known" else each for each in stated),
        series=frozenset({series}),
        unnamed=None in units and declared_prices(_names(refs, shape)) is not None,
    )


def series_prices(
    refs: Sequence[str], *, shape: Mapping[str, object], code_index: CodeIndex | None
) -> set[SeriesPrices | None]:
    """The prices of the statistical variables `refs` of a definition with `shape`: those that each
    variable states, else those the shape states, else those declared for the series
    (`declared_prices`). `None` for a variable of which none of them says anything."""
    declared = declared_prices(_names(refs, shape))
    of_shape = PRICES_BY_QUALIFIER.get(_member(shape, "measurement_qualifier"), declared)
    found: set[SeriesPrices | None] = set()
    for ref in refs or [""]:
        row = None if code_index is None else code_index.statvar_by_dcid(bare_dcid(ref))
        qualifier = "" if row is None else row.measurement_qualifier or ""
        found.add(PRICES_BY_QUALIFIER.get(qualifier, of_shape))
    return found


def _is_money(unit: str) -> bool:
    return unit_currency(unit) is not None or is_purchasing_power(unit) or is_unnamed_currency(unit)


def _names(refs: Sequence[str], shape: Mapping[str, object]) -> list[str]:
    """The names a series can be declared by (`declared_prices`)."""
    five_tuple = [_member(shape, name) for name in FIVE_TUPLE_FIELDS]
    population, measure, *_ = five_tuple
    return [*map(bare_dcid, refs), population, measure, "|".join(five_tuple)]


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
    "quotient_prices",
    "series_prices",
    "version_price_basis",
]
