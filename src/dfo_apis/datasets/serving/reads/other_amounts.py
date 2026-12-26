"""The refusal of a unit that would only rename the figures of a series, and the warning of a version
that has them. Both doors refuse by it."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, cast

from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.reads.persisted_responses import refs_from_resolved_stat_vars
from dfo_apis.datasets.wire.warnings import (
    UNIT_NOT_AS_STATED,
    UNIT_NOT_AS_STATED_SEVERITY,
)
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    declared_amount,
    declared_unit,
    in_current_dollars,
)
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import PriceBasis as WordedPrices
from dfo_data_tools.indexes.unit_words.price_basis import price_basis_phrase
from dfo_data_tools.materialise.facets.candidates import UnitRequest
from dfo_data_tools.materialise.rates.recipes import RecipeNotDeclaredError
from dfo_data_tools.materialise.run.request import MaterialisationRequest


@dataclass(frozen=True, slots=True)
class _OtherAmounts:
    """A `series` `asked` for in a unit that no definition converts it to: what its figures `are`,
    the series of its measure in current US dollars, `None` where none is served, and whether its
    figures are in the unit asked for as they are (`met`)."""

    series: str
    asked: str
    are: str
    in_dollars: str | None
    met: bool


_NO_SHAPE: Final[Mapping[str, object]] = MappingProxyType({})

_CURRENCIES: Mapping[str, str] = {
    "USD": "US dollars",
    "international": "purchasing-power dollars",
    "local": "the currency of each place",
    "not_known": "a currency that its source does not name",
}


def _other_amounts(
    units_asked: Iterable[tuple[str, UnitRequest]], shape: Mapping[str, object] = _NO_SHAPE
) -> _OtherAmounts | None:
    """The first of `units_asked`, each a series and the unit asked of it, that is declared in
    purchasing-power dollars or at constant prices, by the names of its definition's `shape` too.
    No recipe converts either, and the graph serves some of them in the unit of current US dollars,
    so the request only renames their figures."""
    for ref, unit in units_asked:
        series = declared_series(declared_names([ref], shape))
        declared = None if series is None else declared_amount([series])
        if series is None or declared is None:
            continue
        if declared.currency != "international" and declared.prices != "constant":
            continue
        year = "" if declared.base_year is None else f"{declared.base_year} "
        prices = {"current": " at current prices", "constant": f" at constant {year}prices"}
        are = _CURRENCIES[declared.currency] + prices.get(declared.prices, "")
        own = declared_unit([series])
        met = own is not None and unit == UnitRequest(**cast("dict[str, Any]", own))
        return _OtherAmounts(series, _in_the_unit(unit), are, in_current_dollars(series), met)
    return None


def _in_the_unit(unit: UnitRequest) -> str:
    """The words of a unit asked for, "constant 2015 US dollars". A role names the currency of each
    of its members."""
    noun = currency_noun(unit.currency, label=None) if unit.currency.isupper() else "local currency"
    return price_basis_phrase(WordedPrices(unit.prices, unit.base_year), currency_noun=noun)


def _asked_in_a_unit(
    requests: Iterable[MaterialisationRequest],
) -> Iterator[tuple[str, UnitRequest]]:
    for request in requests:
        binding = request.facet_bindings.get("unit")
        if binding is not None and binding.request is not None:
            yield request.stat_var, binding.request


def refuse_other_amounts(
    requests: Iterable[MaterialisationRequest], shape: Mapping[str, object] = _NO_SHAPE
) -> None:
    """Refuse a unit that would only rename the figures of a series (`_other_amounts`), of the
    definition with `shape`. The unit that the figures are in already (`met`) renames nothing.

    Raises:
        RecipeNotDeclaredError: `nominal_undeclared`, for the first such series.
    """
    found = _other_amounts(_asked_in_a_unit(requests), shape)
    if found is None or found.met:
        return
    other = f", or read {found.in_dollars} for current US dollars" if found.in_dollars else ""
    raise RecipeNotDeclaredError(
        f"{found.series} is in {found.are}, which no definition converts. Leave out the unit{other}.",
        cause="nominal_undeclared",
    )


def refuse_relabelled(
    definition: StoredDefinition, requests: Iterable[MaterialisationRequest]
) -> None:
    """`refuse_other_amounts` for the `requests` of a stored `definition`."""
    shape = cast("Mapping[str, object]", definition.identity.get("shape") or {})
    refuse_other_amounts(requests, shape)


def other_amounts_caution(
    requests: Iterable[MaterialisationRequest], shape: Mapping[str, object] = _NO_SHAPE
) -> dict[str, object] | None:
    """The warning of a version whose definition, with `shape`, `refuse_other_amounts` refuses to a
    new dataset."""
    return _caution(_other_amounts(_asked_in_a_unit(requests), shape))


def stored_amounts_caution(version: Version) -> dict[str, object] | None:
    """`other_amounts_caution` of a stored base `version`, by the definition and the statistical
    variables that its manifest records. A version built before the warning existed states none."""
    manifest = version.manifest or {}
    definition = cast("Mapping[str, Any]", manifest.get("definition") or {})
    identity = definition.get("identity") or {}
    facets = identity.get("facets") or {}
    asked = (facets.get("unit") or {}).get("request")
    if version.inputs or not asked:
        return None
    currency = asked["currency"]
    unit = UnitRequest(
        currency if isinstance(currency, str) else currency["role"],
        asked["prices"],
        asked.get("base_year"),
    )
    trace = cast("Mapping[str, Any]", manifest.get("trace") or {})
    refs = refs_from_resolved_stat_vars(trace.get("resolved_stat_vars") or []) or ()
    return _caution(_other_amounts(((ref, unit) for ref in refs), identity.get("shape") or {}))


def _caution(found: _OtherAmounts | None) -> dict[str, object] | None:
    if found is None or found.met:
        return None
    other = f" For current US dollars, read {found.in_dollars}." if found.in_dollars else ""
    return {
        "code": UNIT_NOT_AS_STATED,
        "severity": UNIT_NOT_AS_STATED_SEVERITY,
        "detail": f"The dataset asks for {found.asked}, which this series cannot be converted to. "
        f"Its figures are in {found.are}.{other}",
    }


def declared_names(refs: Sequence[str], shape: Mapping[str, object]) -> list[str]:
    """The names a series can be declared by (`declared_amount`)."""
    five_tuple = [shape_member(shape, name) for name in FIVE_TUPLE_FIELDS]
    population, measure, *_ = five_tuple
    return [*map(bare_dcid, refs), population, measure, "|".join(five_tuple)]


def names_read(manifest: Mapping[str, Any] | None) -> frozenset[str]:
    """The names that a table can declare something by, of the series and the provenances that the
    base version with `manifest` read."""
    trace = (manifest or {}).get("trace") or {}
    identity = ((manifest or {}).get("definition") or {}).get("identity") or {}
    refs = refs_from_resolved_stat_vars(trace.get("resolved_stat_vars") or [])
    named = declared_names(refs, identity.get("shape") or {})
    return frozenset([*named, *map(bare_dcid, source_refs_of(trace))])


def names_under(
    level: Iterable[Version], read: Callable[[Collection[str]], Iterable[Version]]
) -> frozenset[str]:
    """`names_read` of each version of `level`, or of the base versions under it. `read` gives the
    rows of versions and is asked once for each level of inputs."""
    names, seen = frozenset[str](), set[str]()
    while level := list(level):
        names = names.union(*(names_read(each.manifest) for each in level if not each.inputs))
        below = {each for version in level for each in version.inputs.values()} - seen
        seen |= below
        level = read(below)
    return names


def declared_series(names: Sequence[str]) -> str | None:
    """The indicator that a series is declared as, by its variable, its population type or its
    measure. `None` for one that is declared by a five-tuple, which holds unlike series."""
    return next((name for name in names if "|" not in name and declared_amount([name])), None)


def shape_member(shape: Mapping[str, object], name: str) -> str:
    """A member of the five-tuple of `shape` as a definition or a manifest states it."""
    value = shape.get(name) or (shape.get("measure") if name == "measured_property" else None)
    if isinstance(value, Mapping):
        value = value.get("ref")
    return value if isinstance(value, str) else ""


__all__ = [
    "declared_names",
    "declared_series",
    "names_read",
    "names_under",
    "other_amounts_caution",
    "refuse_other_amounts",
    "refuse_relabelled",
    "shape_member",
    "stored_amounts_caution",
]
