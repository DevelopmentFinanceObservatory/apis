"""Read the deflator base year the live conversion tables declare.

A constant-price ask naming no year completes to the year in which the deflators are 100. Anything
but one base year shared by every table provenance is a 501. The first year read is kept; a failed
read is not. Rebasing leaves ratios unchanged, so a completed request converts correctly against
later tables.
"""

from __future__ import annotations

import re
import threading
import weakref

from dfo_apis.search.reading.words.unit_lexicon import MAX_YEAR, MIN_YEAR
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.platform.wire.named import named_capped

BASE_YEAR_PROPERTY = "deflatorBaseYear"
_REFRESH_PROPERTY = "lastDataRefreshDate"

TABLE_PROVENANCES: tuple[str, ...] = tuple(
    sorted({recipe.table_provenance for recipe in RECIPE_BODIES.values()})
)
# The graph serves the integer as its decimal text ("2024").
_YEAR_TEXT_RE = re.compile(r"[0-9]{4}")


class TableBaseYearError(RateTableInvalidError):
    """501 `capability_unavailable` when the conversion-table provenances do not
    establish one base year: a provenance is absent, includes no
    `lastDataRefreshDate`, declares no base year, several, or one that is not a
    four-digit year in range, or two provenances declare different years.
    """


_lock = threading.Lock()
_years: weakref.WeakKeyDictionary[EngineGraphClient, int] = weakref.WeakKeyDictionary()


def declared_base_year(graph: EngineGraphClient, *, deadline: float | None = None) -> int:
    """The base year every conversion-table provenance declares, read once per `graph` client.

    Raises:
        TableBaseYearError: the provenances do not establish one year.
    """
    with _lock:
        cached = _years.get(graph)
    if cached is not None:
        return cached
    year = _read_base_year(graph, deadline=deadline)
    with _lock:
        return _years.setdefault(graph, year)


def _read_base_year(graph: EngineGraphClient, *, deadline: float | None) -> int:
    arcs_by_id = graph.node_arcs_many(
        TABLE_PROVENANCES, properties=(_REFRESH_PROPERTY, BASE_YEAR_PROPERTY), deadline=deadline
    )
    years: dict[str, int] = {}
    for provenance_id in TABLE_PROVENANCES:
        arcs = arcs_by_id.get(provenance_id)
        if arcs is None:
            raise TableBaseYearError(
                f"conversion-table provenance {provenance_id!r} is absent from the graph"
            )
        if not arcs.get(_REFRESH_PROPERTY):
            raise TableBaseYearError(
                f"conversion-table provenance {provenance_id!r} carries no "
                f"{_REFRESH_PROPERTY}, so its tables cannot load"
            )
        years[provenance_id] = _parse_year(provenance_id, arcs.get(BASE_YEAR_PROPERTY, ()))
    if len(set(years.values())) != 1:
        declared = ", ".join(f"{pid}={year}" for pid, year in years.items())
        raise TableBaseYearError(
            f"conversion-table provenances declare different {BASE_YEAR_PROPERTY} values "
            f"({declared}), so a constant-price ask has no single base year to complete to"
        )
    return next(iter(years.values()))


def _parse_year(provenance_id: str, values: tuple[str, ...]) -> int:
    if len(values) != 1:
        raise TableBaseYearError(
            f"conversion-table provenance {provenance_id!r} declares {len(values)} "
            f"{BASE_YEAR_PROPERTY} values {named_capped(values)}; exactly one is required"
        )
    (text,) = values
    if _YEAR_TEXT_RE.fullmatch(text) is None or not MIN_YEAR <= int(text) <= MAX_YEAR:
        raise TableBaseYearError(
            f"conversion-table provenance {provenance_id!r} declares {BASE_YEAR_PROPERTY} "
            f"{text!r}, which is not a year in [{MIN_YEAR}, {MAX_YEAR}]"
        )
    return int(text)
