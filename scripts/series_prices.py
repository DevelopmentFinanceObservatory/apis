"""Write the prices of the amounts of money whose series state none, `data/series_prices.toml`.

    uv run python scripts/series_prices.py <catalogue build directory>

The directory holds the Parquet tables of one origin catalogue build. A series is an amount of money
where its title names a currency, and at the prices its title states. A World Bank code that ends in
`_CD`, which the UN's copies keep, is in current dollars by the publisher's code guide where the
title does not say so. One whose prices neither states is listed as not known. Read the difference before committing it.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import packaged_series_prices

_WORLD_BANK = "worldBank/"
_UN = "undata/"
_CURRENCY = re.compile(r"US ?\$|\bUSD\b|\bLCU\b|\$|dollars|local currency|national currency", re.I)
# Titles that name a currency and are of no amount: rates between two currencies, and quantities,
# shares and counts of people measured against money.
_NO_AMOUNT = re.compile(
    r"^official exchange rate|conversion factor|^energy intensity|emissions|poverty"
    r"|dollars per day|proportion of (GDP|population)|remittance costs?|^dollar value of all",
    re.I,
)
# The families of other sources that are money by the unit they are served in, whose titles
# name no currency and whose sources state no prices in the graph.
_NOT_KNOWN = (
    "Amount|wagesDaily|meanValue||",
    "Debt|amountOutstanding|measuredValue||",
    "Debt|amount|measuredValue||",
    "EconomicActivity|amount|measuredValue|Annual|",
    "EconomicActivity|amount|measuredValue|PurchasingPowerParity|",
    "EconomicActivity|amount|measuredValue|Quarterly|",
    "EconomicActivity|amount|measuredValue||",
    "EconomicActivity|amount|measuredValue||Count_Person",
    "EconomicActivity|exports|measuredValue||",
    "EconomicActivity|imports|measuredValue||",
    "Person|earnings|meanValue|Hourly|",
    "Person|earnings|meanValue|Weekly|",
    "Person|income|medianValue|Monthly|",
    "Person|wagesDaily|meanValue||",
    "Person|wagesMonthly|meanValue||",
    "Remittance|amount|measuredValue||",
    "Stock|amount|measuredValue||",
)
_HEADER = """\
# The prices of amounts of money whose variables state no measurementQualifier in the graph.
# Written by scripts/series_prices.py. A series is a World Bank measure, a UN indicator, or the
# five-tuple of a family.
"""


def titles(build: Path) -> Iterator[tuple[str, str]]:
    """The World Bank variables and UN indicators of the catalogue `build`, with their titles."""
    arcs = pq.read_table(build / "arc_targets.parquet").to_pylist()
    for row in pq.read_table(build / "base_arcs.parquet").to_pylist():
        if row["node"].startswith(_WORLD_BANK):
            for arc in (arcs[at] for at in row["arcs"]):
                if arc["property"] == "name":
                    yield row["node"], arc["value"]
    for arc in pq.read_table(build / "un_arcs.parquet").to_pylist():
        if arc["dcid"] and arc["dcid"].startswith(_UN) and "/SERIES-" in arc["dcid"]:
            yield arc["dcid"], arc["name"] or ""


def prices(series: str, title: str) -> str | None:
    """The prices `title` states for the amounts of `series`, `None` where it is of no amount."""
    in_dollars = series.endswith("_CD")
    if not (in_dollars or _CURRENCY.search(title)) or _NO_AMOUNT.search(title):
        return None
    if re.search(r"\bconstant\b", title, re.I):
        return "constant"
    current = re.search(r"\bcurrent (US|LCU|international|prices|United States)", title, re.I)
    return "current" if current or in_dollars else "not_known"


def main(build: Path) -> None:
    served = {part for family in runtime_rules().working.families for part in _parts(family)}
    found: dict[str, set[str]] = {
        "constant": set(),
        "current": set(),
        "not_known": served.intersection(_NOT_KNOWN),
    }
    for series, title in titles(build):
        if series in served and (at := prices(series, title)) is not None:
            found[at].add(series)
    lines = [_HEADER]
    for at, series in found.items():
        lines += [f"{at} = [", *(f'  "{each}",' for each in sorted(series)), "]", ""]
    Path(str(packaged_series_prices())).write_text("\n".join(lines).rstrip() + "\n", "utf-8")
    print({at: len(series) for at, series in found.items()})


def _parts(family: object) -> tuple[str, str, str]:
    """What a series is named by: a family's five-tuple, population type and measure."""
    five_tuple: str = family.five_tuple  # ty: ignore[unresolved-attribute]
    population, measure, *_ = five_tuple.split("|")
    return five_tuple, population, measure


if __name__ == "__main__":
    main(Path(sys.argv[1]))
