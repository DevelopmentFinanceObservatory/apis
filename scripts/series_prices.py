"""Write the currency and prices of the series of money that state none, `data/series_prices.toml`.

    uv run python scripts/series_prices.py <catalogue build directory> <World Bank list>
    uv run --env-file .env python scripts/series_prices.py --check

The directory holds the Parquet tables of one origin catalogue build. The list is the World Bank's own
of its World Development Indicators, saved from
https://api.worldbank.org/v2/source/2/indicator?format=json&per_page=2500

A series is an amount of money where its title names a currency, in that currency and at the prices
its title states. A World Bank code that ends in `_CD`, which the UN's copies keep, is in current
dollars by the publisher's code guide where the title does not say so. One whose prices neither
states is listed as not known.

The base years in the graph's World Bank titles are of several editions, so the collections of its
series are read from the World Bank's list. The script stops where one collection has two base years.
Read the difference before committing it.

`--check` compares the served values. In its base year a series at constant prices equals its pair
at current prices, so the series of one collection must all do so in one year: the same year at
every place in dollars, and one year for each place in local currency. It fails where they do not,
as after the World Bank changes a base year for some series and not for others. It needs
`SEARCH_GRAPH_BASE` and takes `SEARCH_GRAPH_TOKEN` as `scripts/record_per_n_units.py` does.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesAmount,
    SeriesCurrency,
    SeriesPrices,
    packaged_series_prices,
)
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth

_WORLD_BANK = "worldBank/"
_UN = "undata/"
_CURRENCY = re.compile(r"US ?\$|\bUSD\b|\bLCU\b|\$|dollars|local currency|national currency", re.I)
# Titles that name a currency and are of no amount: rates between two currencies, and quantities,
# shares and counts of people measured against money.
_NO_AMOUNT = re.compile(
    r"^official exchange rate|conversion factor|^energy intensity|emissions|poverty"
    r"|dollars per day|proportion of (GDP|population)|remittance costs?",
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
# The UN's series served in a unit of money whose titles name none, by the currency and prices that
# the unit states.
_BY_UNIT: Mapping[tuple[SeriesCurrency, SeriesPrices], tuple[str, ...]] = {
    ("USD", "constant"): (
        "undata/sdg/SERIES-DC_TOF_URBINFRA",
        "undata/sdg/SERIES-EG_IFF_RANDN",
    ),
    ("USD", "not_known"): (
        "undata/sdg/SERIES-AG_PRD_XSUBDY",
        "undata/sdg/SERIES-DC_ENVTECH_EXP",
        "undata/sdg/SERIES-DC_ENVTECH_IMP",
        "undata/sdg/SERIES-DC_ENVTECH_REXP",
        "undata/sdg/SERIES-DC_ENVTECH_RIMP",
        "undata/sdg/SERIES-DC_ENVTECH_TT",
        "undata/sdg/SERIES-DC_FIN_CLIMB",
        "undata/sdg/SERIES-DC_FIN_CLIMM",
        "undata/sdg/SERIES-DC_FIN_CLIMT",
        "undata/sdg/SERIES-DC_FIN_GEN",
        "undata/sdg/SERIES-DC_FIN_TOT",
        "undata/sdg/SERIES-DC_OSSD_GRT",
        "undata/sdg/SERIES-DC_OSSD_GRT_SSC",
        "undata/sdg/SERIES-DC_OSSD_MPF",
        "undata/sdg/SERIES-DC_OSSD_OFFCL",
        "undata/sdg/SERIES-DC_OSSD_OFFNL",
        "undata/sdg/SERIES-DC_OSSD_PRVGRT",
        "undata/sdg/SERIES-SG_STT_CAPTY",
        "undata/who/SERIES-DENTAL_HE_PC",
        "undata/who/SERIES-GHED_PER_CAP",
    ),
    ("international", "not_known"): (
        "undata/ilo/SERIES-GDP_211P_NB",
        "undata/ilo/SERIES-GDP_2HRW_NB",
        "undata/undphdro/SERIES-HDI_gnipc",
    ),
}
# The World Bank's series at constant prices whose base year no served values prove: they have no
# pair at current prices, or one that equals them in no year. They are in a collection by its list.
_NO_PAIR = frozenset(
    _WORLD_BANK + code
    for code in (
        "ER_GDP_FWTL_M3_KD",
        "NE_CON_PRVT_PC_KD",
        "NV_AGR_EMPL_KD",
        "NV_FSM_TOTL_KN",
        "NV_IND_EMPL_KD",
        "NV_SRV_EMPL_KD",
        "NY_EXP_CAPM_KN",
        "NY_GDP_DISC_KN",
        "NY_GDY_TOTL_KN",
        "NY_GNP_PCAP_KD",
        "NY_GNP_PCAP_PP_KD",
        "NY_TRF_NCTR_KN",
        "NY_TTF_GNFS_KN",
    )
)
_CHECKED_AT = ("country/KEN", "country/IND")
_PURCHASING_POWER = re.compile(r"\bPPP\b|purchasing power|international (\$|dollars)", re.I)
_LOCAL = re.compile(r"\bLCU\b|local currency|national currency", re.I)
_AID = re.compile(r"worldBank/D[CT]_ODA_")
_BASE_YEAR = re.compile(r"constant (?:prices of )?(\d{4})", re.I)
_HEADER = """\
# The currency and prices of series of money whose variables do not state them in the graph.
# Written by scripts/series_prices.py. A series is a World Bank measure, a UN indicator, or the
# five-tuple of a family. The series of one collection share the base year of their constant
# prices, and in local currency the currency of each place.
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


def prices(series: str, title: str) -> SeriesPrices | None:
    """The prices `title` states for the amounts of `series`, `None` where it is of no amount."""
    in_dollars = series.endswith("_CD")
    if not (in_dollars or _CURRENCY.search(title)) or _NO_AMOUNT.search(title):
        return None
    if re.search(r"\bconstant\b", title, re.I):
        return "constant"
    current = re.search(r"\bcurrent (US|LCU|international|prices|United States)", title, re.I)
    return "current" if current or in_dollars else "not_known"


def currency(title: str, *, in_dollars: bool) -> SeriesCurrency:
    """The currency that `title` names."""
    if _PURCHASING_POWER.search(title):
        return "international"
    if _LOCAL.search(title):
        return "local"
    return "USD" if in_dollars or re.search(r"US|United State|\bdollars", title) else "not_known"


def collection(series: str, amount: SeriesAmount, *, listed: Mapping[str, str]) -> str | None:
    """The collection whose base year or local currency `series` shares. The World Bank keeps its
    constant dollars of aid at another base year than those of the national accounts."""
    if amount.prices == "not_known" or (amount.currency, amount.prices) == ("USD", "current"):
        return None
    if series in listed:
        return "World Bank aid" if _AID.match(series) else "World Development Indicators"
    return "UNIDO national accounts" if series.startswith("undata/unido/") else None


def in_current_dollars(series: str, *, listed: Mapping[str, str]) -> str | None:
    """The series of the same measure in current US dollars, by the World Bank's codes and titles."""
    if series.startswith("undata/unido/SERIES-NA_"):
        return re.sub("COD$", "CUD", series)
    pair = re.sub(r"(_PP)?_(KD|KN|CN|CD)$", "_CD", series)
    if pair == series or series not in listed or pair not in listed:
        return None
    return pair if _measure(listed[pair]) == _measure(listed[series]) else None


def _measure(title: str) -> str:
    """What `title` measures, without the currency and prices it is in."""
    return re.sub(r"\s*\([^)]*\)", "", title).replace(", PPP", "").strip().lower()


def check() -> None:
    """Compare each series at constant prices with its pair at current prices, in served values."""
    listed = tomllib.loads(packaged_series_prices().read_text("utf-8"))["amounts"]
    pairs = {
        (each["collection"], each["currency"], series): re.sub(
            r"_(K)([DN])$", lambda end: "_CD" if end[2] == "D" else "_CN", series
        )
        for each in listed
        if each["prices"] == "constant" and each.get("collection", "").startswith("World")
        for series in each["series"]
        if series not in _NO_PAIR
    }
    values = _values({series for _, _, series in pairs} | set(pairs.values()))
    years: dict[tuple[str, ...], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    compared = 0
    for (held_in, kind, series), pair in pairs.items():
        for place in _CHECKED_AT:
            real, nominal = values.get((series, place), {}), values.get((pair, place), {})
            if not real or not nominal:
                continue
            compared += 1
            alike = [
                year
                for year, value in real.items()
                if nominal.get(year) and abs(value / nominal[year] - 1) < 1e-4
            ]
            group = (held_in, kind, place) if kind == "local" else (held_in, kind)
            for year in alike:
                years[group][year].append(f"{series} at {place}")
            years[group]["compared"].append(f"{series} at {place}")
    failed = False
    for group, found in sorted(years.items()):
        every = set(found.pop("compared"))
        year = max(found, key=lambda each: len(found[each]), default="none")
        missing = sorted(every - set(found.get(year, [])))
        print(f"{', '.join(group)}: base year {year}, {len(every)} compared")
        if missing:
            failed = True
            print("  at another base year:", *missing, sep="\n    ")
    if failed or not compared:
        raise SystemExit("a collection has no one base year, so its series do not match")


def _values(series: set[str]) -> dict[tuple[str, str], dict[str, float]]:
    """The served values of `series` at each of `_CHECKED_AT`, by year."""
    wanted = sorted(series)
    found: dict[tuple[str, str], dict[str, float]] = {}
    token = os.environ.get("SEARCH_GRAPH_TOKEN")
    with httpx.Client(
        base_url=os.environ["SEARCH_GRAPH_BASE"].rstrip("/"),
        headers={"x-graph-token": token} if token else {},
        auth=cloud_run_auth(),
        timeout=100,
    ) as client:
        for at in range(0, len(wanted), 75):
            body = {
                "date": "",
                "variable": {"dcids": wanted[at : at + 75]},
                "entity": {"dcids": list(_CHECKED_AT)},
                "select": ["variable", "entity", "date", "value"],
            }
            answer = client.post("/core/api/v2/observation", json=body).raise_for_status().json()
            for variable, held in answer["byVariable"].items():
                for place, served in held.get("byEntity", {}).items():
                    if facets := served.get("orderedFacets"):
                        rows = facets[0]["observations"]
                        found[variable, place] = {row["date"]: row["value"] for row in rows}
    return found


def main(build: Path, world_bank: Path) -> None:
    served = {part for family in runtime_rules().working.families for part in _parts(family)}
    listed = {
        _WORLD_BANK + each["id"].replace(".", "_"): each["name"]
        for each in json.loads(world_bank.read_text("utf-8"))[1]
    }
    found: dict[SeriesAmount, set[str]] = defaultdict(set)
    found[SeriesAmount("not_known", "not_known")] = served.intersection(_NOT_KNOWN)
    no_amount: set[str] = set()
    base_years: dict[SeriesAmount, set[str]] = defaultdict(set)
    by_unit = {
        series: SeriesAmount(*stated) for stated, every in _BY_UNIT.items() for series in every
    }
    for series, title in titles(build):
        if series not in served:
            continue
        if series in by_unit:
            found[by_unit[series]].add(series)
            continue
        if (at := prices(series, title)) is None:
            if _CURRENCY.search(title) or series.endswith("_CD"):
                no_amount.add(series)
            continue
        amount = SeriesAmount(currency(title, in_dollars=series.endswith("_CD")), at)
        amount = replace(amount, collection=collection(series, amount, listed=listed))
        found[amount].add(series)
        if amount.collection and (year := _BASE_YEAR.search(listed.get(series, title))):
            base_years[amount].add(year[1])
    if mixed := {amount: years for amount, years in base_years.items() if len(years) > 1}:
        raise SystemExit(f"a collection has two base years: {mixed}")
    lines = [_HEADER, "# Series of no amount, whose titles name a currency.", "not_money = ["]
    lines += [*(f'  "{each}",' for each in sorted(no_amount)), "]", ""]
    lines += [
        "# In a collection by the World Bank's own list, since no pair at current prices proves their",
        "# base year:",
        *(f"#   {each}" for each in sorted(_NO_PAIR)),
        "",
        "# The series of the same measure in current US dollars.",
        "[in_current_dollars]",
        *(
            f'"{series}" = "{pair}"'
            for series in sorted({each for every in found.values() for each in every})
            if (pair := in_current_dollars(series, listed=listed)) in served and pair != series
        ),
        "",
    ]
    for amount, series in sorted(found.items(), key=lambda each: str(each[0])):
        lines += ["[[amounts]]", f'currency = "{amount.currency}"', f'prices = "{amount.prices}"']
        lines += [f'collection = "{amount.collection}"'] if amount.collection else []
        lines += ["series = [", *(f'  "{each}",' for each in sorted(series)), "]", ""]
    Path(str(packaged_series_prices())).write_text("\n".join(lines).rstrip() + "\n", "utf-8")
    for amount, series in found.items():
        print(len(series), amount, sorted(base_years[amount]))
    print(len(no_amount), "of no amount")


def _parts(family: object) -> tuple[str, str, str]:
    """What a series is named by: a family's five-tuple, population type and measure."""
    five_tuple: str = family.five_tuple  # ty: ignore[unresolved-attribute]
    population, measure, *_ = five_tuple.split("|")
    return five_tuple, population, measure


if __name__ == "__main__":
    check() if sys.argv[1:] == ["--check"] else main(Path(sys.argv[1]), Path(sys.argv[2]))
