"""Write the currency and prices of the series of money that state none, `data/series_prices.toml`.

    uv run --env-file .env python scripts/series_prices.py <catalogue build directory> <World Bank list>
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
Read the difference before committing it. It writes that year as the collection's `base_year`, except
in local currency, where each place has its own. A series whose title in the graph states another year
is listed as misnamed, with both names.

In its base year a series at constant prices equals its pair at current prices, so the series of one
collection must all do so in one year: the same year at every place in dollars, and one year for each
place in local currency. The script reads the served values of every country, and lists each place
whose series in local currency are not shown to, with the reason (`apart`). Where they have several
base years, a series matches itself alone, and the series in constant US dollars that have no values
at the place are listed too, since a reader is sent to the others. Where too few series have values
in the base year to tell, the ones that equal their pair in it are listed (`checked`), and one is
combined with any other than those with a caution.

A country that adopts a currency has its earlier amounts in local currency converted at one fixed
rate, so they are in the unit of the others and in no currency that was in use with theirs. The
script lists each place that shares a currency with another, by the graph's `nationalCurrencyOf`,
from the first year in which its official exchange rate is theirs and its output in local currency is
at that rate (`shared_currencies`).

`--check` reads the same values. It fails where that list is another one than the file has, so that a
place whose series can no longer be compared is named, where
the amounts of a place in dollars do not share the `base_year` that their collection declares, and
where a series equals its pair in another year at most places, as after the World Bank changes a base
year for some series and not for others. It also fails where the graph no longer gives a misnamed
series the name listed for it, so that its entry can go, and where a place shares a currency from
another year than is listed, as after one more country adopts the euro.

The figures listed as wrong (`[[known_wrong]]`) are kept by hand, and writing the file keeps them.
`--check` compares each with the World Bank's API. It fails where one agrees, so that its entry can go,
where either has no figure to compare, and where the World Bank does not answer.

Both need `SEARCH_GRAPH_BASE` and take `SEARCH_GRAPH_TOKEN` as `scripts/record_per_n_units.py` does.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import UN_BASE_URL
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    LocalBaseYears,
    SeriesAmount,
    SeriesCurrency,
    SeriesPrices,
    known_wrong,
    packaged_series_prices,
)
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth

_WORLD_BANK = "worldBank/"
_UN = "undata/"
_CURRENCY = re.compile(
    r"US ?\$|\bUSD\b|\bLCU\b|\$|dollars|local currency|national currency"
    r"|purchasing[ -]power",
    re.I,
)
# Titles that name a currency and are of no amount: rates between two currencies, and quantities,
# shares and counts of people measured against money.
_NO_AMOUNT = re.compile(
    r"^official exchange rate|conversion factor|^energy intensity|emissions"
    r"|^proportion of population pushed|poverty headcount"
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
        "undata/sdg/SERIES-GF_COM_PPPI_KD",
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
    ("international", "not_known"): ("undata/undphdro/SERIES-HDI_gnipc",),
    ("local", "not_known"): ("undata/who/SERIES-DEM_RES_EXP_SR",),
}
# The World Health Organization's variables served with no unit, by the currency their titles state.
_WHO: Mapping[SeriesCurrency, tuple[str, ...]] = {
    "USD": (
        "who/GHED_CHE_pc_US_SHA2011",
        "who/GHED_EXT_pc_US_SHA2011",
        "who/GHED_GGHE-D_pc_US_SHA2011",
        "who/GHED_OOP_pc_US_SHA2011",
        "who/GHED_PVT-D_pc_US_SHA2011",
    ),
    "local": (
        "who/GDO_q18x2x1_1",
        "who/GDO_q18x2x3_1",
        "who/GDO_q18x2x3_2",
        "who/GDO_q18x2x3_3",
    ),
}
# Growth rates in per cent, for which the registry declares the prices of the output they are of.
_GROWTH_RATES = frozenset(["undata/sdg/SERIES-NY_GDP_PCAP", "undata/sdg/SERIES-SL_EMP_PCAP"])
# The series at constant prices whose base year no served values prove: they have no pair at current
# prices, or one that equals them in no year. They are in a collection by their publisher's list.
_NO_PAIR = frozenset(["undata/unido/SERIES-SDG9_NV_IND_MANFPC"]) | frozenset(
    _WORLD_BANK + code
    for code in (
        "ER_GDP_FWTL_M3_KD",
        "DT_ODA_OATL_KD",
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
        "NY_GSR_NFCY_KN",
        "NY_TRF_NCTR_KN",
        "NY_TTF_GNFS_KN",
    )
)
# The UN's series are of several variables. These are of all industry and of the whole economy.
_UN_PAIRS: Mapping[str, tuple[str, str]] = {
    "undata/unido/SERIES-NA_COD": (
        "undata/unido/NA_COD.PRODUCT--AGG_IND",
        "undata/unido/NA_CUD.PRODUCT--AGG_IND",
    ),
    "undata/unido/SERIES-NA_GDPCOD": ("undata/unido/NA_GDPCOD", "undata/unido/NA_GDPCUD"),
}
# Exchange rates, of local currency for one unit of the currency they convert into.
_RATES: Mapping[str, SeriesCurrency] = {
    "undata/sdg/SERIES-PA_NUS_ATLS": "USD",
    "worldBank/PA_NUS_ATLS": "USD",
    "worldBank/PA_NUS_FCRF": "USD",
    "worldBank/PA_NUS_PPP": "international",
    "worldBank/PA_NUS_PRVT_PP": "international",
}
# What tells the currency of the amounts of a place in each year: the official exchange rate, and the
# output in local currency and in dollars.
_IN_USE = "worldBank/PA_NUS_FCRF"
_OUTPUT = ("worldBank/NY_GDP_MKTP_CN", "worldBank/NY_GDP_MKTP_CD")
_SHARED_BY = "World Development Indicators"
_OUTLOOK_CURRENCIES = (
    "# The International Monetary Fund serves the places of the euro above in euros for every year, and",
    "# Bulgaria too, which the World Bank serves in the lev. Its other currencies need no list: as read",
    "# on 2026-12-25, its amounts of Guinea-Bissau and Equatorial Guinea before they took the CFA franc",
    "# are at the rate of each year, so they compare with those of the others.",
    '[shared_currencies."World Economic Outlook"."CurrencyEUR"]',
    '"country/BGR" = 2026',
)
"""The lines of the file for the places whose first year counts for the World Economic Outlook alone."""
# The most that two exchange rates of one currency differ by in a year.
_SAME_RATE = 0.01
# The World Bank converts output at another rate than the official one where that is far from the
# one in use, and by fiscal years at some places. A place whose output is further than this from the
# official rate, in two years or more on end, is served in another currency.
_OTHER_RATE = 0.15
_COUNTRIES = "Earth<-containedInPlace+{typeOf:Country}"
# The most two figures of one amount differ by, from rounding.
_ROUNDING = 1e-4
# A series this far from its pair in the base year of its place is not at that base year. Up to two
# such series of a place are single faults of the source, as of its changes in inventories.
_FAR = 0.01
_SINGLE_FAULTS = 2
# The greatest share of the series of a place that can lack a value in its base year, of their own or
# of their pair, for the others to show that all have it. The places with a base year lack at most
# 0.28 of them, and the next ones 0.45 and more.
_UNCOMPARED = 1 / 3
_PURCHASING_POWER = re.compile(r"\bPPP\b|purchasing[ -]power|international (\$|dollars)", re.I)
_LOCAL = re.compile(r"\bLCU\b|local currency|national currency", re.I)
_AID = re.compile(r"worldBank/D[CT]_ODA_")
_BASE_YEAR = re.compile(r"constant (?:prices of )?(\d{4})", re.I)
_INDICATOR = "https://api.worldbank.org/v2/indicator/"
_FIGURES = "https://api.worldbank.org/v2/country/{places}/indicator/{code}"
# A figure further than this from its publisher's is wrong.
_WRONG = 0.03
_KNOWN_WRONG = re.compile(r"# Series with figures in the graph that are not.*?(?=\n\n# )", re.S)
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


def in_constant_dollars(series: str, *, listed: Mapping[str, str]) -> str | None:
    """The series of the same measure in constant US dollars as one in constant local currency."""
    pair = re.sub("_KN$", "_KD", series)
    if pair == series or series not in listed or pair not in listed:
        return None
    return pair if _measure(listed[pair]) == _measure(listed[series]) else None


def _measure(title: str) -> str:
    """What `title` measures, without the currency and prices it is in."""
    return re.sub(r"\s*\([^)]*\)", "", title).replace(", PPP", "").strip().lower()


def check() -> None:
    """Compare each series at constant prices with its pair at current prices, in served values."""
    pairs = _pairs()
    dollars = _in_constant_dollars()
    # A place can have some years of a series refused, and others served with a caution.
    listed = [
        {
            (series, place): years
            for series, places in known_wrong(treatment).items()
            for place, years in places.items()
        }
        for treatment in ("refuse", "caution")
    ]
    series_places = {each for of_treatment in listed for each in of_treatment}
    values = _values(
        {series for _, *each in pairs for series in each}
        | {*dollars.values(), _IN_USE, *_OUTPUT}
        | {series for series, _ in series_places}
    )
    problems = unproven(pairs, values, declared=_base_years(), listed=_listed_apart())
    problems += misstated(_listed_places(), found=_stated(pairs, values, dollars=dollars))
    problems += shared_otherwise(
        _listed_currencies(), found=shared_currencies(_national_currencies(), values)
    )
    misnamed = _misnamed()
    problems += renamed(misnamed, _graph_names(misnamed))
    try:
        published = _published(series_places)
        for of_treatment in listed:
            problems += corrected(of_treatment, values, published=published)
    except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
        problems.append(
            f"the figures listed as wrong are not checked: no World Bank answer: {error!r}"
        )
    if problems:
        raise SystemExit("\n".join(problems))


def _base_years() -> dict[tuple[str, str], int | None]:
    """The base year declared for each collection at constant prices in one currency."""
    return {
        (each["collection"], each["currency"]): each.get("base_year")
        for each in tomllib.loads(packaged_series_prices().read_text("utf-8"))["amounts"]
        if each["prices"] == "constant" and "collection" in each
    }


def _listed_places() -> dict[str, dict[str, dict[str, Any]]]:
    """What is listed for each place whose series in local currency are not known to have one base
    year, by collection."""
    return tomllib.loads(packaged_series_prices().read_text("utf-8"))["local_base_years"]


def _listed_apart() -> dict[str, dict[str, LocalBaseYears]]:
    """What is listed of the base years of each of those places, by collection."""
    return {
        collection: {place: each["base_years"] for place, each in places.items()}
        for collection, places in _listed_places().items()
    }


def _in_constant_dollars() -> dict[str, str]:
    """The series in constant US dollars of each one in constant local currency that has one."""
    return tomllib.loads(packaged_series_prices().read_text("utf-8"))["in_constant_dollars"]


def without_dollars(
    place: str, *, dollars: Mapping[str, str], values: Mapping[tuple[str, str], Mapping[str, float]]
) -> list[str]:
    """The series of `dollars`, in constant US dollars, that have no values at `place`, where the one
    in local currency has."""
    return sorted(
        in_dollars
        for local, in_dollars in dollars.items()
        if values.get((local, place)) and not values.get((in_dollars, place))
    )


def _stated(
    pairs: Iterable[tuple[_Group, str, str]],
    values: Mapping[tuple[str, str], Mapping[str, float]],
    *,
    dollars: Mapping[str, str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """What the file states of each place of `places_apart`, by collection: beside the cause, the
    series in constant US dollars that have no values there, or the ones whose base year is checked."""
    compared = _by_place(pairs, values)
    return {
        collection: {
            place: {
                "base_years": each.base_years,
                "reason": each.why,
                **(
                    {
                        "without_constant_dollars": without_dollars(
                            place, dollars=dollars, values=values
                        )
                    }
                    if each.base_years == "differ"
                    else {"checked": _checked(compared[collection, "local"][place])}
                ),
            }
            for place, each in sorted(places.items())
        }
        for collection, places in places_apart(pairs, values).items()
    }


def _checked(held: Mapping[str, _Amounts]) -> list[str]:
    """The series `held` of a place that equal their pair in its base year."""
    year = _base_year(held)
    return sorted(series for series, amounts in held.items() if year in _proven(amounts))


def misstated(
    listed: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    found: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[str]:
    """The places `listed` for the cause that they are `found` for, with other series."""
    return [
        f"{collection}: {place}: {name} is {now[name]}"
        for collection, places in listed.items()
        for place, each in places.items()
        if (now := found.get(collection, {}).get(place, {})).get("base_years") == each["base_years"]
        for name in ("without_constant_dollars", "checked")
        if now.get(name) != each.get(name)
    ]


def _misnamed() -> dict[str, str]:
    """The name in the graph of each series listed as misnamed."""
    listed = tomllib.loads(packaged_series_prices().read_text("utf-8"))["misnamed"]
    return {each["series"]: each["name_in_graph"] for each in listed}


def renamed(misnamed: Mapping[str, str], names: Mapping[str, str]) -> list[str]:
    """The series of `misnamed` that have another name in `names`, the graph's, or none."""
    return [
        f"{series}: listed as misnamed {listed!r}, and its name in the graph is {names.get(series)!r}"
        for series, listed in misnamed.items()
        if names.get(series) != listed
    ]


type _Shared = dict[str, dict[str, int]]
"""The first year of each place that shares a currency, by the unit of that currency."""


def shared_currencies(
    units: Mapping[str, str], values: Mapping[tuple[str, str], Mapping[str, float]]
) -> _Shared:
    """The places that share a currency, given the unit of each one's (`units`), with the first year
    from which its amounts in local currency are in the currency in use there and in the others."""
    members: dict[str, list[str]] = defaultdict(list)
    for place, unit in units.items():
        members[unit].append(place)
    found: _Shared = {}
    for unit, places in sorted(members.items()):
        since = _first_years({place: _rates(place, values) for place in sorted(places)})
        if len(since) > 1:
            found[unit] = since
    return found


@dataclass(frozen=True, slots=True)
class _Rates:
    """The official exchange rate of a place by year (`official`), and the one that its output is
    converted at (`converted`)."""

    official: Mapping[str, float]
    converted: Mapping[str, float]

    def other_currency(self, year: str) -> bool:
        """Whether output is in another currency than the one in use in `year`."""
        return self._far(year) and self._far(str(int(year) - 1))

    def _far(self, year: str) -> bool:
        if not self.official.get(year) or year not in self.converted:
            return False
        return abs(self.converted[year] / self.official[year] - 1) > _OTHER_RATE

    def of(self, year: str) -> float | None:
        return self.official.get(year) or self.converted.get(year)


def _rates(place: str, values: Mapping[tuple[str, str], Mapping[str, float]]) -> _Rates:
    local, dollars = (values.get((series, place), {}) for series in _OUTPUT)
    return _Rates(
        official=values.get((_IN_USE, place), {}),
        converted={year: local[year] / dollars[year] for year in local if dollars.get(year)},
    )


def _first_years(rates: Mapping[str, _Rates]) -> dict[str, int]:
    """The first year from which each place of `rates` has the exchange rate of the others in every
    year up to the last. A place that has another one in the last year is in none."""
    years = {year for each in rates.values() for year in (*each.official, *each.converted)}
    sharing = dict(rates)
    since: dict[str, int] = {}
    for year in sorted(years, reverse=True):
        sharing = {place: each for place, each in sharing.items() if not each.other_currency(year)}
        official = Counter(
            float(f"{rate:.3g}") for each in sharing.values() if (rate := each.official.get(year))
        )
        if not official:
            continue
        common = official.most_common(1)[0][0]
        sharing = {
            place: each
            for place, each in sharing.items()
            if (rate := each.of(year)) is None or abs(rate / common - 1) <= _SAME_RATE
        }
        in_use = [place for place, each in sharing.items() if each.of(year)]
        if len(in_use) < 2:
            break
        since |= dict.fromkeys(in_use, int(year))
    return dict(sorted(since.items()))


def shared_otherwise(listed: Mapping[str, Mapping[str, int]], *, found: _Shared) -> list[str]:
    """The places that share a currency from another year in `found` than is `listed`."""
    return [
        f"{unit}: {place} is listed from {was}, and shares it from {now}"
        for unit in sorted(listed.keys() | found.keys())
        for place in sorted({*listed.get(unit, {}), *found.get(unit, {})})
        if (was := listed.get(unit, {}).get(place)) != (now := found.get(unit, {}).get(place))
    ]


def _listed_currencies() -> _Shared:
    listed = tomllib.loads(packaged_series_prices().read_text("utf-8"))
    return listed["shared_currencies"][_SHARED_BY]


def currency_lines(found: _Shared) -> list[str]:
    """The lines of the file for the places that `shared_currencies` finds."""
    lines = [
        "# The places whose amounts of a collection in current local currency are in the currency of",
        "# others too, each with the first year in which it was the one in use there. The amounts of",
        "# earlier years are of an older currency, converted at one fixed rate.",
    ]
    for unit, places in found.items():
        lines.append(f'[shared_currencies."{_SHARED_BY}"."{unit}"]')
        lines += [*(f'"{place}" = {since}' for place, since in places.items()), ""]
    return [*lines, *_OUTLOOK_CURRENCIES, ""]


def _national_currencies() -> dict[str, str]:
    """The unit of the one national currency of each country, by the graph's `nationalCurrencyOf`."""
    units: list[str] = []
    of: dict[str, set[str]] = defaultdict(set)
    with _graph() as graph:

        def read(nodes: Sequence[str], prop: str, token: str | None = None) -> dict[str, Any]:
            params = [*(("nodes", each) for each in nodes), ("property", prop)]
            params += [("nextToken", token)] if token else []
            return graph.get("/v2/node", params=params).raise_for_status().json()

        token = None
        while True:
            page = read(["CurrencyUnit"], "<-typeOf", token)
            units += [
                node["dcid"] for node in page["data"]["CurrencyUnit"]["arcs"]["typeOf"]["nodes"]
            ]
            token = page.get("nextToken")
            if not token:
                break
        for at in range(0, len(units), 100):
            data = read(units[at : at + 100], "->[nationalCurrencyOf, typeOf]")["data"]
            for unit, held in data.items():
                for node in held.get("arcs", {}).get("nationalCurrencyOf", {}).get("nodes", ()):
                    of[node["dcid"]].add(unit)
    return {
        place: next(iter(named))
        for place, named in of.items()
        if len(named) == 1 and place.startswith("country/")
    }


def corrected(
    listed: Mapping[tuple[str, str], Collection[int]],
    values: Mapping[tuple[str, str], Mapping[str, float]],
    *,
    published: Mapping[tuple[str, str], Mapping[str, float]],
) -> list[str]:
    """The figures `listed` as wrong, by series and place, that agree in `values`, the graph's, with
    those `published`, or that cannot be compared. A `range` is of the years that the graph has."""
    problems = []
    for (series, place), years in listed.items():
        served, own = values.get((series, place), {}), published.get((series, place), {})
        wanted = (
            sorted(served) if isinstance(years, range) else [str(year) for year in sorted(years)]
        )
        compared = [year for year in wanted if year in served and own.get(year)]
        agree = [year for year in compared if abs(served[year] / own[year] - 1) <= _WRONG]
        absent = [year for year in wanted if year not in compared]
        if agree:
            problems.append(f"{series} at {place}: listed as wrong and right in {', '.join(agree)}")
        if absent or not wanted:
            problems.append(
                f"{series} at {place}: nothing to compare in {', '.join(absent) or 'any year'}"
            )
    return problems


def _published(series_places: Iterable[tuple[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    """The World Bank's own figures of each series at its places, by year."""
    places: dict[str, list[str]] = defaultdict(list)
    for series, place in series_places:
        places[series].append(place.removeprefix("country/"))
    found: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    with httpx.Client(timeout=100) as world_bank:
        for series, codes in places.items():
            code = series.removeprefix(_WORLD_BANK).replace("_", ".")
            url = _FIGURES.format(places=";".join(codes), code=code)
            answer = world_bank.get(url, params={"format": "json", "per_page": 20_000})
            _, rows = answer.raise_for_status().json()
            for row in rows:
                if row["value"] is not None:
                    found[series, f"country/{row['countryiso3code']}"][row["date"]] = row["value"]
    return found


def _pairs() -> list[tuple[tuple[str, str], str, str]]:
    """Each variable at constant prices whose base year a pair at current prices proves, by the
    collection and currency it is declared in."""
    found = []
    for each in tomllib.loads(packaged_series_prices().read_text("utf-8"))["amounts"]:
        if each["prices"] != "constant" or "collection" not in each:
            continue
        for series in each["series"]:
            if series in _NO_PAIR:
                continue
            real, pair = _UN_PAIRS.get(series) or (
                series,
                re.sub("_K(D|N)$", lambda end: "_CD" if end[1] == "D" else "_CN", series),
            )
            found.append(((each["collection"], each["currency"]), real, pair))
    return found


type _Group = tuple[str, str]
"""A collection and the currency its series are in."""
type _Amounts = tuple[Mapping[str, float], Mapping[str, float]]
"""The values of a series at constant prices and those of its pair at current prices, by year."""


def _by_place(
    pairs: Iterable[tuple[_Group, str, str]],
    values: Mapping[tuple[str, str], Mapping[str, float]],
) -> dict[_Group, dict[str, dict[str, _Amounts]]]:
    """The series of each group at each place where they and their pairs have a year in common."""
    places = sorted({place for _, place in values})
    found: dict[_Group, dict[str, dict[str, _Amounts]]] = defaultdict(lambda: defaultdict(dict))
    for group, series, pair in pairs:
        for place in places:
            real, nominal = (values.get((each, place), {}) for each in (series, pair))
            if any(nominal.get(year) for year in real):
                found[group][place][series] = (real, nominal)
    return found


def _proven(amounts: _Amounts) -> set[str]:
    """The years in which a series equals its pair, one of which is its base year."""
    real, nominal = amounts
    return {
        year
        for year, value in real.items()
        if nominal.get(year) and abs(value / nominal[year] - 1) < _ROUNDING
    }


def _base_year(held: Mapping[str, _Amounts]) -> str | None:
    """The year in which the most of the series `held` of a place equal their pair, `None` where none
    does in any year."""
    counts = Counter(year for amounts in held.values() for year in _proven(amounts))
    return max(counts, key=lambda year: (counts[year], year), default=None)


@dataclass(frozen=True, slots=True)
class Apart:
    """What is known of the base years of a place whose series are not shown to have one, and why."""

    base_years: LocalBaseYears
    why: str


def apart(held: Mapping[str, _Amounts], *, year: str | None) -> Apart | None:
    """Why the series `held` of a place are not shown to share the base `year`, `None` where they are.
    They have several where two series or more share another one, or more than `_SINGLE_FAULTS` are
    `_FAR` from their pair in it. A single series that equals its pair in another year does so by
    chance. It cannot be checked where no year is proven, or more than `_UNCOMPARED` of the series
    have no values in it."""
    if year is None:
        return Apart("not_checked", "no base year is proven")
    others = Counter(
        each
        for amounts in held.values()
        if year not in (proven := _proven(amounts))
        for each in proven
    )
    if others and others.most_common(1)[0][1] > 1:
        years = sorted((year, others.most_common(1)[0][0]))
        return Apart("differ", f"base years {' and '.join(years)}")
    far = [
        series
        for series, (real, nominal) in held.items()
        if year in real and nominal.get(year) and abs(real[year] / nominal[year] - 1) >= _FAR
    ]
    if len(far) > _SINGLE_FAULTS:
        return Apart("differ", f"{len(far)} series are far from their pair in the base year {year}")
    lacking = [
        series
        for series, (real, nominal) in held.items()
        if year not in real or not nominal.get(year)
    ]
    if len(lacking) > _UNCOMPARED * len(held):
        why = f"{len(lacking)} of {len(held)} series cannot be compared in the base year {year}"
        return Apart("not_checked", why)
    return None


def places_apart(
    pairs: Iterable[tuple[_Group, str, str]],
    values: Mapping[tuple[str, str], Mapping[str, float]],
) -> dict[str, dict[str, Apart]]:
    """The places whose series in local currency are not shown to have one base year, each with why
    (`apart`), by collection."""
    return {
        collection: {
            place: why
            for place, held in places.items()
            if (why := apart(held, year=_base_year(held))) is not None
        }
        for (collection, kind), places in _by_place(pairs, values).items()
        if kind == "local"
    }


def unproven(
    pairs: Sequence[tuple[_Group, str, str]],
    values: Mapping[tuple[str, str], Mapping[str, float]],
    *,
    declared: Mapping[_Group, int | None],
    listed: Mapping[str, Mapping[str, LocalBaseYears]],
) -> list[str]:
    """What keeps `values`, by variable and place, from proving the base year `declared` for each
    collection, and in local currency one for each place that is not `listed`: the series that no
    place compares, those that equal their pair in the base year at fewer than half of the places, and
    the places whose series are not shown to share one. A `listed` place whose series are, or that is
    listed for the other cause, is named too."""
    problems = []
    compared = _by_place(pairs, values)
    for (collection, kind), series, pair in pairs:
        if not any(series in held for held in compared[collection, kind].values()):
            problems.append(f"{collection}, {kind}: no values of {series} and {pair} to compare")
    for (collection, kind), places in sorted(compared.items()):
        group = f"{collection}, {kind}"
        local, stated = kind == "local", declared.get((collection, kind))
        if not local and stated is None:
            problems.append(f"{group}: no base year is declared")
            continue
        known = listed.get(collection, {}) if local else {}
        years = {
            place: _base_year(held) if local else str(stated) for place, held in places.items()
        }
        tally: dict[str, list[bool]] = defaultdict(list)
        for place, held in sorted(places.items()):
            year = years[place]
            in_year = {
                series: amounts
                for series, amounts in held.items()
                if year in amounts[0] and amounts[1].get(year)
            }
            if place not in known:
                for series, amounts in in_year.items():
                    tally[series].append(year in _proven(amounts))
            why = apart(held, year=year) if local or in_year else None
            if why and not local and why.base_years == "not_checked":
                # In dollars the year is the one that the publisher states for every place.
                why = None
            if why and known.get(place) != why.base_years:
                problems.append(f"{group}: {place}: {why.why} ({why.base_years})")
            elif place in known and not why:
                problems.append(f"{group}: {place} is listed, and its series share {year}")
        problems += [
            f"{group}: {place} is listed, and has no values to compare"
            for place in sorted(known.keys() - places.keys())
        ]
        problems += [
            f"{group}: {series} has another base year at {found.count(False)} of {len(found)} places"
            for series, found in sorted(tally.items())
            if 2 * sum(found) < len(found)
        ]
        print(f"{group}: base year {stated or 'of each place'}, {len(places)} places compared")
    return problems


def _graph() -> httpx.Client:
    token = os.environ.get("SEARCH_GRAPH_TOKEN")
    return httpx.Client(
        base_url=f"{os.environ['SEARCH_GRAPH_BASE'].rstrip('/')}/core/api",
        headers={"x-graph-token": token} if token else {},
        auth=cloud_run_auth(),
        timeout=100,
    )


def _graph_names(series: Iterable[str]) -> dict[str, str]:
    """The graph's name of each of `series` that has one."""
    params = [*(("nodes", each) for each in series), ("property", "->[name]")]
    with _graph() as graph:
        data = graph.get("/v2/node", params=params).raise_for_status().json()["data"]
    return {
        each: nodes[0]["value"]
        for each, held in data.items()
        if (nodes := held.get("arcs", {}).get("name", {}).get("nodes"))
    }


def _values(series: set[str]) -> dict[tuple[str, str], dict[str, float]]:
    """The served values of `series` at every country, by year."""
    found: dict[tuple[str, str], dict[str, float]] = {}
    with _graph() as dfo, httpx.Client(base_url=UN_BASE_URL.rstrip("/"), timeout=100) as un:
        for client, of_un in ((dfo, False), (un, True)):
            wanted = sorted(each for each in series if each.startswith("undata/") is of_un)
            for at in range(0, len(wanted), 8):
                # The UN's deployment answers observations by GET alone.
                params = [
                    ("date", ""),
                    *(("variable.dcids", each) for each in wanted[at : at + 8]),
                    ("entity.expression", _COUNTRIES),
                    *(("select", each) for each in ("variable", "entity", "date", "value")),
                ]
                response = client.get("/v2/observation", params=params).raise_for_status()
                for variable, held in response.json()["byVariable"].items():
                    for place, served in held.get("byEntity", {}).items():
                        if facets := served.get("orderedFacets"):
                            rows = facets[0]["observations"]
                            found[variable, place] = {row["date"]: row["value"] for row in rows}
    return found


def local_base_years(found: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[str]:
    """The lines of the file for the places that `_stated` finds."""
    lines = [
        "# The places whose series of a collection in constant local currency are not shown to have one",
        "# base year by their served values. Where they differ, a series matches itself alone, and the",
        "# series in constant US dollars with no values there are listed. Where that is not checked, for",
        "# lack of values, the series that do have the base year are listed, and any other is combined",
        "# with a caution.",
    ]
    for collection, places in found.items():
        for place, each in places.items():
            lines.append(f'[local_base_years."{collection}"."{place}"]')
            for name, stated in each.items():
                if isinstance(stated, str) or not stated:
                    lines.append(f"{name} = {json.dumps(stated)}")
                else:
                    lines += [f"{name} = [", *(f'  "{of}",' for of in stated), "]"]
            lines.append("")
    return lines


def main(build: Path, world_bank: Path) -> None:
    served = {part for family in runtime_rules().working.families for part in _parts(family)}
    listed = {
        _WORLD_BANK + each["id"].replace(".", "_"): each["name"]
        for each in json.loads(world_bank.read_text("utf-8"))[1]
    }
    found: dict[SeriesAmount, set[str]] = defaultdict(set)
    found[SeriesAmount("not_known", "not_known")] = served.intersection(_NOT_KNOWN)
    for in_currency, variables in _WHO.items():
        found[SeriesAmount(in_currency, "not_known")] |= {
            each for each in variables if each.replace("who/", "WHO_") in served
        }
    no_amount = set(served & _GROWTH_RATES)
    base_years: dict[SeriesAmount, set[str]] = defaultdict(set)
    by_unit = {
        series: SeriesAmount(*stated) for stated, every in _BY_UNIT.items() for series in every
    }
    in_graph: dict[str, str] = {}
    for series, title in titles(build):
        if series not in served:
            continue
        in_graph[series] = title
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
    if unstated := {
        amount
        for amount in found
        if amount.collection
        and (amount.prices, amount.currency == "local") == ("constant", False)
        and amount not in base_years
    }:
        raise SystemExit(f"a collection has no base year: {unstated}")
    lines = [
        _HEADER,
        "# Series of no amount, whose titles name a currency or which the registry gives prices.",
        "not_money = [",
    ]
    lines += [*(f'  "{each}",' for each in sorted(no_amount)), "]", ""]
    lines += [
        "# In a collection by their publisher's own list, since no served values prove their",
        "# base year:",
        *(f"#   {each}" for each in sorted(_NO_PAIR)),
        "",
        "# Local currency for one unit of each currency.",
        "[exchange_rates]",
        *(f'"{series}" = "{into}"' for series, into in _RATES.items()),
        "",
        "# The series of the same measure in current US dollars.",
        "[in_current_dollars]",
        *(
            f'"{series}" = "{pair}"'
            for series in sorted({each for every in found.values() for each in every})
            if (pair := in_current_dollars(series, listed=listed)) in served and pair != series
        ),
        "",
        "# The series of the same measure in constant US dollars, of those in constant local currency.",
        "[in_constant_dollars]",
        *(
            f'"{series}" = "{pair}"'
            for series in sorted({each for every in found.values() for each in every})
            if (pair := in_constant_dollars(series, listed=listed)) in served
        ),
        "",
    ]
    for amount, series in sorted(found.items(), key=lambda each: str(each[0])):
        lines += ["[[amounts]]", f'currency = "{amount.currency}"', f'prices = "{amount.prices}"']
        lines += [f'collection = "{amount.collection}"'] if amount.collection else []
        if amount.collection and amount.prices == "constant" and amount.currency != "local":
            lines += [f"base_year = {year}" for year in base_years[amount]]
        lines += ["series = [", *(f'  "{each}",' for each in sorted(series)), "]", ""]
    lines += [
        "# Series whose name in the graph states another base year than their amounts are at, with",
        "# the name in their publisher's own list.",
    ]
    for amount, every in found.items():
        for series in sorted(every) if amount in base_years and amount.currency != "local" else ():
            year = _BASE_YEAR.search(in_graph[series])
            if series in listed and year and year[1] not in base_years[amount]:
                code = series.removeprefix(_WORLD_BANK).replace("_", ".")
                lines += [
                    "[[misnamed]]",
                    f'series = "{series}"',
                    f"name_in_graph = {json.dumps(in_graph[series])}",
                    f"name = {json.dumps(listed[series])}",
                    f'source = "{_INDICATOR}{code}"',
                    "",
                ]
    file = Path(str(packaged_series_prices()))
    kept = _KNOWN_WRONG.search(file.read_text("utf-8"))
    if kept is None:
        raise SystemExit("the file lists no figures known to be wrong")
    lines += [kept[0], ""]
    file.write_text("\n".join(lines).rstrip() + "\n", "utf-8")
    pairs = _pairs()
    dollars = _in_constant_dollars()
    values = _values(
        {series for _, *each in pairs for series in each} | {*dollars.values(), _IN_USE, *_OUTPUT}
    )
    lines += currency_lines(shared_currencies(_national_currencies(), values))
    lines += local_base_years(_stated(pairs, values, dollars=dollars))
    file.write_text("\n".join(lines).rstrip() + "\n", "utf-8")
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
