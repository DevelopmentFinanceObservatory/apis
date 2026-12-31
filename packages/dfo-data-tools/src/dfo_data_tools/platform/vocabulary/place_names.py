"""The one name of each place that the graph and resolvekit name differently, or by a name its
country has given up.

Each is the United Nations' English short name (UNTERM and M49), without its bracketed form of
government, and with the full name where the short one is two places' ("Congo") or a region's
("Micronesia"). The graph's labels (`datacommons.graph.wire.arcs.display_name`) and the resolver's
both read it, so a file and a sentence name a place alike. A place left out has one name in both.
Every former name still finds its place, since resolvekit matches it.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

PLACE_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "country/BHS": "Bahamas",
        "country/CCK": "Cocos (Keeling) Islands",
        "country/CHN": "China",
        "country/CIV": "Côte d'Ivoire",
        "country/COD": "Democratic Republic of the Congo",
        "country/COG": "Republic of the Congo",
        "country/CPV": "Cabo Verde",
        "country/CYP": "Cyprus",
        "country/CZE": "Czechia",
        "country/FLK": "Falkland Islands (Malvinas)",
        "country/FSM": "Federated States of Micronesia",
        "country/GMB": "Gambia",
        "country/MAF": "Saint Martin (French part)",
        "country/MKD": "North Macedonia",
        "country/MMR": "Myanmar",
        "country/PSE": "State of Palestine",
        "country/SHN": "Saint Helena",
        "country/SWZ": "Eswatini",
        "country/TLS": "Timor-Leste",
        "country/TUR": "Türkiye",
        "country/UMI": "United States Minor Outlying Islands",
        "country/USA": "United States",
        "country/VIR": "United States Virgin Islands",
        "CentralAmerica": "Central America",
        "EasternEurope": "Eastern Europe",
        "SouthEasternAsia": "South-eastern Asia",
        "undata-geo/G00406000": "Organisation for Economic Co-operation and Development",
    }
)
"""The name of each such place, by dcid."""


def place_name[Name: str | None](dcid: str, other: Name) -> str | Name:
    """The reviewed name of `dcid`, or `other` where it needs none."""
    return PLACE_NAMES.get(dcid, other)
