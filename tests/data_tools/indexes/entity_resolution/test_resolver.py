"""EntityResolver tests use resolvekit's composed pack and a fresh FakeGraphLookup per test.

Graph names differ from pack names to check that resolved names come from resolvekit.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import time
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import cast

import pytest
from cachetools import TLRUCache
from resolvekit import ResolutionContext, ResolutionStatus
from resolvekit.core.model.result import CandidateSummary

from dfo_data_tools.indexes.binding.release import bound_release, current_release, current_views
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.group_wordings import normalize_key as _normalize_key
from dfo_data_tools.indexes.entity_resolution.pack import (
    pack,
)
from dfo_data_tools.indexes.entity_resolution.pack.entities import ReleaseEntities
from dfo_data_tools.indexes.entity_resolution.pack.membership import UnknownMembership
from dfo_data_tools.indexes.entity_resolution.pack.regions import identity_to_dcid
from dfo_data_tools.indexes.entity_resolution.resolver import (
    QUERY_ALIASES,
    EntityResolver,
    GateOutcome,
    resolve_batch_job,
    ttu,
    without_article_and_punctuation,
)
from dfo_data_tools.indexes.entity_resolution.shared import SharedResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    ADMITTED_TYPES,
    DEFAULT_KINDS,
    Ambiguous,
    Group,
    KindIndex,
    Matched,
    NotFound,
    NotHeld,
    Resolved,
)
from dfo_data_tools.platform.generation.config import (
    GRAPH_CACHE_MAX_AGE_SECONDS,
    GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
)
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY
from tests.data_tools.indexes.entity_resolution.conftest import FakeGraphLookup

_UNUSED_GRAPH_NAME = ("graph-name-should-not-be-used",)


def _labels(result: NotFound) -> tuple[str, ...]:
    """A `NotFound`'s near matches by name, as a person reads them."""
    return tuple(entity.name for entity in result.near_matches)


def _run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize(
    ("text", "dcid", "name"),
    [
        ("Kenya", "country/KEN", "Kenya"),
        ("France", "country/FRA", "France"),
        ("Türkiye", "country/TUR", "Türkiye"),
        ("Côte d'Ivoire", "country/CIV", "Côte d'Ivoire"),
        ("Kenia", "country/KEN", "Kenya"),
        ("UK", "country/GBR", "United Kingdom"),
        ("DRC", "country/COD", "Democratic Republic of the Congo"),
        # Both names include the article in resolvekit's country pack.
        ("the Gambia", "country/GMB", "Gambia"),
        ("the Netherlands", "country/NLD", "Netherlands"),
        # AU is Australia's ISO 3166 alpha-2 code in the country pack.
        ("AU", "country/AUS", "Australia"),
    ],
)
def test_country_listed_alias_resolves(shared_resolver, text: str, dcid: str, name: str):
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Resolved), (text, result)
    assert result.entity.dcid == dcid
    assert result.entity.kind == "country"
    assert result.entity.graph_type == "Country"
    assert result.entity.name == name


def test_africa_resolves_continent_via_region_map(shared_resolver):
    graph = FakeGraphLookup(
        nodes={"africa": {"typeOf": ("Continent",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Africa"]))

    assert isinstance(result, Resolved)
    assert result.entity.dcid == "africa"
    assert result.entity.kind == "continent"
    assert result.entity.name == "Africa"


def test_sub_saharan_africa_resolves_subregion_via_region_map(shared_resolver):
    graph = FakeGraphLookup(
        nodes={"SubSaharanAfrica": {"typeOf": ("UNGeoRegion",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Sub-Saharan Africa"]))

    assert isinstance(result, Resolved)
    assert result.entity.dcid == "SubSaharanAfrica"
    assert result.entity.kind == "subregion"
    assert result.entity.name == "Sub-Saharan Africa"


def test_central_africa_resolves_subregion_via_query_alias(shared_resolver):
    """The alias maps Central Africa to Middle Africa, whose resolvekit score is 0.868.

    The country alias scores 0.935.
    """
    dcid = identity_to_dcid("m49/017")
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": ("UNGeoRegion",), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    results = _run(resolver.resolve(["Central Africa", "central  africa"]))

    for result in results:
        assert isinstance(result, Resolved), result
        assert result.entity.dcid == dcid
        assert result.entity.kind == "subregion"
        assert result.entity.name == "Middle Africa"


def test_central_african_republic_still_resolves_country(shared_resolver):
    graph = FakeGraphLookup(
        nodes={"country/CAF": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Central African Republic"]))

    assert isinstance(result, Resolved)
    assert result.entity.dcid == "country/CAF"
    assert result.entity.kind == "country"
    assert result.entity.name == "Central African Republic"


@pytest.mark.parametrize(
    ("text", "dcid", "kind"),
    [
        ("East Africa", "EasternAfrica", "subregion"),
        ("West Africa", "WesternAfrica", "subregion"),
        ("North Africa", "NorthernAfrica", "subregion"),
        ("Southern Africa", "SouthernAfrica", "subregion"),
        ("South Asia", "SouthernAsia", "subregion"),
        ("Southeast Asia", "SouthEasternAsia", "subregion"),
        ("Central America", "CentralAmerica", "subregion"),
        ("Latin America", "LatinAmericaAndCaribbean", "subregion"),
        ("Middle East", "WesternAsia", "subregion"),
        ("Caribbean", "Caribbean", "subregion"),
        ("Oceania", "oceania", "continent"),
        ("Sub-Saharan Africa", "SubSaharanAfrica", "subregion"),
    ],
)
def test_other_region_style_queries_resolve_without_a_table_entry(
    shared_resolver, text: str, dcid: str, kind: str
):
    """Each form resolves to its intended region without a query_aliases.json entry."""
    assert _normalize_key(text) not in QUERY_ALIASES, text
    graph_type = "Continent" if kind == "continent" else "UNGeoRegion"
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": (graph_type,), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Resolved), (text, result)
    assert result.entity.dcid == dcid
    assert result.entity.kind == kind


@pytest.mark.parametrize(
    ("text", "dcid", "kind"),
    [
        ("African countries", "africa", "continent"),
        ("countries in Africa", "africa", "continent"),
        ("Asian countries", "asia", "continent"),
        ("Sub-Saharan African countries", "SubSaharanAfrica", "subregion"),
        ("Latin American countries", "LatinAmericaAndCaribbean", "subregion"),
        ("African nations", "africa", "continent"),
        # So does one opened by words that ask for each member, or by their number.
        ("every country in Africa", "africa", "continent"),
        ("each of the 54 countries in Africa", "africa", "continent"),
        ("54 countries in Africa", "africa", "continent"),
        ("all 54 African countries", "africa", "continent"),
        # An answer's own words for the region.
        ("the 60 countries and territories in Africa", "africa", "continent"),
        ("African countries and territories", "africa", "continent"),
        ("every country and territory in Africa", "africa", "continent"),
        ("any country in Sub-Saharan Africa", "SubSaharanAfrica", "subregion"),
    ],
)
def test_a_region_wording_resolves_to_the_regions_members(
    shared_resolver, text: str, dcid: str, kind: str
):
    """A continent or subregion's generated wording reads as its members."""
    graph_type = "Continent" if kind == "continent" else "UNGeoRegion"
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": (graph_type,), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Resolved), (text, result)
    assert (result.entity.dcid, result.entity.kind, result.reading) == (dcid, kind, "members")


@pytest.mark.parametrize(
    "text",
    [
        "10 countries in Africa",
        "every landlocked country in Africa",
        "every country in Kenya",
        "every DAC country",
        "every country",
        "54 countries",
    ],
)
def test_counting_words_name_no_members_of_another_set(shared_resolver, text: str):
    """Another number, a narrower set, a set that reads as itself, and no set at all."""
    resolver = EntityResolver(graph=FakeGraphLookup(nodes={}), shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, NotFound), (text, result)


def _resolve_each_on_shared_thread(resolver, texts):
    context = ResolutionContext(entity_types=ADMITTED_TYPES)
    return {
        text: resolver.resolve(text, as_result=True, context=context, include_entity=True)
        for text in texts
    }


def _members_of_on_shared_thread(resolver, group):
    return resolver.members_of(group)


def test_query_aliases_keys_are_normalized_and_values_resolve_in_the_pack(shared_resolver):
    """Alias keys are normalized, and each row names a canonical pack name. Calls use the resolver thread."""
    raw_aliases = json.loads(pack.query_aliases_path().read_text(encoding="utf-8"))
    assert raw_aliases
    for key in raw_aliases:
        assert key == _normalize_key(key), key

    results = shared_resolver.run(
        _resolve_each_on_shared_thread,
        shared_resolver.resolver,
        [row["name"] for row in raw_aliases.values()],
    ).result()

    for value, result in results.items():
        assert result.status != ResolutionStatus.ERROR, (value, result)
        assert any(c.canonical_name == value for c in result.candidates), (value, result)


@pytest.mark.parametrize(
    ("text", "dcid", "name"),
    [
        ("African Development Bank", "AfricanDevelopmentBank", "African Development Bank"),
        ("AfDB", "AfricanDevelopmentBank", "African Development Bank"),
        ("IDA", "InternationalDevelopmentAssociation", "International Development Association"),
        ("EU Institutions", "EuropeanUnionInstitutions", "European Union institutions"),
        ("Asian Development Bank", "AsianDevelopmentBank", "Asian Development Bank"),
        # `SAME_ENTITY` folds the base-schema node into the one the IDS series name.
        ("AFC", "AfricaFinanceCorporation", "Africa Finance Corporation"),
        ("Africa Finance Corporation", "AfricaFinanceCorporation", "Africa Finance Corporation"),
        ("World Bank Group", "WorldBankGroup", "World Bank Group"),
        # Resolvekit generates no candidate for these stored aliases; the pack's alias index does.
        (
            "OAPEC",
            "OrganizationOfArabPetroleumExportingCountries",
            "Organization of Arab Petroleum Exporting Countries",
        ),
        ("C&A Foundation", "LaudesFoundation", "Laudes Foundation"),
        ("Omidyar Network Fund, Inc.", "OmidyarNetwork", "Omidyar Network"),
        (
            "Latin American Agribusiness Dev. Corp.",
            "LatinAmericanAgribusinessDevelopmentCorporation",
            "Latin American Agribusiness Development Corporation",
        ),
        (
            "African Export\u2013Import Bank",
            "AfricanExportImportBank",
            "African Export-Import Bank",
        ),
        ("Charity Projects Ltd", "ComicRelief", "Comic Relief"),
        ("Inter-American Investment Corporation", "IDBInvest", "IDB Invest"),
        # Without the alias index this canonical name parsed as the UN's member group.
        (
            "Joint United Nations Programme on HIV/AIDS",
            "JointUnitedNationsProgrammeOnHIVAIDS",
            "Joint United Nations Programme on HIV/AIDS",
        ),
    ],
)
def test_organisation_listed_alias_resolves(shared_resolver, text: str, dcid: str, name: str):
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Resolved), (text, result)
    assert result.entity.dcid == dcid
    assert result.entity.kind == "organisation"
    assert result.entity.name == name


@pytest.mark.parametrize(
    ("text", "dcid", "graph_type", "name"),
    [
        # The stored alias keeps its comma; the org normalizer strips punctuation.
        (
            "Africa, regional",
            "DACAfricaUnallocated",
            "DACRecipientUnallocatedByCountry",
            "Africa, unallocated by country (DAC)",
        ),
        (
            "other multilaterals",
            "DACOtherMultilaterals",
            "DACUnspecifiedParty",
            "other multilaterals (DAC)",
        ),
    ],
)
def test_dac_residual_resolves_aggregate(
    shared_resolver, text: str, dcid: str, graph_type: str, name: str
):
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": (graph_type,), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Resolved), (text, result)
    assert result.entity.dcid == dcid
    assert result.entity.kind == "aggregate"
    assert result.entity.name == name


def test_official_donors_resolve_as_a_graph_confirmed_aggregate(shared_resolver):
    graph = FakeGraphLookup(
        nodes={
            "DACOfficialDonors": {
                "typeOf": ("DACGroup",),
                "name": _UNUSED_GRAPH_NAME,
            }
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver, code_index=get_index)

    aliases = _run(
        resolver.resolve(["official donors", "official donors (DAC)"], kinds={"aggregate"})
    )
    assert aliases == _run(
        resolver.resolve(["official donors", "official donors (DAC)"], kinds={"aggregate"})
    )
    (wrong_kind,) = _run(resolver.resolve(["official donors"], kinds={"organisation"}))

    assert all(isinstance(result, Resolved) for result in aliases)
    assert {result.entity.dcid for result in aliases} == {"DACOfficialDonors"}
    assert all(result.entity.kind == "aggregate" for result in aliases)
    assert graph.node_arcs_many_calls == [
        (("DACOfficialDonors",), ("typeOf", "name")),
        (("DACOfficialDonors",), ("typeOf", "name")),
    ]
    assert isinstance(wrong_kind, NotFound)

    (dac_members,) = _run(resolver.resolve(["DAC members"]))
    assert isinstance(dac_members, Group)


class _IndexWithoutParties:
    """The fixture index under another content hash, declaring no party kinds."""

    def __init__(self) -> None:
        self._index = get_index()
        self.stamp = dataclasses.replace(self._index.stamp, content_hash="another-index")

    def is_code_system(self, dcid: str) -> bool:
        return self._index.is_code_system(dcid)

    def code_by_dcid(self, dcid: str) -> object | None:
        return self._index.code_by_dcid(dcid)

    def system_of_code(self, dcid: str) -> str | None:
        return self._index.system_of_code(dcid)

    def party_kind_of(self, dcid: str, types: Iterable[str]) -> str | None:
        return None


def test_a_resolution_is_cached_under_the_code_index_it_was_classed_by(shared_resolver):
    """The index the resolver reads can change between calls, as a graph release swap
    replaces it. A text resolved under one index is resolved again under another, and the
    first index's entry still serves it."""
    graph = FakeGraphLookup(
        nodes={"DACOfficialDonors": {"typeOf": ("DACGroup",), "name": _UNUSED_GRAPH_NAME}}
    )
    packaged, without_parties = get_index(), _IndexWithoutParties()
    current: list[KindIndex] = [packaged]
    resolver = EntityResolver(graph=graph, shared=shared_resolver, code_index=lambda: current[0])

    (first,) = _run(resolver.resolve(["official donors"]))
    current[0] = without_parties
    (swapped,) = _run(resolver.resolve(["official donors"]))
    current[0] = packaged
    (again,) = _run(resolver.resolve(["official donors"]))

    assert isinstance(first, Resolved) and first.entity.kind == "aggregate"
    assert isinstance(swapped, Resolved) and swapped.entity.kind != "aggregate"
    assert again == first
    assert len(graph.node_arcs_many_calls) == 2


def test_a_resolution_is_cached_under_the_entity_records_of_the_bound_release(shared_resolver):
    """Two releases can share the code index and the generation stamp and still hold other
    entity records. A text cached as unknown under the release without a record resolves
    under the release that adds it."""
    release = current_release()
    without = dataclasses.replace(
        release,
        views=dataclasses.replace(
            release.views,
            entities=ReleaseEntities(
                records=tuple(
                    r for r in release.views.entities.records if r.dcid != "SwedishPostcodeLottery"
                ),
                digest="without-postcode-lottery",
            ),
        ),
    )
    graph = FakeGraphLookup(
        nodes={"SwedishPostcodeLottery": {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver, code_index=get_index)

    with bound_release(without):
        (before,) = _run(resolver.resolve(["Swedish Postcode Lottery"]))
    (after,) = _run(resolver.resolve(["Swedish Postcode Lottery"]))

    assert isinstance(before, NotFound)
    assert isinstance(after, Resolved) and after.entity.dcid == "SwedishPostcodeLottery"


class _PackBuildWaitsForTheLoop:
    """`shared` whose `pack` waits, as a build does, until another coroutine on the caller's
    loop has run."""

    def __init__(self, shared: SharedResolver, loop_ran: threading.Event) -> None:
        self._shared = shared
        self._loop_ran = loop_ran

    def pack(self):
        assert self._loop_ran.wait(timeout=5), "the pack was built on the event loop"
        return self._shared.pack()

    def __getattr__(self, name: str):
        return getattr(self._shared, name)


@pytest.mark.parametrize(
    "read",
    [
        lambda resolver: resolver.resolve(["Kenya"]),
        lambda resolver: resolver.group_node_dcids(),
        lambda resolver: resolver.is_exact_registered_name("International Monetary Fund"),
    ],
    ids=["resolve", "group_node_dcids", "is_exact_registered_name"],
)
def test_a_pack_build_leaves_the_event_loop_free(shared_resolver, read):
    loop_ran = threading.Event()
    graph = FakeGraphLookup(nodes={"country/KEN": {"typeOf": ("Country",), "name": ("Kenya",)}})
    resolver = EntityResolver(
        graph=graph,
        shared=cast(SharedResolver, _PackBuildWaitsForTheLoop(shared_resolver, loop_ran)),
    )

    async def other_coroutine() -> None:
        loop_ran.set()

    async def both():
        return await asyncio.gather(read(resolver), other_coroutine())

    _run(both())


def test_official_donors_requires_its_graph_node(shared_resolver):
    graph = FakeGraphLookup()
    resolver = EntityResolver(graph=graph, shared=shared_resolver, code_index=get_index)

    (result,) = _run(resolver.resolve(["official donors"]))

    assert isinstance(result, NotHeld)
    assert len(graph.node_arcs_many_calls) == 1


@pytest.mark.parametrize(
    ("code", "dcid", "graph_type", "graph_name", "kind", "name"),
    [
        (
            "20005",
            "DACOfficialDonors",
            "DACGroup",
            _UNUSED_GRAPH_NAME[0],
            "aggregate",
            "official donors (DAC)",
        ),
        # A total that holds a group lists only its codes, so it takes its graph name.
        ("20001", "DACCountriesTotal", "DACGroup", "DAC countries", "aggregate", "DAC countries"),
        (
            "20006",
            "DACNonDACCountries",
            "DACGroup",
            "non-DAC countries (DAC)",
            "aggregate",
            "non-DAC countries (DAC)",
        ),
        ("20003", "GroupOfSeven", "Grouping", "Group of Seven", "group", "Group of Seven"),
    ],
)
def test_dac_code_resolves_to_the_total_it_names(
    shared_resolver, code: str, dcid: str, graph_type: str, graph_name: str, kind: str, name: str
):
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": (graph_type,), "name": (graph_name,)}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver, code_index=get_index)

    (result,) = _run(resolver.resolve([code]))

    assert isinstance(result, Resolved), (code, result)
    assert result.entity.dcid == dcid
    assert result.entity.kind == kind
    assert result.entity.name == name
    assert result.matched is not None
    assert result.matched.matched_as == "code"


def test_world_bank_ambiguous_between_ibrd_and_ida(shared_resolver):
    ibrd = "InternationalBankForReconstructionAndDevelopment"
    ida = "InternationalDevelopmentAssociation"
    graph = FakeGraphLookup(
        nodes={
            ibrd: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
            ida: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["World Bank"]))

    assert isinstance(result, Ambiguous)
    dcids = [c.dcid for c in result.candidates]
    assert set(dcids) == {ibrd, ida}
    assert len(dcids) == 2
    assert all(c.kind == "organisation" for c in result.candidates)


@pytest.mark.parametrize(
    ("text", "dcid", "name"),
    [
        ("IMF", "InternationalMonetaryFund", "International Monetary Fund"),
        ("WHO", "WorldHealthOrganization", "World Health Organization"),
        ("UN agencies", "DACUnitedNations", "United Nations entities (DAC)"),
        ("UN entities", "DACUnitedNations", "United Nations entities (DAC)"),
        ("the UN agencies", "DACUnitedNations", "United Nations entities (DAC)"),
        ("United Nations agencies", "DACUnitedNations", "United Nations entities (DAC)"),
        ("United Nations entities", "DACUnitedNations", "United Nations entities (DAC)"),
        ("multilaterals", "DACMultilaterals", "multilaterals (DAC)"),
        ("multilateral organisations", "DACMultilaterals", "multilaterals (DAC)"),
        ("multilateral agencies", "DACMultilaterals", "multilaterals (DAC)"),
        ("multilateral institutions", "DACMultilaterals", "multilaterals (DAC)"),
        ("multilateral donors", "DACMultilaterals", "multilaterals (DAC)"),
        ("private donors", "DACPrivateDonors", "private donors (DAC)"),
        ("All Donors, Total", "DACOfficialDonors", "official donors (DAC)"),
        ("all official donors", "DACOfficialDonors", "official donors (DAC)"),
        ("all recipients", "DACAllRecipients", "all recipients (DAC)"),
        ("Total Recipients", "DACAllRecipients", "all recipients (DAC)"),
        ("developing countries", "DACDevelopingCountries", "developing countries (DAC)"),
        ("all developing countries", "DACDevelopingCountries", "developing countries (DAC)"),
        ("Developing Countries, Total", "DACDevelopingCountries", "developing countries (DAC)"),
        (
            "regional development banks",
            "DACRegionalDevelopmentBanks",
            "regional development banks (DAC)",
        ),
        (
            "other multilateral organisations",
            "DACOtherMultilateralOrganisations",
            "other multilateral organisations (DAC)",
        ),
        ("EU members of the DAC", "DACEUMembers", "DAC EU members"),
    ],
)
def test_curated_acronym_resolves_to_the_pinned_parent(
    shared_resolver, text: str, dcid: str, name: str
):
    graph = FakeGraphLookup(nodes={dcid: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Resolved), (text, result)
    assert result.entity.dcid == dcid
    assert result.entity.name == name


@pytest.mark.parametrize(
    ("text", "kind", "dcid"),
    [
        ("ODA recipients", NotFound, None),
        ("low and middle income countries", NotFound, None),
        ("Developing countries unspecified", Resolved, "DACBilateralUnallocated"),
        ("least developed countries", Group, "groups/UN.LDC"),
        ("landlocked developing countries", Group, "groups/UN.LLDC"),
        ("small island developing states", Group, "groups/UN.SIDS"),
    ],
)
def test_a_developing_countries_neighbour_keeps_its_own_reading(
    shared_resolver, text: str, kind: type, dcid: str | None
):
    """The developing countries' total takes only its own names. "ODA recipients" could be
    either recipient total and "low and middle income countries" is the World Bank's list,
    so both stay unresolved; the DAC's unallocated line and the UN's country groups keep
    their own reading."""
    graph = FakeGraphLookup(
        nodes={
            node: {"typeOf": ("DACGroup",), "name": _UNUSED_GRAPH_NAME}
            for node in ("DACDevelopingCountries", "DACAllRecipients", "DACBilateralUnallocated")
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, kind), (text, result)
    if isinstance(result, Resolved):
        assert result.entity.dcid == dcid
    if isinstance(result, Group):
        assert result.dcid == dcid


def test_gate_invariant_no_listed_survivor_falls_to_fallback_ladder(shared_resolver):
    """A node that lists the input as a name or alternate name wins the fallback ladder.

    Lagos resolves by alternate name. Nigria remains NotFound. A folded spelling of a listed
    name can also win the ladder when no node lists the input.
    """
    graph = FakeGraphLookup(
        nodes={
            "geoId/lagos": {
                "typeOf": ("AdministrativeArea1",),
                "name": ("Lagos State",),
                "alternateName": ("Lagos",),
            }
        },
        arcs={("<-description->dcid", "Lagos"): ["geoId/lagos"]},
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    results = _run(resolver.resolve(["Lagos", "Nigria"]))

    lagos, nigria = results
    assert isinstance(lagos, Resolved)
    assert lagos.entity.dcid == "geoId/lagos"
    assert lagos.entity.kind == "place_other"
    assert lagos.entity.name == "Lagos State"
    assert isinstance(nigria, NotFound)
    assert _labels(nigria) == ("Nigeria",)


def test_trailing_period_typo_recovers_via_the_article_and_punctuation_retry(shared_resolver):
    """The retry strips the period and finds country/KEN. The graph fixture lacks that node.

    NotHeld, not Resolved, shows the retry found the candidate and the fallback ladder did not.
    """
    graph = FakeGraphLookup()
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Kenya."]))

    assert isinstance(result, NotHeld), result
    assert result.dcid == "country/KEN"


@pytest.mark.parametrize(
    ("text", "near_matches", "alike"),
    [
        ("Lagos", ("Laos",), False),
        ("Gaza", ("State of Palestine",), False),
        ("Narnia", ("Denmark",), True),
        # The alias index matches exactly, so a code no row stores stays unmatched.
        ("0915", ("European Union (15 members, 1995\u20132004)",), True),
    ],
)
def test_gate_invariant_near_match_reported_but_never_wins(
    shared_resolver, text: str, near_matches: tuple[str, ...], alike: bool
):
    """A rejected candidate is reported as a near match, not returned as the result."""
    graph = FakeGraphLookup()
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, NotFound)
    assert _labels(result) == near_matches
    assert all(place.only_alike is alike for place in result.near_matches)


def test_every_stored_name_keeps_its_owner_past_the_gate(shared_resolver):
    """Each name and alias in the bound release's records and the curated map yields its own row
    as a survivor."""
    curated = pack.curated_aliases()
    pairs = [
        (name, f"{pack.NAMESPACE_PREFIX}{record.dcid}")
        for record in current_views().entities.records
        for name in [record.name, *record.aliases, *curated.get(record.dcid, ())]
    ]
    assert pairs

    outcomes = shared_resolver.run(
        resolve_batch_job, shared_resolver, None, [name for name, _ in pairs]
    ).result()

    unreachable = [
        name
        for (name, owner), outcome in zip(pairs, outcomes, strict=True)
        if owner not in {survivor.entity_id for survivor in outcome.survivors}
    ]
    assert unreachable == []


def test_alias_shared_by_a_country_code_and_an_organisation_is_ambiguous(shared_resolver):
    """`CAF` is the Central African Republic's ISO code and an alias of the CAF bank."""
    bank = "DevelopmentBankOfLatinAmericaAndTheCaribbean"
    graph = FakeGraphLookup(
        nodes={
            "country/CAF": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            bank: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["CAF"]))

    assert isinstance(result, Ambiguous), result
    assert [c.dcid for c in result.candidates] == ["country/CAF", bank]


def test_european_union_falls_back_to_the_organisation_storing_the_alias(shared_resolver):
    """Without a graph node for the union, the group takes the organisation that stores
    `European Union` as an alias for its entity."""
    member_ids = shared_resolver.run(
        _members_of_on_shared_thread, shared_resolver.resolver, "European Union"
    ).result()
    nodes = {dcid: {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME} for dcid in member_ids}
    nodes["EuropeanUnionInstitutions"] = {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME}
    resolver = EntityResolver(graph=FakeGraphLookup(nodes=nodes), shared=shared_resolver)

    (result,) = _run(resolver.resolve(["European Union"]))

    assert isinstance(result, Group), result
    assert result.entity is not None
    assert result.entity.dcid == "EuropeanUnionInstitutions"
    assert [e.dcid for e in result.members] == sorted(member_ids)


@pytest.mark.parametrize("text", ["OECD", "G7"])
def test_geo_organization_grouping_resolves_group(shared_resolver, text: str):
    """The geo pack returns a group id, and the registry confirms the group and its members:
    a graph holding none of them still yields the Group, and no graph read names a member.

    Member ids come from resolvekit's offline members_of lookup.
    """
    member_ids = shared_resolver.run(
        _members_of_on_shared_thread, shared_resolver.resolver, text
    ).result()
    assert member_ids
    graph = FakeGraphLookup()
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Group), (text, result)
    assert result.entity is None
    assert [e.dcid for e in result.members] == sorted(member_ids)
    assert all(e.kind == "country" for e in result.members)
    read = {dcid for dcids, _ in graph.node_arcs_many_calls for dcid in dcids}
    assert not read & set(member_ids)


_DAC_REGIONS = [
    (f"{name} (DAC)", f"groups/OECD.DAC.Region.{key}")
    for name, key in [
        ("Asia", "Asia"),
        ("Caribbean and Central America", "CaribbeanAndCentralAmerica"),
        ("Eastern Africa", "EasternAfrica"),
        ("Europe", "Europe"),
        ("Far East Asia", "FarEastAsia"),
        ("Middle Africa", "MiddleAfrica"),
        ("Middle East", "MiddleEast"),
        ("North of Sahara", "NorthOfSahara"),
        ("South America", "SouthAmerica"),
        ("South and Central Asia", "SouthAndCentralAsia"),
        ("South of Sahara", "SouthOfSahara"),
        ("Western Africa", "WesternAfrica"),
    ]
]


def test_the_dac_regions_here_are_the_ones_the_code_index_pairs():
    paired = {g for g in get_index().totals_by_group if g.startswith("groups/OECD.DAC.Region.")}
    assert paired == {dcid for _, dcid in _DAC_REGIONS}


@pytest.mark.parametrize(("text", "dcid"), _DAC_REGIONS)
def test_a_dac_region_resolves_to_the_group_its_total_is_paired_with(
    shared_resolver, text: str, dcid: str
):
    """Each DAC region resolves to its resolvekit group, whose id is the key the code index
    pairs the region's total with, and not to the DAC donor committee. It has no node of its
    own, and its members are the graph-held countries resolvekit lists."""
    member_ids = shared_resolver.groups.get(dcid).places()
    assert member_ids
    graph = FakeGraphLookup(
        nodes={d: {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME} for d in member_ids}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Group), (text, result)
    assert (result.dcid, result.entity) == (dcid, None)
    assert [e.dcid for e in result.members] == sorted(member_ids)


@pytest.mark.parametrize(
    ("text", "region"),
    [
        ("Africa (DAC)", "africa"),
        ("Caribbean (DAC)", "Caribbean"),
        ("Micronesia (DAC)", "Micronesia"),
        ("Polynesia (DAC)", "Polynesia"),
    ],
)
def test_a_dac_region_answered_by_a_place_has_the_places_of_it(shared_resolver, text, region):
    """The DAC lists fewer territories than the region whose id its group takes, and every
    reader of the id counts the region's."""
    resolver = EntityResolver(graph=FakeGraphLookup(nodes={}), shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Group), (text, result)
    assert result.dcid == region
    places = shared_resolver.policy.places(region)
    assert tuple(e.dcid for e in result.members) == places
    # A resubmit confirms the posted group against the registry.
    assert shared_resolver.groups.get(region).places() == places
    assert result.label == text


@pytest.mark.parametrize(
    ("text", "group_name", "reading"),
    [
        ("G7 countries", "G7", "entity"),
        ("the G7 countries", "G7", "entity"),
        ("G20 countries", "G20", "members"),
        ("OECD countries", "OECD", "members"),
        ("European Union countries", "European Union", "members"),
        ("countries in the European Union", "European Union", "members"),
        ("G20 economies", "G20", "members"),
        ("Group of Twenty countries", "G20", "members"),
        ("European Union", "European Union", "entity"),
        ("EU countries", "European Union", "members"),
        ("EU member states", "European Union", "members"),
        ("European Union member states", "European Union", "members"),
        ("the EU member states.", "European Union", "members"),
        ("DAC members", "OECD Development Assistance Committee", "members"),
        ("DAC countries", "OECD Development Assistance Committee", "entity"),
        ("the DAC countries", "OECD Development Assistance Committee", "entity"),
        ("all DAC countries", "OECD Development Assistance Committee", "entity"),
        ("DAC Countries, Total", "OECD Development Assistance Committee", "entity"),
        ("DAC countries total", "OECD Development Assistance Committee", "entity"),
        ("United Nations", "United Nations", "entity"),
        ("UN", "United Nations", "entity"),
        ("the UN", "United Nations", "entity"),
        ("UN members", "United Nations", "entity"),
        ("G7 member countries", "G7", "entity"),
        ("G-7 countries", "G7", "entity"),
        ("DAC donor countries", "OECD Development Assistance Committee", "entity"),
        ("G20 creditors", "G20", "members"),
        ("G20 members", "G20", "members"),
        ("members of the EU", "European Union", "members"),
        ("EU member countries", "European Union", "members"),
        ("every EU member state", "European Union", "members"),
        ("the 27 EU countries", "European Union", "members"),
        ("OECD member countries", "OECD", "members"),
        ("low-income countries (LICs)", "Low income", "entity"),
        ("countries in the G7", "G7", "entity"),
        ("members of the G7", "G7", "entity"),
        ("all G20 countries", "G20", "members"),
        ("European Union (EU)", "European Union", "entity"),
        ("OECD DAC donors", "OECD Development Assistance Committee", "entity"),
    ],
)
def test_group_phrase_recovers_the_bare_groups_membership(
    shared_resolver, text: str, group_name: str, reading: str
):
    """Long group phrases recover the bare group's membership.

    A group's listed name resolves whole ("European Union (EU)"). A wording generated from a
    group's own names ("G7 countries", "members of the G7") takes the reading of the group's
    curated rows ("<name> countries", "members" or "member states") where they agree ("G20
    members" reads as the G20's members, as "G20 countries" does, whichever of its names the
    text uses), and otherwise reads as the group itself, as its bare name does. A curated
    alias row states its own reading.
    """
    member_ids = shared_resolver.run(
        _members_of_on_shared_thread, shared_resolver.resolver, group_name
    ).result()
    assert member_ids
    graph = FakeGraphLookup(
        nodes={dcid: {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME} for dcid in member_ids}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Group), (text, result)
    assert [e.dcid for e in result.members] == sorted(member_ids)
    assert result.reading == reading


@pytest.mark.parametrize(
    "text",
    [
        "recipient countries (DAC)",
        "African countries (G20)",
        "G7 countries (excluding Canada)",
        "OECD countries in the DAC",
        "OECD members of the DAC",
        "DAC members of the OECD",
    ],
)
def test_a_phrase_wider_than_its_group_span_does_not_resolve_to_the_group(
    shared_resolver, text: str
):
    """A group's name inside a longer phrase does not resolve the phrase. The phrase names a
    different set (a part of the group, or two groups' overlap), and no alias holds it."""
    resolver = EntityResolver(graph=FakeGraphLookup(nodes={}), shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, NotFound), (text, result)


def test_an_alias_that_declares_no_members_resolves_as_the_whole(shared_resolver):
    """ "Central Africa" resolves through an alias row with no `members`, so the result
    reads as the entity."""
    graph = FakeGraphLookup(
        nodes={"MiddleAfrica": {"typeOf": ("UNGeoRegion",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Central Africa"]))

    assert isinstance(result, Resolved), result
    assert result.entity.dcid == "MiddleAfrica"
    assert result.reading == "entity"


def test_group_node_dcids_are_the_nodes_a_group_resolves_to(shared_resolver):
    """The reverse lookup holds the dcid a group resolves to as its own node, and no
    member, country or continent."""
    member_ids = shared_resolver.run(
        _members_of_on_shared_thread, shared_resolver.resolver, "European Union"
    ).result()
    nodes = {dcid: {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME} for dcid in member_ids}
    nodes["EuropeanUnion"] = {"typeOf": ("ContinentalUnion",), "name": _UNUSED_GRAPH_NAME}
    graph = FakeGraphLookup(nodes=nodes)
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    async def resolve_and_look_up():
        (union,) = await resolver.resolve(["European Union"])
        return union, await resolver.group_node_dcids(), await resolver.group_node_names()

    union, group_nodes, names = _run(resolve_and_look_up())

    assert isinstance(union, Group) and union.entity is not None
    assert union.entity.dcid in group_nodes
    assert set(names) == group_nodes
    (again,) = _run(resolver.resolve([names[union.entity.dcid]]))
    assert isinstance(again, Group) and again.entity == union.entity
    assert not group_nodes & {*(member.dcid for member in union.members), "africa"}
    # The one graph read is the resolve's confirmation: the lookup reads the packs alone.
    assert len(graph.node_arcs_many_calls) == 1


_GROUP_G = "dfo_graph/GroupG"


class _GroupGRegistry:
    """A registry holding the one group `GroupG`, with no members."""

    def by_entity_id(self, entity_id: str) -> SimpleNamespace:
        if entity_id != _GROUP_G:
            raise UnknownMembership(entity_id)
        return SimpleNamespace(
            ref="GroupG", label="Group G", members=lambda: (), places=lambda: (), member_labels={}
        )


@pytest.mark.parametrize(
    ("known_groups", "expected"),
    [
        (("Shared name", "Group G"), {"GroupG": "Group G"}),
        (("Shared name",), {}),
    ],
    ids=["a-later-name-resolves-to-the-group-alone", "no-name-resolves-to-the-group-alone"],
)
def test_a_group_node_takes_only_a_name_that_resolves_to_the_group_alone(
    monkeypatch, known_groups, expected
):
    """ "Shared name" tops on a group the registry does not hold, beside `GroupG` as an
    organisation, so `resolve` reads it as an ordinary hit, ambiguous between the two.
    "Group G" tops on the registry's group, which `resolve` answers alone. `GroupG` stays a
    group node either way, so a pin on it still cannot ask for its members."""
    import dfo_data_tools.indexes.entity_resolution.resolver as resolver_module

    groups_x = CandidateSummary(entity_id="groups/X", entity_type="geo.organization")
    group_g_as_org = CandidateSummary(entity_id=_GROUP_G, entity_type="org.organisation")
    group_g = CandidateSummary(entity_id=_GROUP_G, entity_type="geo.organization")
    survivors = {"Shared name": (groups_x, group_g_as_org), "Group G": (group_g,)}

    def scripted_survivors(shared, text, context):
        listed = tuple((candidate, None) for candidate in survivors[text])
        return listed, survivors[text], "entity"

    monkeypatch.setattr(resolver_module, "resolve_text_survivors", scripted_survivors)
    shared = SimpleNamespace(
        resolver=SimpleNamespace(known_groups=lambda: known_groups),
        groups=_GroupGRegistry(),
        policy=SimpleNamespace(holds_region=lambda dcid: False),
    )

    lookup = resolver_module.group_nodes_job(cast(SharedResolver, shared))

    assert lookup.names == expected
    assert lookup.dcids == {"groups/X", "GroupG"}


@pytest.mark.parametrize(
    "text",
    [
        "the EU",
        "the European Union",
        "european union.",
    ],
)
def test_article_prefixed_or_punctuated_eu_phrasing_recovers_the_groups_membership(
    shared_resolver, text: str
):
    """Parsing drops union spans. Retrying stripped phrases resolves the EU group."""
    member_ids = shared_resolver.run(
        _members_of_on_shared_thread, shared_resolver.resolver, "European Union"
    ).result()
    assert member_ids
    graph = FakeGraphLookup(
        nodes={dcid: {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME} for dcid in member_ids}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve([text]))

    assert isinstance(result, Group), (text, result)
    assert [e.dcid for e in result.members] == sorted(member_ids)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the EU", "EU"),
        ("The EU", "EU"),
        ("the European Union", "European Union"),
        ("european union.", "european union"),
        ("the G7", "G7"),
        ("the G7.", "G7"),
        ("Gambia", "Gambia"),
        ("the Gambia", "Gambia"),
        ("Theodore", "Theodore"),
        ("  the  EU  ", "EU"),
    ],
)
def test_without_article_and_punctuation(text: str, expected: str):
    """Retry-after-miss preserves Gambia. Theodore has no article boundary."""
    assert without_article_and_punctuation(text) == expected


def test_the_sudan_region_does_not_resolve_to_the_country_it_names(shared_resolver):
    """The unlisted phrase "the Sudan region" does not resolve to Sudan."""
    graph = FakeGraphLookup(
        nodes={"country/SDN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["the Sudan region"]))

    assert isinstance(result, NotFound), result


def test_world_bank_top_raw_candidate_is_a_group_the_gate_must_drop(shared_resolver):
    """Resolvekit ranks a low-income group first, but its names omit "World Bank".

    The listed-name gate drops it, leaving IBRD and IDA as ambiguous organisations.
    """
    raw = shared_resolver.run(
        _resolve_each_on_shared_thread, shared_resolver.resolver, ["World Bank"]
    ).result()["World Bank"]
    assert raw.candidates[0].entity_type == "geo.organization"

    ibrd = "InternationalBankForReconstructionAndDevelopment"
    ida = "InternationalDevelopmentAssociation"
    graph = FakeGraphLookup(
        nodes={
            ibrd: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
            ida: {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["World Bank"]))

    assert isinstance(result, Ambiguous), result
    assert {c.dcid for c in result.candidates} == {ibrd, ida}


def test_congo_ambiguous_with_no_fallback_call(shared_resolver):
    graph = FakeGraphLookup(
        nodes={
            "country/COD": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            "country/COG": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Congo"]))

    assert isinstance(result, Ambiguous)
    assert {c.dcid for c in result.candidates} == {"country/COD", "country/COG"}
    assert graph.resolve_by_arc_calls == []


def test_ambiguous_candidates_ordered_by_dcid_not_entity_id(shared_resolver, monkeypatch):
    """Candidates sort by confidence then dcid, which can differ from entity-id order.

    The stub supplies a tied pair whose namespace stripping reverses that order.
    """
    import dfo_data_tools.indexes.entity_resolution.resolver as resolver_module

    country = CandidateSummary(
        entity_id="country/AAA", confidence=0.9, canonical_name="AAA Land", pack_id="geo.countries"
    )
    org = CandidateSummary(
        entity_id="dfo_graph/ZZZOrg", confidence=0.9, canonical_name="ZZZ Org", pack_id="org"
    )

    def fake_batch_job(resolver, code_index, texts):
        return [GateOutcome(survivors=(country, org), near_matches=())]

    monkeypatch.setattr(resolver_module, "resolve_batch_job", fake_batch_job)

    graph = FakeGraphLookup(
        nodes={
            "country/AAA": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            "ZZZOrg": {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Tied Entities"]))

    assert isinstance(result, Ambiguous)
    assert [c.dcid for c in result.candidates] == ["ZZZOrg", "country/AAA"]


def test_batch_of_five_hits_makes_one_shared_name_read_and_one_confirmation_call(
    shared_resolver,
):
    """Asked for near matches, five hits whose names nothing else lists cost one last-rung
    read for all five, no name read, and one confirmation read; unasked, no last-rung read."""
    graph = FakeGraphLookup(
        nodes={
            "country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            "country/FRA": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            "africa": {"typeOf": ("Continent",), "name": _UNUSED_GRAPH_NAME},
            "AfricanDevelopmentBank": {"typeOf": ("Organization",), "name": _UNUSED_GRAPH_NAME},
            "InternationalDevelopmentAssociation": {
                "typeOf": ("Organization",),
                "name": _UNUSED_GRAPH_NAME,
            },
        }
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    texts = ["Kenya", "France", "Africa", "AfDB", "IDA"]
    unasked_graph = FakeGraphLookup(nodes=graph.nodes)

    results = _run(resolver.resolve(texts, near_matches=True))
    _run(EntityResolver(graph=unasked_graph, shared=shared_resolver).resolve(texts))

    assert unasked_graph.resolve_by_arc_calls == []
    assert all(isinstance(r, Resolved) and r.near_matches == () for r in results)
    assert len(graph.node_arcs_many_calls) == 1
    assert graph.resolve_by_arc_calls == [
        (("Kenya", "France", "Africa", "AfDB", "IDA"), "<-description->dcid")
    ]
    assert graph.node_names_many_calls == []


def test_batch_with_two_misses_makes_at_most_four_fallback_calls(shared_resolver):
    graph = FakeGraphLookup()
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    results = _run(resolver.resolve(["Nigria", "Guinea Bissau"]))

    assert all(isinstance(r, NotFound) for r in results)
    assert len(graph.resolve_by_arc_calls) <= 4


@pytest.mark.parametrize(
    ("kinds", "near"),
    [
        (DEFAULT_KINDS, ("geoId/13", "wikidataId/Q1", "wikidataId/Q3")),
        (None, ("geoId/13", "wikidataId/Q1", "GeorgiaEnum")),
    ],
)
def test_a_hit_carries_the_other_nodes_listing_its_name_as_near_matches(
    shared_resolver, kinds, near
):
    """Resolvekit's packs hold no US state, so "Georgia" resolves to the country and the last
    rung's other confirmed nodes listing the name follow as near matches, in the graph's order,
    by the requested kinds, at most three. A node whose names do not list the text is left
    out. The batch
    costs one last-rung read and one name read beside the one confirmation read."""
    graph = FakeGraphLookup(
        nodes={
            "country/GEO": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            "geoId/13": {"typeOf": ("State",), "name": ("Georgia",)},
            "wikidataId/Q1": {"typeOf": ("City",), "name": ("Georgia",)},
            "wikidataId/Q2": {"typeOf": ("City",), "name": ("Georgetown",)},
            "GeorgiaEnum": {"typeOf": ("SomeEnum",), "name": ("Georgia",)},
            "wikidataId/Q3": {"typeOf": ("City",), "name": ("Georgia",)},
        },
        arcs={
            ("<-description->dcid", "Georgia"): [
                "country/GEO",
                "geoId/13",
                "wikidataId/Q2",
                "wikidataId/Q1",
                "GeorgiaEnum",
                "wikidataId/Q3",
            ]
        },
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Georgia"], kinds=kinds, near_matches=True))

    assert isinstance(result, Resolved)
    assert result.entity.dcid == "country/GEO"
    assert tuple(e.dcid for e in result.near_matches) == near
    assert result.near_matches[0].kind == "place_other"
    assert [arc for _, arc in graph.resolve_by_arc_calls] == ["<-description->dcid"]
    assert graph.node_names_many_calls == [
        ("geoId/13", "wikidataId/Q2", "wikidataId/Q1", "GeorgiaEnum", "wikidataId/Q3")
    ]
    assert len(graph.node_arcs_many_calls) == 1


@pytest.mark.parametrize(
    ("last_rung", "asked", "expected"),
    [
        (["country/GEO", "geoId/13"], True, ("resolved", ("geoId/13",))),
        (["geoId/13", "wikidataId/Q1"], True, ("ambiguous", ("geoId/13", "wikidataId/Q1"))),
        (
            ["wikidataId/Q4", "geoId/13", "wikidataId/Q3", "wikidataId/Q1", "wikidataId/Q2"],
            True,
            (
                "ambiguous",
                ("geoId/13", "wikidataId/Q1", "wikidataId/Q2", "wikidataId/Q3", "wikidataId/Q4"),
            ),
        ),
        (["country/GEO", "geoId/13"], False, ("not_found", ())),
    ],
)
def test_a_kinds_filter_that_removes_the_hit_answers_with_the_nodes_sharing_its_name(
    shared_resolver, last_rung, asked, expected
):
    """Asked for near matches, "Georgia" under `kinds=["place_other"]` answers with the
    confirmed place_other nodes listing the name: one resolves, several are ambiguous with
    every one as a candidate, and either keeps the removed country as a near match. The call costs the same one last-rung
    read, one name read and one confirmation read. Unasked, it stays `NotFound` with no
    last-rung read."""
    graph = FakeGraphLookup(
        nodes={
            "country/GEO": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME},
            "geoId/13": {"typeOf": ("State",), "name": ("Georgia",)},
            "wikidataId/Q1": {"typeOf": ("City",), "name": ("Georgia",)},
            "wikidataId/Q2": {"typeOf": ("City",), "name": ("Georgia",)},
            "wikidataId/Q3": {"typeOf": ("City",), "name": ("Georgia",)},
            "wikidataId/Q4": {"typeOf": ("City",), "name": ("Georgia",)},
        },
        arcs={("<-description->dcid", "Georgia"): last_rung},
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Georgia"], kinds={"place_other"}, near_matches=asked))

    status, refs = expected
    if status == "not_found":
        assert isinstance(result, NotFound)
        assert [e.dcid for e in result.removed] == ["country/GEO"]
        assert graph.resolve_by_arc_calls == []
        return
    if status == "resolved":
        assert isinstance(result, Resolved)
        assert (result.entity.dcid,) == refs
        assert result.entity.kind == "place_other"
        assert result.matched is not None and result.matched.matched_as == "name"
    else:
        assert isinstance(result, Ambiguous)
        assert tuple(c.dcid for c in result.candidates) == refs
    assert [(e.dcid, e.kind) for e in result.near_matches] == [("country/GEO", "country")]
    assert [arc for _, arc in graph.resolve_by_arc_calls] == ["<-description->dcid"]
    assert len(graph.node_names_many_calls) == 1
    assert len(graph.node_arcs_many_calls) == 1


def test_fallback_ambiguous_when_the_answering_arc_names_two_held_dcids(shared_resolver):
    """Two held dcids list Twin Peaks, so the fallback result is ambiguous."""
    graph = FakeGraphLookup(
        nodes={
            "dcid/first": {"typeOf": ("Country",), "name": ("Twin Peaks",)},
            "dcid/second": {"typeOf": ("Country",), "name": ("Twin Peaks",)},
        },
        arcs={("<-description->dcid", "Twin Peaks"): ["dcid/first", "dcid/second"]},
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Twin Peaks"]))

    assert isinstance(result, Ambiguous)
    assert [c.dcid for c in result.candidates] == ["dcid/first", "dcid/second"]


def test_fallback_resolves_to_the_one_candidate_the_graph_still_holds(shared_resolver):
    """Only one named dcid confirms, so the dangling candidate is dropped."""
    graph = FakeGraphLookup(
        nodes={"dcid/first": {"typeOf": ("Country",), "name": ("Twin Peaks",)}},
        arcs={("<-description->dcid", "Twin Peaks"): ["dcid/first", "dcid/second"]},
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Twin Peaks"]))

    assert isinstance(result, Resolved)
    assert result.entity.dcid == "dcid/first"


def test_fallback_not_found_when_neither_named_dcid_confirms(shared_resolver):
    graph = FakeGraphLookup(
        arcs={("<-description->dcid", "Nigria"): ["dcid/first", "dcid/second"]},
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    (result,) = _run(resolver.resolve(["Nigria"]))

    assert isinstance(result, NotFound)
    assert _labels(result) == ("Nigeria",)


def test_fallback_drops_a_description_match_and_keeps_the_listed_spelling(shared_resolver):
    """The arc answers both spellings, but only listed name "Nigeria" resolves."""
    graph = FakeGraphLookup(
        nodes={"country/NGA": {"typeOf": ("Country",), "name": ("Nigeria",)}},
        arcs={
            ("<-description->dcid", "Nigria"): ["country/NGA"],
            ("<-description->dcid", "Nigeria"): ["country/NGA"],
        },
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    typo, listed = _run(resolver.resolve(["Nigria", "Nigeria"]))

    assert isinstance(typo, NotFound)
    assert _labels(typo) == ("Nigeria",)
    assert isinstance(listed, Resolved)
    assert listed.entity.dcid == "country/NGA"


def test_fallback_resolves_a_text_the_answering_node_lists_as_an_alternate_name(shared_resolver):
    """Lagos resolves as a listed alternate. Lagoss stays NotFound."""
    graph = FakeGraphLookup(
        nodes={
            "geoId/lagos": {
                "typeOf": ("AdministrativeArea1",),
                "name": ("Lagos State",),
                "alternateName": ("Lagos",),
            }
        },
        arcs={
            ("<-description->dcid", "Lagos"): ["geoId/lagos"],
            ("<-description->dcid", "Lagoss"): ["geoId/lagos"],
        },
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    result, unlisted = _run(resolver.resolve(["Lagos", "Lagoss"]))

    assert isinstance(result, Resolved)
    assert result.entity.dcid == "geoId/lagos"
    assert result.entity.name == "Lagos State"
    assert isinstance(unlisted, NotFound)


def test_fallback_resolves_a_healthy_text_alongside_an_unnormalisable_one(shared_resolver):
    """The geo normaliser rejects ">" without interrupting Lagos's resolution in the batch."""
    graph = FakeGraphLookup(
        nodes={
            "geoId/lagos": {
                "typeOf": ("AdministrativeArea1",),
                "name": ("Lagos State",),
                "alternateName": ("Lagos",),
            }
        },
        arcs={
            ("<-description->dcid", "Lagos"): ["geoId/lagos"],
            ("<-description->dcid", ">"): ["geoId/lagos"],
        },
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    healthy, refused = _run(resolver.resolve(["Lagos", ">"]))

    assert isinstance(healthy, Resolved)
    assert healthy.entity.dcid == "geoId/lagos"
    assert isinstance(refused, NotFound)


def test_fallback_resolves_a_spaced_spelling_of_a_hyphenated_listed_name(shared_resolver):
    """No node lists "Guinea Bissau" exactly, so the folded comparison admits Guinea-Bissau and
    labels the match as its name."""
    graph = FakeGraphLookup(
        nodes={"country/GNB": {"typeOf": ("Country",), "name": ("Guinea-Bissau",)}},
        arcs={
            ("<-description->dcid", "Guinea-Bissau"): ["country/GNB"],
            ("<-description->dcid", "Guinea Bissau"): ["country/GNB"],
        },
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    spaced, hyphenated = _run(resolver.resolve(["Guinea Bissau", "Guinea-Bissau"]))

    assert isinstance(spaced, Resolved)
    assert spaced.entity.dcid == "country/GNB"
    assert spaced.matched == Matched(text="Guinea Bissau", matched_as="name")
    assert isinstance(hyphenated, Resolved)
    assert hyphenated.entity.dcid == "country/GNB"


def test_lru_avoids_a_second_resolvekit_job_for_a_cached_text(shared_resolver, monkeypatch):
    import dfo_data_tools.indexes.entity_resolution.resolver as resolver_module

    calls: list[list[str]] = []
    original = resolver_module.resolve_batch_job

    def counting(resolver, code_index, texts):
        calls.append(list(texts))
        return original(resolver, code_index, texts)

    monkeypatch.setattr(resolver_module, "resolve_batch_job", counting)

    graph = FakeGraphLookup(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    first = _run(resolver.resolve(["Kenya"]))
    second = _run(resolver.resolve(["Kenya"]))

    assert first == second
    assert len(calls) == 1


class _RaisesOnceThenDelegates(FakeGraphLookup):
    """Raise on the first node_arcs_many call, then delegate."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._raise_next = True

    def node_arcs_many(
        self,
        dcids,
        *,
        properties,
        deadline: float | None = None,
    ):
        if self._raise_next:
            self._raise_next = False
            raise RuntimeError("simulated graph failure")
        return super().node_arcs_many(dcids, properties=properties)


def test_an_exception_from_the_graph_is_not_cached(shared_resolver):
    graph = _RaisesOnceThenDelegates(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    with pytest.raises(RuntimeError):
        _run(resolver.resolve(["Kenya"]))

    (result,) = _run(resolver.resolve(["Kenya"]))
    assert isinstance(result, Resolved)
    assert result.entity.dcid == "country/KEN"


def test_empty_and_whitespace_text_yields_not_found_without_any_graph_call(shared_resolver):
    graph = FakeGraphLookup()
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    results = _run(resolver.resolve(["", "   "]))

    assert all(isinstance(r, NotFound) and r.near_matches == () for r in results)
    assert graph.node_arcs_many_calls == []
    assert graph.resolve_by_arc_calls == []


def test_resolve_passes_the_callers_deadline_to_every_graph_read(shared_resolver):
    """The same deadline reaches resolve_by_arc, node_names_many, and node_arcs_many.

    Qqqlandia reaches the fallback ladder and triggers all three reads.
    """
    graph = FakeGraphLookup(
        nodes={"dcid/one": {"typeOf": ("Country",), "name": ("Qqqlandia",)}},
        arcs={("<-description{typeOf:Country}->dcid", "Qqqlandia"): ["dcid/one"]},
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)
    deadline = time.monotonic() + 5.0

    results = _run(resolver.resolve(["Qqqlandia"], deadline=deadline))

    assert [r.entity.dcid for r in results if isinstance(r, Resolved)] == ["dcid/one"]
    assert graph.deadline_calls, "no graph read recorded a deadline"
    assert {name for name, _ in graph.deadline_calls} == {
        "resolve_by_arc",
        "node_names_many",
        "node_arcs_many",
    }
    assert [recorded for _, recorded in graph.deadline_calls] == [deadline] * len(
        graph.deadline_calls
    )


def test_resolve_without_a_deadline_passes_none_to_every_graph_read(shared_resolver):
    """Calls without a deadline pass None to each graph read."""
    graph = FakeGraphLookup(nodes={"country/KEN": {"typeOf": ("Country",)}})
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    results = _run(resolver.resolve(["Kenya"]))

    assert all(isinstance(r, Resolved) for r in results)
    assert [recorded for _, recorded in graph.deadline_calls] == [None] * len(graph.deadline_calls)


def test_stale_write_race_lands_under_the_stamp_its_own_call_captured(shared_resolver):
    """A blocked gen-a read writes under its captured key after gen-b advances.

    Restoring gen-a serves Kenya without another graph read.
    """
    release_confirmation = threading.Event()
    confirmation_started = threading.Event()

    class BlockingGraph(FakeGraphLookup):
        def node_arcs_many(self, dcids, *, properties, deadline=None):
            if "country/KEN" in dcids:
                confirmation_started.set()
                assert release_confirmation.wait(timeout=5), "test deadlocked"
            return super().node_arcs_many(dcids, properties=properties, deadline=deadline)

    graph = BlockingGraph(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    generation = FakeGeneration(token="gen-a")
    resolver = EntityResolver(graph=graph, shared=shared_resolver, generation=generation)

    async def request_a():
        return await resolver.resolve(["Kenya"])

    async def request_b():
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, confirmation_started.wait, 5)
        generation.advance("gen-b")
        await resolver.resolve(["some other text not otherwise cached"])
        release_confirmation.set()

    async def race():
        task_a = asyncio.create_task(request_a())
        task_b = asyncio.create_task(request_b())
        (result_a,) = await task_a
        await task_b
        return result_a

    result_a = _run(race())

    assert isinstance(result_a, Resolved)
    assert result_a.entity.dcid == "country/KEN"

    calls_before = len(graph.node_arcs_many_calls)
    generation.advance("gen-a")
    (again,) = _run(resolver.resolve(["Kenya"]))
    assert isinstance(again, Resolved)
    assert len(graph.node_arcs_many_calls) == calls_before


def _counting_resolve_batch_job(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record each `resolve_batch_job` call for cache-hit assertions."""
    import dfo_data_tools.indexes.entity_resolution.resolver as resolver_module

    calls: list[list[str]] = []
    original = resolver_module.resolve_batch_job

    def counting(resolver, code_index, texts):
        calls.append(list(texts))
        return original(resolver, code_index, texts)

    monkeypatch.setattr(resolver_module, "resolve_batch_job", counting)
    return calls


def test_hit_under_the_same_generation_token_avoids_a_second_resolvekit_job(
    shared_resolver, monkeypatch
):
    calls = _counting_resolve_batch_job(monkeypatch)
    graph = FakeGraphLookup(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    generation = FakeGeneration(token="gen-a")
    resolver = EntityResolver(graph=graph, shared=shared_resolver, generation=generation)

    first = _run(resolver.resolve(["Kenya"]))
    second = _run(resolver.resolve(["Kenya"]))

    assert first == second
    assert len(calls) == 1


def test_advancing_the_generation_token_misses_a_previously_cached_text(
    shared_resolver, monkeypatch
):
    calls = _counting_resolve_batch_job(monkeypatch)
    graph = FakeGraphLookup(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    generation = FakeGeneration(token="gen-a")
    resolver = EntityResolver(graph=graph, shared=shared_resolver, generation=generation)

    _run(resolver.resolve(["Kenya"]))
    generation.advance("gen-b")
    _run(resolver.resolve(["Kenya"]))

    assert len(calls) == 2


def test_unknown_and_known_generations_never_share_a_cache_entry(shared_resolver, monkeypatch):
    calls = _counting_resolve_batch_job(monkeypatch)
    graph = FakeGraphLookup(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    generation = FakeGeneration()  # starts unknown
    resolver = EntityResolver(graph=graph, shared=shared_resolver, generation=generation)

    _run(resolver.resolve(["Kenya"]))  # unknown-generation key
    generation.advance("gen-a")
    _run(resolver.resolve(["Kenya"]))  # known-generation key

    assert len(calls) == 2


def test_stats_reports_entries_and_clear_empties_the_cache(shared_resolver):
    graph = FakeGraphLookup(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)

    assert resolver.stats() == {"hits": 0, "misses": 0, "entries": 0}
    _run(resolver.resolve(["Kenya"]))
    assert resolver.stats() == {"hits": 0, "misses": 1, "entries": 1}
    _run(resolver.resolve(["Kenya"]))
    assert resolver.stats() == {"hits": 1, "misses": 1, "entries": 1}

    resolver.clear()
    assert resolver.stats() == {"hits": 1, "misses": 1, "entries": 0}


def test_ttu_uses_the_known_lifetime_for_a_real_token():
    assert ttu(("gen-a", "kenya"), None, 100.0) == 100.0 + GRAPH_CACHE_MAX_AGE_SECONDS


def test_ttu_uses_the_unknown_lifetime_for_the_unknown_key():
    assert ttu((UNKNOWN_KEY, "kenya"), None, 100.0) == (
        100.0 + GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS
    )


class _LockAssertingCache(TLRUCache):
    """A TLRUCache that asserts EntityResolver holds `_cache_lock` on every cache operation."""

    def __init__(self, *, owner: EntityResolver, maxsize: int, ttu: Callable[..., float]) -> None:
        super().__init__(maxsize=maxsize, ttu=ttu)
        self._owner = owner

    def _assert_locked(self) -> None:
        assert self._owner._cache_lock.locked(), "cache accessed without _cache_lock held"

    def get(self, key, default=None):
        self._assert_locked()
        return super().get(key, default)

    def __getitem__(self, key):
        self._assert_locked()
        return super().__getitem__(key)

    def __setitem__(self, key, value) -> None:
        self._assert_locked()
        super().__setitem__(key, value)

    def __contains__(self, key) -> bool:
        self._assert_locked()
        return super().__contains__(key)

    def __len__(self) -> int:
        self._assert_locked()
        return super().__len__()

    def clear(self) -> None:
        self._assert_locked()
        super().clear()


def test_every_cache_access_holds_the_lock(shared_resolver):
    """Miss, hit, stats, and clear exercise every cache access with the lock assertion active."""
    graph = FakeGraphLookup(
        nodes={"country/KEN": {"typeOf": ("Country",), "name": _UNUSED_GRAPH_NAME}}
    )
    resolver = EntityResolver(graph=graph, shared=shared_resolver)
    resolver._cache = _LockAssertingCache(owner=resolver, maxsize=4096, ttu=ttu)

    _run(resolver.resolve(["Kenya"]))
    _run(resolver.resolve(["Kenya"]))
    resolver.stats()
    resolver.clear()
