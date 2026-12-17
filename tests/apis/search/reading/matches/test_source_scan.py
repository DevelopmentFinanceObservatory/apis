"""Tests the raw-text source scan over the committed dev catalogue build and the fixture
code index."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from itertools import permutations, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.source_code import SeriesCodeMembers, SourceCodeRefusal
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.models.doors.request import (
    RawTextInput,
    ResolveRequest,
    SourceMention,
)
from dfo_apis.search.models.doors.response import (
    Resolution,
    ScopeSource,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    ORGANISATION_READ_AS_PARTY,
    ORGANISATION_READ_AS_SOURCE,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.vocab import (
    NoDataReason,
)
from dfo_apis.search.reading.interpretation import Interpretation, InterpretationSet
from dfo_apis.search.reading.matches import source_scan
from dfo_apis.search.reading.matches.exclusion_admission import (
    ExcludedItem,
    Exclusion,
    ExclusionRead,
    LeftOut,
    QueryReading,
    SourceRequest,
    admit_exclusions,
)
from dfo_apis.search.reading.matches.source_scan import (
    find_organisations,
    scan_sources,
    source_phrases,
    sources_alone,
    unread_posted_sources,
)
from dfo_apis.search.reading.model_reads import studio_router
from dfo_apis.search.reading.model_reads.extract import (
    Extraction,
    ExtractionResult,
)
from dfo_apis.search.reading.model_reads.extracted import (
    ExtractedEntity,
)
from dfo_apis.search.render.facts.departure_fact import PartyReason
from dfo_apis.search.retrieval.clients.graph import DetectedSV, Detection, settled_un
from dfo_apis.search.retrieval.graph_reads.interpret import Detected
from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.clients.llm_clients import FixedAgreement
from dfo_apis.search.runtime.errors import FamilyNotResolvableError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.scope.sources import (
    SourceCollection,
    SourceDictionary,
    SourceReference,
    SourceRefusal,
    SourceScope,
    match_source_words,
    source_dictionary,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Ambiguous, Entity
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from scripts.stage_origin_catalogue_fixture import stage_fixture
from search.engine.conjoin import combine_regions
from search.engine.core import resolve_events
from search.engine.entry import exclusions, raw_text
from search.engine.envelope import now_ms
from search.engine.events import (
    DoneEvent,
    Event,
    FrameEvent,
    ShapeEvent,
    SlotOptionsEvent,
    StepEvent,
)
from search.engine.fanout import _FanOutResult, _run_variables_streaming
from search.engine.region import phase_election, source_choice
from search.engine.region.phase_election import _phase_settle
from search.engine.region.phase_place_materialise import _election_refusal
from search.engine.region.phase_rank_bind import (
    _declined_terminal,
    _phase_prune_and_rank,
    _refusal_before_bind,
    _role_bearing_outranks,
)
from search.engine.region.pipeline import _with_pass_facts
from search.engine.region.result import AmbiguousEntity, RegionResult, RoleNotAdmittedEntity
from search.engine.region.source_choice import (
    ContestedOrganisation,
    OrganisationEvidence,
    OrganisationReading,
    OrganisationReadings,
    RecalledFamily,
    choose_reading,
    choose_readings,
    party_possible,
    read_as_party,
    read_as_source,
    read_organisations,
)
from search.engine.region.state import ResolveState
from tests.apis.search.reading.model_reads.test_studio_router import RouterAsk
from tests.apis.search.support._binders import as_bound, elected_reply
from tests.apis.search.support._builders import conjoin_spec, shape_five_tuple
from tests.apis.search.support._conjoin_fixtures import ECON_SHAPE, PERSON_SHAPE, region_result
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import EMPTY_SDMX
from tests.apis.search.test_bind_slot_reserve import reserve_state as _bare_state
from tests.apis.search.test_bind_slot_reserve import shape as _bare_shape
from tests.apis.search.test_dispositions import ExtractOnlyLLM, StubResolver
from tests.apis.search.test_dispositions import extraction as _disposition_extraction
from tests.apis.search.test_dispositions import raw_text_events as _disposition_events
from tests.apis.search.test_dispositions import response_of as _disposition_answer
from tests.apis.search.test_dispositions import shape as _disposition_shape
from tests.apis.search.test_measure_query_collapse_pipeline import collapse_state as _election_state
from tests.apis.search.test_raw_text_handle_close_order import params, stub_region
from tests.apis.search.test_raw_text_parser_service import _ok as _parser_ok
from tests.apis.search.test_raw_text_parser_service import _serve as _serve_parser
from tests.apis.search.test_response_cache_flow import make_scope
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_door_reads_the_requests",
)


_EVAL_FIXTURE_DIR = Path(__file__).resolve().parents[4] / "fixtures" / "origin_catalogue_eval"


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory: pytest.TempPathFactory) -> CatalogueSnapshot:
    return load_catalogue(stage_fixture(_EVAL_FIXTURE_DIR, tmp_path_factory.mktemp("eval")))


@pytest.fixture(scope="module")
def dictionary(catalogue: CatalogueSnapshot) -> SourceDictionary:
    return source_dictionary(catalogue)


def _in(text: str) -> SourceMention:
    return SourceMention(text=text)


def _out(text: str) -> SourceMention:
    return SourceMention(text=text, polarity="exclude")


def _src(span: str, text: str | None = None, *, publisher: bool = False) -> ExcludedItem:
    """An item the read calls a source: a dataset or table, by `span`, else `text`."""
    return ExcludedItem(span=span, text=text or span, kind="source", publisher=publisher)


def _org(span: str, text: str | None = None, *, publisher: bool = False) -> ExcludedItem:
    """An item the read calls an organisation."""
    return ExcludedItem(span=span, text=text or span, kind="organisation", publisher=publisher)


def _other(span: str) -> ExcludedItem:
    """An item the read calls neither a source nor an organisation."""
    return ExcludedItem(span=span, text=span, kind="other", publisher=False)


def _ask(phrase: str, *items: ExcludedItem) -> SourceRequest:
    """A source request the read returns: its phrase and the items it names."""
    return SourceRequest(phrase=phrase, items=list(items))


def _pub(span: str, text: str | None = None) -> ExcludedItem:
    """A source item the read marks as the publisher of the numbers."""
    return _src(span, text, publisher=True)


def _by(span: str, text: str | None = None) -> ExcludedItem:
    """An organisation item the read marks as the publisher of the numbers."""
    return _org(span, text, publisher=True)


# Each row: the query, the extraction's variables and entity spans, the read's source
# requests, and each variable's source mentions. The read decides which words ask for a
# source; the rows hold what the scan derives from it.
_SCANS = [
    # A table is a source wherever it stands.
    (
        "education aid to Kenya from the CRS",
        ["education aid"],
        ["Kenya", "CRS"],
        [_ask("from the CRS", _pub("CRS"))],
        [[_in("CRS")]],
    ),
    ("DAC2a ODA to Kenya", ["ODA"], ["Kenya"], [_ask("DAC2a", _pub("DAC2a"))], [[_in("DAC2a")]]),
    (
        "GDP per capita current prices in Kenya from the April 2025 World Economic Outlook",
        ["GDP per capita"],
        ["Kenya"],
        [_ask("from the April 2025 World Economic Outlook", _pub("World Economic Outlook"))],
        [[_in("World Economic Outlook")]],
    ),
    # The request names the source in any language: its own words where the dictionary
    # holds them, else its English name.
    (
        "APD au Kenya, données du SNPC",
        ["APD"],
        ["Kenya"],
        [_ask("données du SNPC", _pub("SNPC", "Creditor Reporting System"))],
        [[_in("SNPC")]],
    ),
    (
        "AOD a Kenia, datos del CRS",
        ["AOD"],
        ["Kenia"],
        [_ask("datos del CRS", _pub("CRS", "Creditor Reporting System"))],
        [[_in("CRS")]],
    ),
    # A short key matches only in capitals, whatever the read lists.
    (
        "who gives the most health aid to Kenya",
        ["health aid"],
        ["Kenya"],
        [_ask("who", _by("who", "World Health Organization"))],
        [[]],
    ),
    # A key inside a longer item names that item only where the item's words or English
    # name name what the key does: "CRS" in "Catholic Relief Services (CRS)" does not.
    (
        "aid to Kenya from Catholic Relief Services (CRS)",
        ["aid"],
        ["Kenya", "Catholic Relief Services (CRS)"],
        [
            _ask(
                "from Catholic Relief Services (CRS)",
                _org("Catholic Relief Services (CRS)", "Catholic Relief Services"),
            )
        ],
        [[]],
    ),
    # An item whose words no key holds names the source its English name names where the
    # read marks it as the publisher; an unmarked organisation stays the extraction's entity.
    (
        "malaria data from the Organisation mondiale de la Santé",
        ["malaria"],
        [],
        [
            _ask(
                "from the Organisation mondiale de la Santé",
                _by("Organisation mondiale de la Santé", "World Health Organization"),
            )
        ],
        [[_in("World Health Organization")]],
    ),
    (
        "malaria funding by the Organisation mondiale de la Santé",
        ["malaria funding"],
        [],
        [
            _ask(
                "the Organisation mondiale de la Santé",
                _org("Organisation mondiale de la Santé", "World Health Organization"),
            )
        ],
        [[]],
    ),
    # A request whose phrase the text does not write names nothing, wherever else the text
    # writes its items' words.
    (
        "education aid to Kenya excluding the CRS",
        ["education aid"],
        ["Kenya"],
        [_ask("from the CRS", _pub("CRS"))],
        [[]],
    ),
    # A request the read takes from inside a group of countries' name is the entity's, which
    # holds it past the request phrase.
    ("ODA from DAC countries", ["ODA"], ["DAC countries"], [_ask("DAC", _org("DAC"))], [[]]),
    (
        "World Bank IDA disbursements to Kenya",
        ["disbursements"],
        ["World Bank IDA", "Kenya"],
        [_ask("World Bank IDA", _org("World Bank IDA", "International Development Association"))],
        [[]],
    ),
    # An entity that crosses the key's edge keeps its words, so "Northern Ireland" does not
    # read as the Ireland Census.
    (
        "Northern Ireland census population",
        ["population"],
        ["Northern Ireland"],
        [_ask("Northern Ireland census", _src("Northern Ireland census"))],
        [[]],
    ),
    # An entity inside the hit is part of the hit's name. Examples are the place in a
    # dataset's or publisher's name and "United Nations" in a UN agency's.
    (
        "households in Nakuru from the Kenya Census",
        ["households"],
        ["Nakuru", "Kenya"],
        [_ask("from the Kenya Census", _pub("Kenya Census"))],
        [[_in("Kenya Census")]],
    ),
    (
        "population from the Uganda Bureau of Statistics",
        ["population"],
        ["Uganda"],
        [_ask("from the Uganda Bureau of Statistics", _by("Uganda Bureau of Statistics"))],
        [[_in("Uganda Bureau of Statistics")]],
    ),
    (
        "child mortality in Kenya from the United Nations Children's Fund",
        ["child mortality"],
        ["Kenya", "United Nations"],
        [
            _ask(
                "from the United Nations Children's Fund",
                _by("United Nations Children's Fund"),
            )
        ],
        [[_in("United Nations Children's Fund")]],
    ),
    # An entity holding the hit inside the request phrase is the hit.
    (
        "Kenya Census data on households",
        ["households"],
        ["Kenya Census data"],
        [_ask("Kenya Census data", _pub("Kenya Census"))],
        [[_in("Kenya Census")]],
    ),
    (
        "households from the Kenya Census",
        ["households"],
        ["the Kenya Census"],
        [_ask("from the Kenya Census", _pub("Kenya Census"))],
        [[_in("Kenya Census")]],
    ),
    # The read decides whether a place before data words names a dataset.
    (
        "Statistics Canada data on trade",
        ["trade"],
        ["Canada"],
        [_ask("Statistics Canada data", _by("Statistics Canada"))],
        [[_in("Statistics Canada")]],
    ),
    (
        "GDP from Statistics Canada",
        ["GDP"],
        [],
        [_ask("from Statistics Canada", _by("Statistics Canada"))],
        [[_in("Statistics Canada")]],
    ),
    (
        "Statistics Canada trade",
        ["trade"],
        ["Canada"],
        [_ask("Statistics Canada", _by("Statistics Canada"))],
        [[_in("Statistics Canada")]],
    ),
    ("Nigeria statistics", ["poverty"], ["Nigeria"], [], [[]]),
    ("statistics on Nigeria", ["statistics"], ["Nigeria"], [], [[]]),
    (
        "Nigeria statistics data on poverty",
        ["poverty"],
        ["Nigeria"],
        [_ask("Nigeria statistics data", _by("Nigeria statistics"))],
        [[_in("Nigeria statistics")]],
    ),
    (
        "poverty in Nigeria according to Nigeria statistics",
        ["poverty"],
        ["Nigeria"],
        [_ask("according to Nigeria statistics", _by("Nigeria statistics"))],
        [[_in("Nigeria statistics")]],
    ),
    # A key the dictionary holds with its data words names the item it holds.
    (
        "OECD statistics on poverty",
        ["poverty"],
        ["OECD"],
        [_ask("OECD statistics", _by("OECD"))],
        [[_in("OECD statistics")]],
    ),
    (
        "WHO data on malaria",
        ["malaria"],
        ["WHO"],
        [_ask("WHO data", _by("WHO", "World Health Organization"))],
        [[_in("WHO data")]],
    ),
    # A key running past the request phrase is no hit, and the item's English name names
    # the source at its own words.
    (
        "OECD DAC ODA to Kenya",
        ["DAC ODA"],
        ["Kenya"],
        [_ask("OECD", _by("OECD"))],
        [[_in("OECD")]],
    ),
    # A hit naming a table stays the table's beside a measure sharing its words.
    (
        "Kenya census population",
        ["census population"],
        ["Kenya"],
        [_ask("Kenya census", _pub("Kenya census"))],
        [[_in("Kenya census")]],
    ),
    # An organisation holding an entity that names an organisation is the entity's, a party
    # to the flow, unless the read marks it as the publisher.
    (
        "disbursements to Kenya from the European Union Eurostat",
        ["disbursements"],
        ["Kenya", "European Union"],
        [_ask("the European Union Eurostat", _org("European Union Eurostat"))],
        [[]],
    ),
    # An organisation the entity pack names that the read does not mark as the publisher is
    # contested, an entity or not; the door also builds the reading with it as a party.
    (
        "Ghana debt service to the World Bank",
        ["debt service"],
        ["Ghana", "World Bank"],
        [_ask("the World Bank", _org("World Bank"))],
        [[_in("World Bank")]],
    ),
    (
        "World Bank core contributions",
        ["World Bank core contributions"],
        [],
        [_ask("World Bank", _org("World Bank"))],
        [[_in("World Bank")]],
    ),
    (
        "Ghana debt service to the World Bank",
        ["debt service"],
        ["Ghana"],
        [_ask("the World Bank", _org("World Bank"))],
        [[_in("World Bank")]],
    ),
    (
        "World Bank GNI of Denmark",
        ["World Bank GNI"],
        ["Denmark"],
        [_ask("World Bank", _org("World Bank"))],
        [[_in("World Bank")]],
    ),
    (
        "which DAC donors met the 0.7% target in 2023",
        ["ODA as percentage of GNI"],
        ["DAC"],
        [],
        [[]],
    ),
    (
        "OECD data on education aid to Kenya",
        ["education aid"],
        ["OECD", "Kenya"],
        [_ask("OECD data", _by("OECD"))],
        [[_in("OECD")]],
    ),
    (
        "GDP of Kenya according to the IMF",
        ["GDP"],
        ["Kenya", "IMF"],
        [_ask("according to the IMF", _by("IMF"))],
        [[_in("IMF")]],
    ),
    # The read marks the publisher in any wording: "per the DAC" names the DAC as the
    # source of the numbers.
    (
        "Germany ODA per the DAC",
        ["ODA"],
        ["Germany", "DAC"],
        [_ask("per the DAC", _by("DAC"))],
        [[_in("DAC")]],
    ),
    # An unmarked organisation an entity of its words holds beside a measure is a party.
    ("ODA per DAC member", ["ODA"], ["DAC"], [_ask("DAC", _org("DAC"))], [[]]),
    (
        "ODA to Kenya reported to the DAC",
        ["ODA"],
        ["Kenya", "DAC"],
        [_ask("reported to the DAC", _by("DAC"))],
        [[_in("DAC")]],
    ),
    (
        "ODA from Germany as published by the DAC",
        ["ODA"],
        ["Germany", "DAC"],
        [_ask("as published by the DAC", _by("DAC"))],
        [[_in("DAC")]],
    ),
    (
        "IMF GDP current prices Kenya",
        ["GDP"],
        ["Kenya"],
        [_ask("IMF", _by("IMF"))],
        [[_in("IMF")]],
    ),
    # A whole measure, or words inside a longer code label, are the measure, whatever the
    # read lists.
    (
        "adolescent birth rate in Bangladesh",
        ["adolescent birth rate"],
        ["Bangladesh"],
        [_ask("adolescent birth rate", _src("adolescent birth rate"))],
        [[]],
    ),
    (
        "aid to UN peacekeeping from Norway",
        ["aid"],
        ["Norway"],
        [_ask("UN", _org("UN", "United Nations"))],
        [[]],
    ),
    ("Imputed multilateral ODA from Norway", ["imputed multilateral ODA"], ["Norway"], [], [[]]),
    (
        "ONE Imputed Multilateral Sectors data for Kenya",
        ["Imputed Multilateral Sectors data"],
        ["Kenya"],
        [
            _ask(
                "ONE Imputed Multilateral Sectors data",
                _pub("ONE Imputed Multilateral Sectors"),
            )
        ],
        [[_in("ONE Imputed Multilateral Sectors")]],
    ),
    # A key inside a longer item names it where the item's English name writes that key.
    (
        "ONE Imputed Multilateral Sectors data for Kenya",
        ["Imputed Multilateral Sectors"],
        ["Kenya"],
        [
            _ask(
                "ONE Imputed Multilateral Sectors data",
                _pub("ONE Imputed Multilateral Sectors data"),
            )
        ],
        [[_in("ONE Imputed Multilateral Sectors")]],
    ),
    # A key holding the item may run past the request phrase where its other words are no
    # measure's.
    (
        "ONE Imputed Multilateral Sectors data for Kenya",
        ["Imputed Multilateral Sectors data"],
        ["Kenya"],
        [_ask("Imputed Multilateral Sectors data", _pub("Imputed Multilateral Sectors"))],
        [[_in("ONE Imputed Multilateral Sectors")]],
    ),
    # A source qualifies the measure holding its words, else the one it precedes, else the
    # nearest before it.
    (
        "CRS and imputed figures for education aid to Kenya",
        ["CRS education aid", "imputed education aid"],
        ["Kenya"],
        [_ask("CRS", _pub("CRS"))],
        [[_in("CRS")], []],
    ),
    (
        "WEO inflation and population of Peru",
        ["inflation", "population"],
        ["Peru"],
        [_ask("WEO", _pub("WEO"))],
        [[_in("WEO")], []],
    ),
    (
        "GDP from the WEO and population of Peru",
        ["GDP", "population"],
        ["Peru"],
        [_ask("from the WEO", _pub("WEO"))],
        [[_in("WEO")], []],
    ),
    # One mention per wording and polarity; each request takes its own phrase.
    (
        "CRS aid to Kenya from the CRS",
        ["aid"],
        ["Kenya"],
        [_ask("CRS", _pub("CRS")), _ask("from the CRS", _pub("CRS"))],
        [[_in("CRS")]],
    ),
    # A key the read does not list is no hit.
    ("education aid to Kenya from the CRS", ["education aid"], ["Kenya", "CRS"], [], [[]]),
]


# The read's source requests for each query a test sends through the raw-text door, by the
# text the door reads. A query missing here names no source.
_REQUESTS: dict[str, list[SourceRequest]] = {
    "Germany total ODA, as reported to the DAC": [_ask("as reported to the DAC", _by("DAC"))],
    "total ODA by Germany as reported to the DAC": [_ask("as reported to the DAC", _by("DAC"))],
    "total ODA from Germany reported to the DAC": [_ask("reported to the DAC", _by("DAC"))],
    "ODA reported to the DAC by Germany": [_ask("reported to the DAC", _by("DAC"))],
    "Germany total ODA, as reported to Eurostat": [
        _ask("as reported to Eurostat", _by("Eurostat"))
    ],
    "GDP of Kenya from the April 2025 World Economic Outlook": [
        _ask("World Economic Outlook", _pub("World Economic Outlook"))
    ],
    "World Bank debt service from Kenya to the IMF": [
        _ask("World Bank", _org("World Bank")),
        _ask("the IMF", _org("IMF")),
    ],
    "World Bank and IMF GDP of Kenya": [
        _ask("World Bank and IMF", _org("World Bank"), _org("IMF"))
    ],
    "World Bank DT.AMT.BLAT.CD Kenya": [_ask("World Bank", _org("World Bank"))],
    "World Bank NY.GNP.PCAP.CD Kenya": [_ask("World Bank", _org("World Bank"))],
    "Global Fund disbursements to Kenya": [_ask("Global Fund", _org("Global Fund"))],
    "WHO funding to Kenya and GDP of Kenya": [
        _ask("WHO", _org("WHO", "World Health Organization"))
    ],
    "debt of Kenya from IDS and not CRS": [_ask("from IDS", _pub("IDS"))],
    "ODA to Kenya without CRS but from DAC2a": [_ask("from DAC2a", _pub("DAC2a"))],
    "GDP of Kenya excluding the WEO and IDS external debt of Kenya": [_ask("IDS", _pub("IDS"))],
    "aid to Kenya from the DAC excluding the CRS": [_ask("from the DAC", _by("DAC"))],
    "aid to Kenya excluding the imf, and IMF loans to Uganda": [_ask("IMF", _org("IMF"))],
    "IOM DTM": [_ask("IOM DTM", _pub("IOM DTM"))],
    "DAC2a to Kenya": [_ask("DAC2a", _pub("DAC2a"))],
    "Kenya census data for Kenya": [_ask("Kenya census data", _pub("Kenya census"))],
    "CRS for Africa": [_ask("CRS", _pub("CRS"))],
    "data as published by the World Bank": [
        _ask("data as published by the World Bank", _by("World Bank"))
    ],
    "World Bank data by country": [_ask("World Bank data", _by("World Bank"))],
    "Kenya census": [_ask("Kenya census", _pub("Kenya census"))],
    "the Kenya census": [_ask("Kenya census", _pub("Kenya census"))],
    "show me the Kenya census": [_ask("the Kenya census", _pub("Kenya census"))],
    "Kenya Census data": [_ask("Kenya Census data", _pub("Kenya Census"))],
    "World Bank data": [_ask("World Bank data", _by("World Bank"))],
    "Kenya census households": [_ask("Kenya census", _pub("Kenya census"))],
    "Kenya census 2019": [_ask("Kenya census", _pub("Kenya census"))],
    "Kenya census by county": [_ask("Kenya census", _pub("Kenya census"))],
    "World Bank data by Kenya": [_ask("World Bank data", _by("World Bank"))],
    "World Bank data excluding the IMF": [_ask("World Bank data", _by("World Bank"))],
    "adolescent birth rate data for Georgia": [
        _ask("adolescent birth rate data", _pub("adolescent birth rate"))
    ],
    "adolescent birth rate data": [
        _ask("adolescent birth rate data", _pub("adolescent birth rate"))
    ],
    "Kenya census data for Atlantis": [_ask("Kenya census data", _pub("Kenya census"))],
    "number of households in Kenya from the Kenya Census": [
        _ask("from the Kenya Census", _pub("Kenya Census"))
    ],
    "Kenya census data for Kenya and the Gates Foundation": [
        _ask("Kenya census data", _pub("Kenya census")),
        _ask("the Gates Foundation", _org("Gates Foundation")),
    ],
    "what does the OECD publish": [_ask("the OECD", _by("OECD"))],
    "CRS for Kenya": [_ask("CRS", _pub("CRS"))],
    "Kenya census data for Nairobi": [_ask("Kenya census data", _pub("Kenya census"))],
    "UNHCR data": [_ask("UNHCR data", _by("UNHCR"))],
    "Kenya census and adolescent birth rate data": [
        _ask(
            "Kenya census and adolescent birth rate data",
            _pub("Kenya census"),
            _pub("adolescent birth rate"),
        )
    ],
    "Kenya census and adolescent birth rate data for Kenya": [
        _ask(
            "Kenya census and adolescent birth rate data",
            _pub("Kenya census"),
            _pub("adolescent birth rate"),
        )
    ],
    "Kenya census and adolescent birth rate data?": [
        _ask(
            "Kenya census and adolescent birth rate data",
            _pub("Kenya census"),
            _pub("adolescent birth rate"),
        )
    ],
    "Kenya census and UNHCR data": [
        _ask("Kenya census and UNHCR data", _pub("Kenya census"), _by("UNHCR"))
    ],
    "what about the data available through the Kenya Census data?": [
        _ask("the Kenya Census data", _pub("Kenya Census"))
    ],
    "what Kenya Census data do you hold for Kenya?": [
        _ask("Kenya Census data", _pub("Kenya Census"))
    ],
    "what Kenya Census data do you hold": [_ask("Kenya Census data", _pub("Kenya Census"))],
    "what data do you have from the World Bank": [_ask("from the World Bank", _by("World Bank"))],
    "what does Statistics Canada publish": [_ask("Statistics Canada", _by("Statistics Canada"))],
    "what does Statistics Finland publish": [_ask("Statistics Finland", _by("Statistics Finland"))],
    "ONE conversion tables": [_ask("ONE conversion tables", _pub("ONE conversion tables"))],
    "OECD data on education aid to Kenya": [_ask("OECD data", _by("OECD"))],
    "Ghana debt service to the World Bank": [_ask("the World Bank", _org("World Bank"))],
    "World Bank data on aid to Ghana": [_ask("World Bank data", _by("World Bank"))],
    "World Bank data on aid from the World Bank to Kenya": [
        _ask("World Bank data", _by("World Bank")),
        _ask("the World Bank", _org("World Bank")),
    ],
    "World Bank core contributions": [_ask("World Bank", _org("World Bank"))],
    "World Bank GNI of Denmark": [_ask("World Bank", _org("World Bank"))],
    "CRS DT.AMT.BLAT.CD to the World Bank": [
        _ask("CRS", _pub("CRS")),
        _ask("the World Bank", _org("World Bank")),
    ],
    "education aid to Kenya from the CRS": [_ask("from the CRS", _pub("CRS"))],
}


def _requests(query: str) -> list[SourceRequest]:
    """The read's source requests for `query` (`_REQUESTS`)."""
    return _REQUESTS.get(query, [])


@pytest.fixture
def _door_reads_the_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """The door's read returns `_REQUESTS`' requests for its query beside whatever the test
    has it leave out, and a prep built for a query takes them unless given its own."""
    admit = raw_text.admit_exclusions
    prepare = raw_text._prepare_extraction

    def _admit(query: str, read: ExclusionRead, **kwargs: Any) -> QueryReading:
        if not read.requests:
            read = read.model_copy(update={"requests": _requests(query)})
        return admit(query, read, **kwargs)

    def _prepare(*args: Any, query: str, requests: Any = None, **kwargs: Any) -> Any:
        return prepare(
            *args,
            query=query,
            requests=_requests(query) if requests is None else requests,
            **kwargs,
        )

    monkeypatch.setattr(raw_text, "admit_exclusions", _admit)
    monkeypatch.setattr(raw_text, "_prepare_extraction", _prepare)


@pytest.mark.parametrize(("query", "variables", "entity_spans", "requests", "mentions"), _SCANS)
def test_scan_finds_the_sources_a_query_names(
    dictionary: SourceDictionary,
    query: str,
    variables: list[str],
    entity_spans: list[str],
    requests: list[SourceRequest],
    mentions: list[list[SourceMention]],
):
    scanned = scan_sources(
        query,
        dictionary=dictionary,
        measures=variables,
        entity_spans=entity_spans,
        index=get_index(),
        requests=requests,
    )
    assert [list(found) for found in scanned.per_measure] == mentions


class _CountedKeys(dict):
    """A dictionary's keys that count each walk over them."""

    walks = 0

    def __iter__(self):
        type(self).walks += 1
        return super().__iter__()


def test_every_scan_reads_the_dictionary_keys_built_with_it(dictionary: SourceDictionary):
    """The dictionary walks its keys once, as it is built, and no scan walks them again."""
    _CountedKeys.walks = 0
    counted = SourceDictionary(
        references=dictionary.references,
        keys=_CountedKeys(dictionary.keys),
        provenances=dictionary.provenances,
        parents=dictionary.parents,
        every=dictionary.every,
    )
    for query in ("Kenya census", "education aid to Kenya from the CRS"):
        scan_sources(
            query, dictionary=counted, measures=[], entity_spans=["Kenya"], index=get_index()
        )

    assert _CountedKeys.walks == 1


@pytest.mark.parametrize(
    ("query", "variables", "entity_spans", "requests", "source_entities"),
    [
        (
            "OECD data on education aid to Kenya",
            ["education aid"],
            ["OECD", "Kenya"],
            [_ask("OECD data", _by("OECD"))],
            {"OECD"},
        ),
        (
            "education aid to Kenya from the CRS",
            ["education aid"],
            ["Kenya", "CRS"],
            [_ask("from the CRS", _pub("CRS"))],
            {"CRS"},
        ),
        # The source reading reads a contested organisation as the source, an entity or not.
        (
            "Ghana debt service to the World Bank",
            ["debt service"],
            ["Ghana", "World Bank"],
            [_ask("the World Bank", _org("World Bank"))],
            {"World Bank"},
        ),
        # The second "World Bank" belongs to "World Bank IDA", so the source covers the
        # entity's only occurrence.
        (
            "World Bank data on World Bank IDA disbursements to Kenya",
            ["IDA disbursements"],
            ["World Bank", "World Bank IDA", "Kenya"],
            [_ask("World Bank data", _by("World Bank"))],
            {"World Bank"},
        ),
        # A place inside a dataset's name is the dataset's, and one standing on its own stays.
        (
            "Kenya Census data",
            [],
            ["Kenya"],
            [_ask("Kenya Census data", _pub("Kenya Census"))],
            {"Kenya"},
        ),
        (
            "households in Nakuru from the Kenya Census",
            ["households"],
            ["Nakuru", "Kenya"],
            [_ask("from the Kenya Census", _pub("Kenya Census"))],
            {"Kenya"},
        ),
        (
            "population of Kenya from the Kenya Census",
            ["population"],
            ["Kenya"],
            [_ask("from the Kenya Census", _pub("Kenya Census"))],
            set(),
        ),
        (
            "Kenya Census data on households",
            ["households"],
            ["Kenya Census data"],
            [_ask("Kenya Census data", _pub("Kenya Census"))],
            {"Kenya Census data"},
        ),
        ("Nigeria statistics on poverty", ["poverty"], ["Nigeria"], [], set()),
        (
            "what does Statistics Finland publish",
            [],
            ["Finland"],
            [_ask("Statistics Finland", _by("Statistics Finland"))],
            {"Finland"},
        ),
    ],
)
def test_an_entity_a_source_covers_is_no_entity(
    dictionary: SourceDictionary,
    query: str,
    variables: list[str],
    entity_spans: list[str],
    requests: list[SourceRequest],
    source_entities: set[str],
):
    """One span gets one reading: an entity read as a source leaves the part's entities."""
    scanned = scan_sources(
        query,
        dictionary=dictionary,
        measures=variables,
        entity_spans=entity_spans,
        index=get_index(),
        requests=requests,
    )
    assert scanned.source_entities == source_entities


def test_the_raw_text_door_reads_a_source_entity_as_the_source_alone(
    catalogue: CatalogueSnapshot,
):
    """ "OECD data on education aid to Kenya": the extraction makes OECD an entity, the scan
    a source. The part carries OECD as its source and Kenya as its only entity, so no role
    is asked of OECD."""
    query = "OECD data on education aid to Kenya"
    extraction = Extraction(
        kind="resolution",
        variables=["education aid"],
        entities=[
            ExtractedEntity(text="OECD", span="OECD"),
            ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to"),
        ],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction, ExtractionResult(extraction=extraction, qualifiers={}), query=query
        )

    assert prep.entities == ["Kenya"]
    assert set(prep.per_variable_entity_roles[0]) == {"Kenya"}
    assert prep.entity_words == {"Kenya": "Kenya"}
    assert prep.per_variable_sources == [(_in("OECD"),)]


@pytest.mark.parametrize(
    ("query", "place"),
    [
        ("what about the data available through the Kenya Census data?", None),
        (
            "what Kenya Census data do you hold for Kenya?",
            GraphRef(ref="country/KEN", label="Kenya"),
        ),
    ],
)
def test_a_catalogue_answer_scopes_to_no_place_a_source_name_holds(
    catalogue: CatalogueSnapshot, query: str, place: GraphRef | None
):
    """A place whose every occurrence lies inside a source's name is that source's, so the
    catalogue answer's `scope.place` leaves it out, and a place standing on its own stays."""
    llm = ExtractOnlyLLM(_disposition_extraction("catalogue", entities=["Kenya"]))
    with bound_catalogue(catalogue):
        response = _disposition_answer(_disposition_events(query, llm, StubResolver()))

    assert response.scope.place == place


_KENYA_CENSUS = ScopeSource(
    ref="dc/d/OpenDataForAfrica_KenyaCensus", label="Kenya Census", kind="dataset"
)


@pytest.mark.parametrize(
    ("query", "kind", "variables", "entities", "sources"),
    [
        (
            "what about the data available through the Kenya Census data?",
            "catalogue",
            [],
            ["Kenya"],
            [_KENYA_CENSUS],
        ),
        (
            "what data do you have from the World Bank",
            "catalogue",
            [],
            ["World Bank"],
            [ScopeSource(ref="dc/s/WorldBank", label="World Bank", kind="source")],
        ),
        (
            "what does Statistics Canada publish",
            "catalogue",
            [],
            ["Canada"],
            [ScopeSource(ref="dc/s/StatisticsCanada", label="Statistics Canada", kind="source")],
        ),
        (
            "Kenya census and adolescent birth rate data",
            "resolution",
            ["Kenya census", "adolescent birth rate data"],
            ["Kenya"],
            [
                _KENYA_CENSUS,
                ScopeSource(
                    ref="dc/d/WorldHealthOrganizationWho_AdolescentBirthRate",
                    label="Adolescent Birth Rate",
                    kind="dataset",
                ),
            ],
        ),
        (
            "ONE conversion tables",
            "resolution",
            ["ONE conversion tables"],
            [],
            [
                ScopeSource(
                    ref="provenance/ONEConversionTablesDAC",
                    label="ONE Conversion Tables (DAC)",
                    kind="provenance",
                ),
                ScopeSource(
                    ref="provenance/ONEConversionTablesIMF",
                    label="ONE Conversion Tables (IMF)",
                    kind="provenance",
                ),
            ],
        ),
    ],
    ids=[
        "catalogue-kind",
        "organisation",
        "place-and-data-words",
        "two-parts",
        "table-name-of-two-tables",
    ],
)
def test_a_question_naming_sources_and_no_measure_is_a_catalogue_answer_scoped_to_them(
    catalogue: CatalogueSnapshot,
    query: str,
    kind: str,
    variables: list[str],
    entities: list[str],
    sources: list[ScopeSource],
):
    """A catalogue answer carries the sources the question names as `scope.sources`, and a
    resolution whose text names sources alone and whose parts find no measure is that
    catalogue answer."""
    llm = ExtractOnlyLLM(_disposition_extraction(kind, entities=entities, variables=variables))
    with bound_catalogue(catalogue):
        response = _disposition_answer(
            _disposition_events(query, llm, StubResolver(), graph=FakeGraph())
        )

    assert response.kind == "catalogue"
    assert response.scope.sources == sources
    assert response.scope.place is None


_CATALOGUE_AFTER_RECALL = {
    "table-name": [
        "step(extract)",
        "InterpretationEvent",
        "step(recall)",
        "step(shape)",
        "ResponseEvent",
        "DoneEvent",
    ],
    "two-parts": [
        "step(extract)",
        "InterpretationEvent",
        "step(recall)",
        "step(recall)",
        "step(shape)",
        "step(shape)",
        "ResponseEvent",
        "DoneEvent",
    ],
}


@pytest.mark.parametrize(
    ("query", "variables", "shape"),
    [
        ("Kenya census", ["Kenya census"], _CATALOGUE_AFTER_RECALL["table-name"]),
        (
            "Kenya census and adolescent birth rate data",
            ["Kenya census", "adolescent birth rate data"],
            _CATALOGUE_AFTER_RECALL["two-parts"],
        ),
    ],
    ids=list(_CATALOGUE_AFTER_RECALL),
)
def test_a_resolution_answering_catalogue_streams_its_recall_then_the_answer(
    catalogue: CatalogueSnapshot, query: str, variables: list[str], shape: list[str]
):
    """A resolution that answers catalogue once its recall ends keeps the interpretation and
    the per-part step events it streamed, and the answer that follows has no parts, with
    the recall's step timings on its diagnostics. The parts' legs run side by side, so
    their step events interleave in any order and each part's own steps keep theirs."""
    llm = ExtractOnlyLLM(
        _disposition_extraction("resolution", entities=["Kenya"], variables=variables)
    )
    with bound_catalogue(catalogue):
        events = _disposition_events(query, llm, StubResolver(), graph=FakeGraph())

    seen = _disposition_shape(events)
    assert seen[:2] == shape[:2]
    assert seen[-2:] == shape[-2:]
    assert sorted(seen[2:-2]) == sorted(shape[2:-2])
    part_steps = [
        ev for ev in events if isinstance(ev, StepEvent) and ev.variable_index is not None
    ]
    for index in range(len(variables)):
        assert [ev.step for ev in part_steps if ev.variable_index == index] == ["recall", "shape"]
    response = _disposition_answer(events)
    assert response.kind == "catalogue"
    assert "parts" not in response.model_dump()
    assert response.diagnostics.timing_ms.by_step is not None
    assert {"recall", "source_scan", "entity_check"} <= set(response.diagnostics.timing_ms.by_step)


_OECD = ScopeSource(
    ref="dc/s/OrganisationForEconomicCo-operationAndDevelopmentOecd",
    label="Organisation for Economic Co-operation and Development (OECD)",
    kind="source",
)
_WORLD_BANK_SOURCE = ScopeSource(ref="dc/s/WorldBank", label="World Bank", kind="source")
_UNHCR = ScopeSource(
    ref="undata/p/UNHCR",
    label="United Nations High Commissioner for Refugees (UNHCR)",
    kind="provenance",
)


def _gate_extraction(
    kind: str,
    variables: Sequence[str],
    entities: Sequence[str | tuple[str, str]],
    dates: Sequence[dict] = (),
    dropped: Sequence[str] = (),
) -> dict:
    """An extraction whose entities are names, or (name, the query's words for it) pairs."""
    return {
        "kind": kind,
        "variables": list(variables),
        "entities": [
            {"text": entity} if isinstance(entity, str) else {"text": entity[0], "span": entity[1]}
            for entity in entities
        ],
        "dates": list(dates),
        "dropped_qualifiers": list(dropped),
    }


def _refused_region(variable: str, recall: str) -> RegionResult:
    """The refusal a part's recall ends in, built where the engine builds it: "declined"
    where the binder declines every shape recall offered (`_declined_terminal`), "elected"
    where the mint refuses the elected shape (`FamilyNotResolvableError`), "admission" where
    no recalled shape admits the place, as the admission prune refuses, and "binder-fault"
    as a binder contract breach or a refused bind reply refuses. A "before-bind-" prefix
    refuses on the reason that follows it, as a part every reading of which refused on
    that reason refuses before the bind (`_refusal_before_bind`)."""
    shape = _bare_shape("Census", score=0.9, recalled=True)
    state = _bare_state([shape])
    state.variable = variable
    match recall:
        case "declined":
            return _declined_terminal(state)
        case "elected":
            state.shape_draft = shape
            return _election_refusal(state, FamilyNotResolvableError("a member at fault"))
        case "admission":
            return state.no_data("entity_role_not_admitted")
        case "binder-fault":
            return state.no_data("variable_not_resolved")
        case str() if recall.startswith("before-bind-"):
            reason = cast("NoDataReason", recall.removeprefix("before-bind-"))
            state.interpretations = InterpretationSet(
                interpretations=(Interpretation(shape=shape, reason=reason),)
            )
            return _refusal_before_bind(state)
    raise AssertionError(recall)


def _count_shape(shape_id: str, label: str, population_type: str) -> ShapeDraft:
    return ShapeDraft(
        shape_id=shape_id,
        label=label,
        pop_type_dcid=population_type,
        meas_prop_dcid="count",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        representative_score=0.9,
        recalled=True,
    )


# The shapes recall offers for "Kenya census". The binder elects person count as the
# closest measure the data hold.
_PERSON_COUNT = _count_shape("person_count_measuredvalue", "Population", "Person")
_CENSUS_MENU = (
    _PERSON_COUNT,
    _count_shape("household_count_measuredvalue", "Households", "Household"),
    _count_shape("birthevent_count_measuredvalue", "Births", "BirthEvent"),
)
_ADOLESCENT_BIRTH_RATE = _count_shape(
    "adolescent_birth_rate", "Adolescent birth rate", "BirthEvent"
)
# A series labelled with its publisher's name, as UNHCR labels its refugee counts.
_UNHCR_REFUGEES = _count_shape("unhcr_refugee_count", "UNHCR refugees", "Person")


def _slug(text: str) -> str:
    """A dcid-shaped token for `text`, as the constraint value of a definite spec."""
    return re.sub(r"\W+", "_", text).strip("_") or "x"


def _door_events(*args: Any, **kwargs: Any) -> list[Event]:
    """The door's events for a request whose every leg answers or refuses. A leg that
    degrades (`DoneEvent.degraded_leg`) fails the test, since it would stand in a
    `variable_not_resolved` placeholder and let the test pass for the wrong reason."""
    events = _disposition_events(*args, **kwargs)
    (done,) = [ev for ev in events if isinstance(ev, DoneEvent)]
    assert not done.degraded_leg
    return events


async def _elected_region(
    variable: str,
    recall: str,
    *,
    sources_alone: str | None = None,
    emit: Callable[[Event], Awaitable[None]] | None = None,
    variable_index: int = 0,
    **_leg: Any,
) -> RegionResult:
    """The part's result where its binder elects a shape and the election settles
    (`_phase_settle`) under the leg's `sources_alone` and `emit`, as `resolve_variable`
    receives them. "elected-closest" elects person count from `_CENSUS_MENU`,
    "elected-named" an adolescent birth rate shape and "elected-publisher" a series labelled
    "UNHCR refugees". "elected-replay" elects person count from `_CENSUS_MENU` with
    the adolescent birth rate shape beside it, then settles a copy of the part on that
    shape, as a stand-in replay does (`phase_place_materialise._replayed_election`), which
    the part adopts with "elected-replay-adopted" and drops otherwise. Ranking sends the
    part's `frame` and `step(shape)` events, and the bind its `shape` and `step(bind)`
    events. "elected-unheld" elects person count and installing it refuses the part
    `qualifier_not_bound`, as a code no table of the part's scope holds refuses
    (`phase_election._install_vetted`). "elected-named-relabelled" then labels the elected
    shape "Fertility", as the aggregate class of a ratio family may relabel it before a
    refusal (`phase_shared.on_ratio_class`). Any other part goes on to the mint, which
    refuses the family (`FamilyNotResolvableError`), with a "-definite" suffix answers on
    the shape that stands, with "-standin-definite" answers on a stand-in it never adopts,
    as candidate collapse serves a lone structural stand-in (adolescent birth rate after
    person count, person count after adolescent birth rate), or with a "-candidates" suffix
    offers two readings: person count and adolescent birth rate after "elected-replay",
    person count and household count otherwise. The result records whether the words name
    a measure it rests on, as the pass's does (`pipeline._with_pass_facts`). On a text
    naming more than sources (`sources_alone` unset) it records nothing."""
    if recall.startswith("elected-named"):
        menu, elected = (_ADOLESCENT_BIRTH_RATE,), _ADOLESCENT_BIRTH_RATE
    elif recall.startswith("elected-publisher"):
        menu, elected = (_UNHCR_REFUGEES,), _UNHCR_REFUGEES
    elif recall.startswith("elected-replay"):
        menu, elected = (*_CENSUS_MENU, _ADOLESCENT_BIRTH_RATE), _PERSON_COUNT
    else:
        menu, elected = _CENSUS_MENU, _PERSON_COUNT
    state = _election_state(variable=variable, shapes_found=list(menu))
    state.graph = FakeGraph()
    state.emit = emit
    state.sources_alone = sources_alone
    state.variable_index = variable_index
    assert await _phase_prune_and_rank(state) is None
    if emit is not None:
        await emit(ShapeEvent.model_construct(kind="shape", variable_index=variable_index))
        await emit(StepEvent(variable_index=variable_index, step="bind", ran=True, ms=1))
    index = [shape.shape_id for shape in state.capped_shapes].index(elected.shape_id)
    state.bind_result = elected_reply(index, bindings=[], also_plausible=[])
    if recall == "elected-unheld":
        install = phase_election._install

        def _unheld(state: ResolveState, settled: Any) -> RegionResult:
            assert install(state, settled) is None
            return state.no_data("qualifier_not_bound")

        with patch.object(phase_election, "_install", _unheld):
            refused = await _phase_settle(as_bound(state))
        assert refused is not None
        return _with_pass_facts(refused, state)
    assert await _phase_settle(as_bound(state)) is None
    if recall.startswith("elected-replay"):
        assert state.pre_election is not None
        replay = state.pre_election.fork()
        replay.emit = None
        named = [shape.shape_id for shape in replay.capped_shapes].index(
            _ADOLESCENT_BIRTH_RATE.shape_id
        )
        replay.bind_result = elected_reply(named, bindings=[], also_plausible=[])
        assert await _phase_settle(as_bound(replay)) is None
        words_name = phase_election._words_name_the_election
        assert not words_name(state) and words_name(replay)
        if recall.startswith("elected-replay-adopted"):
            state.adopt(replay)
    if recall == "elected-named-relabelled":
        words_name = phase_election._words_name_the_election
        assert words_name(state)
        state.shape_draft = dataclasses.replace(state.shape_draft, label="Fertility")
        assert not words_name(state)
    if recall.endswith("-candidates"):
        offered = (
            (_PERSON_COUNT, _ADOLESCENT_BIRTH_RATE)
            if recall.startswith("elected-replay")
            else _CENSUS_MENU[:2]
        )
        first, *others = (_offered_spec(shape, variable) for shape in offered)
        region = region_result(first, variable, status="candidates", extra_specs=tuple(others))
    elif recall.endswith("-standin-definite"):
        stand_in = _ADOLESCENT_BIRTH_RATE if elected is _PERSON_COUNT else _PERSON_COUNT
        assert state.shape_draft.shape_id != stand_in.shape_id
        region = region_result(_offered_spec(stand_in, variable), variable)
    elif recall.endswith("-definite"):
        region = region_result(_offered_spec(state.shape_draft, variable), variable)
    else:
        region = _election_refusal(state, FamilyNotResolvableError("a member at fault"))
    return _with_pass_facts(region, state)


def _offered_spec(shape: ShapeDraft, variable: str) -> Spec:
    """The reading a part answers with or offers on `shape`: its five-tuple and label."""
    offered = shape_five_tuple(shape.pop_type_dcid, shape.meas_prop_dcid).model_copy(
        update={"shape_id": shape.shape_id, "label": shape.label}
    )
    return conjoin_spec(offered, _slug(variable), sv_dcid=shape.shape_id)


_GEORGIA = Ambiguous(
    candidates=(
        Entity(dcid="country/GEO", name="Georgia", kind="country", graph_types=("Country",)),
        Entity(dcid="geoId/13", name="Georgia", kind="place_other", graph_types=("State",)),
    )
)


class _GateResolver(StubResolver):
    """`_StubResolver` that also resolves "Georgia" to the country and the US state."""

    async def resolve(self, texts: list[str], *, deadline: float | None = None):
        answers = await super().resolve(texts, deadline=deadline)
        extra = {"Georgia": _GEORGIA}
        return [extra.get(text, answer) for text, answer in zip(texts, answers, strict=True)]


# Each row: the query, its extraction, how each part's recall ends ("search" runs it over the
# offline graph, an "elected-" value elects a shape (`_elected_region`), any other value is a
# `_refused_region` refusal), the stretches it leaves out, and the answer: its kind, its
# `scope.sources` (`None` for a resolution) and, optionally, its parts' statuses.
_GATE = {
    "kenya-census": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "search",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "kenya-census-data": (
        "Kenya Census data",
        _gate_extraction("resolution", ["Kenya Census data"], ["Kenya"]),
        "search",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "world-bank-data": (
        "World Bank data",
        _gate_extraction("resolution", ["World Bank data"], ["World Bank"]),
        "search",
        [],
        ("catalogue", [_WORLD_BANK_SOURCE]),
    ),
    "bind-declined": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "declined",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "unclaimed-word": (
        "Kenya census households",
        _gate_extraction("resolution", ["Kenya census households"], ["Kenya"]),
        "search",
        [],
        ("resolution", None),
    ),
    "date": (
        "Kenya census 2019",
        _gate_extraction(
            "resolution",
            ["Kenya census"],
            ["Kenya"],
            dates=[{"kind": "point", "start": "2019", "end": "2019"}],
        ),
        "search",
        [],
        ("resolution", None),
    ),
    "breakdown": (
        "Kenya census by county",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"], dropped=["by county"]),
        "search",
        [],
        ("resolution", None),
    ),
    "breakdown-word": (
        "World Bank data by Kenya",
        _gate_extraction("resolution", ["World Bank data"], ["World Bank", "Kenya"]),
        "search",
        [],
        ("resolution", None),
    ),
    "source-left-out": (
        "World Bank data excluding the IMF",
        _gate_extraction("resolution", ["World Bank data"], ["World Bank"]),
        "search",
        [
            Exclusion(
                phrase="excluding the IMF",
                items=[
                    ExcludedItem(
                        span="IMF",
                        text="International Monetary Fund",
                        kind="organisation",
                        publisher=False,
                    )
                ],
            )
        ],
        ("resolution", None),
    ),
    "elected-shape-refused": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "elected",
        [],
        ("resolution", None),
    ),
    "ambiguous-place": (
        "adolescent birth rate data for Georgia",
        _gate_extraction("resolution", ["adolescent birth rate data"], ["Georgia"]),
        "search",
        [],
        ("resolution", None),
    ),
    "admission-refused": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "admission",
        [],
        ("resolution", None),
    ),
    "binder-fault": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "binder-fault",
        [],
        ("resolution", None),
    ),
    "readings-refused-on-roles": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "before-bind-role_incompatible",
        [],
        ("resolution", None),
    ),
    "readings-refused-on-form": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "before-bind-denominator_not_available",
        [],
        ("resolution", None),
    ),
    "readings-refused-on-the-measure": (
        "Kenya census",
        _gate_extraction("resolution", ["Kenya census"], ["Kenya"]),
        "before-bind-variable_not_resolved",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "unresolved-entity": (
        "Kenya census data for Atlantis",
        _gate_extraction("resolution", ["Kenya census data"], ["Kenya", "Atlantis"]),
        "declined",
        [],
        ("resolution", None),
    ),
    "measure-from-dataset": (
        "number of households in Kenya from the Kenya Census",
        _gate_extraction("resolution", ["number of households"], ["Kenya"]),
        "search",
        [],
        ("resolution", None),
    ),
    "organisation-outside-the-sources": (
        "Kenya census data for Kenya and the Gates Foundation",
        _gate_extraction("resolution", ["Kenya census data"], ["Kenya", "Gates Foundation"]),
        "search",
        [],
        ("resolution", None),
    ),
    "source-entity-with-no-measure": (
        "what does the OECD publish",
        _gate_extraction("catalogue", [], ["OECD"]),
        "search",
        [],
        ("catalogue", [_OECD]),
    ),
    "elected-closest-measure": (
        "Kenya census",
        _gate_extraction("resolution", ["census"], ["Kenya"]),
        "elected-closest",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "elected-closest-measure-answers": (
        "Kenya census",
        _gate_extraction("resolution", ["census"], ["Kenya"]),
        "elected-closest-definite",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "elected-closest-measure-refused-on-install": (
        "Kenya census",
        _gate_extraction("resolution", ["census"], ["Kenya"]),
        "elected-unheld",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "elected-named-measure": (
        "adolescent birth rate data",
        _gate_extraction("resolution", ["adolescent birth rate data"], []),
        "elected-named-definite",
        [],
        ("resolution", None),
    ),
    "table-beside-a-country": (
        "CRS for Kenya",
        _gate_extraction("resolution", ["CRS"], ["Kenya"]),
        "search",
        [],
        ("resolution", None),
    ),
    "closest-measure-answers-beside-a-place": (
        "Kenya census data for Nairobi",
        _gate_extraction("resolution", ["Kenya census data"], ["Kenya", "Nairobi"]),
        "elected-closest-definite",
        [],
        ("resolution", None, ["definite"]),
    ),
    "closest-measure-refused-beside-a-place": (
        "Kenya census data for Nairobi",
        _gate_extraction("resolution", ["Kenya census data"], ["Kenya", "Nairobi"]),
        "elected-closest",
        [],
        ("resolution", None, ["no_data"]),
    ),
    "closest-measure-stands-beside-an-entity": (
        "Kenya census data for Kenya and the Gates Foundation",
        _gate_extraction("resolution", ["Kenya census data"], ["Kenya", "Gates Foundation"]),
        "elected-closest-definite",
        [],
        ("resolution", None, ["definite"]),
    ),
    "paraphrased-measure": (
        "Kenya census",
        _gate_extraction("resolution", ["population"], ["Kenya"]),
        "elected-closest-definite",
        [],
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "publisher-named-series": (
        "UNHCR data",
        _gate_extraction("resolution", ["UNHCR data"], ["UNHCR"]),
        "elected-publisher-definite",
        [],
        ("catalogue", [_UNHCR]),
    ),
}


@pytest.mark.parametrize(
    ("query", "extraction", "recall", "left_out", "answer"), _GATE.values(), ids=list(_GATE)
)
def test_a_resolution_answers_catalogue_only_when_its_text_names_sources_alone_and_no_measure_matches(
    catalogue: CatalogueSnapshot,
    query: str,
    extraction: dict,
    recall: str,
    left_out: list[Exclusion],
    answer: tuple,
):
    """A resolution answers catalogue when every word of its text lies in a source name or is
    a function or source-phrase word, it leaves nothing out, and every part refuses finding
    no measure in its words. A part refused on an ambiguous place, on a place no shape
    admits, on a binder fault, or on a shape elected and then refused keeps the resolution.
    With no measure, a source named as an entity is the source. A part whose binder elects
    a shape its words do not name, as person count for "census", found no measure, whether
    the mint would refuse or answer it, or installing the shape refuses the part, and the
    words a part's tables give are the request's own, so an extraction that words "Kenya
    census" as "population" converts too, and a publisher's name ("UNHCR") names no series
    it labels. A place or organisation beside the source names asks for more than the
    sources, so the part's own answer stands, whether it answers or refuses. A table named
    for its measure ("adolescent birth rate data") elects that measure. An answer of three
    items names the statuses of the parts."""
    kind, sources, *statuses = answer

    async def _read_exclusions(query, *, llm, sources=None):
        return ExclusionRead(exclusions=left_out), None, FixedAgreement(True)

    async def _refused(variable, **kwargs):
        if recall.startswith("elected-"):
            return await _elected_region(variable, recall, **kwargs)
        return _refused_region(variable, recall)

    with contextlib.ExitStack() as stack:
        stack.enter_context(bound_catalogue(catalogue))
        stack.enter_context(patch("search.engine.entry.raw_text.read_exclusions", _read_exclusions))
        if recall != "search":
            stack.enter_context(patch("search.engine.fanout.resolve_variable", _refused))
        response = _disposition_answer(
            _door_events(query, ExtractOnlyLLM(extraction), _GateResolver(), graph=FakeGraph())
        )

    assert response.kind == kind
    if sources is not None:
        assert response.scope.sources == sources
    if statuses:
        assert [part.status for part in response.parts] == statuses[0]


_HELD = {
    "converted": (
        "Kenya census",
        ["census"],
        ["elected-closest-definite"],
        ("catalogue", None),
        [["step(recall)", "step(shape)", "step(bind)", "step(answer)"]],
    ),
    "replay-dropped": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-replay-refused-definite"],
        ("catalogue", None),
        [["step(recall)", "step(shape)", "step(bind)", "step(answer)"]],
    ),
    "replay-adopted": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-replay-adopted-definite"],
        ("resolution", ["definite"]),
        [
            [
                "step(recall)",
                "FrameEvent",
                "step(shape)",
                "ShapeEvent",
                "step(bind)",
                "step(answer)",
                "SlotOptionsEvent",
            ]
        ],
    ),
    "replay-dropped-candidate-named": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-replay-dropped-candidates"],
        ("resolution", ["candidates"]),
        [
            [
                "step(recall)",
                "FrameEvent",
                "step(shape)",
                "ShapeEvent",
                "step(bind)",
                "step(answer)",
                "SlotOptionsEvent",
            ]
        ],
    ),
    "named-election-candidates-none-named": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-named-candidates"],
        ("catalogue", None),
        [["step(recall)", "step(shape)", "step(bind)", "step(answer)"]],
    ),
    "standin-named": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-closest-standin-definite"],
        ("resolution", ["definite"]),
        [
            [
                "step(recall)",
                "FrameEvent",
                "step(shape)",
                "ShapeEvent",
                "step(bind)",
                "step(answer)",
                "SlotOptionsEvent",
            ]
        ],
    ),
    "named-election-standin-unnamed": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-named-standin-definite"],
        ("catalogue", None),
        [["step(recall)", "step(shape)", "step(bind)", "step(answer)"]],
    ),
    "named-election-relabelled-refused": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-named-relabelled"],
        ("resolution", ["no_data"]),
        [["step(recall)", "FrameEvent", "step(shape)", "ShapeEvent", "step(bind)"]],
    ),
    "measure-named": (
        "adolescent birth rate data",
        ["adolescent birth rate data"],
        ["elected-named-definite"],
        ("resolution", ["definite"]),
        [
            [
                "step(recall)",
                "FrameEvent",
                "step(shape)",
                "ShapeEvent",
                "step(bind)",
                "step(answer)",
                "SlotOptionsEvent",
            ]
        ],
    ),
    "two-parts-both-definite": (
        "Kenya census and UNHCR data",
        ["Kenya census", "UNHCR data"],
        ["elected-closest-definite", "elected-publisher-definite"],
        ("catalogue", None),
        [["step(recall)", "step(shape)", "step(bind)", "step(answer)"]] * 2,
    ),
    "another-part-answers": (
        "Kenya census and adolescent birth rate data",
        ["census", "adolescent birth rate data"],
        ["elected-closest-definite", "elected-named-definite"],
        ("resolution", ["definite", "definite"]),
        [
            [
                "step(recall)",
                "FrameEvent",
                "step(shape)",
                "ShapeEvent",
                "step(bind)",
                "step(answer)",
                "SlotOptionsEvent",
            ],
            [
                "step(recall)",
                "FrameEvent",
                "step(shape)",
                "ShapeEvent",
                "step(bind)",
                "step(answer)",
                "SlotOptionsEvent",
            ],
        ],
    ),
}


def _leg_events(events: Sequence[Event], index: int) -> list[str]:
    """The events of `events` leg `index` sent: its `step`, `frame` and `shape` events, and
    the `slot_options` events `_leg` sends for it."""
    return _disposition_shape(
        [
            ev
            for ev in events
            if (isinstance(ev, StepEvent | FrameEvent | ShapeEvent) and ev.variable_index == index)
            or (isinstance(ev, SlotOptionsEvent) and ev.spec_id == f"leg{index}")
        ]
    )


@pytest.mark.parametrize(
    ("query", "variables", "recalls", "answer", "legs"), _HELD.values(), ids=list(_HELD)
)
def test_a_text_naming_sources_alone_holds_each_leg_frame_and_shape_until_its_words_name_the_measure(
    catalogue: CatalogueSnapshot,
    query: str,
    variables: list[str],
    recalls: list[str],
    answer: tuple[str, list[str] | None],
    legs: list[list[str]],
):
    """On a text naming sources alone, a leg's `frame` and `shape` events, and every event
    after them, wait until its final result shows its words name the elected measure. A
    copy of the part settled on a shape the words name releases nothing unless the part
    adopts it. A leg whose words do not name its measure releases neither and goes on
    answering: a catalogue answer sends its held `step` events alone, and drops the rest,
    and a resolution another part keeps sends them all once the legs end, with the part's
    own closest-measure answer. A part that answers rests on its readings: a candidates part
    on every reading it offers, so one reading the words name keeps both, though the part
    first elected a measure they do not name, and a part offering none they name converts,
    though it first elected one they name; a definite answer on a stand-in the part never
    adopted rests on the stand-in, whatever it elected. A refusal rests on the election as
    it settled, whatever later relabels the shape. Each leg's events arrive in the order it
    sent them."""

    async def _leg(variable, *, variable_index, emit, **kwargs):
        async def step(name):
            await emit(StepEvent(variable_index=variable_index, step=name, ran=True, ms=1))

        await step("recall")
        region = await _elected_region(
            variable, recalls[variable_index], emit=emit, variable_index=variable_index, **kwargs
        )
        if region.status != "no_data":
            await step("answer")
            await emit(
                SlotOptionsEvent.model_construct(
                    kind="slot_options", spec_id=f"leg{variable_index}"
                )
            )
        return region

    llm = ExtractOnlyLLM(
        _disposition_extraction("resolution", entities=["Kenya"], variables=variables)
    )
    with bound_catalogue(catalogue), patch("search.engine.fanout.resolve_variable", _leg):
        events = _door_events(query, llm, _GateResolver(), graph=FakeGraph())

    kind, statuses = answer
    response = _disposition_answer(events)
    assert response.kind == kind
    if statuses is not None:
        assert [part.status for part in response.parts] == statuses
        # Every candidates part of these rows offers two readings.
        assert all(
            len(part.candidates.specs) == 2
            for part in response.parts
            if part.status == "candidates"
        )
    assert [_leg_events(events, i) for i in range(len(variables))] == legs


def test_a_part_whose_leg_failed_stays_a_resolution(catalogue: CatalogueSnapshot):
    """A leg that raised reads no measure for a reason other than the words, so its part
    names no catalogue question."""

    async def _recalled(variable, **kwargs):
        if variable == "Kenya census":
            raise RuntimeError("recall failed")
        return stub_region(variable)

    query = "Kenya census and adolescent birth rate data"
    llm = ExtractOnlyLLM(
        _disposition_extraction(
            "resolution",
            entities=["Kenya"],
            variables=["Kenya census", "adolescent birth rate data"],
        )
    )
    with bound_catalogue(catalogue), patch("search.engine.fanout.resolve_variable", _recalled):
        response = _disposition_answer(
            _disposition_events(query, llm, StubResolver(), graph=FakeGraph())
        )

    assert response.kind == "resolution"


def test_a_catalogue_answer_whose_source_scan_fails_names_no_source(
    catalogue: CatalogueSnapshot,
):
    """The scan only scopes the answer, so one that fails leaves every entity a place
    candidate and names no source. The run is not marked degraded."""
    llm = ExtractOnlyLLM(_disposition_extraction("catalogue", entities=["Kenya"]))

    def _fails(*args, **kwargs):
        raise RuntimeError("code index unreadable")

    with bound_catalogue(catalogue), patch.object(raw_text, "scan_sources", _fails):
        events = _disposition_events("Kenya Census data", llm, StubResolver())

    response = _disposition_answer(events)
    assert response.kind == "catalogue"
    assert response.scope.sources == []
    assert response.scope.place == GraphRef(ref="country/KEN", label="Kenya")
    (done,) = [ev for ev in events if isinstance(ev, DoneEvent)]
    assert done.degraded_leg is False


def test_a_source_hit_naming_no_reference_takes_no_place(catalogue: CatalogueSnapshot):
    """A hit whose words name several references, one a publishing Source, names no source
    on `scope.sources`, so the place inside it stays a place."""
    publisher = SourceReference(ref="dc/s/OpenDataForAfrica", label="Open Data", kind="source")

    def _with_publisher(dictionary, text):
        named = match_source_words(dictionary, text)
        if text.casefold() != "kenya census" or isinstance(named, SourceCollection):
            return named
        return (*named, publisher)

    llm = ExtractOnlyLLM(_disposition_extraction("catalogue", entities=["Kenya"]))
    with (
        bound_catalogue(catalogue),
        patch("dfo_apis.search.reading.matches.source_scan.match_source_words", _with_publisher),
    ):
        response = _disposition_answer(
            _disposition_events("what Kenya Census data do you hold", llm, StubResolver())
        )

    assert response.scope.sources == []
    assert response.scope.place == GraphRef(ref="country/KEN", label="Kenya")


_KENYA_CENSUS_REF = "dc/d/OpenDataForAfrica_KenyaCensus"


@pytest.mark.parametrize(
    ("query", "entities", "dropped", "dated", "references"),
    [
        ("Kenya census", ["Kenya"], [], False, [_KENYA_CENSUS_REF]),
        ("the Kenya census", ["Kenya"], [], False, [_KENYA_CENSUS_REF]),
        ("show me the Kenya census", ["Kenya"], [], False, [_KENYA_CENSUS_REF]),
        ("Kenya Census data", ["Kenya"], [], False, [_KENYA_CENSUS_REF]),
        ("World Bank data", ["World Bank"], [], False, ["dc/s/WorldBank"]),
        ("IOM DTM", [], [], False, ["undata/p/IOM_DTM"]),
        ("Kenya census 2019", ["Kenya"], [], True, None),
        ("CRS for Kenya", ["Kenya"], [], False, None),
        ("DAC2a to Kenya", ["Kenya"], [], False, None),
        ("Kenya census data for Nairobi", ["Kenya", "Nairobi"], [], False, None),
        ("Kenya census data for Kenya", ["Kenya"], [], False, None),
        ("CRS for Africa", ["Africa"], [], False, None),
        ("data as published by the World Bank", ["World Bank"], [], False, ["dc/s/WorldBank"]),
        ("World Bank data by country", ["World Bank"], ["by country"], False, None),
    ],
)
def test_a_text_names_sources_alone_only_where_it_names_no_place_outside_them(
    dictionary: SourceDictionary,
    query: str,
    entities: list[str],
    dropped: list[str],
    dated: bool,
    references: list[str] | None,
):
    """A place inside a source's name is a word of the name, so "Kenya census" names the
    Kenya Census alone, whatever words no field of the extraction holds stand beside it. A
    date, or an entity or dropped qualifier outside the read's request phrases, a place
    among them, asks for more than the sources (`None`). The rows' requests are
    `_REQUESTS`'."""
    alone = sources_alone(
        query,
        dictionary=dictionary,
        entity_spans=entities,
        index=get_index(),
        requests=_requests(query),
        dropped_qualifiers=dropped,
        dated_or_operated=dated,
    )

    if references is None:
        assert alone is None
    else:
        assert alone is not None
        assert [reference.ref for reference in alone.references] == references


@pytest.mark.parametrize("sources_alone_first", [True, False])
def test_a_wording_naming_sources_alone_shares_no_layer2_entry_with_one_that_does_not(
    catalogue: CatalogueSnapshot, sources_alone_first: bool
):
    """Two wordings of one extraction of several parts, one naming sources alone and one
    ("... for Kenya") naming a place besides, key apart on layer 2, in either order, so the
    first one's stored answer is not served to the other."""
    cache = ResponseCache()
    variables = ["Kenya census", "adolescent birth rate data"]
    extraction = _disposition_extraction("resolution", entities=["Kenya"], variables=variables)
    queries = [
        "Kenya census and adolescent birth rate data",
        "Kenya census and adolescent birth rate data for Kenya",
    ]
    if not sources_alone_first:
        queries.reverse()
    kinds = []
    with bound_catalogue(catalogue):
        for query in queries:
            response = _disposition_answer(
                _door_events(
                    query,
                    ExtractOnlyLLM(extraction),
                    StubResolver(),
                    graph=FakeGraph(),
                    response_cache=cache,
                )
            )
            kinds.append((query.endswith("for Kenya"), response.kind))

    by_wording = dict(kinds)
    assert by_wording[False] == "catalogue"
    assert by_wording[True] != "catalogue"


def test_a_resolution_of_several_parts_naming_sources_alone_keeps_its_layer2_entry(
    catalogue: CatalogueSnapshot,
):
    """A request of several parts whose text names sources alone and stays a resolution
    reads no text its layer-2 key lacks, so it stores its answer there, and a second
    wording of the same extraction and read, keyed apart on layer 1 by its punctuation, is
    served it."""

    async def _leg(variable, *, variable_index, **kwargs):
        recall = ("elected-closest-definite", "elected-named-definite")[variable_index]
        return await _elected_region(variable, recall, variable_index=variable_index, **kwargs)

    cache = ResponseCache()
    extraction = _disposition_extraction(
        "resolution", entities=["Kenya"], variables=["census", "adolescent birth rate data"]
    )
    queries = (
        "Kenya census and adolescent birth rate data",
        "Kenya census and adolescent birth rate data?",
    )
    with bound_catalogue(catalogue), patch("search.engine.fanout.resolve_variable", _leg):
        responses = [
            _disposition_answer(
                _door_events(
                    query,
                    ExtractOnlyLLM(extraction),
                    _GateResolver(),
                    graph=FakeGraph(),
                    response_cache=cache,
                )
            )
            for query in queries
        ]

    assert [response.kind for response in responses] == ["resolution", "resolution"]
    assert cache.stats().hits == 1


@pytest.mark.parametrize(
    ("query", "variables", "entities", "resolved"),
    [
        (
            "South Africa budget deficit",
            ["budget deficit"],
            ["South Africa"],
            [["South Africa"]],
        ),
        (
            "Ghana debt service to the World Bank",
            ["debt service"],
            ["Ghana", "World Bank"],
            [["Ghana"]],
        ),
        (
            "aid to Kenya from the Food and Agriculture Organization of the United Nations",
            ["aid"],
            ["Kenya", "United Nations"],
            [["Kenya", "United Nations"]],
        ),
    ],
    ids=["measure-holds-the-key", "contested-organisation", "contested-organisation-holds-a-place"],
)
def test_a_resolution_moved_to_studio_reads_its_sources_against_its_measures(
    catalogue: CatalogueSnapshot,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    variables: list[str],
    entities: list[str],
    resolved: list[list[str]],
):
    """A resolution Studio takes answers declined with its variables, which the source scan
    reads as measures. A key the measure shares words with is the measure's and its place
    stays a place, and an organisation that may be a party names no source."""
    studio_router.clear_memo()
    monkeypatch.setattr(studio_router, "LANE", studio_router.router_lane())
    monkeypatch.setattr(studio_router, "ask", RouterAsk(0.75))
    llm = ExtractOnlyLLM(
        _disposition_extraction("resolution", entities=entities, variables=variables)
    )
    resolver = StubResolver()
    request = ResolveRequest(input=RawTextInput(query=query, studio_routing=True))

    async def _collect() -> list[Event]:
        return [
            ev
            async for ev in resolve_events(
                request,
                graph=FakeGraph(),
                resolver=cast(EntityResolver, resolver),
                llm=llm,
                sdmx=EMPTY_SDMX,
            )
        ]

    with bound_catalogue(catalogue):
        response = _disposition_answer(asyncio.run(_collect()))
    studio_router.clear_memo()

    assert response.kind == "declined"
    assert response.reason == "requires_analysis"
    assert response.scope.sources == []
    assert [[name for name in call if name != "World Bank"] for call in resolver.calls] == resolved


_OWE_DEBT_AND_INTEREST = "what does Zambia owe the IMF in debt and interest"


@pytest.mark.parametrize(
    ("query", "words", "entity", "measure", "stated"),
    [
        # dq-ids-011: a role the extraction keeps states it, though the model misquoted its
        # cue ("owes" for "owe").
        pytest.param(
            "what does Zambia owe the IMF",
            "IMF",
            ExtractedEntity(text="IMF", span="IMF", role="creditor", cue="owes"),
            "debt",
            True,
            id="kept role, misquoted cue",
        ),
        # dq-mls-018: a cue the query holds states it with no role.
        pytest.param(
            "How much goes through the World Bank?",
            "World Bank",
            ExtractedEntity(text="World Bank", span="World Bank", cue="through"),
            "financial flows",
            True,
            id="held cue, no role",
        ),
        pytest.param(
            _OWE_DEBT_AND_INTEREST,
            "IMF",
            ExtractedEntity(text="IMF", span="IMF", cue="lends"),
            "debt",
            False,
            id="no role, cue not held",
        ),
        pytest.param(
            _OWE_DEBT_AND_INTEREST,
            "IMF",
            ExtractedEntity(text="IMF", span="IMF"),
            "debt",
            False,
            id="no role, no cue",
        ),
        # A cue that is the organisation's own name reads its role off the measure.
        pytest.param(
            _OWE_DEBT_AND_INTEREST,
            "IMF",
            ExtractedEntity(text="IMF", span="IMF", role="source", cue="IMF"),
            "debt",
            False,
            id="own name as cue",
        ),
        # An entity scoping only the other measure states no role in this part.
        pytest.param(
            _OWE_DEBT_AND_INTEREST,
            "IMF",
            ExtractedEntity(text="IMF", span="the IMF", role="creditor", cue="owe", variables=[1]),
            "debt",
            False,
            id="other part",
        ),
        pytest.param(
            _OWE_DEBT_AND_INTEREST,
            "IMF",
            ExtractedEntity(text="IMF", span="the IMF", role="creditor", cue="owe", variables=[1]),
            "interest",
            True,
            id="its own part",
        ),
    ],
)
def test_an_organisations_role_is_stated_by_a_kept_role_or_a_held_cue_in_its_part(
    query: str, words: str, entity: ExtractedEntity, measure: str, stated: bool
):
    """`query`'s extraction holds `entity` beside the measures "debt" and "interest", or
    "financial flows" alone, and is read for the part of `measure`."""
    variables = ["financial flows"] if measure == "financial flows" else ["debt", "interest"]
    extraction = Extraction(kind="resolution", variables=variables, entities=[entity])

    assert raw_text._role_stated(extraction, words, measure=measure, query=query) == stated


def test_the_party_reading_keeps_an_extracted_organisation_as_its_entity(
    catalogue: CatalogueSnapshot,
):
    """ "World Bank data on aid from the World Bank to Kenya": the first "World Bank" is the
    source of the numbers, and the extraction returned the second as the donor, which is
    contested. The source reading reads both as the source; the party reading keeps the
    extracted World Bank, with its origin role, and the first "World Bank" as its source."""
    query = "World Bank data on aid from the World Bank to Kenya"
    extraction = Extraction(
        kind="resolution",
        variables=["aid"],
        entities=[
            ExtractedEntity(text="World Bank", span="World Bank", role="source", cue="from"),
            ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to"),
        ],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction, ExtractionResult(extraction=extraction, qualifiers={}), query=query
        )

    assert prep.entities == ["Kenya"]
    assert prep.per_variable_sources == [(_in("World Bank"),)]
    assert prep.per_variable_party_readings is not None
    (party,) = prep.per_variable_party_readings
    assert party is not None
    assert [organisation.role_stated for organisation in party.contested] == [True]
    assert party.reading.entities == ["World Bank", "Kenya"]
    assert [role.axis for role in party.reading.entity_roles["World Bank"]] == ["origin"]
    scope = party.reading.source_scope
    assert isinstance(scope, SourceScope)
    assert scope.named


@pytest.mark.parametrize(
    ("query", "variables", "entity_spans", "requests", "contested"),
    [
        # The read does not mark the World Bank as the publisher, an entity or not: it may
        # be the creditor.
        (
            "Ghana debt service to the World Bank",
            ["debt service"],
            ["Ghana"],
            [_ask("the World Bank", _org("World Bank"))],
            ["World Bank"],
        ),
        (
            "Ghana debt service to the World Bank",
            ["debt service"],
            ["Ghana", "World Bank"],
            [_ask("the World Bank", _org("World Bank"))],
            ["World Bank"],
        ),
        (
            "World Bank IDA concessional flows to Kenya",
            ["IDA concessional flows"],
            ["World Bank", "Kenya"],
            [_ask("World Bank", _org("World Bank"))],
            ["World Bank"],
        ),
        (
            "World Bank GNI of Denmark",
            ["World Bank GNI"],
            ["Denmark"],
            [_ask("World Bank", _org("World Bank"))],
            ["World Bank"],
        ),
        (
            "IMF GDP current prices Kenya",
            ["GDP"],
            ["Kenya"],
            [_ask("IMF", _org("IMF"))],
            ["IMF"],
        ),
        # The read's publisher mark makes it the source, and a table names no party.
        (
            "World Bank data on aid to Ghana",
            ["aid"],
            ["Ghana"],
            [_ask("World Bank data", _by("World Bank"))],
            [],
        ),
        (
            "GDP of Kenya according to the IMF",
            ["GDP"],
            ["Kenya"],
            [_ask("according to the IMF", _by("IMF"))],
            [],
        ),
        (
            "education aid to Kenya from the CRS",
            ["education aid"],
            ["Kenya"],
            [_ask("from the CRS", _src("CRS"))],
            [],
        ),
        # The OECD is a source the entity pack does not name, so it is no party here.
        (
            "OECD education aid to Kenya",
            ["education aid"],
            ["Kenya"],
            [_ask("OECD", _org("OECD"))],
            [],
        ),
    ],
)
def test_an_unmarked_organisation_the_pack_names_is_contested(
    dictionary: SourceDictionary,
    query: str,
    variables: list[str],
    entity_spans: list[str],
    requests: list[SourceRequest],
    contested: list[str],
):
    scanned = scan_sources(
        query,
        dictionary=dictionary,
        measures=variables,
        entity_spans=entity_spans,
        index=get_index(),
        requests=requests,
    )
    assert [hit.text for hit in scanned.hits if hit.contested] == contested


@pytest.mark.parametrize(
    ("query", "variables", "entity_spans", "found"),
    [
        (
            "Global Fund disbursements to Kenya",
            ["Global Fund disbursements"],
            ["Kenya"],
            [("Global Fund", (0,))],
        ),
        # A short name matches only in capitals; "who" is a word.
        ("who funds GAVI in Kenya", ["funds"], ["Kenya"], [("GAVI", (0,))]),
        ("WHO funding to Kenya and GDP of Kenya", ["funding", "GDP"], ["Kenya"], []),
        # A source the read requests, an entity's words and a longer entity are not
        # recovered; an organisation the read does not request is.
        ("Ghana debt service to the World Bank", ["debt service"], ["Ghana"], []),
        (
            "Ghana debt service owed to the World Bank",
            ["debt service"],
            ["Ghana"],
            [("World Bank", (0,))],
        ),
        ("aid from the Global Fund to Malawi", ["aid"], ["Global Fund", "Malawi"], []),
        (
            "World Bank IDA concessional flows to Kenya",
            ["concessional flows"],
            ["World Bank IDA", "Kenya"],
            [],
        ),
        # A name is written as one: capitalised at both ends, or an acronym in capitals. The
        # pack's generic aliases ("international finance", "multilateral fund") name nothing
        # in lower case.
        ("international finance flows to Kenya", ["international finance flows"], ["Kenya"], []),
        (
            "multilateral fund disbursements to Ghana",
            ["multilateral fund disbursements"],
            ["Ghana"],
            [],
        ),
        (
            "International Finance Corporation investments in Kenya",
            ["investments"],
            ["Kenya"],
            [("International Finance Corporation", (0,))],
        ),
        ("IFC investments in Kenya", ["investments"], ["Kenya"], [("IFC", (0,))]),
        # A short name written as the pack stores it reads as one.
        ("Gavi disbursements to Kenya", ["disbursements"], ["Kenya"], [("Gavi", (0,))]),
        ("AfDB loans to Ghana", ["loans"], ["Ghana"], [("AfDB", (0,))]),
        ("IsDB financing to Senegal", ["financing"], ["Senegal"], [("IsDB", (0,))]),
        # A capital that only opens the sentence names nothing: no name of WHO holds "Who".
        ("Who funds GAVI in Kenya", ["funds"], ["Kenya"], [("GAVI", (0,))]),
        # Each attaches to the measures a source would: here the nearest before it.
        (
            "grants from GAVI to Kenya and GDP of Kenya",
            ["grants", "GDP"],
            ["Kenya"],
            [("GAVI", (0,))],
        ),
    ],
)
def test_find_organisations_reads_the_pack_names_no_source_or_entity_holds(
    dictionary: SourceDictionary,
    query: str,
    variables: list[str],
    entity_spans: list[str],
    found: list[tuple[str, tuple[int, ...]]],
):
    """The rows' requests are `_REQUESTS`'."""
    mentions = find_organisations(
        query,
        dictionary=dictionary,
        entity_spans=entity_spans,
        measures=variables,
        index=get_index(),
        requests=_requests(query),
    )
    assert [(mention.text, mention.targets) for mention in mentions] == found


@pytest.mark.parametrize(
    ("query", "variables", "entity_spans", "requests", "found"),
    [
        # The lender a requested parent's name opens still reads.
        (
            "World Bank IDA concessional flows to Kenya",
            ["IDA concessional flows"],
            ["Kenya"],
            [_ask("World Bank", _org("World Bank"))],
            [("IDA", (0,))],
        ),
        # The parent's name before an entity qualifies it and names no second organisation.
        ("World Bank IDA loans to Kenya", ["loans"], ["IDA", "Kenya"], [], []),
        # A run overlapping both an entity and a requested source is passed over whole.
        # The entity is checked first, so the lender after the source is not reported.
        (
            "World Bank IDA loans to Kenya",
            ["loans"],
            ["IDA", "Kenya"],
            [_ask("World Bank", _org("World Bank"))],
            [],
        ),
        # A run overlapping an entity is passed over whole, the names inside it with it.
        (
            "Black Sea Trade and Development Bank loans to Kenya",
            ["loans"],
            ["Black Sea", "Kenya"],
            [],
            [],
        ),
    ],
)
def test_find_organisations_reads_on_only_after_a_taken_span(
    dictionary: SourceDictionary,
    query: str,
    variables: list[str],
    entity_spans: list[str],
    requests: list[SourceRequest],
    found: list[tuple[str, tuple[int, ...]]],
):
    """Where the pack's longest name at a word overlaps a requested source, a shorter name
    is one only where it starts after that source. Where it overlaps an entity, no name
    inside it is one."""
    mentions = find_organisations(
        query,
        dictionary=dictionary,
        entity_spans=entity_spans,
        measures=variables,
        index=get_index(),
        requests=requests,
    )
    assert [(mention.text, mention.targets) for mention in mentions] == found


@pytest.mark.parametrize(
    ("query", "found"),
    [
        # The stored name running into the requested World Bank yields to the shorter one
        # ending before it.
        ("Gates Foundation World Bank grants to Kenya", ["Gates Foundation"]),
        # With no shorter name before the source the scan moves past the source.
        ("Gates World Bank grants to Kenya", []),
    ],
)
def test_find_organisations_tries_shorter_names_before_a_requested_source(
    dictionary: SourceDictionary,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    found: list[str],
):
    """The pack here also stores "Gates Foundation World Bank", "Gates World Bank" and
    "Gates Foundation", so the longest name at "Gates" overlaps the requested World Bank."""
    stored = {"gates foundation world bank", "gates world bank", "gates foundation"}
    named = source_scan.is_organisation_name
    monkeypatch.setattr(
        source_scan,
        "is_organisation_name",
        lambda text: text.casefold() in stored or named(text),
    )
    mentions = find_organisations(
        query,
        dictionary=dictionary,
        entity_spans=["Kenya"],
        measures=["grants"],
        index=get_index(),
        requests=[_ask("World Bank", _org("World Bank"))],
    )
    assert [mention.text for mention in mentions] == found


def _prep(query: str, extraction: Extraction, catalogue: CatalogueSnapshot) -> Any:
    with bound_catalogue(catalogue):
        return raw_text._prepare_extraction(
            extraction, ExtractionResult(extraction=extraction, qualifiers={}), query=query
        )


@pytest.mark.parametrize(
    ("entities", "role_stated"),
    [
        ([ExtractedEntity(text="Ghana", span="Ghana")], False),
        (
            [
                ExtractedEntity(text="Ghana", span="Ghana"),
                ExtractedEntity(
                    text="World Bank", span="the World Bank", role="creditor", cue="to"
                ),
            ],
            True,
        ),
        # Listed with no role and no cue, the World Bank states no role.
        (
            [
                ExtractedEntity(text="Ghana", span="Ghana"),
                ExtractedEntity(text="World Bank", span="World Bank"),
            ],
            False,
        ),
    ],
)
def test_the_raw_text_door_records_whether_the_extraction_states_the_organisation_s_role(
    catalogue: CatalogueSnapshot, entities: list[ExtractedEntity], role_stated: bool
):
    """ "Ghana debt service to the World Bank" contests the World Bank either way. Its contest
    records whether the extraction states the World Bank's role, which decides between two
    possible readings (`source_choice.choose_reading`)."""
    extraction = Extraction(kind="resolution", variables=["debt service"], entities=entities)
    prep = _prep("Ghana debt service to the World Bank", extraction, catalogue)

    (party,) = prep.per_variable_party_readings
    assert [(organisation.words, organisation.role_stated) for organisation in party.contested] == [
        ("World Bank", role_stated)
    ]


def test_the_raw_text_door_reads_an_uncued_world_bank_both_ways_and_a_cued_one_as_the_source(
    catalogue: CatalogueSnapshot,
):
    """ "Ghana debt service to the World Bank", with no entity for the World Bank, reads it
    as its source and holds a reading with the World Bank as an entity and no source, whose
    contest names IBRD and IDA and that the extraction states no role for it.
    "World Bank data on aid to Ghana" reads it as the source alone."""
    ghana = Extraction(
        kind="resolution",
        variables=["debt service"],
        entities=[ExtractedEntity(text="Ghana", span="Ghana")],
    )
    cued = Extraction(
        kind="resolution",
        variables=["aid"],
        entities=[ExtractedEntity(text="Ghana", span="Ghana", role="recipient", cue="to")],
    )

    contested = _prep("Ghana debt service to the World Bank", ghana, catalogue)
    source_only = _prep("World Bank data on aid to Ghana", cued, catalogue)

    assert contested.entities == ["Ghana"]
    assert contested.per_variable_sources == [(_in("World Bank"),)]
    (party,) = contested.per_variable_party_readings
    assert party.contested == (
        ContestedOrganisation(
            words="World Bank",
            parties=frozenset(
                {
                    "InternationalBankForReconstructionAndDevelopment",
                    "InternationalDevelopmentAssociation",
                }
            ),
            role_stated=False,
            mention=0,
            entity="World Bank",
        ),
    )
    assert party.reading.entities == ["Ghana", "World Bank"]
    assert party.reading.source_scope is None

    assert source_only.per_variable_sources == [(_in("World Bank"),)]
    assert source_only.per_variable_party_readings is None


def test_the_raw_text_door_reads_a_publisher_before_the_indicator_as_a_source_mention(
    catalogue: CatalogueSnapshot,
):
    """ "World Bank GNI of Denmark": the model leaves the World Bank in the measure. The
    part's source mention is the World Bank, and its party reading, which the part runs only
    where the data read the World Bank as a party, records that the extraction states no
    role for it."""
    extraction = Extraction(
        kind="resolution",
        variables=["World Bank GNI"],
        entities=[ExtractedEntity(text="Denmark", span="Denmark")],
    )
    prep = _prep("World Bank GNI of Denmark", extraction, catalogue)

    assert prep.per_variable_sources == [(_in("World Bank"),)]
    (party,) = prep.per_variable_party_readings
    assert [organisation.role_stated for organisation in party.contested] == [False]
    assert party.reading.entities == ["Denmark", "World Bank"]


def test_the_raw_text_door_recovers_the_global_fund_as_the_provider(
    catalogue: CatalogueSnapshot,
):
    """ "Global Fund disbursements to Kenya": the model leaves the Global Fund in the
    measure. The Global Fund is no source, so the door adds it as an entity, and it stands
    straight before the measure word, so it is the provider."""
    extraction = Extraction(
        kind="resolution",
        variables=["Global Fund disbursements"],
        entities=[ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to")],
    )
    prep = _prep("Global Fund disbursements to Kenya", extraction, catalogue)

    assert prep.entities == ["Kenya", "Global Fund"]
    assert [role.axis for role in prep.per_variable_entity_roles[0]["Global Fund"]] == ["origin"]
    assert prep.per_variable_sources == [()]
    assert prep.per_variable_party_readings is None


class _KeyingScope:
    """A cache scope that misses and keeps the layer-2 key a real scope builds from the
    lookup the door makes."""

    def __init__(self) -> None:
        self.key: str | None = None

    async def lookup_parsed(self, **kwargs):
        scope = make_scope(ResponseCache(max_bytes=10_000_000, max_entry_bytes=10_000_000))
        await scope.lookup_parsed(**kwargs)
        self.key = scope._layer2_key
        await scope.release()
        return None

    def hold_samples(self, llm):
        return llm

    def note_extraction(self, *agreed) -> None:
        pass

    def note_health(
        self,
        *,
        timed_out: bool = False,
        degraded_leg: bool = False,
        trailing_incomplete: bool = False,
    ) -> None:
        pass


def _layer2_key(
    query: str,
    extraction: Extraction,
    catalogue: CatalogueSnapshot,
    *,
    exclusions: Sequence[Exclusion] = (),
) -> str | None:
    """The layer-2 key the raw-text door looks `query` up under, `extraction` its parse of
    the blanked text and `exclusions` what the door's read finds it leaves out."""
    scope = _KeyingScope()

    async def _extract(query, *, llm):
        return ExtractionResult(extraction=extraction, qualifiers={}), None

    async def _resolve_variable(variable, **kwargs):
        return stub_region(variable)

    async def _combiner(regions, **kwargs):
        yield None

    async def _read_exclusions(query, *, llm, sources=None):
        return ExclusionRead(exclusions=list(exclusions)), None, FixedAgreement(True)

    async def _run() -> None:
        graph = FakeGraph()
        async with scoped_concurrency():
            async for _ in raw_text.handle(
                RawTextInput(query=query),
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                materialise_graph=None,
                materialise_sdmx=None,
                start_ms=0,
                params=params(),
                scope=scope,  # ty: ignore[invalid-argument-type]
            ):
                pass

    with (
        bound_catalogue(catalogue),
        patch("search.engine.entry.raw_text.extract", _extract),
        patch("search.engine.entry.raw_text.read_exclusions", _read_exclusions),
        patch("search.engine.fanout.resolve_variable", _resolve_variable),
        patch("search.engine.entry.raw_text._stream_combined_regions", _combiner),
    ):
        asyncio.run(_run())
    return scope.key


def test_an_organisation_the_door_adds_with_no_role_keys_layer2_apart(
    catalogue: CatalogueSnapshot,
):
    """ "health aid and education aid with GAVI in Kenya": the door adds GAVI as an entity
    of both parts and grounds no role for it, so the parts' roles match the query without
    it, and a query of two parts keys on no query text. The layer-2 key holds the entities
    of the extraction the door prepared, so the two queries key apart."""
    extraction = Extraction(
        kind="resolution",
        variables=["health aid", "education aid"],
        entities=[ExtractedEntity(text="Kenya", span="Kenya")],
    )

    with_gavi = _layer2_key(
        "health aid and education aid with GAVI in Kenya", extraction, catalogue
    )
    without = _layer2_key("health aid and education aid in Kenya", extraction, catalogue)

    assert with_gavi is not None
    assert without is not None
    assert with_gavi != without


def test_a_lower_case_organisation_reaches_the_part_through_the_extraction(
    catalogue: CatalogueSnapshot, dictionary: SourceDictionary
):
    """ "global fund disbursements to kenya": a lower-case run names no organisation to the
    scan (`source_scan._names_an_organisation`), so the Global Fund reaches the part as the
    entity the extraction returns, once, and is no source."""
    query = "global fund disbursements to kenya"
    extraction = Extraction(
        kind="resolution",
        variables=["disbursements"],
        entities=[
            ExtractedEntity(text="global fund", span="global fund"),
            ExtractedEntity(text="kenya", span="kenya", role="recipient", cue="to"),
        ],
    )
    found = find_organisations(
        query,
        dictionary=dictionary,
        entity_spans=[],
        measures=extraction.variables,
        index=get_index(),
    )
    prep = _prep(query, extraction, catalogue)

    assert found == []
    assert prep.entities == ["global fund", "kenya"]
    assert prep.per_variable_sources == [()]
    assert prep.per_variable_party_readings is None


def _refusal(variable: str, reason: NoDataReason) -> RegionResult:
    return RegionResult(
        variable_text=variable,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=(),
        timing_by_step={},
    )


def _stream_door(
    query: str,
    prep: Any,
    catalogue: CatalogueSnapshot,
    pipeline: Callable[..., Awaitable[RegionResult]],
    *,
    degrade_on_error: bool,
) -> list[RegionResult]:
    """The regions the raw-text fan-out answers `prep`'s parts with, `pipeline` standing in
    for `resolve_variable`."""
    graph = FakeGraph()

    async def _scenario() -> _FanOutResult:
        out = _FanOutResult()
        with bound_catalogue(catalogue), patch("search.engine.fanout.resolve_variable", pipeline):
            async for _event in _run_variables_streaming(
                prep.unique,
                out=out,
                per_variable_entities=prep.per_variable_entities,
                per_variable_entity_roles=prep.per_variable_entity_roles,
                per_variable_source_scopes=prep.per_variable_source_scopes,
                per_variable_party_readings=prep.per_variable_party_readings,
                entities=prep.entities,
                date_request=None,
                query=query,
                pac=False,
                graph=graph,
                resolver=make_resolver(graph),
                admission=Admission(graph=graph),
                llm=FakeLLM(responses={}),
                binder=GeminiBinder(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                base_timing={},
                pre_resolved=None,
                deadline=time.monotonic() + 3600,
                use_semaphore=False,
                coverage=empty_coverage_snapshot(),
                degrade_on_error=degrade_on_error,
                door="raw_text",
            ):
                pass
        return out

    return asyncio.run(_scenario()).regions


_IDS = "provenance/WorldBankInternationalDebtStatistics"
_WDI = "provenance/WorldBankWorldDevelopmentIndicators"
_CRS = "provenance/OECDCreditorReportingSystem"
_DAC2A = "provenance/OECDDAC2A"
_DAC1 = "provenance/OECDDAC1"
_WEO = "provenance/IMFWorldEconomicOutlook"
_FLOW: frozenset[RoleAxis] = frozenset({"origin", "destination"})
_DONOR: frozenset[RoleAxis] = frozenset({"origin"})
# The World Bank's tables a source reading of it is scoped to.
_WORLD_BANK_TABLES = frozenset({_IDS, _WDI})
# Where the index publishes IBRD and IDA as parties.
_WORLD_BANK_PARTIES: frozenset[tuple[str, RoleAxis]] = frozenset(
    {
        (_IDS, "origin"),
        (_CRS, "origin"),
        (_DAC2A, "origin"),
        (_DAC2A, "destination"),
    }
)
_IDS_DEBT = RecalledFamily(datasets=frozenset({_IDS}), axes=_FLOW)
_IDS_DEBT_STOCK = RecalledFamily(datasets=frozenset({_IDS}), axes=frozenset[RoleAxis]({"origin"}))
_WDI_SERIES = RecalledFamily(datasets=frozenset({_WDI}), axes=frozenset())
_DAC2A_FLOW = RecalledFamily(datasets=frozenset({_DAC2A}), axes=_FLOW)
_CRS_FLOW = RecalledFamily(datasets=frozenset({_CRS}), axes=_FLOW)
_WEO_GDP = RecalledFamily(datasets=frozenset({_WEO}), axes=frozenset())
_IDS_BY_DEBTOR = RecalledFamily(
    datasets=frozenset({_IDS}), axes=frozenset[RoleAxis]({"destination"})
)
# An IDS row the fixture index lists, with a creditor and a debtor, and a GDP series it
# does not list.
_IDS_BY_CREDITOR = "Amount_FinancialFlow_Buyback_PublicOrPubliclyGuaranteed_ByCreditor_Nominal"
_GDP_SERIES = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"


@pytest.mark.parametrize(
    (
        "measure",
        "scoped",
        "allowed",
        "role_stated",
        "role",
        "source_possible",
        "answered",
        "discloses",
    ),
    [
        # IDS debt service publishes IBRD and IDA as creditors and the World Bank's tables
        # hold it too, so both readings are possible. The extraction states the World Bank's
        # role: the party reading refuses entity_ambiguous.
        pytest.param(
            [_IDS_DEBT],
            [_IDS_DEBT],
            _WORLD_BANK_TABLES,
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="Ghana debt service to the World Bank",
        ),
        # Both readings are possible and the extraction states the World Bank's role by the
        # cue "through", which names no direction.
        pytest.param(
            [_IDS_DEBT],
            [_IDS_DEBT],
            _WORLD_BANK_TABLES,
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="How much goes through the World Bank",
        ),
        # GNI families are subject-only, so the World Bank is no party there, whatever the
        # extraction states.
        pytest.param(
            [_WDI_SERIES],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            False,
            "source",
            True,
            None,
            None,
            id="World Bank GNI of Denmark",
        ),
        pytest.param(
            [_WDI_SERIES],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            True,
            "source",
            True,
            None,
            None,
            id="World Bank GNI of Denmark, the World Bank an entity",
        ),
        # DAC2a publishes IBRD and IDA as recipients, and no World Bank table holds the
        # measure, so the party reading is the only one, whatever the extraction states.
        pytest.param(
            [_DAC2A_FLOW],
            [],
            _WORLD_BANK_TABLES,
            False,
            "party",
            False,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="World Bank core contributions",
        ),
        pytest.param(
            [_DAC2A_FLOW],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="Norway contributions to the World Bank",
        ),
        # Both readings are possible and the extraction states no role for the World Bank:
        # the World Bank is the source.
        pytest.param(
            [_IDS_DEBT_STOCK],
            [_IDS_DEBT_STOCK],
            _WORLD_BANK_TABLES,
            False,
            "source",
            True,
            None,
            None,
            id="World Bank external debt owed to China",
        ),
        pytest.param(
            [_WDI_SERIES],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            False,
            "source",
            True,
            None,
            None,
            id="World Bank GDP of Taiwan",
        ),
        # The extraction states the IMF's role and recall's tail holds a debt family
        # by debtor, but the answer's GDP series has no flow axis: silent.
        pytest.param(
            [_WEO_GDP, _IDS_BY_DEBTOR],
            [_WEO_GDP],
            frozenset({_WEO}),
            True,
            "source",
            True,
            _GDP_SERIES,
            None,
            id="GDP of Kenya from the IMF",
        ),
        pytest.param(
            [_IDS_DEBT],
            [_IDS_DEBT],
            _WORLD_BANK_TABLES,
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="Ghana debt service to Norway and the World Bank",
        ),
        # IDA is a CRS donor.
        pytest.param(
            [_CRS_FLOW],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="Kenya grants from the World Bank",
        ),
        # A creditor family recalled under the GDP family governs only from the top or at
        # SEARCH_UNKNOWN_SCORE_THRESHOLD (0.65), as the pass reads a flow family.
        pytest.param(
            [dataclasses.replace(_WEO_GDP, score=0.79), dataclasses.replace(_IDS_DEBT, score=0.61)],
            [_WEO_GDP],
            frozenset({_WEO}),
            True,
            "source",
            True,
            _GDP_SERIES,
            None,
            id="GDP over a creditor family at 0.61",
        ),
        pytest.param(
            [dataclasses.replace(_WEO_GDP, score=0.79), dataclasses.replace(_IDS_DEBT, score=0.70)],
            [_WEO_GDP],
            frozenset({_WEO}),
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="GDP over a creditor family at 0.70",
        ),
        # DAC1 families lead "contributions" without the World Bank, and the DAC2a family
        # under them publishes it: the flow measure governs, so the party reading is possible.
        pytest.param(
            [
                RecalledFamily(datasets=frozenset({_DAC1}), axes=_DONOR, score=0.58),
                dataclasses.replace(_DAC2A_FLOW, score=0.52),
            ],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            True,
            "party",
            True,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="Norway contributions to the World Bank under DAC1",
        ),
        # The scoped detection of "core contributions" leads with DAC1 families, and a
        # family the World Bank's tables publish trails at 0.53: no source reading.
        pytest.param(
            [
                RecalledFamily(datasets=frozenset({_DAC1}), axes=_DONOR, score=0.58),
                dataclasses.replace(_DAC2A_FLOW, score=0.52),
            ],
            [
                RecalledFamily(datasets=frozenset({_DAC1}), axes=_DONOR, score=0.58),
                dataclasses.replace(_WDI_SERIES, score=0.53),
            ],
            _WORLD_BANK_TABLES,
            False,
            "party",
            False,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="World Bank core contributions under DAC1",
        ),
        # An organisation whose role the extraction states, read as the source, the only
        # reading the data allow, discloses itself where the answer's series has a flow
        # axis; one whose role it does not state is silent.
        pytest.param(
            [_WEO_GDP, RecalledFamily(datasets=frozenset({_WEO}), axes=_FLOW)],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            True,
            "source",
            True,
            _IDS_BY_CREDITOR,
            ORGANISATION_READ_AS_SOURCE,
            id="a flow measure that publishes no World Bank party",
        ),
        pytest.param(
            [_WEO_GDP, RecalledFamily(datasets=frozenset({_WEO}), axes=_FLOW)],
            [_WDI_SERIES],
            _WORLD_BANK_TABLES,
            False,
            "source",
            True,
            _IDS_BY_CREDITOR,
            None,
            id="a flow measure that publishes no World Bank party, no entity",
        ),
        # Neither reading is possible: the party reading refuses on the World Bank's words.
        pytest.param(
            [_WEO_GDP],
            [],
            frozenset(),
            False,
            "party",
            False,
            None,
            ORGANISATION_READ_AS_PARTY,
            id="neither reading possible",
        ),
    ],
)
def test_the_data_decide_whether_an_organisation_is_a_source_or_a_party(
    monkeypatch: pytest.MonkeyPatch,
    measure: list[RecalledFamily],
    scoped: list[RecalledFamily],
    allowed: frozenset[str],
    role_stated: bool,
    role: str,
    source_possible: bool,
    answered: str | None,
    discloses: str | None,
):
    """`answered` is the series the source reading's answer elected, if any. The rows'
    scores read against a governance threshold of 0.65."""
    monkeypatch.setattr(
        config, "SETTINGS", config.settings().model_copy(update={"unknown_score_threshold": 0.65})
    )
    contested = dataclasses.replace(_WORLD_BANK, role_stated=role_stated)
    reading = choose_reading(
        measure=measure,
        scoped=scoped,
        allowed=allowed,
        published=_WORLD_BANK_PARTIES,
        role_stated=role_stated,
    )

    assert (reading.role, reading.source_possible) == (role, source_possible)
    if role == "party":
        answer = dataclasses.replace(
            _refusal("debt service", "entity_ambiguous"),
            ambiguous_entities=(AmbiguousEntity(text="World Bank", candidates=()),),
        )
        disclosed = read_as_party(answer, contested, reading)
    else:
        answer = dataclasses.replace(
            _refusal("debt service", "no_observations"),
            elected_stat_vars=[GraphRef(ref=answered, label=answered)] if answered else None,
        )
        disclosed = read_as_source(answer, contested)
    assert [warning.code for warning in disclosed.warnings] == ([discloses] if discloses else [])
    if discloses is None:
        return
    (fact,) = disclosed.departure_facts.values()
    assert (fact.code, fact.asked) == (discloses, "World Bank")
    if role == "party":
        # With no other source named, the extraction's entity chose the reading where the
        # source reading was possible, and the World Bank's own data leads nothing otherwise.
        assert reading.reason == ("named_as_party" if source_possible else "no_own_data")
        assert fact.party_reason == reading.reason


_DISBURSEMENTS = ([_CRS_FLOW], [_IDS_DEBT, _CRS_FLOW])


@pytest.mark.parametrize(
    ("named", "recalls", "role", "source_possible"),
    [
        # "CRS World Bank disbursements to Kenya": the CRS publishes IBRD and IDA as donors,
        # so naming it says whose data the part reads and the World Bank is a party in it,
        # though an IDS family, a World Bank table, leads the source reading's recall.
        pytest.param(
            {"CRS": frozenset({_CRS})},
            _DISBURSEMENTS,
            "party",
            False,
            id="CRS World Bank disbursements",
        ),
        # The WDI publishes neither as a party, so the source reading stands as it does
        # with no other source named.
        pytest.param(
            {"WDI": frozenset({_WDI})},
            _DISBURSEMENTS,
            "source",
            True,
            id="WDI and World Bank disbursements",
        ),
        pytest.param({}, _DISBURSEMENTS, "source", True, id="World Bank disbursements"),
        # No flow family governs GDP, so the World Bank can be no party there, and the CRS
        # listing it rules out nothing.
        pytest.param(
            {"CRS": frozenset({_CRS})},
            ([_WEO_GDP], [_WDI_SERIES]),
            "source",
            True,
            id="CRS World Bank GDP of Kenya",
        ),
    ],
)
def test_another_named_source_that_publishes_the_organisation_makes_it_a_party(
    named: dict[str, frozenset[str]],
    recalls: tuple[list[RecalledFamily], list[RecalledFamily]],
    role: str,
    source_possible: bool,
):
    """Each recall leads with a family that governs, and the extraction states no role for
    the World Bank."""
    measure, scoped = recalls
    reading = choose_reading(
        measure=measure,
        scoped=scoped,
        allowed=_WORLD_BANK_TABLES,
        named=named,
        published=_WORLD_BANK_PARTIES,
        role_stated=False,
    )

    assert (reading.role, reading.source_possible) == (role, source_possible)
    assert reading.listed_by == (("CRS",) if role == "party" else ())


# A table of the African Development Bank.
_AFDB = "provenance/AfDBStatistics"
# Where the index publishes the IMF as a party: an IDS creditor.
_IMF_PARTIES: frozenset[tuple[str, RoleAxis]] = frozenset({(_IDS, "origin")})


def _world_bank(*, role_stated: bool) -> OrganisationEvidence:
    return OrganisationEvidence(
        words="World Bank",
        role_stated=role_stated,
        allowed=_WORLD_BANK_TABLES,
        published=_WORLD_BANK_PARTIES,
    )


def _imf(
    *, role_stated: bool, published: frozenset[tuple[str, RoleAxis]] = _IMF_PARTIES
) -> OrganisationEvidence:
    return OrganisationEvidence(
        words="IMF", role_stated=role_stated, allowed=frozenset({_WEO}), published=published
    )


@pytest.mark.parametrize(
    ("organisations", "measure", "scoped", "readings"),
    [
        # The extraction states no role for the World Bank, and its IDS leads both
        # recalls, so it is the source. The IDS, the World Bank's table, lists the IMF as a
        # creditor, so the IMF is a party.
        pytest.param(
            [_world_bank(role_stated=False), _imf(role_stated=True)],
            [_IDS_DEBT],
            [_IDS_DEBT],
            [("source", None, ()), ("party", "named_source", ("World Bank",))],
            id="World Bank debt service from Kenya to the IMF",
        ),
        # The extraction states both roles, and the CRS publishes each as a donor.
        pytest.param(
            [
                _world_bank(role_stated=True),
                _imf(role_stated=True, published=frozenset({(_CRS, "origin")})),
            ],
            [_CRS_FLOW],
            [_WDI_SERIES],
            [("party", "named_as_party", ()), ("party", "no_own_data", ())],
            id="Kenya grants from the World Bank and the IMF",
        ),
        # Both are possible sources whose roles the extraction does not state, and each one's tables
        # list the other as a party: neither reading is more the question's, so both stay
        # sources.
        pytest.param(
            [
                dataclasses.replace(
                    _world_bank(role_stated=False),
                    published=_WORLD_BANK_PARTIES | {(_WEO, "origin")},
                ),
                _imf(role_stated=False),
            ],
            [_IDS_DEBT, RecalledFamily(datasets=frozenset({_WEO}), axes=_FLOW, score=0.9)],
            [_IDS_DEBT, RecalledFamily(datasets=frozenset({_WEO}), axes=_FLOW, score=0.9)],
            [("source", None, ()), ("source", None, ())],
            id="two sources listing each other",
        ),
        # GDP families have no flow, so the IMF can be no party, though the IDS, a World
        # Bank table, lists it as a creditor: both read as sources.
        pytest.param(
            [_world_bank(role_stated=False), _imf(role_stated=False)],
            [dataclasses.replace(_WDI_SERIES, score=0.9), dataclasses.replace(_WEO_GDP, score=0.9)],
            [dataclasses.replace(_WDI_SERIES, score=0.9), dataclasses.replace(_WEO_GDP, score=0.9)],
            [("source", None, ()), ("source", None, ())],
            id="World Bank and IMF GDP of Kenya",
        ),
        # The World Bank lists the IMF and the IMF lists the AfDB, each where a debt family
        # publishing both lenders governs. Only a source no other source lists names a
        # source for the others, so the IMF reads as a party and the AfDB stays a source.
        pytest.param(
            [
                _world_bank(role_stated=False),
                _imf(role_stated=False),
                OrganisationEvidence(
                    words="AfDB",
                    role_stated=False,
                    allowed=frozenset({_AFDB}),
                    published=frozenset({(_WEO, "origin")}),
                ),
            ],
            [RecalledFamily(datasets=frozenset({_IDS, _WEO}), axes=_FLOW, score=0.9)],
            [
                dataclasses.replace(_IDS_DEBT, score=0.9),
                RecalledFamily(datasets=frozenset({_WEO}), axes=_FLOW, score=0.9),
                RecalledFamily(datasets=frozenset({_AFDB}), axes=_FLOW, score=0.9),
            ],
            [
                ("source", None, ()),
                ("party", "named_source", ("World Bank",)),
                ("source", None, ()),
            ],
            id="a chain of listings",
        ),
    ],
)
def test_each_contested_organisation_takes_its_own_reading(
    monkeypatch: pytest.MonkeyPatch,
    organisations: list[OrganisationEvidence],
    measure: list[RecalledFamily],
    scoped: list[RecalledFamily],
    readings: list[tuple[str, PartyReason | None, tuple[str, ...]]],
):
    """Each row's readings give each organisation's role, reason and the sources listing
    it, read against a governance threshold of 0.65."""
    monkeypatch.setattr(
        config, "SETTINGS", config.settings().model_copy(update={"unknown_score_threshold": 0.65})
    )
    chosen = choose_readings(organisations, measure=measure, scoped=scoped)

    assert [(r.role, r.reason, r.listed_by) for r in chosen] == readings


@pytest.mark.parametrize(
    ("hit", "role_stated", "role", "source_possible"),
    [
        # Outside the scope the IDS row seats IBRD and IDA, IDS creditors in the fixture
        # index, and inside it the World Bank's IDS publishes it, so the extraction decides.
        (_IDS_BY_CREDITOR, True, "party", True),
        (_IDS_BY_CREDITOR, False, "source", True),
        # No index row or catalogue entry records who publishes the series, so, as for
        # candidacy, any allowed provenance but a declared dataset may.
        ("Unrecorded_Series", False, "source", True),
        # A topic stands for no family.
        ("dc/topic/Unrecorded", False, "party", False),
    ],
)
def test_an_organisations_reading_reads_the_index_under_and_outside_its_scope(
    catalogue: CatalogueSnapshot,
    hit: str,
    role_stated: bool,
    role: str,
    source_possible: bool,
):
    """Each reading's pass text is detected under that pass's scope: the party reading's,
    unscoped and keeping the World Bank's words, and the source reading's, scoped to the
    World Bank's tables. Both recall `hit`."""
    detected: list[tuple[str, frozenset[str] | None]] = []
    type_of = "Topic" if hit.startswith("dc/topic/") else "StatisticalVariable"

    async def detect(_graph: Any, text: str, *, variable: str) -> Detected:
        detected.append((text, current_catalogue().scope))
        return _detection(
            text, DetectedSV(dcid=hit, score=0.9, type_of=type_of, sentence=None), variable=variable
        )

    async def read() -> OrganisationReadings:
        with bound_catalogue(catalogue), patch.object(source_choice, "detect_measure", detect):
            return await read_organisations(
                [dataclasses.replace(_WORLD_BANK, role_stated=role_stated)],
                party_text="World Bank debt buyback",
                party_variable="World Bank debt buyback",
                party_scope=None,
                source_text="debt buyback",
                source_variable="debt buyback",
                source_scope=_scope(("World Bank", _WORLD_BANK_TABLES)),
                graph=cast(Any, FakeGraph()),
            )

    readings = asyncio.run(read())

    (reading,) = readings.readings
    assert (reading.role, reading.source_possible) == (role, source_possible)
    # The readings carry their own pass's detection, which that pass recalls from.
    assert readings.detected is not None
    assert readings.detected.text == (
        "World Bank debt buyback" if role == "party" else "debt buyback"
    )
    assert sorted(detected, key=lambda pair: pair[1] is not None) == [
        ("World Bank debt buyback", None),
        ("debt buyback", _WORLD_BANK_TABLES),
    ]


# A CRS row the fixture index lists, with a donor and a recipient. IBRD and IDA are CRS donors.
_CRS_DISBURSEMENT = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)


def _detection(text: str, *hits: DetectedSV, variable: str | None = None) -> Detected:
    """`hits` as the graph's detection of `text` for `variable` (`text` where omitted), with
    no UN candidate."""
    return Detected(
        text=text,
        variable=text if variable is None else variable,
        detection=Detection(candidates=hits, un=settled_un(())),
    )


def _scope(*named: tuple[str, frozenset[str]]) -> SourceScope:
    """A scope including each of `named`, its words and the provenances it stands for."""
    return SourceScope(
        allowed=frozenset().union(*(tables for _, tables in named)),
        named=True,
        mentions=tuple(SourceMention(text=words, polarity="include") for words, _ in named),
        expansions=tuple(tables for _, tables in named),
    )


@pytest.mark.parametrize(
    ("source_scope", "party_scope", "hit", "role", "source_possible"),
    [
        # "CRS World Bank disbursements to Kenya": the CRS families lead the source reading's
        # recall but are no World Bank table, so the World Bank has no source reading, and
        # the CRS, where IDA is a donor, reads it as a party.
        pytest.param(
            _scope(("CRS", frozenset({_CRS})), ("World Bank", _WORLD_BANK_TABLES)),
            _scope(("CRS", frozenset({_CRS}))),
            _CRS_DISBURSEMENT,
            "party",
            False,
            id="CRS World Bank disbursements to Kenya",
        ),
        # An IDS creditor family, a World Bank table, leads both recalls, but the CRS the
        # part names publishes IBRD and IDA as donors, so the World Bank is a party in it.
        pytest.param(
            _scope(("CRS", frozenset({_CRS})), ("World Bank", _WORLD_BANK_TABLES)),
            _scope(("CRS", frozenset({_CRS}))),
            _IDS_BY_CREDITOR,
            "party",
            False,
            id="CRS World Bank disbursements with IDS leading",
        ),
        # A source reading whose scope refused runs no scoped search.
        pytest.param(
            SourceRefusal(
                reason="source_not_resolved", terms=("World Bank",), ambiguous=(), mentions=()
            ),
            None,
            _CRS_DISBURSEMENT,
            "party",
            False,
            id="a refused source scope",
        ),
    ],
)
def test_only_the_organisations_own_tables_make_its_source_reading_possible(
    catalogue: CatalogueSnapshot,
    source_scope: SourceScope | SourceRefusal,
    party_scope: SourceScope | None,
    hit: str,
    role: str,
    source_possible: bool,
):
    """Both recalls lead with `hit`; the extraction states no role for the World Bank."""
    detected: list[frozenset[str] | None] = []

    async def detect(_graph: Any, text: str, *, variable: str) -> Detected:
        detected.append(current_catalogue().scope)
        return _detection(
            text, DetectedSV(dcid=hit, score=0.8, type_of="StatisticalVariable", sentence=None)
        )

    async def read() -> OrganisationReadings:
        with bound_catalogue(catalogue), patch.object(source_choice, "detect_measure", detect):
            return await read_organisations(
                # The World Bank's mention follows the CRS's in the source reading's scope.
                [dataclasses.replace(_WORLD_BANK, role_stated=False, mention=1)],
                party_text="World Bank disbursements",
                party_variable="World Bank disbursements",
                party_scope=party_scope,
                source_text="disbursements",
                source_variable="disbursements",
                source_scope=source_scope,
                graph=cast(Any, FakeGraph()),
            )

    (reading,) = asyncio.run(read()).readings

    assert (reading.role, reading.source_possible) == (role, source_possible)
    assert reading.reason == (
        "source_unresolved" if isinstance(source_scope, SourceRefusal) else "named_source"
    )
    party_allowed = party_scope.allowed if party_scope is not None else None
    scoped = [source_scope.allowed] if isinstance(source_scope, SourceScope) else []
    assert Counter(detected) == Counter([party_allowed, *scoped])


@pytest.mark.parametrize(
    ("role", "role_stated", "calls", "answer", "warned"),
    [
        # The data read the World Bank as a party: the leg runs the party reading alone and
        # restates it.
        (
            "party",
            True,
            [(["Ghana", "World Bank"], False)],
            "entity_ambiguous",
            [ORGANISATION_READ_AS_PARTY],
        ),
        # A source reading of an organisation whose role the extraction states answers from
        # a flow series, so it discloses itself; one whose role it does not state is silent.
        (
            "source",
            True,
            [(["Ghana"], True)],
            "variable_not_resolved",
            [ORGANISATION_READ_AS_SOURCE],
        ),
        ("source", False, [(["Ghana"], True)], "variable_not_resolved", []),
    ],
)
def test_the_raw_text_door_runs_the_one_reading_the_data_choose(
    catalogue: CatalogueSnapshot,
    role: str,
    role_stated: bool,
    calls: list[tuple[list[str], bool]],
    answer: str,
    warned: list[str],
):
    """The leg decides its contested organisation's reading before any pass and runs that
    reading alone. The pipeline is a stub that refuses on the World Bank's words where it is
    an entity."""
    query = "Ghana debt service to the World Bank"
    extraction = Extraction(
        kind="resolution",
        variables=["debt service"],
        entities=[
            ExtractedEntity(text="Ghana", span="Ghana"),
            *(
                [ExtractedEntity(text="World Bank", span="World Bank", role="creditor", cue="to")]
                if role_stated
                else []
            ),
        ],
    )
    prep = _prep(query, extraction, catalogue)
    ran: list[tuple[list[str], bool]] = []

    async def _pipeline(variable: str, **kwargs: Any) -> RegionResult:
        ran.append((kwargs["entities"], kwargs["source_scope"] is not None))
        if "World Bank" in kwargs["entities"]:
            return dataclasses.replace(
                _refusal(variable, "entity_ambiguous"),
                ambiguous_entities=(AmbiguousEntity(text="World Bank", candidates=()),),
            )
        # The source reading elects a debt series by creditor and finds no data.
        return dataclasses.replace(
            _refusal(variable, "variable_not_resolved"),
            elected_stat_vars=[GraphRef(ref=_IDS_BY_CREDITOR, label=_IDS_BY_CREDITOR)],
        )

    async def _read(*_args: Any, **_kwargs: Any) -> OrganisationReadings:
        reading = OrganisationReading(role=cast(Any, role), source_possible=True)
        return OrganisationReadings(readings=(reading,), detected=None)

    with patch("search.engine.fanout.read_organisations", _read):
        (region,) = _stream_door(query, prep, catalogue, _pipeline, degrade_on_error=False)

    assert ran == calls
    assert region.no_data_reason == answer
    assert [warning.code for warning in region.warnings] == warned
    assert region.parsed_form is not None
    assert [entity.text for entity in region.parsed_form.entities or ()] == calls[0][0]


@pytest.mark.parametrize(
    ("query", "variable", "hit", "place", "extracted", "entities", "scoped", "handed", "warned"),
    [
        # The extraction states the World Bank's role and an IDS creditor family
        # publishes IBRD and IDA: the leg reads it as a party and its pass recalls from the
        # probe's party detection.
        pytest.param(
            "Ghana debt service to the World Bank",
            "debt service",
            _IDS_BY_CREDITOR,
            "Ghana",
            ("World Bank",),
            ["Ghana", "World Bank"],
            (),
            True,
            [("World Bank", ORGANISATION_READ_AS_PARTY)],
            id="Ghana debt service to the World Bank",
        ),
        # Each mention is read on its own evidence. The extraction states no role for the
        # World Bank, and its IDS leads the recall, so it is the source. The IDS lists the IMF
        # as a creditor, so it is a party. The mixed reading's pass detects its own text
        # after the probe's two detections.
        pytest.param(
            "World Bank debt service from Kenya to the IMF",
            "debt service",
            _IDS_BY_CREDITOR,
            "Kenya",
            ("IMF",),
            ["Kenya", "IMF"],
            ("World Bank",),
            False,
            [("IMF", ORGANISATION_READ_AS_PARTY)],
            id="World Bank debt service from Kenya to the IMF",
        ),
        # A series no index row lists recalls GDP, so neither organisation can be a party
        # and each one's tables may publish it: both read as sources, though the IDS, a World
        # Bank table, lists the IMF as a creditor.
        pytest.param(
            "World Bank and IMF GDP of Kenya",
            "GDP",
            "Unrecorded_Series",
            "Kenya",
            (),
            ["Kenya"],
            ("World Bank", "IMF"),
            True,
            [],
            id="World Bank and IMF GDP of Kenya",
        ),
    ],
)
def test_the_raw_text_door_reads_each_contested_organisation_on_its_own_evidence(
    catalogue: CatalogueSnapshot,
    query: str,
    variable: str,
    hit: str,
    place: str,
    extracted: tuple[str, ...],
    entities: list[str],
    scoped: tuple[str, ...],
    handed: bool,
    warned: list[tuple[str, str]],
):
    """Both probe detections recall `hit`. The extraction returns `place`, and the
    organisations `extracted` as creditors after "to". The pipeline is a stub that refuses on every
    organisation the reading holds as an entity. `scoped` names the source mentions whose
    tables scope the pass, and `handed` whether the pass recalls from a probe detection."""
    extraction = Extraction(
        kind="resolution",
        variables=[variable],
        entities=[
            ExtractedEntity(text=place, span=place),
            *(
                ExtractedEntity(text=words, span=words, role="creditor", cue="to")
                for words in extracted
            ),
        ],
    )
    prep = _prep(query, extraction, catalogue)
    (own_scope,) = prep.per_variable_source_scopes
    tables = {
        mention.text: expansion & own_scope.allowed
        for mention, expansion in zip(own_scope.mentions, own_scope.expansions, strict=True)
    }
    detections: list[str] = []
    ran: list[tuple[list[str], frozenset[str] | None, bool]] = []

    async def detect(_graph: Any, text: str, *, variable: str) -> Detected:
        detections.append(text)
        return _detection(
            text,
            DetectedSV(dcid=hit, score=0.9, type_of="StatisticalVariable", sentence=None),
        )

    async def _pipeline(variable: str, **kwargs: Any) -> RegionResult:
        scope = kwargs["source_scope"]
        ran.append(
            (kwargs["entities"], scope.allowed if scope else None, kwargs["detected"] is not None)
        )
        return dataclasses.replace(
            _refusal(variable, "entity_ambiguous"),
            ambiguous_entities=tuple(
                AmbiguousEntity(text=entity, candidates=())
                for entity in kwargs["entities"]
                if entity != place
            ),
        )

    with patch.object(source_choice, "detect_measure", detect):
        (region,) = _stream_door(query, prep, catalogue, _pipeline, degrade_on_error=False)

    expected = frozenset().union(*(tables[words] for words in scoped)) if scoped else None
    assert ran == [(entities, expected, handed)]
    assert len(detections) == 2
    assert [(fact.asked, fact.code) for fact in region.departure_facts.values()] == warned


@pytest.mark.parametrize("role", ["party", "source"])
def test_the_probe_detects_the_text_and_scope_the_chosen_pass_recalls(
    catalogue: CatalogueSnapshot, role: str
):
    """ "World Bank core contributions" with the World Bank left in the variable: the party
    reading recalls the variable whole and the source reading without the World Bank's
    words. The probe detects each reading's own text under its own scope, so the pass that
    runs takes the probe's detection as its recall's."""
    query = "World Bank core contributions"
    extraction = Extraction(
        kind="resolution", variables=["World Bank core contributions"], entities=[]
    )
    prep = _prep(query, extraction, catalogue)
    probed: dict[str, Any] = {}
    ran: list[tuple[str, object, object]] = []
    chosen = _detection("chosen")

    async def _pipeline(variable: str, **kwargs: Any) -> RegionResult:
        ran.append((kwargs["detect_query"], kwargs["source_scope"], kwargs["detected"]))
        return _refusal(variable, "variable_not_resolved")

    async def _read(_contested: Any, **kwargs: Any) -> OrganisationReadings:
        probed.update(kwargs)
        reading = OrganisationReading(role=cast(Any, role), source_possible=True)
        return OrganisationReadings(readings=(reading,), detected=chosen)

    with patch("search.engine.fanout.read_organisations", _read):
        _stream_door(query, prep, catalogue, _pipeline, degrade_on_error=False)

    assert probed["party_text"] == "World Bank core contributions"
    assert probed["source_text"] == "core contributions"
    # The pass recalls from the detection that chose it (`interpret.recall`).
    assert ran == [(probed[f"{role}_text"], probed[f"{role}_scope"], chosen)]


def test_each_reading_compiles_the_series_code_within_its_own_scope(
    catalogue: CatalogueSnapshot,
):
    """ "CRS DT.AMT.BLAT.CD to the World Bank": IDS alone holds the code. The source reading
    allows the World Bank's tables and reads the code's IDS series; the party reading allows
    the CRS alone, which holds no such code, so it refuses the code there."""
    query = "CRS DT.AMT.BLAT.CD to the World Bank"
    extraction = Extraction(kind="resolution", variables=["DT.AMT.BLAT.CD"], entities=[])
    prep = _prep(query, extraction, catalogue)

    (own,) = prep.per_variable_compiled_codes
    assert isinstance(own, SeriesCodeMembers)
    assert own.provenance == _IDS
    (party,) = prep.per_variable_party_readings
    assert isinstance(party.reading.source_code, SourceCodeRefusal)
    assert party.reading.source_code.reason == "source_code_not_held"


@pytest.mark.parametrize(
    ("reason", "listed_by", "message"),
    [
        (
            "named_as_party",
            (),
            "World Bank was read as a party to the flow, as the question names it, not as the "
            "source of the data.",
        ),
        (
            "named_source",
            ("CRS",),
            "World Bank was read as a party to the flow, since CRS lists it as a party.",
        ),
        (
            "source_unresolved",
            (),
            "World Bank was read as a party to the flow, since its words name no single "
            "source of data.",
        ),
        (
            "no_own_data",
            (),
            "World Bank was read as a party to the flow, since none of the data it publishes "
            "measures this.",
        ),
    ],
)
def test_a_party_reading_states_its_reason(
    reason: PartyReason, listed_by: tuple[str, ...], message: str
):
    reading = OrganisationReading(
        role="party",
        source_possible=reason == "named_as_party",
        reason=reason,
        listed_by=listed_by,
    )
    answer = dataclasses.replace(
        _refusal("disbursements", "entity_ambiguous"),
        ambiguous_entities=(AmbiguousEntity(text="World Bank", candidates=()),),
    )

    disclosed = read_as_party(answer, _WORLD_BANK, reading)

    (warning,) = disclosed.warnings
    assert warning.message == message
    (fact,) = disclosed.departure_facts.values()
    assert (fact.party_reason, fact.shown) == (reason, listed_by[0] if listed_by else None)


@pytest.mark.parametrize(
    ("query", "code", "role", "source_possible"),
    [
        # The IDS code names principal repayments by creditor, which the IDS, a World Bank
        # table, publishes with IBRD and IDA as creditors: both readings are possible and the
        # extraction states no role for the World Bank, so it is the source.
        ("World Bank DT.AMT.BLAT.CD Kenya", "DT.AMT.BLAT.CD", "source", True),
        # No index row holds the WDI code, so both readings refuse it and recall nothing.
        ("World Bank NY.GNP.PCAP.CD Kenya", "NY.GNP.PCAP.CD", "party", False),
    ],
)
def test_a_reading_with_a_series_code_is_judged_on_its_members_with_no_search(
    catalogue: CatalogueSnapshot, query: str, code: str, role: str, source_possible: bool
):
    """A reading whose code compiles recalls the code's StatVars and searches nothing, so the
    probe judges it on their families and makes no detection for it."""
    extraction = Extraction(kind="resolution", variables=[code], entities=[])
    prep = _prep(query, extraction, catalogue)
    (party,) = prep.per_variable_party_readings
    (own_code,) = prep.per_variable_compiled_codes
    (own_scope,) = prep.per_variable_source_scopes

    async def detect(_graph: Any, text: str, *, variable: str) -> Detected:
        raise AssertionError(f"a coded reading searched {text!r}")

    async def read() -> OrganisationReadings:
        with bound_catalogue(catalogue), patch.object(source_choice, "detect_measure", detect):
            return await read_organisations(
                party.contested,
                party_text="",
                party_variable="",
                party_scope=party.reading.source_scope,
                party_code=party.reading.source_code,
                source_text="",
                source_variable="",
                source_scope=own_scope,
                source_code=own_code,
                graph=cast(Any, FakeGraph()),
            )

    readings = asyncio.run(read())

    (reading,) = readings.readings
    assert (reading.role, reading.source_possible) == (role, source_possible)
    assert readings.detected is None


def test_a_part_with_no_contest_reads_once_with_no_probe(catalogue: CatalogueSnapshot):
    """A data word makes the World Bank the source, so the part holds no party reading and
    the leg makes no detection before its pass."""
    query = "World Bank data on aid to Ghana"
    extraction = Extraction(
        kind="resolution",
        variables=["aid"],
        entities=[ExtractedEntity(text="Ghana", span="Ghana")],
    )
    prep = _prep(query, extraction, catalogue)
    ran: list[list[str]] = []

    async def _pipeline(variable: str, **kwargs: Any) -> RegionResult:
        ran.append(kwargs["entities"])
        return _refusal(variable, "variable_not_resolved")

    async def _read(*_args: Any, **_kwargs: Any) -> OrganisationReadings:
        raise AssertionError("a part with no contest reads no organisation")

    with patch("search.engine.fanout.read_organisations", _read):
        (region,) = _stream_door(query, prep, catalogue, _pipeline, degrade_on_error=False)

    assert ran == [["Ghana"]]
    assert region.warnings == ()


_WORLD_BANK = ContestedOrganisation(
    words="World Bank",
    parties=frozenset(
        {"InternationalBankForReconstructionAndDevelopment", "InternationalDevelopmentAssociation"}
    ),
    role_stated=True,
    mention=0,
    entity="World Bank",
)


def _ida_spec() -> Any:
    return SimpleNamespace(
        definition=SimpleNamespace(
            identity=SimpleNamespace(
                entities={
                    "origin": ["InternationalDevelopmentAssociation"],
                    "destination": ["country/GHA"],
                }
            )
        )
    )


@pytest.mark.parametrize(
    ("answer", "discloses"),
    [
        # The party reading binds IDA, one of the World Bank's organisations.
        (
            dataclasses.replace(
                _refusal("debt service", "variable_not_resolved"), status="definite"
            ),
            True,
        ),
        # It refuses on the World Bank's own words.
        (
            dataclasses.replace(
                _refusal("debt service", "entity_ambiguous"),
                ambiguous_entities=(AmbiguousEntity(text="World Bank", candidates=()),),
            ),
            True,
        ),
        (
            dataclasses.replace(
                _refusal("debt service", "entity_not_resolved"),
                unresolved_entity_names=("World Bank",),
            ),
            True,
        ),
        # It refuses on something else: it says nothing of a party reading.
        (
            dataclasses.replace(
                _refusal("debt service", "entity_not_resolved"),
                unresolved_entity_names=("Taiwan",),
            ),
            False,
        ),
        (_refusal("debt service", "no_observations"), False),
    ],
)
def test_a_party_reading_discloses_itself_only_where_it_reads_the_organisation(
    answer: RegionResult, discloses: bool
):
    if answer.status == "definite":
        answer = dataclasses.replace(answer, specs=(_ida_spec(),))
    reading = OrganisationReading(role="party", source_possible=True)
    disclosed = read_as_party(answer, _WORLD_BANK, reading)
    codes = [warning.code for warning in disclosed.warnings]
    assert codes == ([ORGANISATION_READ_AS_PARTY] if discloses else [])


def _gdp_or_debt_shape(shape_id: str, *, roles: tuple[str, ...], score: float) -> ShapeDraft:
    """A shape the pass admitted, declaring `roles` beside its subject, recalled at
    `score`."""
    return ShapeDraft(
        shape_id=shape_id,
        label=shape_id,
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        slot_taxonomy={},
        declared_roles=("observationAbout", *roles),
        representative_score=score,
    )


def test_a_party_reading_the_pass_admits_no_flow_for_refuses_and_says_so(
    monkeypatch: pytest.MonkeyPatch, catalogue: CatalogueSnapshot
):
    """The pre-pass forecasts the pass (`source_choice.party_possible`): a debt family
    leading the recall at 0.60 governs it, so the World Bank, an entity, reads as a party. The
    pass admits only the GDP shape recalled at 0.58 and a debt shape at 0.50, which no
    longer governs, so no flow outranks the subject (`_role_bearing_outranks`). The part
    refuses `entity_role_not_admitted` on the World Bank and says it read it as a party."""
    monkeypatch.setattr(
        config, "SETTINGS", config.settings().model_copy(update={"unknown_score_threshold": 0.65})
    )
    recall = [
        dataclasses.replace(_IDS_DEBT, score=0.60),
        dataclasses.replace(_WDI_SERIES, score=0.58),
        dataclasses.replace(_IDS_DEBT, score=0.50),
    ]
    admitted = [
        _gdp_or_debt_shape("gdp", roles=(), score=0.58),
        _gdp_or_debt_shape("debt", roles=("creditor",), score=0.50),
    ]
    reading = choose_reading(
        measure=recall,
        scoped=[_WDI_SERIES],
        allowed=_WORLD_BANK_TABLES,
        published=_WORLD_BANK_PARTIES,
        role_stated=True,
    )
    with bound_catalogue(catalogue):
        outranks = _role_bearing_outranks(admitted)
    refused = dataclasses.replace(
        _refusal("debt service", "entity_role_not_admitted"),
        role_not_admitted_entities=(
            RoleNotAdmittedEntity(
                text="World Bank",
                dcid="InternationalDevelopmentAssociation",
                graph_type="Organization",
            ),
        ),
    )

    disclosed = read_as_party(refused, _WORLD_BANK, reading)

    assert party_possible(recall, _WORLD_BANK_PARTIES)
    assert (reading.role, reading.reason) == ("party", "named_as_party")
    assert not outranks
    assert [warning.code for warning in disclosed.warnings] == [ORGANISATION_READ_AS_PARTY]


def _left_out(
    query: str,
    *stretches: str,
    items: Sequence[ExcludedItem] | None = None,
    sources: SourceDictionary,
) -> QueryReading:
    """`query` with each of `stretches` admitted under `sources`, the dictionary the door
    reads the sources each names with, each leaving out `items`, else its words less its
    first, read as no source."""
    return admit_exclusions(
        query,
        ExclusionRead(
            exclusions=[
                Exclusion(
                    phrase=stretch,
                    items=list(items) if items is not None else _others(stretch.split()[1:]),
                )
                for stretch in stretches
            ]
        ),
        sources=sources,
    )


def _others(words: Sequence[str]) -> list[ExcludedItem]:
    return [_other(word) for word in words]


# Each row: the query, the stretch the read returns, the items it leaves out, the
# extraction's variables and entity spans of the blanked text, each variable's source
# mentions, and whether the stretch leaves out sources alone.
_STRETCHES = [
    pytest.param(
        "aid to Kenya excluding the CRS",
        "excluding the CRS",
        [_src("CRS")],
        ["aid"],
        ["Kenya"],
        [[_out("CRS")]],
        True,
        id="a-table",
    ),
    pytest.param(
        "GDP of Kenya excluding IMF figures",
        "excluding IMF figures",
        [_org("IMF", "International Monetary Fund", publisher=True)],
        ["GDP"],
        ["Kenya"],
        [[_out("IMF")]],
        True,
        id="an-organisation-as-publisher",
    ),
    pytest.param(
        "AOD a Kenia sin el CRS",
        "sin el CRS",
        [_src("CRS", "Creditor Reporting System")],
        ["AOD"],
        ["Kenia"],
        [[_out("CRS")]],
        True,
        id="spanish",
    ),
    # The dictionary resolves the English name where the query's words name no source.
    pytest.param(
        "aide au Kenya hors Système de notification des pays créanciers",
        "hors Système de notification des pays créanciers",
        [_src("Système de notification des pays créanciers", "Creditor Reporting System")],
        ["aid"],
        ["Kenya"],
        [[_out("Creditor Reporting System")]],
        True,
        id="by-its-english-name",
    ),
    pytest.param(
        "ODA to Kenya, neither the CRS nor DAC2a",
        "neither the CRS nor DAC2a",
        [_src("CRS"), _src("DAC2a")],
        ["ODA"],
        ["Kenya"],
        [[_out("CRS"), _out("DAC2a")]],
        True,
        id="a-list",
    ),
    # What the read does not leave out stays asked for.
    pytest.param(
        "debt of Kenya from IDS and not CRS",
        "not CRS",
        [_src("CRS")],
        ["debt"],
        ["Kenya"],
        [[_in("IDS"), _out("CRS")]],
        True,
        id="beside-an-inclusion",
    ),
    pytest.param(
        "ODA to Kenya without CRS but from DAC2a",
        "without CRS",
        [_src("CRS")],
        ["ODA"],
        ["Kenya"],
        [[_out("CRS"), _in("DAC2a")]],
        True,
        id="a-contrast",
    ),
    # An item naming no source leaves the stretch to its disclosure.
    pytest.param(
        "aid to Kenya excluding the CRS, Norway and DAC2a",
        "excluding the CRS, Norway and DAC2a",
        [_src("CRS"), _other("Norway"), _src("DAC2a")],
        ["aid"],
        ["Kenya"],
        [[_out("CRS"), _out("DAC2a")]],
        False,
        id="an-item-naming-no-source",
    ),
    # A longer thing an organisation's name starts is no source.
    pytest.param(
        "external debt of Kenya without IMF credit",
        "without IMF credit",
        [_other("IMF credit")],
        ["external debt"],
        ["Kenya"],
        [[]],
        False,
        id="a-longer-thing",
    ),
    # A source attaches from the stretch's blank, to the nearest measure before it.
    pytest.param(
        "GDP of Kenya excluding the WEO and IDS external debt of Kenya",
        "excluding the WEO",
        [_src("WEO")],
        ["GDP", "external debt"],
        ["Kenya"],
        [[_out("WEO")], [_in("IDS")]],
        True,
        id="the-measure-before",
    ),
]


@pytest.mark.parametrize(
    ("query", "stretch", "items", "measures", "spans", "mentions", "alone"), _STRETCHES
)
def test_a_stretch_leaves_out_the_sources_its_items_name(
    dictionary: SourceDictionary, query, stretch, items, measures, spans, mentions, alone
):
    reading = _left_out(query, stretch, items=items, sources=dictionary)
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=measures,
        entity_spans=spans,
        index=get_index(),
        left_out=reading.left_out,
        requests=_requests(query),
    )
    assert [list(part) for part in scan.per_measure] == mentions
    assert all(s in scan.source_stretches for s in reading.left_out) is alone


# Each row: a query, the stretch the read returns for it, the items it leaves out, the text
# the door's readers take, the stretches it admits, and the measure's source mentions. Only
# the phrase is blanked; a source item written outside it still leaves its source out.
_SHORT_STRETCHES = [
    pytest.param(
        "ODA to Nigeria in 2022 excluding data from the CRS",
        "excluding data",
        [_src("CRS", publisher=True)],
        "ODA to Nigeria in 2022 ; from the CRS",
        ["excluding data"],
        [_out("CRS")],
        id="a-source-past-the-phrase",
    ),
    pytest.param(
        "ODA to Nigeria excluding data from the CRS and DAC2a in 2022",
        "excluding data",
        [_src("CRS", publisher=True), _src("DAC2a", publisher=True)],
        "ODA to Nigeria ; from the CRS and DAC2a in 2022",
        ["excluding data"],
        [_out("CRS"), _out("DAC2a")],
        id="each-source-of-a-list",
    ),
    # The words past the phrase reach extraction; an organisation there is still left out.
    pytest.param(
        "aid excluding loans to Kenya from the World Bank",
        "excluding loans",
        [_other("loans"), _org("World Bank")],
        "aid ; to Kenya from the World Bank",
        ["excluding loans"],
        [_out("World Bank")],
        id="a-place-between",
    ),
    # A source item names its source from any occurrence written as a source name.
    pytest.param(
        "APD au Kenya sauf un financement de l'UN",
        "sauf un financement",
        [_other("financement"), _org("UN", "United Nations")],
        "APD au Kenya ; de l'UN",
        ["sauf un financement"],
        [_out("UN")],
        id="a-source-named-wherever-written",
    ),
    pytest.param(
        "ODA excluding the Creditor Reporting System, compared with CRS figures for Kenya",
        "excluding the Creditor Reporting System",
        [_src("CRS", "Creditor Reporting System")],
        "ODA ;, compared with CRS figures for Kenya",
        ["excluding the Creditor Reporting System"],
        [_out("CRS")],
        id="a-later-abbreviation-stays-in-the-text",
    ),
    pytest.param(
        "ODA to Nigeria excluding data from the CRS and excluding data from DAC2a",
        "excluding data",
        [_src("CRS", publisher=True), _src("DAC2a", publisher=True)],
        "ODA to Nigeria ; from the CRS and ; from DAC2a",
        ["excluding data"],
        [_out("CRS"), _out("DAC2a")],
        id="two-occurrences",
    ),
    pytest.param(
        "ODA to Kenya excluding the OECD; DAC2a data for Kenya",
        "excluding the OECD",
        [_org("OECD"), _src("DAC2a")],
        "ODA to Kenya ;; DAC2a data for Kenya",
        ["excluding the OECD"],
        [_out("OECD"), _out("DAC2a")],
        id="past-a-semicolon",
    ),
    # A span that starts inside the phrase counts as inside; nothing past the phrase is
    # blanked, and a source it names is never included.
    pytest.param(
        "ODA to Nigeria excluding debt data from the CRS",
        "excluding debt data",
        [_src("debt data from the CRS", "Creditor Reporting System")],
        "ODA to Nigeria ; from the CRS",
        ["excluding debt data"],
        [_out("Creditor Reporting System")],
        id="a-span-running-past-the-phrase",
    ),
    pytest.param(
        "health ODA excluding malaria control ODA",
        "excluding malaria control",
        [_other("malaria control ODA")],
        "health ODA ; ODA",
        ["excluding malaria control"],
        [],
        id="a-measure-word-past-the-phrase",
    ),
    pytest.param(
        "ODA excluding grants to Kenya",
        "excluding grants",
        [_other("grants to Kenya")],
        "ODA ; to Kenya",
        ["excluding grants"],
        [],
        id="a-place-after-the-item",
    ),
    pytest.param(
        "oda to kenya excluding the world bank, and World Bank loans to ghana",
        "excluding the world bank",
        [_org("World Bank")],
        "oda to kenya ;, and World Bank loans to ghana",
        ["excluding the world bank"],
        [_out("world bank")],
        id="a-later-clause-in-another-case",
    ),
    # A source left out is never included for the measure, wherever else it is written.
    pytest.param(
        "ODA to Kenya from the CRS excluding the CRS",
        "excluding the CRS",
        [_src("the CRS")],
        "ODA to Kenya from the CRS ;",
        ["excluding the CRS"],
        [_out("the CRS")],
        id="a-source-written-twice",
    ),
    pytest.param(
        "ODA to Kenya excluding world bank data",
        "excluding world bank data",
        [_org("World Bank", publisher=True)],
        "ODA to Kenya ;",
        ["excluding world bank data"],
        [_out("world bank")],
        id="a-name-in-lower-case",
    ),
    # A residual include stays unless the stretch leaves out every source it names.
    pytest.param(
        "aid to Kenya from the DAC excluding the CRS",
        "excluding the CRS",
        [_src("the CRS")],
        "aid to Kenya from the DAC ;",
        ["excluding the CRS"],
        [_in("DAC"), _out("the CRS")],
        id="a-collection-less-one-member",
    ),
    # A source item belongs to its exclusion wherever the query writes it.
    pytest.param(
        "CRS data on ODA to Kenya excluding loans",
        "excluding loans",
        [_other("loans"), _src("CRS")],
        "CRS data on ODA to Kenya ;",
        ["excluding loans"],
        [_out("CRS")],
        id="a-source-written-before-the-phrase",
    ),
    # An item the read calls other, written only past the phrase, is disclosed on its own.
    pytest.param(
        "ODA to Kenya excluding, in 2020, loans",
        "excluding",
        [_other("loans")],
        "ODA to Kenya ;, in 2020, loans",
        ["loans", "excluding"],
        [],
        id="another-item-past-the-phrase",
    ),
]


def test_an_include_the_exclusion_drops_still_covers_its_entity_words(
    dictionary: SourceDictionary,
):
    """An include the stretch's exclusion drops is no mention, and its words still name a
    source, so the entity extraction read there leaves the entities."""
    query = "ODA to Nigeria excluding data from the World Bank"
    reading = _left_out(
        query, "excluding data", items=[_org("World Bank", publisher=True)], sources=dictionary
    )
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=["ODA"],
        entity_spans=["Nigeria", "World Bank"],
        index=get_index(),
        left_out=reading.left_out,
        requests=_requests(query),
    )

    assert list(scan.per_measure[0]) == [_out("World Bank")]
    assert scan.source_entities == {"World Bank"}


def test_a_later_clause_keeps_the_source_a_stretch_leaves_out_of_another_measure(
    dictionary: SourceDictionary,
):
    """The stretch leaves the IMF out of the measure of its own clause, and the later
    clause's measure keeps its IMF include."""
    query = "aid to Kenya excluding the imf, and IMF loans to Uganda"
    reading = _left_out(query, "excluding the imf", items=[_org("IMF")], sources=dictionary)
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=["aid", "loans"],
        entity_spans=["Kenya", "Uganda"],
        index=get_index(),
        left_out=reading.left_out,
        requests=_requests(query),
    )

    assert reading.text == "aid to Kenya ;, and IMF loans to Uganda"
    assert [list(mentions) for mentions in scan.per_measure] == [[_out("IMF")], [_in("IMF")]]


@pytest.mark.parametrize(
    ("query", "stretch", "items", "text", "admitted", "mentions"), _SHORT_STRETCHES
)
def test_the_phrase_decides_the_blank_and_the_items_decide_the_scope(
    dictionary: SourceDictionary, query, stretch, items, text, admitted, mentions
):
    reading = _left_out(query, stretch, items=items, sources=dictionary)
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=["ODA" if "ODA" in query.upper() else ("APD" if "APD" in query else "aid")],
        entity_spans=["Nigeria", "Kenya"],
        index=get_index(),
        left_out=reading.left_out,
        requests=_requests(query),
    )

    assert reading.text == text
    assert [s.phrase for s in reading.left_out] == admitted
    assert list(scan.per_measure[0]) == mentions


# Each row: a query, its extraction's variable, entity and dropped phrase, the read's source
# requests, and whether a source the query asks for applies the phrase: whether the phrase
# lies inside a request phrase, which the read gives as the words that only say where the
# numbers come from.
_SOURCE_PHRASE_ROWS = [
    # A phrase holding the edition its request asks for stays unapplied; the same phrase read
    # as the source whole is applied.
    (
        "GDP per capita in Kenya from the April 2025 World Economic Outlook",
        "GDP per capita",
        "Kenya",
        "from the April 2025 World Economic Outlook",
        [
            _ask(
                "from the April 2025 World Economic Outlook", _pub("World Economic Outlook")
            ).model_copy(update={"edition": "April 2025"})
        ],
        False,
    ),
    (
        "GDP per capita in Kenya from the April 2025 World Economic Outlook",
        "GDP per capita",
        "Kenya",
        "from the April 2025 World Economic Outlook",
        [_ask("from the April 2025 World Economic Outlook", _pub("World Economic Outlook"))],
        True,
    ),
    # A dropped word sharing characters with the edition stays unapplied too.
    (
        "GDP per capita in Kenya from the April 2025 World Economic Outlook",
        "GDP per capita",
        "Kenya",
        "April",
        [
            _ask(
                "from the April 2025 World Economic Outlook", _pub("World Economic Outlook")
            ).model_copy(update={"edition": "April 2025"})
        ],
        False,
    ),
    # An edition the phrase writes with other words between its own is found from its first
    # word to its last, and one the phrase does not hold in order applies nothing.
    (
        "GDP of Kenya from the latest WEO vintage",
        "GDP",
        "Kenya",
        "latest",
        [
            _ask("from the latest WEO vintage", _pub("WEO")).model_copy(
                update={"edition": "latest vintage"}
            )
        ],
        False,
    ),
    (
        "GDP of Kenya from the 2019 WEO vintage",
        "GDP",
        "Kenya",
        "from the 2019 WEO vintage",
        [
            _ask("from the 2019 WEO vintage", _pub("WEO")).model_copy(
                update={"edition": "vintage of 2019"}
            )
        ],
        False,
    ),
    (
        "Germany total ODA, as reported to the DAC",
        "total ODA",
        "Germany",
        "as reported to the DAC",
        [_ask("as reported to the DAC", _by("DAC"))],
        True,
    ),
    # The read marks the publisher in any wording, "per" among them.
    (
        "Germany total ODA per the DAC",
        "total ODA",
        "Germany",
        "per the DAC",
        [_ask("per the DAC", _by("DAC"))],
        True,
    ),
    (
        "Germany total ODA, as published by the DAC",
        "total ODA",
        "Germany",
        "as published by the DAC",
        [_ask("as published by the DAC", _by("DAC"))],
        True,
    ),
    (
        "Germany total ODA including the DAC",
        "total ODA",
        "Germany",
        "including the DAC",
        [_ask("including the DAC", _by("DAC"))],
        True,
    ),
    (
        "aide à l'éducation au Kenya selon le SNPC",
        "education aid",
        "Kenya",
        "selon le SNPC",
        [_ask("selon le SNPC", _pub("SNPC", "Creditor Reporting System"))],
        True,
    ),
    (
        "ODA to Kenya, the DAC2a figures",
        "ODA",
        "Kenya",
        "the DAC2a figures",
        [_ask("the DAC2a figures", _pub("DAC2a"))],
        True,
    ),
    (
        "education aid to Kenya from the CRS",
        "education aid",
        "Kenya",
        "from the CRS",
        [_ask("from the CRS", _pub("CRS"))],
        True,
    ),
    (
        "Germany total ODA, preliminary figures as reported to the DAC",
        "total ODA",
        "Germany",
        "preliminary figures as reported to the DAC",
        [_ask("as reported to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, preliminary data from the DAC",
        "total ODA",
        "Germany",
        "preliminary data from the DAC",
        [_ask("from the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, net disbursements as reported to the DAC",
        "total ODA",
        "Germany",
        "net disbursements as reported to the DAC",
        [_ask("as reported to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany ODA on a grant-equivalent basis from the DAC",
        "ODA",
        "Germany",
        "on a grant-equivalent basis from the DAC",
        [_ask("from the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, bilateral only, as reported to the DAC",
        "total ODA",
        "Germany",
        "bilateral only, as reported to the DAC",
        [_ask("as reported to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany ODA for humanitarian purposes reported to the DAC",
        "ODA",
        "Germany",
        "for humanitarian purposes reported to the DAC",
        [_ask("reported to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, excluding debt relief as reported to the DAC",
        "total ODA",
        "Germany",
        "excluding debt relief as reported to the DAC",
        [_ask("as reported to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, revised figures from the DAC",
        "total ODA",
        "Germany",
        "revised figures from the DAC",
        [_ask("from the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA in constant prices from the DAC",
        "total ODA",
        "Germany",
        "in constant prices from the DAC",
        [_ask("from the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA in euros according to the DAC",
        "total ODA",
        "Germany",
        "in euros according to the DAC",
        [_ask("according to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, forecasts according to the DAC",
        "total ODA",
        "Germany",
        "forecasts according to the DAC",
        [_ask("according to the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA not reported to the DAC",
        "total ODA",
        "Germany",
        "not reported to the DAC",
        [],
        False,
    ),
    (
        "Germany total ODA reported outside the DAC",
        "total ODA",
        "Germany",
        "reported outside the DAC",
        [],
        False,
    ),
    (
        "Germany total ODA compared with the DAC",
        "total ODA",
        "Germany",
        "compared with the DAC",
        [_ask("the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA relative to the DAC",
        "total ODA",
        "Germany",
        "relative to the DAC",
        [_ask("the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA as a share of the DAC",
        "total ODA",
        "Germany",
        "as a share of the DAC",
        [_ask("the DAC", _by("DAC"))],
        False,
    ),
    (
        "Germany total ODA, other than the DAC",
        "total ODA",
        "Germany",
        "other than the DAC",
        [],
        False,
    ),
    (
        "Germany total ODA, DAC data for 2020",
        "total ODA",
        "Germany",
        "DAC data for 2020",
        [_ask("DAC data", _by("DAC"))],
        False,
    ),
    (
        "education aid to Kenya, the CRS commitments",
        "education aid",
        "Kenya",
        "the CRS commitments",
        [_ask("the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya from the CRS gross disbursements",
        "education aid",
        "Kenya",
        "from the CRS gross disbursements",
        [_ask("from the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, preliminary figures from the CRS",
        "education aid",
        "Kenya",
        "preliminary figures from the CRS",
        [_ask("from the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, commitments from the CRS",
        "education aid",
        "Kenya",
        "commitments from the CRS",
        [_ask("from the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, humanitarian projects in the CRS",
        "education aid",
        "Kenya",
        "humanitarian projects in the CRS",
        [_ask("in the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, private donors in the CRS",
        "education aid",
        "Kenya",
        "private donors in the CRS",
        [_ask("in the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, flows not in the CRS",
        "education aid",
        "Kenya",
        "flows not in the CRS",
        [],
        False,
    ),
    (
        "education aid to Kenya, flows missing from the CRS",
        "education aid",
        "Kenya",
        "flows missing from the CRS",
        [],
        False,
    ),
    (
        "education aid to Kenya, 2019 edition of the CRS",
        "education aid",
        "Kenya",
        "2019 edition of the CRS",
        [_ask("the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, grants as reported to the CRS",
        "education aid",
        "Kenya",
        "grants as reported to the CRS",
        [_ask("as reported to the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, loans from the CRS",
        "education aid",
        "Kenya",
        "loans from the CRS",
        [_ask("from the CRS", _pub("CRS"))],
        False,
    ),
    (
        "education aid to Kenya, bilateral data from the CRS",
        "education aid",
        "Kenya",
        "bilateral data from the CRS",
        [_ask("from the CRS", _pub("CRS"))],
        False,
    ),
    (
        "GDP of Kenya, the 2025 edition of the World Economic Outlook",
        "GDP",
        "Kenya",
        "the 2025 edition of the World Economic Outlook",
        [_ask("the World Economic Outlook", _pub("World Economic Outlook"))],
        False,
    ),
    (
        "GDP of Kenya, the latest vintage of the World Economic Outlook",
        "GDP",
        "Kenya",
        "the latest vintage of the World Economic Outlook",
        [_ask("the World Economic Outlook", _pub("World Economic Outlook"))],
        False,
    ),
    (
        "GDP of Kenya, staff projections from the World Economic Outlook",
        "GDP",
        "Kenya",
        "staff projections from the World Economic Outlook",
        [_ask("from the World Economic Outlook", _pub("World Economic Outlook"))],
        False,
    ),
    (
        "GDP of Kenya, October update of the World Economic Outlook",
        "GDP",
        "Kenya",
        "October update of the World Economic Outlook",
        [_ask("the World Economic Outlook", _pub("World Economic Outlook"))],
        False,
    ),
    (
        "GDP of Kenya, from the April 2025 World Economic Outlook",
        "GDP",
        "Kenya",
        "from the April 2025 World Economic Outlook",
        [_ask("World Economic Outlook", _pub("World Economic Outlook"))],
        False,
    ),
    (
        "aide à l'éducation au Kenya, chiffres provisoires selon le SNPC",
        "education aid",
        "Kenya",
        "chiffres provisoires selon le SNPC",
        [_ask("selon le SNPC", _pub("SNPC", "Creditor Reporting System"))],
        False,
    ),
    (
        "aide à l'éducation au Kenya, engagements selon le SNPC",
        "education aid",
        "Kenya",
        "engagements selon le SNPC",
        [_ask("selon le SNPC", _pub("SNPC", "Creditor Reporting System"))],
        False,
    ),
    (
        "ayuda a la educación en Kenia, datos preliminares según el CRS",
        "education aid",
        "Kenia",
        "datos preliminares según el CRS",
        [_ask("según el CRS", _pub("CRS"))],
        False,
    ),
    (
        "ayuda a la educación en Kenia, compromisos según el CRS",
        "education aid",
        "Kenia",
        "compromisos según el CRS",
        [_ask("según el CRS", _pub("CRS"))],
        False,
    ),
    (
        "ODA to Kenya, imputed shares from the DAC2a",
        "ODA",
        "Kenya",
        "imputed shares from the DAC2a",
        [_ask("from the DAC2a", _pub("DAC2a"))],
        False,
    ),
    (
        "CRS education aid to Kenya",
        "education aid",
        "Kenya",
        "according to the CRS",
        [_ask("CRS", _pub("CRS"))],
        False,
    ),
    ("aid to Kenya in fragile states", "aid", "Kenya", "in fragile states", [], False),
    (
        "Kenya census households",
        "households",
        "Kenya",
        "census",
        [_ask("Kenya census", _pub("Kenya census"))],
        True,
    ),
    (
        "GDP of Kenya according to the IMF",
        "GDP",
        "Kenya",
        "according to the IMF",
        [_ask("according to the IMF", _by("IMF"))],
        True,
    ),
    (
        "GDP of Kenya, World Bank figures",
        "GDP",
        "Kenya",
        "World Bank figures",
        [_ask("World Bank figures", _by("World Bank"))],
        True,
    ),
    # A request in any language applies its own phrase.
    (
        "APD au Kenya, données du SNPC",
        "APD",
        "Kenya",
        "données du SNPC",
        [_ask("données du SNPC", _pub("SNPC", "Creditor Reporting System"))],
        True,
    ),
    (
        "AOD a Kenia, datos del CRS",
        "AOD",
        "Kenia",
        "datos del CRS",
        [_ask("datos del CRS", _pub("CRS"))],
        True,
    ),
]


@pytest.mark.parametrize(
    ("query", "variable", "entity", "dropped", "requests", "applied"), _SOURCE_PHRASE_ROWS
)
def test_a_dropped_phrase_naming_only_a_source_is_applied_by_it(
    catalogue: CatalogueSnapshot,
    query: str,
    variable: str,
    entity: str,
    dropped: str,
    requests: list[SourceRequest],
    applied: bool,
):
    extraction = Extraction(
        kind="resolution",
        variables=[variable],
        entities=[ExtractedEntity(text=entity, span=entity)],
        dropped_qualifiers=[dropped],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction,
            ExtractionResult(extraction=extraction, qualifiers={}),
            query=query,
            requests=requests,
        )
    assert bool(prep.qualifier_warnings) is not applied
    assert bool(prep.qualifier_facts) is not applied


_LOANS = "CRS data on ODA to Kenya excluding loans"
_DAC = "aid to Kenya from the DAC excluding the CRS"


@pytest.mark.parametrize(
    ("query", "measure", "stretch", "items", "requests", "mentions"),
    [
        pytest.param(
            _LOANS,
            "ODA",
            "excluding loans",
            [_other("loans"), _src("CRS", publisher=True)],
            [_ask("CRS data", _pub("CRS"))],
            [_in("CRS")],
            id="requested",
        ),
        pytest.param(
            _LOANS,
            "ODA",
            "excluding loans",
            [_other("loans"), _src("CRS", publisher=True)],
            [],
            [_out("CRS")],
            id="not-requested",
        ),
        # A collection asked for names its members only through itself, so an unblanked
        # exclusion of one member still leaves it out.
        pytest.param(
            _DAC,
            "aid",
            "excluding CRS",
            [_src("CRS")],
            [_ask("from the DAC", _by("DAC"))],
            [_in("DAC"), _out("CRS")],
            id="collection-requested",
        ),
    ],
)
def test_a_requested_source_outlives_an_excluded_item_written_outside_its_phrase(
    dictionary: SourceDictionary, query, measure, stretch, items, requests, mentions
):
    """A read that places the CRS among the items of "excluding loans" leaves it out from
    words the query writes outside the phrase; the CRS the query asks for is asked for, so it
    stays, and only without that request does the misplaced item leave it out. A request
    keeps an excluded item only where it names the same references."""
    reading = _left_out(query, stretch, items=items, sources=dictionary)
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=[measure],
        entity_spans=["Kenya"],
        index=get_index(),
        left_out=reading.left_out,
        requests=requests,
    )
    assert list(scan.per_measure[0]) == mentions


_CENSUS_2019 = "Kenya census 2019"
_CENSUS_2019_ASKED = _ask(_CENSUS_2019, _pub("Kenya census")).model_copy(update={"edition": "2019"})


@pytest.mark.parametrize(
    ("query", "variables", "entity_spans", "requests", "unread"),
    [
        # A source the read asks for nowhere is unread; an entity inside it is a word of its
        # name.
        (_CENSUS_2019, ["population"], ["Kenya"], [], ("Kenya census",)),
        (_CENSUS_2019, ["population"], ["Kenya"], [_CENSUS_2019_ASKED], ()),
        # A key an entity holds, or crosses the edge of, is the entity's.
        (
            "aid to Kenya from Catholic Relief Services (CRS)",
            ["aid"],
            ["Kenya", "Catholic Relief Services (CRS)"],
            [],
            (),
        ),
        ("Northern Ireland census population", ["population"], ["Northern Ireland"], [], ()),
        # An organisation the door added as an entity is read.
        (
            "Ghana debt service owed to the World Bank",
            ["debt service"],
            ["Ghana", "World Bank"],
            [],
            (),
        ),
        (
            "Ghana debt service owed to the World Bank",
            ["debt service"],
            ["Ghana"],
            [],
            ("World Bank",),
        ),
        # A key a measure holds is the measure's.
        ("adolescent birth rate in Kenya", ["adolescent birth rate"], ["Kenya"], [], ()),
    ],
)
def test_a_source_nothing_reads_is_unread(
    dictionary: SourceDictionary, query, variables, entity_spans, requests, unread
):
    scan = scan_sources(
        query,
        dictionary=dictionary,
        measures=variables,
        entity_spans=entity_spans,
        index=get_index(),
        requests=requests,
    )
    assert scan.unread == unread


@pytest.mark.parametrize(
    ("query", "variable", "entities", "requests", "warned"),
    [
        (_CENSUS_2019, "population", ["Kenya"], [], ["Kenya census"]),
        (_CENSUS_2019, "population", ["Kenya"], [_CENSUS_2019_ASKED], []),
        # The door adds the organisation it finds as an entity, so nothing departs.
        ("Ghana debt service owed to the World Bank", "debt service", ["Ghana"], [], []),
    ],
)
def test_a_source_the_read_misses_departs_as_not_applied(
    catalogue: CatalogueSnapshot, query, variable, entities, requests, warned
):
    """A read that requests no source the text names leaves the answer without it, so the
    door discloses its words as a qualifier it did not apply."""
    extraction = Extraction(
        kind="resolution",
        variables=[variable],
        entities=[ExtractedEntity(text=entity, span=entity) for entity in entities],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction,
            ExtractionResult(extraction=extraction, qualifiers={}),
            query=query,
            requests=requests,
        )
    assert prep.dropped_qualifier_phrases == warned
    assert len(prep.qualifier_warnings) == len(warned)


def test_a_source_the_query_leaves_out_applies_no_phrase(catalogue: CatalogueSnapshot):
    """The stretch that leaves out the CRS is the exclusion's to judge, and the source it
    leaves out is no source the answer serves."""
    reading = _left_out(
        "education aid to Kenya excluding the CRS",
        "excluding the CRS",
        items=[_src("CRS")],
        sources=source_dictionary(catalogue),
    )
    with bound_catalogue(catalogue):
        scan = scan_sources(
            reading.text,
            dictionary=source_dictionary(catalogue),
            measures=["education aid"],
            entity_spans=["Kenya"],
            index=get_index(),
            left_out=reading.left_out,
        )
    assert [hit.polarity for hit in scan.hits] == ["exclude"]
    assert source_phrases(["excluding the CRS"], query=reading.text, hits=scan.hits) == set()
    assert (
        source_phrases(
            ["excluding the CRS"],
            query="education aid to Kenya excluding the CRS",
            hits=[dataclasses.replace(scan.hits[0], start=27, end=30)],
        )
        == set()
    )


@pytest.mark.parametrize(
    ("query", "variable", "dropped", "warned"),
    [
        ("Germany total ODA, as reported to the DAC", "total ODA", "as reported to the DAC", False),
        (
            "total ODA by Germany as reported to the DAC",
            "total official development assistance",
            "as reported to the DAC",
            False,
        ),
        ("total ODA from Germany reported to the DAC", "ODA", "reported to the DAC", False),
        ("ODA reported to the DAC by Germany", "official development assistance", None, False),
        # A source the dictionary does not hold is no mention, so its phrase still warns.
        (
            "Germany total ODA, as reported to Eurostat",
            "total ODA",
            "as reported to Eurostat",
            True,
        ),
        # A named source the phrase narrows to one edition is not what the answer serves.
        (
            "GDP of Kenya from the April 2025 World Economic Outlook",
            "GDP",
            "from the April 2025 World Economic Outlook",
            True,
        ),
    ],
)
def test_raw_door_warns_for_a_source_phrase_only_where_its_mention_does_not_apply_it(
    catalogue: CatalogueSnapshot, query: str, variable: str, dropped: str | None, warned: bool
):
    """Each row carries the extraction recorded live for its query (Germany's role aside)."""
    extraction = Extraction(
        kind="resolution",
        variables=[variable],
        entities=[ExtractedEntity(text="Germany", span="Germany")],
        dropped_qualifiers=[dropped] if dropped is not None else [],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction, ExtractionResult(extraction=extraction, qualifiers={}), query=query
        )
    assert bool(prep.qualifier_warnings) is warned
    assert bool(prep.qualifier_facts) is warned


_CRS_TABLE = "provenance/OECDCreditorReportingSystem"
_DAC2A_TABLE = "provenance/OECDDAC2A"
_IDA = "InternationalDevelopmentAssociation"
_OFFICIAL_DONORS = "DACOfficialDonors"


def _reading(index: int, table: str, donor: str | None) -> tuple[Spec, str]:
    """A reading of ODA to Nigeria from `table` with `donor` bound as its origin, else with
    the origin left open ("by donor"), and the table, which serves it."""
    spec = conjoin_spec(PERSON_SHAPE, f"reading{index}", sv_dcid=f"sv{index}")
    entities = [
        ResolvedEntity(ref="country/NGA", role="destination"),
        *([ResolvedEntity(ref=donor, role="origin")] if donor is not None else []),
    ]
    resolved = spec.resolved.model_copy(update={"entities": entities})
    spec = spec.model_copy(update={"resolved": resolved})
    if donor is None:
        identity = spec.definition.identity.model_copy(update={"open_roles": ["origin"]})
        spec = spec.model_copy(
            update={"definition": spec.definition.model_copy(update={"identity": identity})}
        )
    return spec, table


def _read(*entries: tuple[str, Sequence[ExcludedItem]]) -> ExclusionRead:
    """A read returning each of `entries`, a phrase and the items it leaves out."""
    return ExclusionRead(
        exclusions=[Exclusion(phrase=phrase, items=list(items)) for phrase, items in entries]
    )


_WB = _org("World Bank")
_WB_DATA = _org("World Bank", publisher=True)
_CRS_DATA = _src("CRS", "Creditor Reporting System", publisher=True)
_DAC2A_DATA = _src("DAC2a", publisher=True)
_NINE = ["CRS", "DAC2a", "DAC1", "IDS", "WEO", "IMF", "OECD", "FAO", "ILO"]


# Each row: the query, the read's phrases and items, the entities extraction returns from
# the blanked text, the source mentions the part's scope compiles, the readings the part
# answers with as (table, origin), how many the response shows, the part warnings that name
# an organisation as a party, as (position of the reading, organisations named), and the
# stretches the response says it did not apply.
_DOOR_ROWS = [
    pytest.param(
        "ODA to Nigeria excluding data from the World Bank",
        _read(("excluding data from the World Bank", [_WB_DATA])),
        ["Nigeria"],
        [_out("World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="publisher-wording",
    ),
    pytest.param(
        "ODA to Nigeria excluding the World Bank",
        _read(("excluding the World Bank", [_WB])),
        ["Nigeria"],
        [_out("World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS), (_DAC2A_TABLE, "country/FRA")],
        6,
        [(0, ["World Bank"])],
        [],
        id="bare-organisation",
    ),
    pytest.param(
        "ODA to Nigeria excluding the World Bank and IMF",
        _read(("excluding the World Bank and IMF", [_WB, _org("IMF")])),
        ["Nigeria"],
        [_out("World Bank"), _out("IMF")],
        [(_DAC2A_TABLE, _IDA)],
        6,
        [(0, ["World Bank"])],
        [],
        id="only-the-organisation-counted",
    ),
    pytest.param(
        "ODA to Nigeria excluding the World Bank",
        _read(("excluding the World Bank", [_WB])),
        ["Nigeria"],
        [_out("World Bank")],
        [
            (_DAC2A_TABLE, "country/FRA"),
            (_DAC2A_TABLE, "country/DEU"),
            (_DAC2A_TABLE, _OFFICIAL_DONORS),
        ],
        2,
        [],
        [],
        id="counted-only-past-the-cap",
    ),
    # An answer that leaves the donor axis open counts every donor DAC2a publishes.
    pytest.param(
        "ODA to Nigeria by donor excluding the World Bank",
        _read(("excluding the World Bank", [_WB])),
        ["Nigeria"],
        [_out("World Bank")],
        [(_DAC2A_TABLE, None)],
        6,
        [(0, ["World Bank"])],
        [],
        id="the-donor-axis-open",
    ),
    # A stretch the part reports as not applied raises no organisation warning beside it.
    pytest.param(
        "ODA excluding debt relief and the World Bank to Nigeria",
        _read(("excluding debt relief and the World Bank", [_other("debt relief"), _WB])),
        ["Nigeria"],
        [_out("World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        ["excluding debt relief and the World Bank"],
        id="more-than-sources",
    ),
    # Each cue's items carry their own flags, whatever order the read returns them in.
    pytest.param(
        "ODA to Nigeria excluding data from the CRS and excluding the World Bank",
        _read(("excluding data from the CRS", [_CRS_DATA]), ("excluding the World Bank", [_WB])),
        ["Nigeria"],
        [_out("CRS"), _out("World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [(0, ["World Bank"])],
        [],
        id="two-cues",
    ),
    pytest.param(
        "ODA to Nigeria excluding data from the CRS and excluding the World Bank",
        _read(("excluding the World Bank", [_WB]), ("excluding data from the CRS", [_CRS_DATA])),
        ["Nigeria"],
        [_out("CRS"), _out("World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [(0, ["World Bank"])],
        [],
        id="two-cues-reversed",
    ),
    pytest.param(
        "ODA to Nigeria excluding the CRS and not including DAC2a",
        _read(("excluding the CRS", [_src("CRS"), _src("DAC2a")])),
        ["Nigeria"],
        [_out("CRS"), _out("DAC2a")],
        [("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="a-second-cue-past-a-short-phrase",
    ),
    pytest.param(
        "ODA to Nigeria sans le SNPC et DAC2a",
        _read(
            ("sans le SNPC et DAC2a", [_src("SNPC", "Creditor Reporting System"), _src("DAC2a")])
        ),
        ["Nigeria"],
        [_out("SNPC"), _out("DAC2a")],
        [("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="french",
    ),
    pytest.param(
        "AOD a Nigeria sin el CRS ni DAC2a",
        _read(("sin el CRS ni DAC2a", [_src("CRS", "Creditor Reporting System"), _src("DAC2a")])),
        ["Nigeria"],
        [_out("CRS"), _out("DAC2a")],
        [("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="spanish",
    ),
    # A phrase the model miswrote is not found, so nothing is blanked, and its source item,
    # written in the query, still leaves the CRS out, which applies it: nothing is disclosed.
    pytest.param(
        "APD au Nigeria en 2022 sans les données du SNPC",
        _read(
            (
                "sans les donn3 du SNPC",
                [_src("SNPC", "Creditor Reporting System", publisher=True)],
            )
        ),
        ["Nigeria"],
        [_out("SNPC")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="a-phrase-not-found",
    ),
    # An item the query writes nowhere names no source, so the stretch is disclosed.
    pytest.param(
        "ODA to Nigeria excluding OECD data",
        _read(("excluding OECD data", [_org("OECD", publisher=True), _src("DAC2a")])),
        ["Nigeria"],
        [_out("OECD")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        ["excluding OECD data"],
        id="an-unwritten-item",
    ),
    # The party is found by the item's English name, whatever article its span carries.
    pytest.param(
        "ODA to Nigeria excluding the World Bank",
        _read(("excluding the World Bank", [_org("the World Bank", "World Bank")])),
        ["Nigeria"],
        [_out("the World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [(0, ["the World Bank"])],
        [],
        id="a-span-with-its-article",
    ),
    # A span the dictionary does not hold resolves by the English name, less its data words.
    pytest.param(
        "AOD au Nigeria sauf les données de la Banque mondiale",
        _read(
            (
                "sauf les données de la Banque mondiale",
                [_org("Banque mondiale", "the World Bank data", publisher=True)],
            )
        ),
        ["Nigeria"],
        [_out("World Bank")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="an-english-name-with-data-words",
    ),
    # A span or name is read less the English words around a source's name.
    pytest.param(
        "ODA to Nigeria excluding the CRS database",
        _read(("excluding the CRS database", [_src("the CRS database")])),
        ["Nigeria"],
        [_out("CRS")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="a-span-with-a-data-word",
    ),
    pytest.param(
        "AOD au Nigeria sans le SNPC",
        _read(("sans le SNPC", [_src("le SNPC", "the Creditor Reporting System")])),
        ["Nigeria"],
        [_out("Creditor Reporting System")],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        [],
        id="a-span-with-a-french-article",
    ),
    # A short name counts in capitals alone, so the French article names no source.
    pytest.param(
        "AOD au Nigeria sauf un don",
        _read(("sauf un don", [_other("don"), _org("un", "United Nations")])),
        ["Nigeria"],
        [],
        [(_DAC2A_TABLE, _OFFICIAL_DONORS)],
        6,
        [],
        ["sauf un don"],
        id="a-short-name-in-lower-case",
    ),
    # A source past the part's cap of mentions is not applied, so it alone is disclosed.
    pytest.param(
        f"ODA to Nigeria excluding {', '.join(_NINE[:-1])} and {_NINE[-1]}",
        _read((f"excluding {', '.join(_NINE[:-1])} and {_NINE[-1]}", [_src(n) for n in _NINE])),
        ["Nigeria"],
        [_out(name) for name in _NINE[:8]],
        [("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        6,
        [],
        [_NINE[-1]],
        id="a-ninth-source",
    ),
    pytest.param(
        f"ODA to Nigeria excluding {', '.join(_NINE[:-1])} and le BIT",
        _read(
            (
                f"excluding {', '.join(_NINE[:-1])} and le BIT",
                [*(_src(n) for n in _NINE[:-1]), _src("le BIT", "ILO")],
            )
        ),
        ["Nigeria"],
        [_out(name) for name in _NINE[:8]],
        [("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        6,
        [],
        ["le BIT"],
        id="a-ninth-source-in-its-own-words",
    ),
    # A stretch leaving out more than sources is disclosed whole, its capped source once.
    pytest.param(
        f"ODA to Nigeria excluding {', '.join(_NINE)} and debt relief",
        _read(
            (
                f"excluding {', '.join(_NINE)} and debt relief",
                [*(_src(n) for n in _NINE), _other("debt relief")],
            )
        ),
        ["Nigeria"],
        [_out(name) for name in _NINE[:8]],
        [("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        6,
        [],
        [f"excluding {', '.join(_NINE)} and debt relief"],
        id="a-capped-source-in-a-mixed-stretch",
    ),
]


@pytest.mark.parametrize(
    ("query", "read", "entities", "mentions", "readings", "shown", "named", "disclosed"),
    _DOOR_ROWS,
)
def test_raw_door_reads_each_stretch_once_for_scope_and_warnings(
    monkeypatch,
    catalogue: CatalogueSnapshot,
    query,
    read,
    entities,
    mentions,
    readings,
    shown,
    named,
    disclosed,
):
    """One record per stretch decides the blank, the part's source scope and the warnings.
    Every source the read leaves out is left out, so none is asked for. A stretch leaving out
    more than sources, or a source the part's cap drops, is disclosed as not applied. An
    organisation left out by its bare name warns on each reading the response shows that
    counts it as a donor, under that reading's `spec_id` and naming only what it counts;
    publisher wording warns nothing."""
    _, scope, response, ids = _answer_through_raw_door(
        monkeypatch, catalogue, query, read, entities=entities, readings=readings, shown=shown
    )

    _assert_scope(scope, mentions)
    assert _named_as_party(response, ids, mentions) == named
    assert [w.code for w in response.diagnostics.warnings] == [
        "query_qualifier_dropped" for _ in disclosed
    ]
    assert [
        d.asked for d in response.parts[0].departures if d.code == "measure_not_applied"
    ] == disclosed


@pytest.mark.parametrize(
    ("dropped", "not_applied"),
    [
        pytest.param("sans les données du SNPC", [], id="the-phrase-its-sources-applied"),
        pytest.param("sauf les prêts", ["sauf les prêts"], id="another-phrase"),
    ],
)
def test_a_dropped_phrase_holding_an_applied_unplaced_exclusion_is_applied(
    monkeypatch, catalogue: CatalogueSnapshot, dropped, not_applied
):
    """The read miswrote "sans les données du SNPC", so nothing is blanked and extraction
    drops the query's own words. Those words hold the SNPC, which left the CRS out, so the
    part says nothing was left unapplied; a dropped phrase holding no such source still
    departs."""
    query = "APD au Nigeria en 2022 sans les données du SNPC"
    if dropped not in query:
        query = f"{query} {dropped}"
    read = _read(
        ("sans les donn3 du SNPC", [_src("SNPC", "Creditor Reporting System", publisher=True)])
    )
    _, scope, response, _ = _answer_through_raw_door(
        monkeypatch, catalogue, query, read, dropped=[dropped]
    )

    _assert_scope(scope, [_out("SNPC")])
    assert [
        d.asked for d in response.parts[0].departures if d.code == "measure_not_applied"
    ] == not_applied


def test_an_idle_organisation_exclusion_warns_only_that_it_removed_nothing(
    monkeypatch, catalogue: CatalogueSnapshot
):
    """An exclusion of the World Bank that removed nothing from the answer warns that it was
    not applied (`source_choice.idle_exclusion_warnings`) and no second time as a party
    the answer counts."""
    query = "ODA to Nigeria excluding the World Bank"
    _, scope, response, _ = _answer_through_raw_door(
        monkeypatch, catalogue, query, _read(("excluding the World Bank", [_WB])), idle=True
    )

    assert scope is not None and scope.idle
    assert [w.spec_id for w in response.parts[0].warnings if w.spec_id is not None] == []


def test_a_no_data_part_warns_on_the_alternate_it_shows():
    """A no_data part whose sentence shows an alternate reading (`only_alternate_has_data`)
    shows that reading, so an organisation exclusion warns on it."""
    alternate, _ = _reading(0, _DAC2A_TABLE, _OFFICIAL_DONORS)
    region = dataclasses.replace(
        region_result(alternate, "ODA"),
        status="no_data",
        specs=(),
        gate="only_alternate_has_data",
        alternate_match=alternate,
        no_data_bound_role_dcids={
            "destination": ("country/NGA",),
            "origin": (_OFFICIAL_DONORS,),
        },
    )

    assert exclusions.shown_specs(region, max_candidates=6) == (alternate,)


def test_an_organisation_warning_quotes_the_phrase_up_to_the_qualifier_cap(
    monkeypatch, catalogue: CatalogueSnapshot
):
    """The warning quotes the stretch up to `max_dropped_qualifier_length` characters, as
    every dropped qualifier is quoted."""
    filler = ", ".join(["the World Bank"] * 20)
    query = f"ODA to Nigeria excluding {filler}"
    phrase = query.removeprefix("ODA to Nigeria ")
    _, _, response, _ = _answer_through_raw_door(
        monkeypatch, catalogue, query, _read((phrase, [_WB]))
    )
    cap = config.settings().max_dropped_qualifier_length

    (warning,) = [w for w in response.parts[0].warnings if w.spec_id is not None]
    assert len(phrase) > cap
    assert warning.params is not None and warning.params["exclusion"] == phrase[:cap]


# Each row: a query and the reads a model may return for it, cut short, whole, or as
# separate phrases in either order.
_SPAN_VARIANTS = [
    pytest.param(
        "ODA to Nigeria excluding data from the CRS and DAC2a",
        [
            _read(("excluding data", [_CRS_DATA, _DAC2A_DATA])),
            _read(("excluding data from the CRS", [_CRS_DATA, _DAC2A_DATA])),
            _read(("excluding data from the CRS and DAC2a", [_CRS_DATA, _DAC2A_DATA])),
            _read(("excluding data from the CRS", [_CRS_DATA]), ("DAC2a", [_DAC2A_DATA])),
            _read(("DAC2a", [_DAC2A_DATA]), ("excluding data from the CRS", [_CRS_DATA])),
        ],
        id="one-cue",
    ),
    pytest.param(
        "ODA to Nigeria excluding the CRS and not including DAC2a",
        [
            _read(("excluding the CRS", [_src("CRS"), _src("DAC2a")])),
            _read(("excluding the CRS and not including DAC2a", [_src("CRS"), _src("DAC2a")])),
            _read(("excluding the CRS", [_src("CRS")]), ("not including DAC2a", [_src("DAC2a")])),
            _read(("not including DAC2a", [_src("DAC2a")]), ("excluding the CRS", [_src("CRS")])),
        ],
        id="two-cues",
    ),
    pytest.param(
        "ODA to Nigeria excluding data from the CRS and excluding the World Bank",
        [
            _read(("excluding data", [_CRS_DATA, _WB])),
            _read(("excluding data from the CRS and excluding the World Bank", [_CRS_DATA, _WB])),
            _read(
                ("excluding data from the CRS", [_CRS_DATA]), ("excluding the World Bank", [_WB])
            ),
            _read(
                ("excluding the World Bank", [_WB]), ("excluding data from the CRS", [_CRS_DATA])
            ),
        ],
        id="a-publisher-and-a-bare-name",
    ),
]


@pytest.mark.parametrize(("query", "reads"), _SPAN_VARIANTS)
def test_short_whole_and_separate_spans_answer_alike(
    monkeypatch, catalogue: CatalogueSnapshot, query, reads
):
    """However the read cuts or splits a list it leaves out, the door scopes and warns
    alike."""
    answers = []
    for read in reads:
        _, scope, response, _ = _answer_through_raw_door(
            monkeypatch, catalogue, query, read, readings=[(_DAC2A_TABLE, _OFFICIAL_DONORS)]
        )
        assert scope is not None
        answers.append(
            (
                [(m.text, m.polarity) for m in scope.mentions],
                [(w.code, w.spec_id) for w in response.parts[0].warnings],
                [w.code for w in response.diagnostics.warnings],
            )
        )

    assert all(answer == answers[0] for answer in answers)


def _answer_through_raw_door(
    monkeypatch: pytest.MonkeyPatch,
    catalogue: CatalogueSnapshot,
    query: str,
    read: ExclusionRead,
    *,
    entities: Sequence[str] = ("Nigeria",),
    readings: Sequence[tuple[str, str]] = ((_DAC2A_TABLE, _OFFICIAL_DONORS),),
    shown: int = 6,
    idle: bool = False,
    dropped: Sequence[str] = (),
) -> tuple[QueryReading, SourceScope | None, Resolution, list[str]]:
    """`query` with `read` admitted, read by the raw-text door with `entities` extracted from
    the blanked text, and answered with `readings`, as (table, origin), of which the response
    shows `shown`, under the part's source scope, every excluding mention of it idle where
    `idle`, the extraction dropping `dropped`: the reading, the part's source scope, the response and the readings' spec ids."""
    if not read.requests:
        read = read.model_copy(update={"requests": _requests(query)})
    reading = admit_exclusions(query, read, sources=source_dictionary(catalogue))
    extraction = Extraction(
        kind="resolution",
        variables=["ODA"],
        entities=[ExtractedEntity(text=words, span=words) for words in entities],
        dropped_qualifiers=list(dropped),
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction,
            ExtractionResult(extraction=extraction, qualifiers={}),
            query=reading.text,
            left_out=reading.left_out,
            requests=reading.requests,
        )
        scope = prep.per_variable_source_scopes[0]
        if idle and scope is not None:
            scope = dataclasses.replace(scope, idle=frozenset(range(len(scope.mentions))))
        specs = [_reading(i, table, donor) for i, (table, donor) in enumerate(readings)]
        tables = {spec.spec_id: table for spec, table in specs}
        monkeypatch.setattr(
            source_choice, "served_datasets", lambda spec: frozenset({tables[spec.spec_id]})
        )
        first, *rest = [spec for spec, _ in specs]
        status = "candidates" if rest else "definite"
        region = dataclasses.replace(
            region_result(first, "ODA", status=status, extra_specs=tuple(rest)), source_scope=scope
        )
        answered = prep.onto(region, 0, max_candidates=shown)
        response, _ = combine_regions(
            [answered],
            extra_warnings=prep.surviving([answered]),
            start_ms=now_ms(),
            engine_build="test",
            max_candidates=shown,
        )
    assert isinstance(scope, SourceScope | None)
    return reading, scope, response, [spec.spec_id for spec, _ in specs]


def _assert_scope(scope: SourceScope | None, mentions: Sequence[SourceMention]) -> None:
    """`scope` compiles `mentions`, by words and polarity, and allows no source one of them
    leaves out; no mentions compile no scope."""
    if not mentions:
        assert scope is None
        return
    assert scope is not None
    assert [(m.text, m.polarity) for m in scope.mentions] == [
        (m.text, m.polarity) for m in mentions
    ]
    assert scope.allowed
    assert not any(
        scope.allowed & expansion
        for mention, expansion in zip(scope.mentions, scope.expansions, strict=True)
        if mention.polarity == "exclude"
    )


_TWO_PARTS = (
    "gross ODA to Kenya excluding data from the CRS, and net ODA to Ghana excluding data from DAC2a"
)


# The two measures a two-part query writes, by its first word.
_TWO_PART_VARIABLES = {
    "gross": ["gross ODA", "net ODA"],
    "APD": ["APD brute", "APD nette"],
    "AOD": ["AOD bruta", "AOD neta"],
}


def _answer_two_parts(
    monkeypatch: pytest.MonkeyPatch,
    catalogue: CatalogueSnapshot,
    query: str,
    read: ExclusionRead,
    variables: Sequence[str],
) -> tuple[list[SourceScope | None], list[RegionResult], list[Warning]]:
    """`query` with `read` admitted, read by the raw-text door as `variables`, gross ODA to
    Kenya and net ODA to Ghana, each part answered with DAC2a's Official Donors under its source scope:
    each part's scope, each part's region as the door finishes it and the envelope's
    warnings. The parts' readings are alike, so they are compared before the response
    merges them."""
    reading = admit_exclusions(query, read, sources=source_dictionary(catalogue))
    extraction = Extraction(
        kind="resolution",
        variables=list(variables),
        entities=[ExtractedEntity(text=words, span=words) for words in ("Kenya", "Ghana")],
    )
    monkeypatch.setattr(source_choice, "served_datasets", lambda _spec: frozenset({_DAC2A_TABLE}))
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction,
            ExtractionResult(extraction=extraction, qualifiers={}),
            query=reading.text,
            left_out=reading.left_out,
        )
        scopes = [
            scope if isinstance(scope, SourceScope) else None
            for scope in prep.per_variable_source_scopes
        ]
        answered = [
            prep.onto(
                dataclasses.replace(
                    region_result(_reading(i, _DAC2A_TABLE, _OFFICIAL_DONORS)[0], variable),
                    source_scope=scope,
                ),
                i,
                max_candidates=6,
            )
            for i, (variable, scope) in enumerate(zip(prep.unique, scopes, strict=True))
        ]
        return scopes, answered, prep.surviving(answered)


@pytest.mark.parametrize(
    ("query", "read", "mentions", "warned"),
    [
        pytest.param(
            _TWO_PARTS,
            _read(("excluding data", [_CRS_DATA]), ("excluding data", [_DAC2A_DATA])),
            [[_out("CRS")], [_out("DAC2a")]],
            [[], []],
            id="one-phrase-per-exclusion",
        ),
        # One exclusion alone takes every occurrence of its words, with all its items.
        pytest.param(
            _TWO_PARTS,
            _read(("excluding data", [_CRS_DATA, _DAC2A_DATA])),
            [[_out("CRS"), _out("DAC2a")], [_out("CRS"), _out("DAC2a")]],
            [[], []],
            id="one-exclusion-for-both",
        ),
        # A short phrase inside a longer one's occurrence belongs to it, so the short
        # exclusion takes the free occurrence and nothing warns.
        pytest.param(
            _TWO_PARTS,
            _read(("excluding data from the CRS", [_CRS_DATA]), ("excluding data", [_DAC2A_DATA])),
            [[_out("CRS")], [_out("DAC2a")]],
            [[], []],
            id="a-short-phrase-beside-a-long-one",
        ),
        # Items written before their cue belong to their exclusion all the same.
        pytest.param(
            "gross ODA to Kenya with CRS data excluded, and net ODA to Ghana with DAC2a data "
            "excluded",
            _read(("data excluded", [_CRS_DATA]), ("data excluded", [_DAC2A_DATA])),
            [[_out("CRS")], [_out("DAC2a")]],
            [[], []],
            id="post-positive-english",
        ),
        pytest.param(
            "APD brute au Kenya avec les données du CRS exclues, et APD nette au Ghana avec les "
            "données de DAC2a exclues",
            _read(("exclues", [_CRS_DATA]), ("exclues", [_DAC2A_DATA])),
            [[_out("CRS")], [_out("DAC2a")]],
            [[], []],
            id="post-positive-french",
        ),
        pytest.param(
            "AOD bruta a Kenia con los datos del CRS excluidos, y AOD neta a Ghana con los "
            "datos de DAC2a excluidos",
            _read(
                ("datos del CRS excluidos", [_CRS_DATA]),
                ("datos de DAC2a excluidos", [_DAC2A_DATA]),
            ),
            [[_out("CRS")], [_out("DAC2a")]],
            [[], []],
            id="post-positive-spanish",
        ),
        pytest.param(
            _TWO_PARTS,
            _read(
                ("excluding data from the CRS", [_CRS_DATA]),
                ("excluding data from DAC2a", [_DAC2A_DATA]),
            ),
            [[_out("CRS")], [_out("DAC2a")]],
            [[], []],
            id="whole-phrases",
        ),
        pytest.param(
            "gross ODA to Kenya excluding the World Bank, and net ODA to Ghana excluding DAC2a",
            _read(("excluding the World Bank", [_WB]), ("excluding DAC2a", [_src("DAC2a")])),
            [[_out("World Bank")], [_out("DAC2a")]],
            [["World Bank"], []],
            id="an-organisation-in-one-part",
        ),
        pytest.param(
            "APD brute au Kenya sauf la Banque mondiale, et APD nette au Ghana sans le SNPC",
            _read(
                ("sauf la Banque mondiale", [_org("Banque mondiale", "World Bank")]),
                ("sans le SNPC", [_src("SNPC", "Creditor Reporting System")]),
            ),
            [[_out("World Bank")], [_out("SNPC")]],
            [["World Bank"], []],
            id="french",
        ),
        pytest.param(
            "AOD bruta a Kenia sin el CRS, y AOD neta a Ghana excepto el Banco Mundial",
            _read(
                ("sin el CRS", [_src("CRS", "Creditor Reporting System")]),
                ("excepto el Banco Mundial", [_org("Banco Mundial", "World Bank")]),
            ),
            [[_out("CRS")], [_out("World Bank")]],
            [[], ["World Bank"]],
            id="spanish",
        ),
    ],
)
def test_each_part_leaves_out_the_sources_its_own_clause_names(
    monkeypatch, catalogue: CatalogueSnapshot, query, read, mentions, warned
):
    """Two exclusions the read words alike stay apart: the k-th takes the k-th occurrence of
    its words, whatever order the question writes its items and cues in, so each part's
    source scope leaves out its own clause's source alone, and an organisation left out by
    its bare name warns on the part whose clause names it alone."""
    variables = _TWO_PART_VARIABLES[query.split()[0]]
    scopes, regions, surviving = _answer_two_parts(monkeypatch, catalogue, query, read, variables)

    for scope, expected in zip(scopes, mentions, strict=True):
        _assert_scope(scope, expected)
    assert [
        [
            name
            for w in region.warnings
            if w.spec_id is not None and w.params is not None
            for name in cast(list[str], w.params["organisations"])
        ]
        for region in regions
    ] == warned
    assert surviving == []


def test_the_cap_drops_the_same_source_whatever_order_the_read_returns(
    monkeypatch, catalogue: CatalogueSnapshot
):
    """Nine sources left out pass the part's cap of eight mentions. The sources come in the
    order the query writes them, so a read returning the items reversed compiles alike,
    scopes alike and discloses the same dropped source, the last written."""
    query = f"ODA to Nigeria excluding {', '.join(_NINE[:-1])} and {_NINE[-1]}"
    phrase = query.removeprefix("ODA to Nigeria ")
    answers = []
    for items in (_NINE, _NINE[::-1]):
        reading, scope, response, _ = _answer_through_raw_door(
            monkeypatch,
            catalogue,
            query,
            _read((phrase, [_src(name) for name in items])),
            readings=[("provenance/OECDDAC2B", _OFFICIAL_DONORS)],
        )
        assert scope is not None
        answers.append(
            (
                reading.compiled(),
                [(m.text, m.polarity) for m in scope.mentions],
                [d.asked for d in response.parts[0].departures if d.code == "measure_not_applied"],
            )
        )

    assert answers[0] == answers[1]
    assert answers[0][1] == [(name, "exclude") for name in _NINE[:8]]
    assert answers[0][2] == [_NINE[-1]]


def _door_layer2_key(catalogue: CatalogueSnapshot, query: str, read: ExclusionRead) -> str:
    """The layer-2 key the raw-text door looks `query` up under, read as ODA to Nigeria with
    `read` admitted."""
    extraction = Extraction(
        kind="resolution",
        variables=["ODA"],
        entities=[ExtractedEntity(text="Nigeria", span="Nigeria")],
    )
    key = _layer2_key(query, extraction, catalogue, exclusions=read.exclusions)
    assert key is not None
    return key


def test_each_reading_of_an_excluded_source_keys_layer2_apart(catalogue: CatalogueSnapshot):
    """One wording read with the World Bank as an organisation by its bare name, which warns
    where an answer counts IDA or IBRD, as the publisher of the numbers and as a table keys
    three ways, so no reading serves another's warning or its absence."""
    query = "ODA to Nigeria excluding the World Bank"
    keys = {
        _door_layer2_key(catalogue, query, _read(("excluding the World Bank", [item])))
        for item in (_WB, _WB_DATA, _src("World Bank"))
    }

    assert len(keys) == 3


@pytest.mark.parametrize(
    "wordings",
    [
        pytest.param(
            [
                ("ODA to Nigeria excluding the CRS", "excluding the CRS", [_src("CRS")]),
                ("ODA to Nigeria without the CRS", "without the CRS", [_src("CRS")]),
            ],
            id="one-source",
        ),
        pytest.param(
            [
                (
                    "ODA to Nigeria excluding the World Bank's data",
                    "excluding the World Bank's data",
                    [_WB_DATA],
                ),
                ("ODA to Nigeria without World Bank data", "without World Bank data", [_WB_DATA]),
            ],
            id="a-publisher",
        ),
    ],
)
def test_wordings_leaving_out_alike_share_a_layer2_key(catalogue: CatalogueSnapshot, wordings):
    """Two wordings that blank alike and leave the same sources out of the same part, read
    alike, key alike: the response quotes neither stretch."""
    keys = {
        _door_layer2_key(catalogue, query, _read((phrase, items)))
        for query, phrase, items in wordings
    }

    assert len(keys) == 1


def _named_as_party(
    response: Resolution, ids: Sequence[str], mentions: Sequence[SourceMention]
) -> list[tuple[int, list[str]]]:
    """The part warnings of `response` that name an organisation as a party, as the position
    in `ids` of the reading each stands under and the organisations its `params` name, each
    one of the excluded `mentions`."""
    (part,) = response.parts
    excluded = {m.text for m in mentions if m.polarity == "exclude"}
    named = [
        (ids.index(w.spec_id), list(cast(list[str], w.params["organisations"])))
        for w in part.warnings
        if w.code == "query_qualifier_dropped" and w.spec_id is not None and w.params
    ]
    assert all(set(names) <= excluded for _, names in named)
    return named


@pytest.mark.parametrize(
    ("query", "variables", "codes", "compiled"),
    [
        ("debt service of Kenya", ["debt service"], [None], [None]),
        (
            "Kenya's debt service, dt.tds.degg.cd",
            ["debt service dt.tds.degg.cd"],
            ["DT.TDS.DEGG.CD"],
            ["DT.TDS.DEGG.CD"],
        ),
        (
            "DT.NFL.MIDA.CD to Kenya",
            ["DT.NFL.MIDA.CD"],
            ["DT.NFL.MIDA.CD"],
            ["source_code_shares_variable"],
        ),
    ],
    ids=["no-code", "held", "shares-variable"],
)
def test_the_raw_text_door_reads_a_series_code_the_query_writes(
    catalogue: CatalogueSnapshot, query, variables, codes, compiled
):
    """The extraction names no series code. The scan finds a held one in the query, and the
    part compiles it as a parsed part's `source_code` compiles."""
    extraction = Extraction(
        kind="resolution",
        variables=variables,
        entities=[ExtractedEntity(text="Kenya", span="Kenya")],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction, ExtractionResult(extraction=extraction, qualifiers={}), query=query
        )

    assert prep.per_variable_source_codes == codes
    assert [
        code.reason if isinstance(code, SourceCodeRefusal) else code and code.code
        for code in prep.per_variable_compiled_codes
    ] == compiled


@pytest.mark.parametrize(
    ("query", "stretch", "measures", "targets"),
    [
        (
            "ODA to Kenya and GDP of Kenya excluding humanitarian aid",
            "excluding humanitarian aid",
            ["ODA", "GDP"],
            (1,),
        ),
        (
            "ODA excluding humanitarian aid to Kenya and GDP of Kenya",
            "excluding humanitarian aid",
            ["ODA", "GDP"],
            (0,),
        ),
        pytest.param(
            "ODA and OOF to Kenya excluding debt relief",
            "excluding debt relief",
            ["ODA", "OOF"],
            (0, 1),
            id="coordinated-measures",
        ),
        pytest.param(
            "ODA and OOF to Kenya, both excluding debt relief",
            "excluding debt relief",
            ["ODA", "OOF"],
            (0, 1),
            id="coordinated-measures-both",
        ),
        pytest.param(
            "aid and loans to Kenya excluding debt relief",
            "excluding debt relief",
            ["official development assistance", "loans"],
            (0, 1),
            id="a-measure-the-query-does-not-write",
        ),
        pytest.param(
            "health ODA to Kenya and ODA to Uganda excluding debt relief",
            "excluding debt relief",
            ["health ODA", "ODA"],
            (1,),
            id="a-measure-inside-another",
        ),
        pytest.param(
            "ODA to Uganda and health ODA to Kenya excluding debt relief",
            "excluding debt relief",
            ["ODA", "health ODA"],
            (1,),
            id="a-measure-inside-another-later",
        ),
        pytest.param(
            "ODA excluding debt relief and OOF to Kenya",
            "excluding debt relief",
            ["ODA", "OOF"],
            (0,),
            id="the-blank-parts-coordinated-measures",
        ),
        pytest.param(
            "excluding debt relief, ODA and OOF to Kenya",
            "excluding debt relief",
            ["ODA", "OOF"],
            (0, 1),
            id="before-every-measure",
        ),
        pytest.param(
            "ODA excluding debt relief to Kenya and OOF excluding debt relief to Uganda",
            "excluding debt relief",
            ["ODA", "OOF"],
            (0, 1),
            id="one-stretch-after-each-measure",
        ),
    ],
)
def test_a_stretch_qualifies_the_measure_it_attaches_to(
    dictionary: SourceDictionary, query, stretch, measures, targets
):
    """A stretch qualifies every measure, but the measures of one clause when its blank lies
    in that clause, so only those parts disclose it."""
    reading = _left_out(query, stretch, sources=dictionary)
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=measures,
        entity_spans=["Kenya"],
        index=get_index(),
        left_out=reading.left_out,
        requests=_requests(query),
    )
    assert scan.stretch_targets == (targets,)


def test_a_stretch_the_query_does_not_write_qualifies_every_measure(dictionary: SourceDictionary):
    scan = scan_sources(
        "ODA to Kenya and GDP of Kenya",
        dictionary=dictionary,
        measures=["ODA", "GDP"],
        entity_spans=["Kenya"],
        index=get_index(),
        left_out=[LeftOut("excluding the CRS", ("CRS",), (), "excluding the CRS")],
    )
    assert (scan.stretch_targets, scan.per_measure, scan.source_stretches) == (
        ((0, 1),),
        [(), ()],
        frozenset(),
    )


def test_a_stretch_departs_only_on_the_part_it_qualifies(catalogue: CatalogueSnapshot):
    """ "excluding humanitarian aid" qualifies GDP alone: the envelope warns while the GDP
    part does not leave it out, and only the GDP part says the search did not apply it."""
    query = "ODA to Kenya and GDP of Kenya excluding humanitarian aid"
    reading = _left_out(query, "excluding humanitarian aid", sources=source_dictionary(catalogue))
    extraction = Extraction(
        kind="resolution",
        variables=["ODA", "GDP"],
        entities=[ExtractedEntity(text="Kenya", span="Kenya")],
    )
    with bound_catalogue(catalogue):
        prep = raw_text._prepare_extraction(
            extraction,
            ExtractionResult(extraction=extraction, qualifiers={}),
            query=reading.text,
            left_out=reading.left_out,
        )
    regions = [
        prep.onto(region_result(conjoin_spec(shape, "x"), variable), i, max_candidates=10)
        for i, (shape, variable) in enumerate(((PERSON_SHAPE, "ODA"), (ECON_SHAPE, "GDP")))
    ]

    response, _ = combine_regions(
        regions,
        extra_warnings=prep.surviving(regions),
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
    )

    assert prep.exclusion_targets == ((1,),)
    assert [
        [d.asked for d in part.departures if d.code == "measure_not_applied"]
        for part in response.parts
    ] == [[], ["excluding humanitarian aid"]]
    assert [w.code for w in response.diagnostics.warnings] == ["query_qualifier_dropped"]


@pytest.mark.parametrize(
    ("entity", "refused_as"),
    [
        ("World Bank", "World Bank"),
        ("World Bank", "the World Bank"),
        ("World Bank", "world bank"),
        ("World bank", "World Bank"),
    ],
)
def test_a_refusal_on_the_organisation_s_words_says_it_was_read_as_a_party(entity, refused_as):
    """A refusal built by another path can name the organisation in other case or with a
    leading "the" than the extraction's entity holds; the part still says it read the
    organisation as a party."""
    reading = OrganisationReading(role="party", source_possible=False, reason="no_own_data")
    refused = dataclasses.replace(
        _refusal("debt service", "entity_role_not_admitted"),
        unresolved_entity_names=(refused_as,),
    )

    disclosed = read_as_party(refused, dataclasses.replace(_WORLD_BANK, entity=entity), reading)

    assert [warning.code for warning in disclosed.warnings] == [ORGANISATION_READ_AS_PARTY]


_FAO = "Food and Agriculture Organization of the United Nations"

_GRID_SOURCES = {
    "CRS": "the CRS",
    "DAC2a": "DAC2a",
    "World Bank": "the World Bank",
    _FAO: f"the {_FAO}",
}
"""Each source the grid names, by its mention's words, and as the query writes it."""

_GRID_IDS = {"CRS": "crs", "DAC2a": "dac2a", "World Bank": "wb", _FAO: "fao"}

_COUNTED_AS_DONORS = frozenset({"World Bank", _FAO})
"""The grid's organisations whose donor rows Official Donors, Total holds in DAC2a."""


def _record_grid() -> list[Any]:
    """Each ordered pair of sources, with each kind and publisher flag a read may give both
    items."""
    rows = []
    for (first, second), kind, publisher in product(
        permutations(_GRID_SOURCES, 2), ("source", "organisation", "other"), (False, True)
    ):
        query = f"ODA to Nigeria excluding {_GRID_SOURCES[first]} and {_GRID_SOURCES[second]}"
        items = [
            ExcludedItem(span=name, text=name, kind=kind, publisher=publisher)
            for name in (first, second)
        ]
        excluded = [] if kind == "other" else [first, second]
        bare = kind == "organisation" and not publisher
        warned = [name for name in excluded if bare and name in _COUNTED_AS_DONORS]
        flag = "publisher" if publisher else "bare"
        rows.append(
            pytest.param(
                query,
                items,
                excluded,
                warned,
                id=f"{_GRID_IDS[first]}-{_GRID_IDS[second]}-{kind}-{flag}",
            )
        )
    return rows


@pytest.mark.parametrize(("query", "items", "excluded", "warned"), _record_grid())
def test_each_item_record_decides_scope_and_warning(
    monkeypatch, catalogue: CatalogueSnapshot, query, items, excluded, warned
):
    """A source or organisation item the dictionary resolves is left out and an item the
    read calls other is not; only an organisation named by its bare name warns on a reading
    that counts it as a donor, naming only it."""
    phrase = query.removeprefix("ODA to Nigeria ")
    reading, scope, response, ids = _answer_through_raw_door(
        monkeypatch, catalogue, query, _read((phrase, items))
    )
    mentions = [_out(name) for name in excluded]

    _assert_scope(scope, mentions)
    named = _named_as_party(response, ids, mentions)
    assert sorted(name for _, names in named for name in names) == sorted(warned)
    assert [s.sources_alone for s in reading.left_out] == [bool(excluded)]


def test_a_bare_organisation_exclusion_keys_apart_from_a_publisher_exclusion(
    catalogue: CatalogueSnapshot,
):
    """ "Excluding the World Bank" and "excluding data from the World Bank" blank to one
    text, and only the first warns that an answer counts the World Bank as a donor, so the
    raw-text door's layer-2 key states the first stretch and keys the two apart."""
    extraction = Extraction(
        kind="resolution",
        variables=["ODA"],
        entities=[ExtractedEntity(text="Nigeria", span="Nigeria")],
    )
    bare, publisher = (
        _layer2_key(
            query,
            extraction,
            catalogue,
            exclusions=[Exclusion(phrase=phrase, items=[item])],
        )
        for query, phrase, item in (
            ("ODA to Nigeria excluding the World Bank", "excluding the World Bank", _WB),
            ("ODA to Nigeria excluding data from the World Bank", "excluding data", _WB_DATA),
        )
    )

    assert bare is not None
    assert publisher is not None
    assert bare != publisher


def _posted(dictionary: SourceDictionary, *texts: str) -> list:
    named = [match_source_words(dictionary, text) for text in texts]
    return [
        (text, found if isinstance(found, SourceCollection) else found[0])
        for text, found in zip(texts, named, strict=True)
    ]


@pytest.mark.parametrize(
    ("query", "posted", "measures", "entity_spans", "unread"),
    [
        # A source no part posts is unread; an entity inside it is a word of its name.
        (_CENSUS_2019, (), ["population"], ["Kenya"], ("Kenya census",)),
        (_CENSUS_2019, ("Kenya census",), ["population"], ["Kenya"], ()),
        # A posted mention in other words reads the source its words name.
        (
            "Kenya CRS education aid",
            ("Creditor Reporting System",),
            ["education aid"],
            ["Kenya"],
            (),
        ),
        ("Kenya CRS education aid", (), ["education aid"], ["Kenya"], ("CRS",)),
    ],
    ids=["unposted", "posted", "posted-in-other-words", "other-words-unposted"],
)
def test_a_source_no_posted_mention_reads_is_unread(
    dictionary: SourceDictionary, query, posted, measures, entity_spans, unread
):
    assert (
        unread_posted_sources(
            query,
            dictionary=dictionary,
            posted=_posted(dictionary, *posted),
            entity_spans=entity_spans,
            measures=measures,
            index=get_index(),
        )
        == unread
    )


# The parser posts the words that name where the numbers come from as the part's source.
_CENSUS_PART = {
    "variable_text": "Kenya census",
    "entities": [{"text": "Kenya"}],
    "sources": [{"text": "Kenya census"}],
}


@pytest.mark.parametrize(
    ("query", "parts", "matched", "kind"),
    [
        (
            "Kenya census",
            [_CENSUS_PART],
            False,
            "catalogue",
        ),
        (
            "Kenya census and adolescent birth rate data",
            [
                _CENSUS_PART,
                {
                    "variable_text": "adolescent birth rate",
                    "entities": [{"text": "Kenya"}],
                    "sources": [{"text": "adolescent birth rate"}],
                },
            ],
            False,
            "catalogue",
        ),
        # A leg that finds a measure answers it.
        (
            "Kenya census",
            [_CENSUS_PART],
            True,
            "resolution",
        ),
    ],
    ids=["one-part", "two-parts", "measure-found"],
)
def test_a_parser_reading_naming_sources_alone_answers_catalogue_after_recall(
    catalogue: CatalogueSnapshot, monkeypatch, query, parts, matched, kind
):
    """A parser-read resolution whose text names sources alone and whose parts find no
    measure answers catalogue once its recall ends, as the raw-text door answers its
    extraction (`parsed._catalogue_answer_events`), scoped to the sources its parts name."""

    recalled: list[str] = []

    async def _recalled(variable, **kwargs):
        recalled.append(variable)
        return dataclasses.replace(stub_region(variable), no_measure_matched=not matched)

    body = {"kind": "parsed", "raw_query": query, "user_message": query, "parts": parts}
    _serve_parser(monkeypatch, _parser_ok(body))
    llm = ExtractOnlyLLM(_disposition_extraction("resolution", entities=["Kenya"]))
    with bound_catalogue(catalogue), patch("search.engine.fanout.resolve_variable", _recalled):
        events = _disposition_events(query, llm, StubResolver(), graph=FakeGraph())

    response = _disposition_answer(events)
    assert response.kind == kind
    assert recalled == [part["variable_text"] for part in parts]
    if kind == "catalogue":
        assert response.scope.sources
        assert "parts" not in response.model_dump()
