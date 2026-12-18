"""Tests the raw-text source scan over the committed dev catalogue build and the fixture
code index."""

from __future__ import annotations

import contextlib
import dataclasses
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, cast, override
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.models.doors.request import (
    SourceMention,
)
from dfo_apis.search.models.doors.response import (
    ScopeSource,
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
    scan_sources,
    sources_alone,
    unread_posted_sources,
)
from dfo_apis.search.runtime.errors import FamilyNotResolvableError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.scope.sources import (
    SourceCollection,
    SourceDictionary,
    SourceReference,
    match_source_words,
    source_dictionary,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.types import Ambiguous, Entity
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from scripts.stage_origin_catalogue_fixture import stage_fixture
from search.engine.entry import exclusions
from search.engine.events import (
    DoneEvent,
    Event,
    FrameEvent,
    ShapeEvent,
    SlotOptionsEvent,
    StepEvent,
)
from search.engine.region import phase_election
from search.engine.region.phase_election import _phase_settle
from search.engine.region.phase_place_materialise import _election_refusal
from search.engine.region.phase_rank_bind import (
    _declined_terminal,
    _phase_prune_and_rank,
    _refusal_before_bind,
)
from search.engine.region.pipeline import _with_pass_facts
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from tests.apis.search.support._binders import as_bound, elected_reply
from tests.apis.search.support._builders import conjoin_spec, shape_five_tuple
from tests.apis.search.support._conjoin_fixtures import PERSON_SHAPE, region_result
from tests.apis.search.support._reading import date, entity, query_of, target
from tests.apis.search.test_bind_slot_reserve import reserve_state as _bare_state
from tests.apis.search.test_bind_slot_reserve import shape as _bare_shape
from tests.apis.search.test_dispositions import ReadingOnlyLLM, StubResolver
from tests.apis.search.test_dispositions import raw_text_events as _disposition_events
from tests.apis.search.test_dispositions import reading as _disposition_reading
from tests.apis.search.test_dispositions import response_of as _disposition_answer
from tests.apis.search.test_dispositions import shape as _disposition_shape
from tests.apis.search.test_measure_query_collapse_pipeline import collapse_state as _election_state
from tests.apis.search.test_raw_text_handle_close_order import stub_region
from tests.apis.search.test_raw_text_parser_service import _ok as _parser_ok
from tests.apis.search.test_raw_text_parser_service import _serve as _serve_parser
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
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


class _ReaderLLM(ReadingOnlyLLM):
    """Answers the contract prompt with its reading, each part posting the sources a reader
    names in the query: the items of its requests in `_REQUESTS`."""

    @override
    async def generate_structured[T: BaseModel](
        self, *, prompt: str, system: str, schema: type[T]
    ) -> tuple[T, dict | None]:
        names = [{"name": item.text} for ask in _requests(query_of(prompt)) for item in ask.items]
        reading = self._reading
        if names:
            parts = [{**part, "sources": names} for part in reading["parts"]]
            self._reading = {**reading, "parts": parts}
        try:
            return await super().generate_structured(prompt=prompt, system=system, schema=schema)
        finally:
            self._reading = reading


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
    llm = _ReaderLLM(_disposition_reading("catalogue", entities=["Kenya"]))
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
    llm = _ReaderLLM(_disposition_reading(kind, entities=entities, measures=variables))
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
    llm = _ReaderLLM(_disposition_reading("resolution", entities=["Kenya"], measures=variables))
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


def _gate_reading(
    kind: str,
    measures: Sequence[str],
    entities: Sequence[str],
    dates: Sequence[dict] = (),
    dropped: Sequence[str] = (),
    excluded: Sequence[str] = (),
) -> dict:
    """A reading (`Target`) of `measures`, each with the qualifiers `dropped`, at
    `entities`, leaving out the entities `excluded`."""
    parts = [{"measure": measure, "qualifiers": list(dropped)} for measure in measures]
    named = [*entities, *(entity(name, excluded=True) for name in excluded)]
    return target(kind, measures=parts, entities=named, dates=list(dates))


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
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "search",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "kenya-census-data": (
        "Kenya Census data",
        _gate_reading("resolution", ["Kenya Census data"], ["Kenya"]),
        "search",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "world-bank-data": (
        "World Bank data",
        _gate_reading("resolution", ["World Bank data"], ["World Bank"]),
        "search",
        ("catalogue", [_WORLD_BANK_SOURCE]),
    ),
    "bind-declined": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "declined",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "unclaimed-word": (
        "Kenya census households",
        _gate_reading("resolution", ["Kenya census households"], ["Kenya"]),
        "search",
        ("resolution", None),
    ),
    "date": (
        "Kenya census 2019",
        _gate_reading(
            "resolution",
            ["Kenya census"],
            ["Kenya"],
            dates=[date("point", "2019")],
        ),
        "search",
        ("resolution", None),
    ),
    "breakdown": (
        "Kenya census by county",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"], dropped=["by county"]),
        "search",
        ("resolution", None),
    ),
    "breakdown-word": (
        "World Bank data by Kenya",
        _gate_reading("resolution", ["World Bank data"], ["World Bank", "Kenya"]),
        "search",
        ("resolution", None),
    ),
    "source-left-out": (
        "World Bank data excluding the IMF",
        _gate_reading("resolution", ["World Bank data"], ["World Bank"], excluded=["IMF"]),
        "search",
        ("resolution", None),
    ),
    "elected-shape-refused": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "elected",
        ("resolution", None),
    ),
    "ambiguous-place": (
        "adolescent birth rate data for Georgia",
        _gate_reading("resolution", ["adolescent birth rate data"], ["Georgia"]),
        "search",
        ("resolution", None),
    ),
    "admission-refused": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "admission",
        ("resolution", None),
    ),
    "binder-fault": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "binder-fault",
        ("resolution", None),
    ),
    "readings-refused-on-roles": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "before-bind-role_incompatible",
        ("resolution", None),
    ),
    "readings-refused-on-form": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "before-bind-denominator_not_available",
        ("resolution", None),
    ),
    "readings-refused-on-the-measure": (
        "Kenya census",
        _gate_reading("resolution", ["Kenya census"], ["Kenya"]),
        "before-bind-variable_not_resolved",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "unresolved-entity": (
        "Kenya census data for Atlantis",
        _gate_reading("resolution", ["Kenya census data"], ["Kenya", "Atlantis"]),
        "declined",
        ("resolution", None),
    ),
    "measure-from-dataset": (
        "number of households in Kenya from the Kenya Census",
        _gate_reading("resolution", ["number of households"], ["Kenya"]),
        "search",
        ("resolution", None),
    ),
    "organisation-outside-the-sources": (
        "Kenya census data for Kenya and the Gates Foundation",
        _gate_reading("resolution", ["Kenya census data"], ["Kenya", "Gates Foundation"]),
        "search",
        ("resolution", None),
    ),
    "source-entity-with-no-measure": (
        "what does the OECD publish",
        _gate_reading("catalogue", [], ["OECD"]),
        "search",
        ("catalogue", [_OECD]),
    ),
    "elected-closest-measure": (
        "Kenya census",
        _gate_reading("resolution", ["census"], ["Kenya"]),
        "elected-closest",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "elected-closest-measure-answers": (
        "Kenya census",
        _gate_reading("resolution", ["census"], ["Kenya"]),
        "elected-closest-definite",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "elected-closest-measure-refused-on-install": (
        "Kenya census",
        _gate_reading("resolution", ["census"], ["Kenya"]),
        "elected-unheld",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "elected-named-measure": (
        "adolescent birth rate data",
        _gate_reading("resolution", ["adolescent birth rate data"], []),
        "elected-named-definite",
        ("resolution", None),
    ),
    "table-beside-a-country": (
        "CRS for Kenya",
        _gate_reading("resolution", ["CRS"], ["Kenya"]),
        "search",
        ("resolution", None),
    ),
    "closest-measure-answers-beside-a-place": (
        "Kenya census data for Nairobi",
        _gate_reading("resolution", ["Kenya census data"], ["Kenya", "Nairobi"]),
        "elected-closest-definite",
        ("resolution", None, ["definite"]),
    ),
    "closest-measure-refused-beside-a-place": (
        "Kenya census data for Nairobi",
        _gate_reading("resolution", ["Kenya census data"], ["Kenya", "Nairobi"]),
        "elected-closest",
        ("resolution", None, ["no_data"]),
    ),
    "closest-measure-stands-beside-an-entity": (
        "Kenya census data for Kenya and the Gates Foundation",
        _gate_reading("resolution", ["Kenya census data"], ["Kenya", "Gates Foundation"]),
        "elected-closest-definite",
        ("resolution", None, ["definite"]),
    ),
    "paraphrased-measure": (
        "Kenya census",
        _gate_reading("resolution", ["population"], ["Kenya"]),
        "elected-closest-definite",
        ("catalogue", [_KENYA_CENSUS]),
    ),
    "publisher-named-series": (
        "UNHCR data",
        _gate_reading("resolution", ["UNHCR data"], ["UNHCR"]),
        "elected-publisher-definite",
        ("catalogue", [_UNHCR]),
    ),
}


@pytest.mark.parametrize(("query", "reading", "recall", "answer"), _GATE.values(), ids=list(_GATE))
def test_a_resolution_answers_catalogue_only_when_its_text_names_sources_alone_and_no_measure_matches(
    catalogue: CatalogueSnapshot,
    query: str,
    reading: dict,
    recall: str,
    answer: tuple,
):
    """A resolution answers catalogue when every word of its text lies in a source name or is
    a function or source-phrase word, it leaves nothing out, and every part refuses finding
    no measure in its words. A part refused on an ambiguous place, on a place no shape
    admits, on a binder fault, or on a shape elected and then refused keeps the resolution.
    With no measure, a source named as an entity is the source. A part whose binder elects
    a shape its words do not name, as person count for "census", found no measure, whether
    the mint would refuse or answer it, or installing the shape refuses the part, and the
    words a part's tables give are the request's own, so a reading that words "Kenya
    census" as "population" converts too, and a publisher's name ("UNHCR") names no series
    it labels. A place or organisation beside the source names asks for more than the
    sources, so the part's own answer stands, whether it answers or refuses. A table named
    for its measure ("adolescent birth rate data") elects that measure. An answer of three
    items names the statuses of the parts."""
    kind, sources, *statuses = answer

    async def _refused(variable, **kwargs):
        if recall.startswith("elected-"):
            return await _elected_region(variable, recall, **kwargs)
        return _refused_region(variable, recall)

    with contextlib.ExitStack() as stack:
        stack.enter_context(bound_catalogue(catalogue))
        if recall != "search":
            stack.enter_context(patch("search.engine.fanout.resolve_variable", _refused))
        response = _disposition_answer(
            _door_events(query, _ReaderLLM(reading), _GateResolver(), graph=FakeGraph())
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

    llm = _ReaderLLM(_disposition_reading("resolution", entities=["Kenya"], measures=variables))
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
    llm = _ReaderLLM(
        _disposition_reading(
            "resolution",
            entities=["Kenya"],
            measures=["Kenya census", "adolescent birth rate data"],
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
    llm = _ReaderLLM(_disposition_reading("catalogue", entities=["Kenya"]))

    def _fails(*args, **kwargs):
        raise RuntimeError("code index unreadable")

    with bound_catalogue(catalogue), patch("search.engine.entry.parsed.scan_sources", _fails):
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

    llm = _ReaderLLM(_disposition_reading("catalogue", entities=["Kenya"]))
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
    """Two wordings of one reading of several parts, one naming sources alone and one
    ("... for Kenya") naming a place besides, key apart on layer 2, in either order, so the
    first one's stored answer is not served to the other."""
    cache = ResponseCache()
    variables = ["Kenya census", "adolescent birth rate data"]
    reading = _disposition_reading("resolution", entities=["Kenya"], measures=variables)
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
                    _ReaderLLM(reading),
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
    wording of the same reading, keyed apart on layer 1 by its punctuation, is
    served it under its own echo."""

    async def _leg(variable, *, variable_index, **kwargs):
        recall = ("elected-closest-definite", "elected-named-definite")[variable_index]
        return await _elected_region(variable, recall, variable_index=variable_index, **kwargs)

    cache = ResponseCache()
    reading = _disposition_reading(
        "resolution", entities=["Kenya"], measures=["census", "adolescent birth rate data"]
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
                    _ReaderLLM(reading),
                    _GateResolver(),
                    graph=FakeGraph(),
                    response_cache=cache,
                )
            )
            for query in queries
        ]

    assert [response.kind for response in responses] == ["resolution", "resolution"]
    assert cache.stats().hits == 1
    assert [response.query_echo.raw_query for response in responses] == list(queries)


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
    """An include the stretch's exclusion drops is no mention, and its words still name the
    source the stretch leaves out."""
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


_DAC2A_TABLE = "provenance/OECDDAC2A"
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
_CENSUS_PART = {"measure": "Kenya census", "sources": [{"name": "Kenya census"}]}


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
                    "measure": "adolescent birth rate",
                    "sources": [{"name": "adolescent birth rate"}],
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

    reading = target(measures=parts, entities=["Kenya"])
    _serve_parser(monkeypatch, _parser_ok(reading))
    llm = _ReaderLLM(reading)
    with bound_catalogue(catalogue), patch("search.engine.fanout.resolve_variable", _recalled):
        events = _disposition_events(query, llm, StubResolver(), graph=FakeGraph())

    response = _disposition_answer(events)
    assert response.kind == kind
    assert recalled == [part["measure"] for part in parts]
    if kind == "catalogue":
        assert response.scope.sources
        assert "parts" not in response.model_dump()
