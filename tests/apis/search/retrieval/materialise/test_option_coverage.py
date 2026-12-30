"""Tests option-coverage probes and their request wiring."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import replace

import httpx
import pytest

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageBare,
    CoverageExact,
)
from dfo_apis.search.models.spec.options import (
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    SlotKey,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.materialise.standard import (
    facets_at_own_places,
    standard_option_coverage,
)
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.request_facets import keeping_request_facets
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient
from dfo_data_tools.materialise.facets.candidates import ElectedDataset, bound_variable_breadth
from search.engine.region.option_coverage import _observed_facets
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    offline_resolve,
    with_member_arcs,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, _load_json

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _facet(*, obs_count: int, earliest: str, latest: str) -> MaterialiseFacet:
    """Builds a materialise facet from its summary fields, from one import, since the graph
    names a provenance on every facet it serves."""
    return MaterialiseFacet(
        facet_id=f"f{earliest}",
        provenance_id="dc/base/WorldDevelopmentIndicators",
        measurement_method=None,
        unit=None,
        obs_count=obs_count,
        earliest_date=earliest,
        latest_date=latest,
    )


# FertilityRate_Person_Female|country/KEN's own graph_obs.json facts, reused
# (not duplicated) so the materialise-backed probe and FakeGraph's own
# offline_resolve default agree on the same underlying data.
_FERTILITY_KEN_KEY = "FertilityRate_Person_Female|country/KEN"


def fertility_kenya_materialise():
    obs = _load_json("graph_obs.json")
    return materialise_double_from_obs({_FERTILITY_KEN_KEY: obs[_FERTILITY_KEN_KEY]})


def _by_dcid(options: list[SlotOption]) -> dict[str, SlotOption]:
    """Indexes options by dcid and asserts every fixture has a reference."""
    result: dict[str, SlotOption] = {}
    for opt in options:
        assert opt.value.ref is not None
        result[opt.value.ref.ref] = opt
    return result


def test_the_menu_reads_no_pair_the_family_read_held():
    """The family's read holds the elected variable's pairs, more than the client's cache
    keeps, so the menu's facets come from it with no second request."""
    asked: list[list[str]] = []
    places = ["country/KEN", "country/GHA", "country/UGA"]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        variables, entities = payload["variable"]["dcids"], payload["entity"]["dcids"]
        asked.append(variables)
        observation = {"date": "2020", "value": 1.0}
        block = {"facetId": "f", "obsCount": 1, "observations": [observation]}
        by_entity = {"byEntity": {place: {"orderedFacets": [block]} for place in entities}}
        body = {
            "byVariable": dict.fromkeys(variables, by_entity),
            "facets": {"f": {"provenanceId": "dc/base/WDI"}},
        }
        return httpx.Response(200, json=body)

    ours, un = (
        GraphClient(
            base_url=f"https://{host}.example.org/core/api",
            transport=httpx.MockTransport(handler),
            obs_cache_size=2,
        )
        for host in ("ours", "un")
    )
    graph = OriginGraphClient(ours=ours, un=un)
    catalogue = FakeCatalogue(mixer_domains=("worldbank.org",))
    with bound_catalogue(catalogue), keeping_request_facets():
        facets_at_own_places(
            graph, dict.fromkeys(["sv/elected", "sv/sibling"], places), needs_dates=True
        )
        observed = _observed_facets(
            ["sv/elected"],
            {"observationAbout": places},
            years=None,
            graph=graph,
            coverage=empty_coverage_snapshot().index,
        )

    assert [facet.dates for facet in observed.by_sv["sv/elected"]] == [("2020",)] * 3
    assert asked == [["sv/elected", "sv/sibling"]]


# ---------------------------------------------------------------------------
# standard_option_coverage() probes sibling members from sv_arc_facts
# ---------------------------------------------------------------------------

_MALE_SV = "UnemploymentRate_Person_Male"
_FEMALE_SV = "UnemploymentRate_Person_Female"
_RECIPIENT = "country/USA"


def _gender_arcs(gender: str) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "Person"}]},
        "measuredProperty": {"nodes": [{"dcid": "unemploymentRate"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": "gender"}]},
        "gender": {"nodes": [{"dcid": gender}]},
    }


def _gender_shape() -> ShapeDraft:
    return ShapeDraft(
        shape_id="test_unemployment_shape",
        label="test shape",
        pop_type_dcid="Person",
        meas_prop_dcid="unemploymentRate",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="gender", label="gender"),),
        sv_arc_facts={_MALE_SV: _gender_arcs("Male"), _FEMALE_SV: _gender_arcs("Female")},
        representative_score=0.9,
    )


def _gender_slot_options(*genders: str) -> SlotOptions:
    return SlotOptions(
        key=SlotKey(axis="how", property=GraphRef(ref="gender", label="gender"), label="gender"),
        options=[
            SlotOption(
                value=SlotValue(
                    ref=GraphRef(ref=g, label=g),
                    value_kind="enum_value",
                )
            )
            for g in genders
        ],
        truncated=False,
        source="observed",
    )


def _gender_slot_options_with_relation(*genders: str) -> SlotOptions:
    """Like `_gender_slot_options`, but every option carries `relation`/
    `member_count` too -- the level-scoping fields the coverage rewrap knows
    nothing about and must carry forward unchanged."""
    return SlotOptions(
        key=SlotKey(axis="how", property=GraphRef(ref="gender", label="gender"), label="gender"),
        options=[
            SlotOption(
                value=SlotValue(ref=GraphRef(ref=g, label=g), value_kind="enum_value"),
                relation="child",
                member_count=idx + 1,
            )
            for idx, g in enumerate(genders)
        ],
        truncated=False,
        source="observed",
    )


# Two slots (gender, ageGroup) whose realising StatVars overlap completely.
# Both SVs below carry both constraint properties, so gender's own all_svs
# and ageGroup's own all_svs are the identical two-element set. A per-slot
# probe would read each (SV, entity) pair twice. The union probe reads it
# once.
_SV_MALE_ADULT = "UnemploymentRate_Person_Male_Adult"
_SV_FEMALE_ADULT = "UnemploymentRate_Person_Female_Adult"


def _gender_age_arcs(gender: str, age_group: str) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "Person"}]},
        "measuredProperty": {"nodes": [{"dcid": "unemploymentRate"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": "gender"}, {"dcid": "ageGroup"}]},
        "gender": {"nodes": [{"dcid": gender}]},
        "ageGroup": {"nodes": [{"dcid": age_group}]},
    }


def _gender_age_shape() -> ShapeDraft:
    return ShapeDraft(
        shape_id="test_gender_age_shape",
        label="test shape",
        pop_type_dcid="Person",
        meas_prop_dcid="unemploymentRate",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={
            _SV_MALE_ADULT: _gender_age_arcs("Male", "Adult"),
            _SV_FEMALE_ADULT: _gender_age_arcs("Female", "Adult"),
        },
        representative_score=0.9,
    )


def _slot_options(prop_dcid: str, *values: str) -> SlotOptions:
    return SlotOptions(
        key=SlotKey(axis="how", property=GraphRef(ref=prop_dcid, label=prop_dcid), label=prop_dcid),
        options=[
            SlotOption(value=SlotValue(ref=GraphRef(ref=v, label=v), value_kind="enum_value"))
            for v in values
        ],
        truncated=False,
        source="observed",
    )


class TestStandardOptionCoverage:
    def test_each_option_gets_its_own_sibling_members_coverage(self):
        materialise_graph = FakeGraphReader(
            facets={
                (_MALE_SV, _RECIPIENT): [_facet(obs_count=2, earliest="2020", latest="2021")],
                (_FEMALE_SV, _RECIPIENT): [_facet(obs_count=5, earliest="2019", latest="2021")],
            }
        )
        shape = _gender_shape()
        slot_options = [_gender_slot_options("Male", "Female")]

        result = standard_option_coverage(
            identity_version="spec1",
            shape=shape,
            slot_options=slot_options,
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )

        assert len(result) == 1
        by_dcid = _by_dcid(result[0].options)
        assert isinstance(by_dcid["Male"].coverage, CoverageExact)
        assert by_dcid["Male"].coverage.observation_count == 2
        assert isinstance(by_dcid["Female"].coverage, CoverageExact)
        assert by_dcid["Female"].coverage.observation_count == 5

    @pytest.mark.parametrize(
        ("breadth", "observations"),
        [
            # Dollars serve more places across the whole variable, so the option counts the
            # dollar facet's four points in the window, as the answer at this place serves it.
            pytest.param({"fUSD": 197, "fEUR": 25}, 4, id="broader-across-the-variable"),
            pytest.param({"fUSD": 25, "fEUR": 197}, 3, id="narrower-across-the-variable"),
        ],
    )
    def test_an_option_at_one_place_breaks_a_tie_on_whole_variable_breadth(
        self, breadth, observations
    ):
        """At one place the euro and dollar facets tie on the window years their spans cover,
        their counts and their latest date; the option reports the facet broader across the
        whole variable. Its count is exact because a range probe reads the facets' dates."""
        eur = dataclasses.replace(
            _facet(obs_count=4, earliest="2010", latest="2021"),
            facet_id="fEUR",
            unit="CurrencyEUR",
            dates=("2010", "2019", "2020", "2021"),
            dates_complete=True,
        )
        usd = dataclasses.replace(
            _facet(obs_count=4, earliest="2018", latest="2021"),
            facet_id="fUSD",
            unit="CurrencyUSD",
            dates=("2018", "2019", "2020", "2021"),
            dates_complete=True,
        )
        materialise_graph = FakeGraphReader(facets={(_MALE_SV, _RECIPIENT): [eur, usd]})

        with bound_variable_breadth(
            lambda stat_vars, *, deadline: dict.fromkeys(stat_vars, breadth), refuse_unread=False
        ):
            result = standard_option_coverage(
                identity_version="spec1",
                shape=_gender_shape(),
                slot_options=[_gender_slot_options("Male")],
                entities={"observationAbout": [_RECIPIENT]},
                materialise_graph=materialise_graph,
                date_request=DateRequest(
                    window=TimeWindow(start_year=2018, end_year=2021), latest=False
                ),
                graph=FakeGraph(),
            )

        coverage = _by_dcid(result[0].options)["Male"].coverage
        assert isinstance(coverage, CoverageExact)
        assert coverage.observation_count == observations

    def test_an_option_under_a_range_passes_over_a_facet_with_a_gap_across_the_window(self):
        """One facet is recorded to 2015 and projected from 2027, another holds 2021 and 2022,
        and the request asks for 2018 to 2026. The probe reads dates under the range, so the
        option's coverage counts the recent facet's two points, as the answer serves them,
        and leaves out the gapped facet whose span covers all nine years."""
        gap_years = (*map(str, range(2010, 2016)), *map(str, range(2027, 2031)))
        gap = dataclasses.replace(
            _facet(obs_count=len(gap_years), earliest=gap_years[0], latest=gap_years[-1]),
            facet_id="fGap",
            provenance_id="dc/base/WindowElectionGap",
            dates=gap_years,
        )
        recent = dataclasses.replace(
            _facet(obs_count=2, earliest="2021", latest="2022"),
            facet_id="fRecent",
            provenance_id="dc/base/WindowElectionRecent",
            dates=("2021", "2022"),
        )
        materialise_graph = FakeGraphReader(facets={(_MALE_SV, _RECIPIENT): [gap, recent]})

        result = standard_option_coverage(
            identity_version="spec1",
            shape=_gender_shape(),
            slot_options=[_gender_slot_options("Male")],
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=DateRequest(
                window=TimeWindow(start_year=2018, end_year=2026), latest=False
            ),
            graph=FakeGraph(),
        )

        coverage = _by_dcid(result[0].options)["Male"].coverage
        assert isinstance(coverage, CoverageExact)
        assert coverage.observation_count == 2

    def test_an_option_counts_only_its_members_elected_dataset(self):
        """The male member holds two facets and its family elected the dataset of the
        smaller one, so the option counts that facet's points, as an answer serves it. The
        female member has no elected dataset and counts every facet."""
        elected = dataclasses.replace(
            _facet(obs_count=2, earliest="2020", latest="2021"), provenance_id="provenance/Elected"
        )
        materialise_graph = FakeGraphReader(
            facets={
                (_MALE_SV, _RECIPIENT): [
                    _facet(obs_count=9, earliest="2010", latest="2021"),
                    elected,
                ],
                (_FEMALE_SV, _RECIPIENT): [_facet(obs_count=5, earliest="2019", latest="2021")],
            }
        )

        result = standard_option_coverage(
            identity_version="spec1",
            shape=_gender_shape(),
            slot_options=[_gender_slot_options("Male", "Female")],
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            datasets={
                _MALE_SV: ElectedDataset(
                    provenance="provenance/Elected",
                    provenances=("provenance/Elected",),
                    recorded_provenances=(
                        "dc/base/WorldDevelopmentIndicators",
                        "provenance/Elected",
                    ),
                )
            },
            graph=FakeGraph(),
        )

        by_dcid = _by_dcid(result[0].options)
        assert isinstance(by_dcid["Male"].coverage, CoverageExact)
        assert by_dcid["Male"].coverage.observation_count == 2
        assert isinstance(by_dcid["Female"].coverage, CoverageExact)
        assert by_dcid["Female"].coverage.observation_count == 5

    def test_option_with_no_sibling_member_stays_uncovered(self):
        """Unrealizable members have no coverage; probed members with no data use `CoverageBare`."""
        materialise_graph = FakeGraphReader()
        shape = _gender_shape()  # only Male/Female members
        slot_options = [_gender_slot_options("Male", "Nonbinary")]  # no Nonbinary member

        result = standard_option_coverage(
            identity_version="spec1",
            shape=shape,
            slot_options=slot_options,
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )

        by_dcid = _by_dcid(result[0].options)
        assert by_dcid["Nonbinary"].coverage is None
        # Male exists as a member but has zero observations at this place -> an
        # honest "probed, no data" CoverageBare, not None.
        assert isinstance(by_dcid["Male"].coverage, CoverageBare)
        assert by_dcid["Male"].coverage.has_data is False

    def test_no_entity_no_probe_returns_slot_options_unchanged(self):
        """An empty entity set produces no coverage probe."""
        materialise_graph = FakeGraphReader()
        shape = _gender_shape()
        slot_options = [_gender_slot_options("Male", "Female")]

        result = standard_option_coverage(
            identity_version="spec1",
            shape=shape,
            slot_options=slot_options,
            entities={},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )

        assert all(o.coverage is None for so in result for o in so.options)

    def test_empty_slot_options_returns_unchanged(self):
        materialise_graph = FakeGraphReader()
        result = standard_option_coverage(
            identity_version="spec1",
            shape=_gender_shape(),
            slot_options=[],
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )
        assert result == []

    def test_rewrap_preserves_relation_and_member_count_on_a_covered_option(self):
        """The coverage rewrap preserves the option's `relation` and `member_count`."""
        materialise_graph = FakeGraphReader(
            facets={(_MALE_SV, _RECIPIENT): [_facet(obs_count=2, earliest="2020", latest="2021")]}
        )
        shape = _gender_shape()
        slot_options = [_gender_slot_options_with_relation("Male")]

        result = standard_option_coverage(
            identity_version="spec1",
            shape=shape,
            slot_options=slot_options,
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )

        by_dcid = _by_dcid(result[0].options)
        assert by_dcid["Male"].coverage is not None
        assert by_dcid["Male"].relation == "child"
        assert by_dcid["Male"].member_count == 1

    def test_rewrap_preserves_relation_and_member_count_on_an_uncovered_option(self):
        """Options without sibling members keep their metadata and have no coverage."""
        materialise_graph = FakeGraphReader()
        shape = _gender_shape()  # only Male/Female members
        slot_options = [_gender_slot_options_with_relation("Male", "Nonbinary")]

        result = standard_option_coverage(
            identity_version="spec1",
            shape=shape,
            slot_options=slot_options,
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )

        by_dcid = _by_dcid(result[0].options)
        assert by_dcid["Nonbinary"].coverage is None
        assert by_dcid["Nonbinary"].relation == "child"
        assert by_dcid["Nonbinary"].member_count == 2

    def test_overlapping_slots_probe_the_union_in_one_call(self):
        """Overlapping slots probe their shared StatVar set once, then slice results per slot."""
        materialise_graph = FakeGraphReader(
            facets={
                (_SV_MALE_ADULT, _RECIPIENT): [_facet(obs_count=3, earliest="2020", latest="2021")],
                (_SV_FEMALE_ADULT, _RECIPIENT): [
                    _facet(obs_count=7, earliest="2019", latest="2021")
                ],
            }
        )
        shape = _gender_age_shape()
        gender_slot = _slot_options("gender", "Male", "Female")
        age_slot = _slot_options("ageGroup", "Adult")

        result = standard_option_coverage(
            identity_version="spec1",
            shape=shape,
            slot_options=[gender_slot, age_slot],
            entities={"observationAbout": [_RECIPIENT]},
            materialise_graph=materialise_graph,
            date_request=None,
            graph=FakeGraph(),
        )

        assert materialise_graph.calls["observation_facets_batch_many"] == 1

        assert len(result) == 2
        gender_by_dcid = _by_dcid(result[0].options)
        assert isinstance(gender_by_dcid["Male"].coverage, CoverageExact)
        assert gender_by_dcid["Male"].coverage.observation_count == 3
        assert isinstance(gender_by_dcid["Female"].coverage, CoverageExact)
        assert gender_by_dcid["Female"].coverage.observation_count == 7

        age_by_dcid = _by_dcid(result[1].options)
        assert isinstance(age_by_dcid["Adult"].coverage, CoverageExact)
        # Adult is realised by both SVs, so its combined facet set, and
        # observation_count, sums both: 10 across the two SVs' facets.
        assert age_by_dcid["Adult"].coverage.observation_count == 10


# ---------------------------------------------------------------------------
# End-to-end: ResolveOptions.include_option_coverage wiring
# ---------------------------------------------------------------------------


def test_raw_text_include_option_coverage_populates_gender():
    """With the include_option_coverage flag on, the currently-bound gender
    option's own coverage is populated (reconstructing the same SV the resolve
    already confirmed)."""
    materialise_graph, materialise_sdmx = fertility_kenya_materialise()
    req = ResolveRequest(
        input=RawTextInput(query="fertility rate in Kenya"),
        response_options=ResolveOptions(include_option_coverage=True),
    )
    r = offline_resolve(
        req,
        sdmx=FakeSdmxClient(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
    ).parts[0]
    assert r.status == "definite"
    spec = r.spec
    gender_opts = next(
        so
        for so in spec.resolved.slot_options
        if so.key.property and so.key.property.ref == "gender"
    )
    covered = [o for o in gender_opts.options if o.coverage is not None]
    assert covered, "expected at least the bound gender value to get real coverage"


def test_raw_text_default_leaves_slot_options_uncovered():
    """Without the flag, slot_options coverage stays None -- zero extra graph
    calls, maintaining the opt-in default (regression guard)."""
    req = ResolveRequest(input=RawTextInput(query="fertility rate in Kenya"))
    r = offline_resolve(req, sdmx=FakeSdmxClient()).parts[0]
    assert r.status == "definite"
    spec = r.spec
    assert spec.resolved.slot_options  # sanity: options exist
    assert all(o.coverage is None for so in spec.resolved.slot_options for o in so.options)


def test_available_at_place_false_never_probes_coverage(monkeypatch):
    """A flagged-unavailable part returns no_data and omits coverage options, even with opt-in."""

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("standard_option_coverage must not be reached")

    monkeypatch.setattr(
        "search.engine.region.option_coverage.standard_option_coverage", _fail_if_called
    )

    def _fail_if_facet_called(*args, **kwargs):
        raise AssertionError("facet_options probe must not be reached")

    monkeypatch.setattr(
        "search.engine.region.option_coverage._facet_options", _fail_if_facet_called
    )

    req = ResolveRequest(
        input=RawTextInput(query="teacher count in Nauru"),
        response_options=ResolveOptions(include_option_coverage=True),
    )
    result = offline_resolve(req, sdmx=FakeSdmxClient()).parts[0]
    assert result.status == "no_data"
    assert result.no_data.reason == "no_observations"
    assert result.no_data.flagged_match is not None


def test_resubmit_include_option_coverage_populates_coverage():
    """On-demand popover refresh via a resubmit gets the same computation
    without a full raw_text re-resolve."""
    materialise_graph, materialise_sdmx = fertility_kenya_materialise()
    # First resolve normally to get a real shape_id + slots to resubmit.
    base = offline_resolve(
        ResolveRequest(input=RawTextInput(query="fertility rate in Kenya")),
        sdmx=FakeSdmxClient(),
    ).parts[0]
    assert base.status == "definite"
    spec = base.spec

    resubmit_req = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(
                    variable_text="a resubmitted identity",
                    identity=spec.definition.identity,
                )
            ]
        ),
        response_options=ResolveOptions(include_option_coverage=True),
    )
    r = offline_resolve(
        resubmit_req,
        sdmx=FakeSdmxClient(),
        materialise_graph=with_member_arcs(materialise_graph, FakeGraph()),
        materialise_sdmx=materialise_sdmx,
    ).parts[0]
    assert r.status == "definite"
    covered = [
        o for so in r.spec.resolved.slot_options for o in so.options if o.coverage is not None
    ]
    assert covered, "expected a resubmit with include_option_coverage=True to populate coverage"


# ---------------------------------------------------------------------------
# The probe inside a whole request
# ---------------------------------------------------------------------------


def test_buffered_probe_does_not_block_a_concurrent_plain_request(monkeypatch):
    """The plain request must finish while the buffered coverage probe runs.

    The probe waits on an event from that request, proving it runs off-loop without a timing
    threshold."""
    import asyncio
    import threading
    from unittest.mock import patch

    from search.engine.core import resolve_async

    real_option_coverage = standard_option_coverage
    plain_done = threading.Event()
    observed: dict[str, bool] = {}

    def _blocking_option_coverage(*args, **kwargs):
        # Blocking models synchronous probe cost. The timeout bounds deadlock.
        observed["plain_finished_during_probe"] = plain_done.wait(timeout=10.0)
        return real_option_coverage(*args, **kwargs)

    monkeypatch.setattr(
        "search.engine.region.option_coverage.standard_option_coverage", _blocking_option_coverage
    )

    async def _body():
        async def _run_plain() -> None:
            await resolve_async(
                ResolveRequest(input=RawTextInput(query="total population India")),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
            )
            plain_done.set()

        slow_task = asyncio.create_task(
            resolve_async(
                ResolveRequest(
                    input=RawTextInput(query="fertility rate in Kenya"),
                    response_options=ResolveOptions(include_option_coverage=True),
                ),
                identity_version="spec1",
                graph=FakeGraph(),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(),
            )
        )
        plain_task = asyncio.create_task(_run_plain())
        await asyncio.gather(slow_task, plain_task)

        assert observed.get("plain_finished_during_probe") is True, (
            "the plain request could not finish while the probe was running -- "
            "the buffered probe appears to be blocking the event loop"
        )

    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        asyncio.run(_body())


# ---------------------------------------------------------------------------
# Probe results must be distinguishable: honest-empty and probe-failed must each
# be represented differently
# ---------------------------------------------------------------------------


def test_probe_failure_keeps_the_uncovered_menu_and_surfaces_a_warning(monkeypatch):
    """A failed probe leaves the answer's slot options uncovered and warns on its part."""
    from dfo_apis.search.models.parts.warning_codes import OPTION_COVERAGE_PROBE_FAILED
    from dfo_apis.search.runtime.errors import GraphInfraError

    def _raising_option_coverage(*args, **kwargs):
        raise GraphInfraError("boom")

    monkeypatch.setattr(
        "search.engine.region.option_coverage.standard_option_coverage", _raising_option_coverage
    )

    part = offline_resolve(
        ResolveRequest(
            input=RawTextInput(query="fertility rate in Kenya"),
            response_options=ResolveOptions(include_option_coverage=True),
        ),
        sdmx=FakeSdmxClient(),
    ).parts[0]

    assert part.status == "definite"
    menus = part.spec.resolved.slot_options
    assert menus, "a probe failure must fail open to the original (uncovered) slot options"
    assert all(o.coverage is None for menu in menus for o in menu.options), (
        "the failed probe must not fabricate coverage"
    )
    assert OPTION_COVERAGE_PROBE_FAILED in [w.code for w in part.warnings], (
        "a probe failure must be distinguishable from an honest "
        "'probed, nothing found' via a warning"
    )


def test_probe_non_infra_error_propagates_instead_of_degrading(monkeypatch):
    """`GraphInfraError` becomes a warning; a resolver bug propagates unchanged."""
    from search.engine.region.option_coverage import _maybe_enrich_slot_options

    class _ResolverBug(Exception):
        pass

    def _raising_option_coverage(*args, **kwargs):
        raise _ResolverBug("bug in the probe, not a graph error")

    monkeypatch.setattr(
        "search.engine.region.option_coverage.standard_option_coverage", _raising_option_coverage
    )

    with pytest.raises(_ResolverBug):
        _maybe_enrich_slot_options(
            _gender_shape(),
            [
                SlotBindingDraft(
                    axis="how", property_dcid="gender", kind="value", value_dcids=["Male"]
                )
            ],
            [_gender_slot_options("Male", "Female")],
            identity_version="spec1",
            entities={"observationAbout": [_RECIPIENT]},
            date_request=None,
            materialise_graph=FakeGraphReader(),
            include_option_coverage=True,
            facets_pinned=False,
            open_axes=frozenset(),
            graph=FakeGraph(),
        )


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (GraphReadError("simulated transport error"), "option_coverage_probe_failed"),
        (GraphDeadlineExceededError("late"), "option_coverage_timed_out"),
    ],
    ids=["failed", "late"],
)
def test_a_lost_materialise_read_degrades_through_the_real_translation(error, code):
    """A graph read's error becomes a coverage warning through the bridge, and a crossed
    deadline is stated as one."""
    from search.engine.region.option_coverage import _maybe_enrich_slot_options

    class _RaisingGraphReader(FakeGraphReader):
        def observation_facets_batch(self, *, stat_var, entities, deadline: float | None = None):
            raise error

        def observation_facets_batch_many(
            self, *, stat_vars, entities, needs_dates: bool = False, deadline: float | None = None
        ):
            raise error

    enriched, warn = _maybe_enrich_slot_options(
        _gender_shape(),
        [SlotBindingDraft(axis="how", property_dcid="gender", kind="value", value_dcids=["Male"])],
        [_gender_slot_options("Male", "Female")],
        identity_version="spec1",
        entities={"observationAbout": [_RECIPIENT]},
        date_request=None,
        materialise_graph=_RaisingGraphReader(),
        include_option_coverage=True,
        facets_pinned=False,
        open_axes=frozenset(),
        graph=FakeGraph(),
    )
    assert all(o.coverage is None for so in enriched for o in so.options)
    assert warn is not None
    assert warn.code == code


def test_an_option_with_no_point_in_the_window_shows_no_data() -> None:
    """Under "since 2021", the Male option's member holds 2010 to 2012 alone and shows no
    data; the Female option's member holds 2019 to 2023 and states the years from 2021."""
    graph = FakeGraphReader(
        facets={
            (_MALE_SV, _RECIPIENT): [_facet(obs_count=3, earliest="2010", latest="2012")],
            (_FEMALE_SV, _RECIPIENT): [_facet(obs_count=5, earliest="2019", latest="2023")],
        }
    )
    result = standard_option_coverage(
        identity_version="spec1",
        shape=_gender_shape(),
        slot_options=[_gender_slot_options("Male", "Female")],
        entities={"observationAbout": [_RECIPIENT]},
        materialise_graph=graph,
        date_request=DateRequest(window=TimeWindow(start_year=2021, end_year=None), latest=False),
        graph=FakeGraph(),
    )
    by_dcid = _by_dcid(result[0].options)
    assert by_dcid["Male"].coverage.has_data is False
    assert by_dcid["Female"].coverage.window.start_year == 2021


@pytest.mark.parametrize(
    ("default_methods", "observations"),
    [
        pytest.param({_FEMALE_SV: "ModelEstimate"}, 5, id="declared"),
        pytest.param({}, 14, id="undeclared"),
    ],
)
def test_an_options_coverage_counts_the_method_its_member_declares(
    default_methods: dict[str, str], observations: int
) -> None:
    """The Female option's member holds a survey series from 2010 and a model estimate from
    2019 under one source. Ranked alone its coverage counts the survey's 14 points; with the
    model estimate declared its default method in the graph, it counts the estimate's 5, as
    the answer that picking it serves does."""
    graph = FakeGraphReader(
        facets={
            (_FEMALE_SV, _RECIPIENT): [
                replace(
                    _facet(obs_count=14, earliest="2010", latest="2023"),
                    measurement_method="Survey",
                ),
                replace(
                    _facet(obs_count=5, earliest="2019", latest="2023"),
                    measurement_method="ModelEstimate",
                ),
            ],
        }
    )
    result = standard_option_coverage(
        identity_version="spec1",
        shape=_gender_shape(),
        slot_options=[_gender_slot_options("Female")],
        entities={"observationAbout": [_RECIPIENT]},
        graph=FakeGraph(default_methods=default_methods),
        materialise_graph=graph,
    )
    assert _by_dcid(result[0].options)["Female"].coverage.observation_count == observations


# ---------------------------------------------------------------------------
# The trailing probe counts the series a pick of each option serves
# ---------------------------------------------------------------------------

# GDP of one country has the total and two sector parts, a family the shape holds exactly, as
# a resubmit's elected family is held. The answer binds the activity and leaves the sector
# open, so it serves the total alone.
_GDP_TOTAL = "Amount_EconomicActivity_GDP"
_GDP_AGRICULTURE = "Amount_EconomicActivity_GDP_Agriculture"
_GDP_MINING = "Amount_EconomicActivity_GDP_Mining"


def _gdp_arcs(**constraints: str) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in constraints]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in constraints.items()},
    }


def _gdp_options(prop: str, *dcids: str) -> SlotOptions:
    return SlotOptions(
        key=SlotKey(axis="how", property=GraphRef(ref=prop, label=prop), label=prop),
        options=[
            SlotOption(value=SlotValue(ref=GraphRef(ref=d, label=d), value_kind="enum_value"))
            for d in dcids
        ],
        truncated=True,
        source="observed",
    )


def test_the_probe_counts_the_series_a_pick_serves_and_drops_a_value_no_member_carries():
    """The activity menu's one option is the answer itself, which serves the total alone,
    its 3 rows where counting every member carrying the activity would state 9. Each sector
    serves its part's 3 rows. Construction, which the menu lists but no member of the held
    family carries, serves nothing and is dropped."""
    from search.engine.region.option_coverage import _maybe_enrich_slot_options

    shape = ShapeDraft(
        shape_id="gdp",
        label="gdp",
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(
            SlotKeyDraft(axis="how", property_dcid="activitySource", label="activity"),
            SlotKeyDraft(axis="how", property_dcid="economicSector", label="sector"),
        ),
        sv_arc_facts={
            _GDP_TOTAL: _gdp_arcs(activitySource="GDP"),
            _GDP_AGRICULTURE: _gdp_arcs(activitySource="GDP", economicSector="Agriculture"),
            _GDP_MINING: _gdp_arcs(activitySource="GDP", economicSector="Mining"),
        },
        sv_arc_facts_complete=True,
    )
    graph = FakeGraphReader(
        facets={
            (sv, _RECIPIENT): [_facet(obs_count=3, earliest="2020", latest="2022")]
            for sv in (_GDP_TOTAL, _GDP_AGRICULTURE, _GDP_MINING)
        }
    )

    enriched, warn = _maybe_enrich_slot_options(
        shape,
        [
            SlotBindingDraft(
                axis="how", property_dcid="activitySource", kind="value", value_dcids=["GDP"]
            ),
            SlotBindingDraft(axis="how", property_dcid="economicSector", kind="unbound"),
        ],
        [
            _gdp_options("activitySource", "GDP"),
            _gdp_options("economicSector", "Agriculture", "Mining", "Construction"),
        ],
        identity_version="spec1",
        entities={"observationAbout": [_RECIPIENT]},
        date_request=None,
        materialise_graph=graph,
        include_option_coverage=True,
        facets_pinned=False,
        open_axes=frozenset(),
        graph=FakeGraph(),
    )

    assert warn is None
    counts = {
        so.key.property.ref: {
            o.value.ref.ref: (o.served_rows, o.served_rows_exact) for o in so.options
        }
        for so in enriched
    }
    assert counts == {
        "activitySource": {"GDP": (3, True)},
        "economicSector": {"Agriculture": (3, True), "Mining": (3, True)},
    }
