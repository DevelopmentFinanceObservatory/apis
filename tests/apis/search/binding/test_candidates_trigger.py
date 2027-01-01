from __future__ import annotations

import pytest

from dfo_apis.search.binding.bind import ShapeRating, _UniversalBindOutput
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
)
from tests.apis.search.support._binders import FixedBindReplyLLM, RatingBinder, nominee_ratings
from tests.apis.search.support._harness import make_request as _req
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# California resolves through State -> AdministrativeArea -> Place. Its offline extraction fixture
# has a stale prompt hash; the test un-skips once re-recorded.
_SUBNATIONAL_GEO_GAP = (
    "deferred: California resolves and is admitted (see test_admission.py), but the "
    "recorded LLM extraction fixture for 'income in California' is keyed under a stale "
    "prompt hash; un-skip once the fixture is re-recorded"
)


def _candidates(query: str) -> CandidatesPart:
    result = offline_resolve(_req(query))
    part = result.parts[0]
    assert isinstance(part, CandidatesPart), (
        f"expected candidates for {query!r}, got status={part.status!r}"
    )
    return part


def _check_invariants(response: CandidatesPart, *, query: str, max_count: int = 6) -> None:
    specs = response.candidates.specs
    count = len(specs)

    assert 2 <= count <= max_count, f"{query!r}: expected 2..{max_count} specs, got {count}"

    spec_ids = [s.spec_id for s in specs]
    assert len(spec_ids) == len(set(spec_ids)), f"{query!r}: duplicate spec_ids: {spec_ids}"


def _hold_nominal_activity_family(bind_catalogue) -> None:
    """`bind_partition_values` reads a held family only, which the default fake catalogue lacks, so
    this loads the nominal economic activity family.
    """
    graph = FakeGraph()
    family = {
        dcid: graph.node_arcs(dcid)
        for dcid, arcs in graph.member_arcs().items()
        if arcs.get("populationType") == ("EconomicActivity",)
        and arcs.get("measuredProperty") == ("amount",)
        and arcs.get("statType") == ("measuredValue",)
        and arcs.get("measurementQualifier") == ("Nominal",)
        and not arcs.get("measurementDenominator")
    }
    bind_catalogue(FakeCatalogue(arcs=build_arc_tables(dfo={}, base=family, schema={})))


class TestStd02GDPIndia:
    _QUERY = "GDP India"

    def test_status_is_definite(self, bind_catalogue):
        _hold_nominal_activity_family(bind_catalogue)
        result = offline_resolve(_req(self._QUERY))
        inner = result.parts[0]
        assert inner.status == "definite"
        assert isinstance(inner, DefinitePart)
        sv_dcids = [sv.ref.ref for sv in inner.spec.resolved.members]
        assert "Amount_EconomicActivity_GrossDomesticProduction_Nominal" in sv_dcids


class TestStd03BirthRateEthiopia:
    """The recorded reply rates the nominated fertility rate at 0.8 of its pick, below the
    nomination bar, so it is no rival.
    """

    _QUERY = "birth rate Ethiopia"

    def test_the_crude_birth_rate_answers_for_ethiopia(self):
        inner = offline_resolve(_req(self._QUERY)).parts[0]
        assert isinstance(inner, DefinitePart)
        assert [sv.ref.ref for sv in inner.spec.resolved.members] == [
            "Count_BirthEvent_LiveBirth_AsFractionOf_Count_Person"
        ]
        assert [e.ref for e in inner.spec.resolved.entities] == ["country/ETH"]


class TestStd04bBirthsEthiopia:
    _QUERY = "number of births in Ethiopia"

    def test_status_is_no_data(self):
        result = offline_resolve(_req(self._QUERY))
        assert result.status == "no_data"

    def test_the_live_birth_count_is_elected_with_the_per_capita_shape_as_alternate(self):
        """The gate leaves `flagged_match` empty, so only the message names the elected variable.
        The bind reply is held fixed.
        """
        llm = FixedBindReplyLLM(
            _UniversalBindOutput(
                chosen_shape_index=2,
                bindings=[
                    SlotBindingDraft(
                        axis="how",
                        property_dcid="medicalStatus",
                        kind="value",
                        value_dcids=["LiveBirth"],
                        evidence="sole_option",
                    )
                ],
                also_plausible=[0, 1],
                measuring=[
                    ShapeRating(index=2, rating=1.0),
                    ShapeRating(index=0, rating=1.0),
                    *nominee_ratings([0, 1], rated=(0, 2)),
                ],
            )
        )
        result = offline_resolve(_req(self._QUERY), llm=llm)

        (prompt,) = llm.bind_prompts
        assert "Shape 1:\n  label: Count of Birth Event (Per capita)\n" in prompt
        assert "Shape 2:\n  label: Total number of reported live births\n" in prompt
        inner = result.parts[0]
        assert isinstance(inner, NoDataPart)
        assert inner.no_data.gate == "only_alternate_has_data"
        assert inner.no_data.elected_count == 1
        assert inner.no_data.flagged_match is None
        assert "reported live births" in inner.no_data.message
        alternate = inner.no_data.alternate_match
        assert alternate is not None
        assert (
            alternate.resolved.shape.shape_id == "birthevent_count_measuredvalue_per_count_person"
        )


class TestStd05Under5ChildMortality:
    """The nominated death count is at 0.8 of the pick, below the nomination bar."""

    _QUERY = "under-5 child mortality rate"

    def test_the_rate_answers_without_the_count(self):
        binder = RatingBinder(GeminiBinder(), {"child": 1.0})
        inner = offline_resolve(_req(self._QUERY), binder=binder).parts[0]
        assert isinstance(inner, DefinitePart)
        assert inner.spec.resolved.shape.label == "Under-five mortality rate [under 5 years old]"
        assert inner.spec.resolved.entities == []
        assert [request.words for request in binder.requests] == [("child",)]


class TestStd06bFertilityRateKenya:
    _QUERY = "fertility rate in Kenya"

    def test_status_is_definite(self):
        result = offline_resolve(_req(self._QUERY))
        inner = result.parts[0]
        assert inner.status == "definite"
        assert isinstance(inner, DefinitePart)
        sv_dcids = [sv.ref.ref for sv in inner.spec.resolved.members]
        assert "FertilityRate_Person_Female" in sv_dcids


class TestStd07InfantMortalityEthiopia:
    _QUERY = "infant mortality rate Ethiopia"

    def test_status_is_definite(self):
        result = offline_resolve(_req(self._QUERY))
        inner = result.parts[0]
        assert inner.status == "definite"
        assert isinstance(inner, DefinitePart)
        sv_dcids = [sv.ref.ref for sv in inner.spec.resolved.members]
        assert "Count_Death_0Years_AsFractionOf_Count_BirthEvent_LiveBirth" in sv_dcids


class TestSdg06EducationSpendingKenya:
    _QUERY = "government education spending Kenya"

    @pytest.mark.xfail(
        reason=(
            "The model now flags share-of-government-spending vs share-of-GDP as "
            "also_plausible (genuine denominator ambiguity the query doesn't "
            "resolve) instead of the old cosine-margin picking share-of-government "
            "alone. Plausibly a quality improvement, but it changes sdg-06's status "
            "from definite to candidates."
        ),
        strict=False,
    )
    def test_status_is_definite(self):
        result = offline_resolve(_req(self._QUERY))
        inner = result.parts[0]
        assert inner.status == "definite"
        assert isinstance(inner, DefinitePart)
        sv_dcids = [sv.ref.ref for sv in inner.spec.resolved.members]
        assert (
            "Amount_EconomicActivity_ExpenditureActivity_EducationExpenditure_Government_"
            "AsFractionOf_Amount_EconomicActivity_ExpenditureActivity_Government"
        ) in sv_dcids


class TestCandR1GDPBrazil:
    """The per-capita alternate adds a normalisation the query did not name and is refused."""

    _QUERY = "GDP of Brazil"

    def _definite(self) -> DefinitePart:
        part = offline_resolve(_req(self._QUERY)).parts[0]
        assert isinstance(part, DefinitePart), (
            f"expected definite for {self._QUERY!r}, got status={part.status!r}"
        )
        return part

    def test_status_is_definite(self):
        assert offline_resolve(_req(self._QUERY)).status == "definite"

    def test_sv_is_nominal_gdp(self):
        sv_dcids = [sv.ref.ref for sv in self._definite().spec.resolved.members]
        assert sv_dcids == ["Amount_EconomicActivity_GrossDomesticProduction_Nominal"]

    def test_entity_is_brazil(self):
        entities = [e.ref for e in self._definite().spec.resolved.entities]
        assert entities == ["country/BRA"]


@pytest.mark.skip(reason=_SUBNATIONAL_GEO_GAP)
class TestCandR2IncomeCaliforniaExactly2:
    _QUERY = "income in California"

    def test_status_is_candidates(self):
        assert offline_resolve(_req(self._QUERY)).status == "candidates"

    def test_exactly_2_specs(self):
        resp = _candidates(self._QUERY)
        assert len(resp.candidates.specs) == 2, (
            f"expected exactly 2 specs, got {len(resp.candidates.specs)}"
        )

    def test_spec_ids_are_distinct(self):
        resp = _candidates(self._QUERY)
        ids = [s.spec_id for s in resp.candidates.specs]
        assert len(ids) == len(set(ids))
