"""An answer no one dataset family holds (`FamilyUnplaced`), placed by the identity rules
themselves: a question's part answers no_data, an unplaced alternate is left out of its part,
a merge of two parts leaves them apart, and a resubmit refuses with a 422. A posted definition
the rules refuse is a 400 whose reply and log hold none of the caller's text."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import FamilyUnplaced, Taxonomy
from dfo_data_tools.materialise.facets.candidates import bound_variable_breadth
from search.engine.app import _note_breadth_fallback
from search.engine.events import DoneEvent, ResponseEvent
from search.engine.region import candidate_collapse, candidate_grounding
from search.engine.region.result import RegionResult
from tests.apis.search import test_candidate_provenance as two_candidates
from tests.apis.search import test_dataset_resubmit as resubmit
from tests.apis.search import test_merged_download as merged_download
from tests.apis.search.support._binders import ReplyBinder
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    member_walk_reader,
    offline_events,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import fixture_provenance_names

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
)

_PEOPLE = "Person|count|measuredValue||"
_CRS = "provenance/OECDCreditorReportingSystem"
_CENSUS = "dc/base/IndiaCensus"
_OTHER = "dc/base/WorldDevelopmentIndicators"
_WIKIDATA = "dc/base/WikidataPopulation"
_ELECTED = "FinancialFlow|grantEquivalent|measuredValue|Nominal|"
_ALTERNATE = "FinancialObligation|amount|measuredValue|Nominal|"
_PROPERTIES = (
    "crsCooperationModality",
    "crsPurpose",
    "crsTypeOfFinance",
    "crsTypeOfFlow",
    "financialFlowType",
    "financialObligationType",
    "gender",
)
_TYPED = "callerTypedThisText"


@pytest.fixture
def _listed_catalogue(bind_catalogue, serve_catalogue) -> None:
    catalogue = listing(fixture_provenance_names(_CENSUS, _OTHER, _WIKIDATA))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)


@contextmanager
def _families(*families: tuple[str, str, Sequence[str], Sequence[str]]) -> Iterator[None]:
    """Rules with `families` alone, each an id, five-tuple, datasets and properties. A read of
    any other five-tuple states no family."""
    taxonomy = Taxonomy.model_validate(
        {
            "families": [
                {"id": name, "five_tuple": key, "datasets": datasets, "properties": properties}
                for name, key, datasets, properties in families
            ]
        }
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        yield


def _unplaced(*five_tuples: str, datasets: Sequence[str] = ()) -> AbstractContextManager[None]:
    """Rules under which a read of each of `five_tuples` falls in two families alike."""
    return _families(
        *((f"{n}@{key}", key, datasets, _PROPERTIES) for key in five_tuples for n in "ab")
    )


def _two_candidates() -> RegionResult:
    """The part of a question that elects `_ELECTED` and offers `_ALTERNATE` beside it."""
    return two_candidates.run(
        two_candidates.QUERY,
        two_candidates.ElectShape0AlsoPlausibleShape1LLM(),
        identity_version=2,
        binder=ReplyBinder(),
    )


def _population(**members: Any) -> dict[str, Any]:
    return {
        "identity_version": 2,
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "slots": [],
        "entities": {"observationAbout": ["country/IND"]},
        "requested_window": {"kind": "all"},
        **members,
    }


def _entry(identity: dict[str, Any], **members: Any) -> dict[str, Any]:
    return {"entry_kind": "identity", "variable_text": "people", "identity": identity, **members}


def _resubmitted(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"input": {"kind": "dataset_resubmit", "entries": list(entries)}}


def _people(gender: str, **members: Any) -> dict[str, Any]:
    """An entry posting the spec1 identity of India's `gender` population."""
    slot = {"property": "gender", "binding": {"state": "value", "ref": gender}}
    return _entry(_population(identity_version="spec1", slots=[slot], **members))


def _pinned(source: str) -> dict[str, Any]:
    return {"facets": {"provenance": {"state": "value", "ref": source}}}


_FAMILY = f"@{_PEOPLE}"
_SOUND = _population(family=_FAMILY)
_OUTSIDE = _population(
    family=_FAMILY, slots=[{"property": _TYPED, "binding": {"state": "value", "ref": _TYPED}}]
)
_OUTSIDE_UNBOUND = _population(
    family=_FAMILY, slots=[{"property": _TYPED, "binding": {"state": "unbound"}}]
)
_FAMILYLESS_UNBOUND = _population(slots=[{"property": _TYPED, "binding": {"state": "unbound"}}])
_ORIGIN = {
    "entity_groups": {},
    "asked": {"measure": [], "window": "all"},
}


def _counted(source: str | None, first: int, last: int) -> dict[str, Any]:
    """One yearly count of `source` over `first` to `last`, valued at the year."""
    years = [str(year) for year in range(first, last + 1)]
    return {
        "facetId": source or "unsourced",
        **({} if source is None else {"provenanceId": source}),
        "earliestDate": years[0],
        "latestDate": years[-1],
        "obsCount": len(years),
        "dates": years,
        "values": [float(year) for year in years],
    }


@pytest.mark.parametrize(
    ("datasets", "source", "years"),
    [
        ([_CENSUS, _OTHER], _CENSUS, ("2000", "2009")),
        ([_CENSUS, _OTHER, _WIKIDATA], _WIKIDATA, ("2001", "2008")),
    ],
    ids=["outside-family", "in-family"],
)
def test_a_merge_reads_only_the_sources_its_family_publishes(datasets, source, years):
    """The census counts women and the World Bank men, and Wikidata counts both over fewer
    years. The two parts merged elect Wikidata, as the one source of both, only where their
    family publishes it. A resubmit of the merged identity states the same answer."""
    served = {
        f"{sv}|country/IND": [_counted(own, 2000, 2009), _counted(_WIKIDATA, 2001, 2008)]
        for sv, own in ((resubmit.FEMALE_SV, _CENSUS), (resubmit.MALE_SV, _OTHER))
    }
    graph = resubmit.gender_fold_graph()
    graph._obs.update(served)
    identities = [
        BaseIdentity.model_validate(_people(gender)["identity"]) for gender in ("Female", "Male")
    ]
    _graph, materialise_sdmx = materialise_double_from_obs(served)

    def previewed(posted: list[BaseIdentity]) -> list[tuple[str, str]]:
        observations, _codes = merged_download._merged_preview(
            posted,
            identity_version=2,
            mode="buffered",
            graph=graph,
            materialise_graph=member_walk_reader(graph),
            materialise_sdmx=materialise_sdmx,
        )
        return [(s.facet["provenance"].ref, p.date) for s in observations.series for p in s.points]

    with _families(("people", _PEOPLE, datasets, ["gender"])):
        merged, alone = merged_download._merged_and_resubmitted(
            identities,
            identity_version=2,
            graph=graph,
            mode="buffered",
            materialise_graph=member_walk_reader(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
        rows = previewed(identities)
        assert rows == previewed([merged.definition.identity])

    assert merged_download._cited(merged) == merged_download._cited(alone)
    assert merged.resolved.coverage == alone.resolved.coverage
    assert merged.resolved.download == alone.resolved.download
    assert merged_download._cited(merged)[0] == [source]
    assert {ref for ref, _date in rows} == {source}
    assert (min(date for _, date in rows), max(date for _, date in rows)) == years


@pytest.mark.parametrize("lost", [False, True], ids=["read", "lost"])
def test_a_merge_that_loses_its_breadth_read_is_degraded(lost):
    """Without Wikidata, which its family does not publish, the merge ties the census with the
    World Bank, and only the variables' whole breadth settles it."""
    served = {
        f"{sv}|country/IND": [_counted(own, 2000, 2009), _counted(_WIKIDATA, 2001, 2008)]
        for sv, own in ((resubmit.FEMALE_SV, _CENSUS), (resubmit.MALE_SV, _OTHER))
    }
    graph = resubmit.gender_fold_graph()
    graph._obs.update(served)
    reads: list[Sequence[str]] = []

    def breadth(stat_vars: Sequence[str], *, deadline: float | None) -> dict[str, dict[str, int]]:
        reads.append(stat_vars)
        return {} if lost else {sv: {_CENSUS: 1, _OTHER: 9} for sv in stat_vars}

    entries = [
        ResubmitIdentityEntry(
            variable_text="people",
            identity=BaseIdentity.model_validate(_people(gender)["identity"]),
        )
        for gender in ("Female", "Male")
    ]
    with (
        _families(("people", _PEOPLE, [_CENSUS, _OTHER], ["gender"])),
        bound_variable_breadth(breadth, refuse_unread=False, on_fallback=_note_breadth_fallback),
    ):
        events = offline_events(
            ResolveRequest(input=DatasetResubmitInput(entries=entries)),
            identity_version=2,
            graph=graph,
            materialise_graph=member_walk_reader(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    (response,) = [event.response for event in events if isinstance(event, ResponseEvent)]
    first, second = response.parts
    assert first.spec.spec_id == second.spec.spec_id
    assert reads
    if not lost:
        assert merged_download._cited(first.spec)[0] == [_OTHER]
    (done,) = [event for event in events if isinstance(event, DoneEvent)]
    assert done.degraded_leg is lost


def test_an_unplaced_alternate_leaves_the_elected_reading_standing():
    ground = candidate_collapse.ground_candidates
    kept = []
    with (
        _unplaced(_ALTERNATE),
        patch.object(
            candidate_collapse,
            "ground_candidates",
            side_effect=lambda *args: kept.append(ground(*args)) or kept[-1],
        ),
    ):
        part = _two_candidates()
    assert [grounded.left_out for grounded in kept] == [True]
    assert part.status == "definite"
    assert part.spec.definition.identity.shape.population_type == "FinancialFlow"


@pytest.mark.parametrize("unplaced", [(_ELECTED,), (_ELECTED, _ALTERNATE)], ids=["alone", "both"])
def test_an_unplaced_elected_reading_refuses_the_part(unplaced):
    """The alternate does not answer in its place."""
    with _unplaced(*unplaced):
        part = _two_candidates()
    assert (part.status, part.no_data_reason) == ("no_data", "facet_not_available")
    assert part.specs == ()


def test_readings_left_out_beside_an_elected_one_without_data_answer_no_data():
    with (
        _unplaced(_ELECTED, _ALTERNATE),
        patch.object(candidate_grounding, "_is_elected", return_value=False),
    ):
        part = _two_candidates()
    assert (part.status, part.no_data_reason) == ("no_data", "facet_not_available")


def test_an_engine_slot_outside_its_family_stays_a_fault():
    """The family lacks the properties the engine read on the graph, a fault in the rules, so
    the part does not answer no_data."""
    with (
        _families(("flows", _ELECTED, [], [])),
        pytest.raises(IdentityError, match="outside family") as raised,
    ):
        _two_candidates()
    assert not isinstance(raised.value, FamilyUnplaced)
