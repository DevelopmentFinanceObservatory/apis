"""The reading a refusal offers in place of an elected reading with no data keeps each place
on the side the question names it (`place_roles.keeps_question_sides`): neither the engine's
result, the `/api` body nor the `/v2` body offers aid from Kenya to Norway for a question on
aid from Norway to Kenya."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.doors.response import NoDataPart, Resolution
from dfo_apis.search.models.parts.warning_codes import ONLY_ALTERNATE_HAS_DATA
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.entity import ResolvedEntity
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.v2.answer.projection import project
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from search.engine.conjoin import assemble_region
from search.engine.envelope import now_ms
from search.engine.region import candidate_collapse
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_roles import keeps_question_sides
from search.engine.region.place_set import PlaceNode, PlaceSet
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.v2.answer.conftest import CONTEXT
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_ELECTED = "TESTFIXTURE/OnlyAlternateHasDataRoleGuard/Flow"
_FIRST = "TESTFIXTURE/OnlyAlternateHasDataRoleGuard/FlowFirst"
_SECOND = "TESTFIXTURE/OnlyAlternateHasDataRoleGuard/FlowSecond"
_NOR = "country/NOR"
_KEN = "country/KEN"
_NORWAY_TO_KENYA = "aid from Norway to Kenya"
_BOTH = ("creditor", "debtor")
_SWAPPED = {"origin": "destination", "destination": "origin"}


class _ElectsTheEmptyShape:
    """Elects the StatVar with no data and nominates every other shape on the menu."""

    def __init__(self, nominees: int):
        self._nominees = list(range(1, nominees + 1))

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=self._nominees), None


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    query: str = _NORWAY_TO_KENYA,
    entities: Sequence[str] = ("Norway", "Kenya"),
    nominees: Sequence[str] = (_FIRST,),
    declares: Mapping[str, Sequence[str]] | None = None,
    series: Sequence[tuple] | None = None,
) -> RegionResult:
    """The answer to `query` where the elected StatVar has no data and each of `nominees`
    has the rows `series` gives it, aid from Norway to Kenya by default. `declares` is the
    role properties a StatVar declares, creditor and debtor by default."""
    roles = {sv: (declares or {}).get(sv, _BOTH) for sv in (_ELECTED, *nominees)}
    graph = FakeGraph(
        nodes={
            _NOR: {"label": "Norway", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            **{
                sv: {
                    "label": f"Test flow {position}",
                    "arcs": {
                        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
                        "measuredProperty": {"nodes": [{"dcid": f"amount{position}"}]},
                        "statType": {"nodes": [{"dcid": "measuredValue"}]},
                        "observationProperties": {"nodes": [{"dcid": p} for p in declared]},
                    },
                }
                for position, (sv, declared) in enumerate(roles.items())
            },
        },
        detect={
            query: {
                "svs": list(roles),
                "cosine_scores": [0.9 - 0.05 * i for i in range(len(roles))],
            }
        },
        resolve={"Norway": _NOR, "Kenya": _KEN},
        obs={},
    )
    coverage = patch_coverage(
        monkeypatch,
        list(series or [(sv, "f1", _NOR, _KEN, [2018, 2019, 2020]) for sv in nominees]),
        role_names={
            sv: RoleNames(
                donor="creditor" if "creditor" in roles[sv] else None,
                recipient="debtor" if "debtor" in roles[sv] else None,
            )
            for sv in nominees
        },
    )
    return asyncio.run(
        resolve_variable(
            "aid",
            entities=list(entities),
            date_request=None,
            detect_query=query,
            role_query=query,
            entity_roles=door_roles_for_test_query(query, list(entities)),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            binder=ReplyBinder(),
            llm=_ElectsTheEmptyShape(len(nominees)),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=FakeCoverageService(coverage).snapshot(),
        )
    )


def _swap_sides(monkeypatch: pytest.MonkeyPatch, stat_var: str) -> None:
    """Ground the reading of `stat_var` with its provider and recipient swapped."""
    ground = candidate_collapse.ground_candidates

    def swapped(*args: Any, **kwargs: Any) -> Any:
        grounded = ground(*args, **kwargs)
        entries = dict(grounded.entries)
        for spec_id, entry in entries.items():
            resolved = entry.spec.resolved
            if [m.ref.ref for m in resolved.members] != [stat_var]:
                continue
            entities = [
                e.model_copy(update={"role": _SWAPPED.get(e.role, e.role)})
                for e in resolved.entities
            ]
            spec = entry.spec.model_copy(
                update={"resolved": resolved.model_copy(update={"entities": entities})}
            )
            entries[spec_id] = dataclasses.replace(entry, spec=spec)
        return dataclasses.replace(grounded, entries=entries)

    monkeypatch.setattr(candidate_collapse, "ground_candidates", swapped)


def _bodies(result: RegionResult, query: str = _NORWAY_TO_KENYA) -> tuple[NoDataPart, dict]:
    """The part `/api` answers with, and the part `/v2` answers with."""
    response = assemble_region(
        result,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
        query=query,
    )
    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    (projected,) = project(response, context=CONTEXT)["parts"]
    return part, projected


def _sides(result: RegionResult) -> list[tuple[str, str]]:
    assert result.alternate_match is not None
    return sorted((e.role, e.ref) for e in result.alternate_match.resolved.entities)


def test_a_reading_on_the_questions_sides_is_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run(monkeypatch)
    assert (result.no_data_reason, result.gate) == ("no_observations", ONLY_ALTERNATE_HAS_DATA)
    assert _sides(result) == [("destination", _KEN), ("origin", _NOR)]
    part, _projected = _bodies(result)
    assert "Data exists for" in (part.rendered_sentence or "")


def test_api_offers_no_reading_with_the_sides_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    _swap_sides(monkeypatch, _FIRST)
    part, _projected = _bodies(_run(monkeypatch))
    assert part.no_data.reason == "no_observations"
    assert (part.no_data.gate, part.no_data.alternate_match) == (None, None)
    assert [w for w in part.warnings if w.spec_id is not None] == []
    assert part.departures == []


def test_v2_offers_no_reading_with_the_sides_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    _swap_sides(monkeypatch, _FIRST)
    _part, projected = _bodies(_run(monkeypatch))
    assert [a for a in projected.get("alternatives", []) if a["relation"] == "alternate"] == []
    assert projected["refusal"]["code"] == "no_observations"
    assert not projected["refusal"].get("next")


def test_the_next_reading_on_the_questions_sides_is_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _swap_sides(monkeypatch, _FIRST)
    result = _run(monkeypatch, nominees=(_FIRST, _SECOND))
    assert result.gate == ONLY_ALTERNATE_HAS_DATA
    assert result.alternate_match is not None
    assert [m.ref.ref for m in result.alternate_match.resolved.members] == [_SECOND]
    assert _sides(result) == [("destination", _KEN), ("origin", _NOR)]


@pytest.mark.parametrize(
    ("elected", "nominee", "row"),
    [
        pytest.param("creditor", "debtor", (ABSENT_ENTITY, _KEN), id="elected-reads-a-provider"),
        pytest.param("debtor", "creditor", (_KEN, ABSENT_ENTITY), id="elected-reads-a-recipient"),
    ],
)
def test_a_place_named_without_a_direction_keeps_the_elected_readings_side(
    monkeypatch: pytest.MonkeyPatch, elected: str, nominee: str, row: tuple[str, str]
) -> None:
    """ "aid Kenya" gives no direction. Each shape reads Kenya on the one side it declares, so
    the nominee reads it on the side opposite to the elected shape's."""
    result = _run(
        monkeypatch,
        query="aid Kenya",
        entities=("Kenya",),
        declares={_ELECTED: (elected,), _FIRST: (nominee,)},
        series=[(_FIRST, "f1", *row, [2018, 2019, 2020])],
    )
    assert (result.status, result.no_data_reason) == ("no_data", "no_observations")
    assert (result.gate, result.alternate_match) == (None, None)


def test_a_reading_on_the_named_side_is_offered_beside_a_subject_only_elected_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The elected shape has no recipient, so it reads Kenya as its subject. The nominee
    reads Kenya as the recipient the question names, so the part offers it, and does not say
    that the measure has no recipients."""
    query = "aid to Kenya"
    result = _run(
        monkeypatch,
        query=query,
        entities=("Kenya",),
        declares={_ELECTED: ()},
        series=[(_FIRST, "f1", _NOR, _KEN, [2018, 2019, 2020])],
    )
    assert _sides(result) == [("destination", _KEN)]
    part, _projected = _bodies(result, query)
    assert part.no_data.gate == ONLY_ALTERNATE_HAS_DATA
    assert "direction_discarded" not in {d.code for d in part.departures}


@pytest.mark.parametrize(
    ("role", "ref", "kept"),
    [
        pytest.param("destination", "africa", True, id="the-group-on-its-side"),
        pytest.param("destination", _KEN, True, id="a-member-on-its-side"),
        pytest.param("origin", _KEN, False, id="a-member-on-the-other-side"),
        pytest.param("origin", "DACOfficialDonors", True, id="a-total-the-question-leaves-open"),
        pytest.param("observationAbout", _KEN, True, id="a-subject"),
    ],
)
def test_a_group_gives_its_members_its_side(role: EntityRoleKey, ref: str, kept: bool) -> None:
    """ "aid to Africa" names a group on the recipient side and leaves the provider open."""
    africa = PlaceSet(
        name="Africa",
        kind="region",
        node=PlaceNode(dcid="africa", graph_types=("Continent",)),
        members=(_KEN,),
    )
    state = cast(
        ResolveState,
        SimpleNamespace(
            entities=["Africa"],
            place_sets={"Africa": africa},
            entity_roles={"Africa": [DoorRole(axis="destination", span="Africa")]},
            elected_place_roles=None,
            rcl=None,
        ),
    )
    reading = SimpleNamespace(
        resolved=SimpleNamespace(entities=[ResolvedEntity(ref=ref, role=role)])
    )
    assert keeps_question_sides(state, cast(Spec, reading)) is kept
