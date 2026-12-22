"""What an answer that leaves the unshown out (`unshown_reads.leaving_unshown_out`) reads and
states, over the place set world, beside the same answer on a version 1 route."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.doors.request import ParsedPart
from dfo_apis.search.models.doors.response import ResolveResponse
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_data_tools.indexes.binding.catalogue import note_un_blocked_places
from search.engine.region import phase_answer, unshown_reads
from search.engine.region.observations.dispatch import PreviewRead
from search.engine.region.unshown_reads import leaving_unshown_out, shows_preview
from tests.apis.search.support._place_set_world import (
    AID,
    COUNTRY_YEARS,
    DATA_READS,
    GHA,
    KEN,
    TZA,
    UN_SERIES,
    VARIABLE_TEXT,
    WDI,
    Doors,
    departure_asks,
    destination,
    origin,
    the_spec,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


@pytest.fixture
def doors(monkeypatch: pytest.MonkeyPatch) -> Doors:
    return Doors(monkeypatch)


def _data_reads(doors: Doors) -> int:
    return sum(read.via in DATA_READS for read in doors.reads("first_answer"))


def _warnings(response: ResolveResponse) -> list[str]:
    (part,) = cast(Any, response).parts
    return [w.code for w in (*part.warnings, *cast(Any, response).diagnostics.warnings)]


@pytest.mark.parametrize(
    ("ask", "series", "read"),
    [
        pytest.param(
            lambda d: d.first_answer(WDI, "Ghana", "Kenya", "Tanzania"), 3, False, id="many"
        ),
        pytest.param(lambda d: d.first_answer(WDI, "Kenya"), 1, True, id="one"),
    ],
)
def test_a_preview_is_read_only_for_a_part_of_one_series(
    doors: Doors, ask: Callable[[Doors], ResolveResponse], series: int, read: bool
) -> None:
    """A part of many series sends no observation read, and a version 1 answer sends its own.
    Nothing else the Spec states changes, its option menus aside."""
    with leaving_unshown_out():
        left = the_spec(ask(doors))
    assert (_data_reads(doors) > 0) is read
    before = _data_reads(doors)
    shown = the_spec(ask(doors))

    assert _data_reads(doors) > before
    assert shown.resolved.download is not None
    assert shown.resolved.download.series == series
    assert (left.resolved.observations is not None) is read
    menus = {"slot_options", "facet_options"}
    evidence = {"evidence"}
    kept = {"resolved": {*menus, *(() if read else ("observations",)), "coverage"}}
    assert left.model_dump(exclude=kept) == shown.model_dump(exclude=kept)
    assert left.resolved.coverage.model_dump(
        exclude=evidence
    ) == shown.resolved.coverage.model_dump(exclude=evidence)
    assert {menu.axis for menu in left.resolved.facet_options} <= {"provenance"}


def test_a_flow_at_the_latest_year_keeps_its_preview(doors: Doors) -> None:
    """Its preview can restate the headline, which the part's coverage reads."""
    part = ParsedPart(
        variable_text=VARIABLE_TEXT[AID],
        entities=[origin("France"), destination("Ghana"), destination("Kenya")],
        time_text="latest",
    )
    with leaving_unshown_out():
        spec = the_spec(doors.post(part))

    assert spec.resolved.download is not None and spec.resolved.download.series > 1
    assert spec.resolved.observations is not None


@pytest.fixture
def many(doors: Doors, monkeypatch: pytest.MonkeyPatch) -> tuple[PreviewRead, Any]:
    """The preview and the Spec of a part of three series."""
    seen: list[PreviewRead] = []
    early = unshown_reads.reads_preview_early

    def spy(read: PreviewRead) -> bool:
        seen.append(read)
        return early(read)

    monkeypatch.setattr(phase_answer, "reads_preview_early", spy)
    spec = the_spec(doors.first_answer(WDI, "Ghana", "Kenya", "Tanzania"))
    return seen[-1], spec


def _with_method(read: PreviewRead, method: str) -> PreviewRead:
    plan = read.plan
    assert isinstance(plan, PairPlan)
    first, *rest = plan.series
    group = tuple(dataclasses.replace(f, measurement_method=method) for f in first.group)
    series = (dataclasses.replace(first, group=group), *rest)
    return dataclasses.replace(read, plan=dataclasses.replace(plan, series=series))


@pytest.mark.parametrize(
    ("change", "shows"),
    [
        pytest.param(lambda read: read, False, id="plain"),
        pytest.param(
            lambda read: dataclasses.replace(read, unit_request=cast(Any, SimpleNamespace())),
            True,
            id="converted",
        ),
        pytest.param(
            lambda read: dataclasses.replace(read, facet_filter={"unit": cast(Any, object())}),
            True,
            id="filtered",
        ),
        pytest.param(lambda read: _with_method(read, "Modelled"), True, id="modelled"),
        pytest.param(lambda read: _with_method(read, "Census"), False, id="reported"),
    ],
)
def test_a_part_of_many_series_keeps_a_preview_it_states_more_from(
    many: tuple[PreviewRead, Any], change: Callable[[PreviewRead], PreviewRead], shows: bool
) -> None:
    """`deflator_projected`, `observations_no_matching_source` and `modelled_values` come from
    the rows of the preview, whatever the number of series."""
    read, spec = many
    with leaving_unshown_out():
        assert shows_preview(change(read), spec) is shows
        assert unshown_reads.reads_preview_early(change(read)) is shows
    assert shows_preview(read, spec)


def test_a_place_the_un_refuses_departs_with_no_preview_read(
    doors: Doors, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reads that elect the plan name the refused place, so the warning and the
    `entity_unavailable` departure stand on a part whose preview is left out."""
    text = "health index"
    facet = {
        "facetId": "f0",
        "provenanceId": "undata/p/WHO",
        "earliestDate": str(min(COUNTRY_YEARS)),
        "latestDate": str(max(COUNTRY_YEARS)),
        "obsCount": len(COUNTRY_YEARS),
        "dates": [str(year) for year in COUNTRY_YEARS],
        "values": [float(year) for year in COUNTRY_YEARS],
    }
    doors.graph._obs |= {f"{UN_SERIES}|{place}": [facet] for place in (GHA, KEN)}
    doors.graph.recall(text, [UN_SERIES])
    read = FakeGraph.observation_facets_batch

    def refusing(graph: Any, stat_vars: Any, entities: Any, *args: Any, **kwargs: Any) -> Any:
        if UN_SERIES in stat_vars:
            note_un_blocked_places(entity for entity in entities if entity == TZA)
        return read(graph, stat_vars, entities, *args, **kwargs)

    monkeypatch.setattr(FakeGraph, "observation_facets_batch", refusing)
    with leaving_unshown_out():
        answer = doors.first_answer(UN_SERIES, "Ghana", "Kenya", "Tanzania")

    spec = the_spec(answer)
    assert spec.resolved.download is not None and spec.resolved.download.series == 2
    assert spec.resolved.observations is None
    assert _data_reads(doors) == 0
    assert "un_system_unavailable" in _warnings(answer)
    assert departure_asks(answer, "entity_unavailable") == ["Tanzania"]
