"""A dataset_resubmit of a composite, and a fresh part whose read elected one, mint the Spec
as the composite (`spec_build.build_spec` with a `scope.composite.CompositeMint`), so each
states the composite's spec_id, warnings and counts with no restatement of the table answer
it read.

Each resubmit case answers a composite under the spec_id of its identity. A fresh answer
equals a resubmit of its definition.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.coverage import YearsWithData
from dfo_apis.search.models.spec.scope import Entry
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityWindowRange,
)
from dfo_data_tools.indexes.code_index.model.composites import table_identity
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine import app as search_app
from search.engine import core as search_core
from search.engine.entry import dataset_resubmit
from search.engine.events import ResponseEvent
from search.engine.region.composite_answer import CompositeRelaunch
from search.engine.region.result import RegionResult
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_events, offline_resolve, walk_arcs
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM
from tests.apis.search.test_composite_mint import headline_coverage, recorded_builds
from tests.apis.search.test_dac2a_destination_populations import (
    AT_TOTAL,
    AT_TOTAL_NET,
    HELD,
    IMPUTED_ONLY,
    SCENARIOS,
    VARIABLE,
    answer,
    base_identity,
    fake_sdmx,
    graph_with_parties,
    materialise,
    patched_coverage,
    resolve_fresh,
    resolve_resubmit,
    resubmit_request,
)
from tests.apis.search.test_promote_shape_sample import (
    HEADLINE,
    USA,
    SampleReader,
    composites,
    member_node,
)
from tests.apis.search.test_whole_total_bind_e2e import FRA
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DAC1 = "provenance/OECDDAC1"


def _part(response: object) -> DefinitePart:
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _stated(part: DefinitePart) -> dict[str, Any]:
    """The part's Spec, what its resolved part states beyond its dump, and its warnings."""
    return {
        "spec": part.spec.model_dump(mode="json"),
        "private": part.spec.resolved.__pydantic_private__,
        "warnings": [warning.model_dump(mode="json") for warning in part.warnings],
    }


def dac2a(
    monkeypatch: pytest.MonkeyPatch,
    identity: BaseIdentity,
    *,
    held: dict[tuple[str, str, str], int] = HELD,
) -> Callable[[], DefinitePart]:
    """Resubmits of `identity` over the DAC2a fixture's series `held`
    (`test_dac2a_destination_populations`)."""
    patched_coverage(monkeypatch, held)

    def resubmitted() -> DefinitePart:
        return _part(
            offline_resolve(
                resubmit_request(identity),
                graph=graph_with_parties(),
                llm=ScriptedLLM(VARIABLE),
                sdmx=fake_sdmx(held),
            )
        )

    return resubmitted


def _fresh_definition(monkeypatch: pytest.MonkeyPatch, scenario: str) -> BaseIdentity:
    """The definition a fresh answer to `scenario` states over the DAC2a fixture."""
    patched_coverage(monkeypatch, HELD)
    return _part(
        offline_resolve(
            SCENARIOS[scenario](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )
    ).spec.definition.identity


def _headline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    origin: str = USA,
    label: str = "United States",
    years: tuple[int, int] = (2015, 2020),
    scope_entries: list[Entry] | None = None,
) -> Callable[[], DefinitePart]:
    """The OECD headline from `origin` over `years`, net flows to 2017 and grant equivalents
    from 2018."""
    window = {"kind": "range", "start_year": years[0], "end_year": years[1]}
    document = {
        **composites()[HEADLINE],
        "entities": {"origin": [origin]},
        "requested_window": window,
    }
    service = headline_coverage(document, origin=origin)
    monkeypatch.setattr(search_app, "get_coverage_service", lambda: service)
    monkeypatch.setattr(search_core, "get_coverage_service", lambda: service)
    graph = FakeGraph(
        nodes={
            origin: {"label": label, "type": "Country"},
            **{row.dcid: member_node(row) for row in get_index().statvars},
        }
    )
    request = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(
                    variable_text="official development assistance",
                    identity=BaseIdentity.model_validate(document),
                    scope_entries=scope_entries,
                )
            ]
        )
    )
    return lambda: _part(
        offline_resolve(
            request,
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=SampleReader(serve=False, arcs=walk_arcs(graph)),
        )
    )


@pytest.mark.parametrize(
    "case",
    [
        *(
            pytest.param(lambda mp, name=name: dac2a(mp, _fresh_definition(mp, name)), id=name)
            for name in ("H1", "H2", "H6")
        ),
        pytest.param(
            lambda mp: dac2a(mp, base_identity(DAC2A_INCLUSIVE)), id="inclusive-open-destination"
        ),
        # The imputed line holds a recipient the bilateral table lacks, so the composite
        # counts two recipients where its table answer counts one.
        pytest.param(
            lambda mp: dac2a(mp, base_identity(DAC2A_INCLUSIVE), held=IMPUTED_ONLY),
            id="inclusive-imputed-only-recipient",
        ),
        pytest.param(_headline, id="oecd-headline"),
    ],
)
def test_a_composite_resubmit_answers_as_the_composite(
    case: Callable[[pytest.MonkeyPatch], Callable[[], DefinitePart]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answered = case(monkeypatch)()

    assert answered.spec.definition.identity.facets is not None
    assert answered.spec.spec_id == identity_spec_id(answered.spec.definition.identity)


def test_a_streamed_composite_resubmit_launches_none_of_its_table_s_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The table identity a composite reads offers slot options to stream. The composite
    launches none and reads its preview per component under its own spec_id."""
    patched_coverage(monkeypatch, HELD)
    composite = base_identity(DAC2A_INCLUSIVE)
    document = composite.model_dump(mode="json", exclude_none=True)
    table = BaseIdentity.model_validate(dict(table_identity(get_index(), document).identity))
    launched: list[RegionResult] = []
    launch = dataset_resubmit._launch_trailing_tasks

    def recording(region: RegionResult, **kwargs: bool) -> RegionResult:
        launched.append(region)
        return launch(region, **kwargs)

    monkeypatch.setattr(dataset_resubmit, "_launch_trailing_tasks", recording)
    for identity in (table, composite):
        materialise_graph, materialise_sdmx = materialise()
        request = resubmit_request(identity, observations=True)
        options = request.response_options.model_copy(update={"include_option_coverage": True})
        events = offline_events(
            request.model_copy(update={"response_options": options}),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            stream_slot_options=True,
        )

    read, minted = launched
    assert read.slot_options_relaunch is not None
    assert minted.slot_options_relaunch is None
    assert minted.place_options_relaunch is None
    assert isinstance(minted.observations_relaunch, CompositeRelaunch)
    assert [(e.kind, getattr(e, "spec_id", None)) for e in events if e.kind != "sentence"] == [
        ("response", None),
        ("observations", identity_spec_id(composite)),
        ("done", None),
    ]


@pytest.mark.parametrize(
    ("scenario", "held"),
    [
        *(pytest.param(scenario, HELD, id=scenario) for scenario in ("H1", "H2", "H5", "H6")),
        pytest.param("D2", AT_TOTAL, id="D2"),
        pytest.param("D2-ranking", AT_TOTAL_NET, id="D2-ranking"),
    ],
)
def test_a_fresh_answer_equals_a_resubmit_of_its_definition(
    scenario: str, held: dict[tuple[str, str, str], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh part reads its composite within its population and mints its Spec as the
    composite, so it states the scope, headline, coverage, entities and warnings a resubmit
    of its definition states."""
    patched_coverage(monkeypatch, held)
    fresh = resolve_fresh(scenario, held=held)

    again = resolve_resubmit(fresh.spec.definition.identity, held=held)

    assert again.spec.spec_id == fresh.spec.spec_id
    assert answer(again.spec, again) == answer(fresh.spec, fresh)


@pytest.mark.parametrize("door", ["question", "dataset"])
def test_a_composite_states_the_years_its_components_have_outside_its_window(
    door: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The snapshot has 2019 to 2021, also where the dataset posted back asks for 2020 alone."""
    patched_coverage(monkeypatch, HELD)
    answered = resolve_fresh("H2", held=HELD)
    if door == "dataset":
        one_year = IdentityWindowRange(kind="range", start_year=2020, end_year=2020)
        identity = answered.spec.definition.identity
        answered = resolve_resubmit(
            identity.model_copy(update={"requested_window": one_year}), held=HELD
        )
        assert answered.spec.definition.identity.requested_window == one_year

    years = answered.spec.resolved.years_with_data
    assert years == YearsWithData(start_year=2019, end_year=2021)


def test_a_streamed_fresh_composite_launches_none_of_its_table_s_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh part whose read elected the bilateral composite streams no slot or place
    option of the table it read, and reads its preview per component under the composite's
    spec_id."""
    patched_coverage(monkeypatch, HELD)
    materialise_graph, materialise_sdmx = materialise()
    request = SCENARIOS["H1"]().model_copy(
        update={
            "response_options": ResolveOptions(
                include_observations=True, include_option_coverage=True
            )
        }
    )

    events = offline_events(
        request,
        graph=graph_with_parties(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        stream_slot_options=True,
    )

    (response,) = [e for e in events if isinstance(e, ResponseEvent)]
    part = _part(response.response)
    assert (part.spec.definition.identity.facets or {}).get("provenance") is not None
    trailing = events[events.index(response) :]
    assert [(e.kind, getattr(e, "spec_id", None)) for e in trailing if e.kind != "sentence"] == [
        ("response", None),
        ("observations", part.spec.spec_id),
        ("done", None),
    ]


def test_the_oecd_headline_resubmitted_serves_net_flows_then_grant_equivalents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OECD headline over France from 2015 to 2020, posted at the resubmit door, is
    minted as the composite. Its net flows component serves 2015 to 2017 and its grant
    equivalent component 2018 to 2020, both from DAC1, and the Spec states both tables'
    series in the years each serves."""
    minted = recorded_builds(monkeypatch)

    part = _headline(monkeypatch, origin=FRA, label="France")()

    (built,) = [each for each in minted if each.kwargs.get("composite") is not None]
    mint = built.kwargs["composite"]
    assert [
        (
            component.role,
            [tuple(period) for period in component.periods],
            component.provenance,
        )
        for component in mint.components()
    ] == [
        ("headline_net", [(2015, 2017)], _DAC1),
        ("headline_ge", [(2018, 2020)], _DAC1),
    ]
    resolved = part.spec.resolved
    assert part.spec.spec_id == mint.spec_id == identity_spec_id(mint.identity)
    assert part.spec.definition.identity.entities == {"origin": [FRA]}
    assert (resolved.stat_vars.member_count, resolved.stat_vars.served_count) == (2, 2)
    assert resolved.download is not None and resolved.download.series == 2
    assert resolved.coverage is not None and resolved.coverage.observation_count == 6
    assert resolved.headline is not None
    assert [year.year for year in resolved.headline.recent_years] == [2020, 2019, 2018]


@pytest.mark.parametrize(
    ("years", "active", "component"),
    [
        pytest.param(
            (2021, 2024), "grant_equivalent", ("headline_ge", [(2021, 2024)]), id="from-2018"
        ),
        pytest.param((2012, 2016), "net", ("headline_net", [(2012, 2016)]), id="before-2018"),
    ],
)
def test_the_oecd_headline_of_years_on_one_side_of_2018_is_resubmitted(
    monkeypatch: pytest.MonkeyPatch, years: tuple[int, int], active: str, component: tuple
) -> None:
    """The headline of years on one side of 2018 answers as the composite, served by the one
    component that covers them, and its choice holds that component's basis. Its years with data are
    those of both components, and so are the variables it serves."""
    whole = _headline(monkeypatch)().spec.resolved.served_variables
    part = _headline(monkeypatch, years=years, scope_entries=[])()
    assert whole is not None
    assert len(whole) == 2
    assert part.spec.resolved.served_variables == whole

    scope = part.spec.resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    assert choice.active == f"measure_basis:{active}"
    assert part.spec.spec_id == scope.base.spec_id == scope.compiled.spec_id
    assert [
        (c.role, [tuple(p) for p in c.periods]) for c in scope.compiled.components if c.periods
    ] == [component]
    assert part.spec.resolved.coverage is not None
    assert part.spec.resolved.coverage.observation_count == years[1] - years[0] + 1
