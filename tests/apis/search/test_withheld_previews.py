"""Which answers can have a source row that an operator named, and which previews show one
(`search.engine.withheld_previews`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.search.models.request import ResolveOptions
from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    SeriesEntityRef,
    SeriesFacetRef,
    SeriesStatVarRef,
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityShapePin,
    IdentityShapeSchema,
)
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import CRS, CRS_INCLUSIVE, DAC1
from search.engine import withheld_previews
from search.engine.withheld_previews import can_have_one, shows_one
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search.support import _place_set_world as world
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._place_set_world import Doors, the_spec

_KENYA, _FRANCE = "country/KEN", "country/FRA"


def _preview(provenance: str = "dataset") -> SpecObservations:
    """France to Kenya in 2020 and 2021, read from `provenance`, by default a declared dataset. 2022 has no
    value."""
    series = ObservationSeries(
        stat_var=SeriesStatVarRef(ref="dcid:SV"),
        entities=[
            SeriesEntityRef(role="origin", ref=_FRANCE),
            SeriesEntityRef(role="destination", ref=f"dcid:{_KENYA}"),
        ],
        points=[
            ObservationPoint(date="2020", value=1.0),
            ObservationPoint(date="2021", value=0.0),
            ObservationPoint(date="2022", value=None),
        ],
        total_obs=3,
        facet={"provenance": SeriesFacetRef(ref=provenance)},
    )
    return SpecObservations(series=[series], total_obs=3, truncated=False)


@pytest.mark.parametrize(
    ("named", "shown"),
    [
        ({}, True),
        ({"stat_var": "OTHER"}, False),
        ({"nodes": (_KENYA,)}, True),
        ({"nodes": (_KENYA, "country/DEU")}, False),
        ({"first_period": "2021", "last_period": "2021"}, True),
        ({"first_period": "2021-03", "last_period": "2021-03"}, True),
        ({"first_period": "2022"}, False),
        ({"source": "dataset"}, True),
        ({"source": "table"}, True),
        ({"source": "elsewhere"}, False),
    ],
    ids=str,
)
def test_a_preview_shows_a_row_by_variable_places_period_and_source(
    monkeypatch: pytest.MonkeyPatch, named: dict, shown: bool
) -> None:
    index = SimpleNamespace(dataset_of=lambda ref: "dataset" if ref == "table" else ref)
    monkeypatch.setattr(withheld_previews, "get_index", lambda: index)
    nodes = frozenset(named.get("nodes", ()))
    row = WithheldRows(**{"version_id": "cv_a", "stat_var": "SV", **named, "nodes": nodes})

    assert shows_one(_preview(), [row]) is shown


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        (CRS_INCLUSIVE, True),
        *((each.dataset, True) for each in DECLARED_COMPOSITES[CRS_INCLUSIVE].components),
        ("a table of the CRS", True),
        (DAC1, False),
    ],
)
def test_the_preview_of_a_composite_shows_the_rows_of_its_component_tables(
    monkeypatch: pytest.MonkeyPatch, source: str, shown: bool
) -> None:
    index = SimpleNamespace(dataset_of=lambda ref: CRS if ref == "a table of the CRS" else ref)
    monkeypatch.setattr(withheld_previews, "get_index", lambda: index)
    row = WithheldRows(version_id="cv_a", stat_var="SV", source=source)

    assert shows_one(_preview(CRS_INCLUSIVE), [row]) is shown


_AFDB, _UGANDA, _GERMANY = "AfricanDevelopmentBank", "country/UGA", "country/DEU"
_FLOW = ("financingProvider", "financingRecipient")
_LISTED: Mapping[str, tuple[str, ...]] = {"SV": (), "FLOW": _FLOW}


_AID = IdentityShapeSchema(population_type="FinancialFlow", measured_property="amount")


def _identity(
    entities: Mapping[str, list[str]], shape: object = _AID, source: object = None
) -> BaseIdentity:
    facets = None if source is None else {"provenance": source}
    return cast(BaseIdentity, SimpleNamespace(entities=entities, shape=shape, facets=facets))


def _listing(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = {
        dcid: SimpleNamespace(
            observation_properties=roles,
            population_type="FinancialFlow",
            measured_property="attributedAmount" if dcid == "ATTRIBUTED" else "amount",
        )
        for dcid, roles in {**_LISTED, "ATTRIBUTED": _LISTED["FLOW"]}.items()
    }
    index = SimpleNamespace(statvar_by_dcid=listed.get)
    monkeypatch.setattr(withheld_previews, "get_index", lambda: index)


@pytest.mark.parametrize(
    ("variable", "nodes", "entities", "can"),
    [
        pytest.param("SV", {_KENYA}, {"observationAbout": [_FRANCE]}, False, id="another-place"),
        pytest.param("SV", {_KENYA}, {"observationAbout": [f"dcid:{_KENYA}"]}, True, id="place"),
        pytest.param("SV", {_KENYA}, {"observationAbout": [_FRANCE, _KENYA]}, True, id="a-group"),
        pytest.param("SV", {_KENYA}, {}, True, id="everywhere"),
        pytest.param("SV", (), {"observationAbout": [_FRANCE]}, True, id="a-row-of-every-place"),
        pytest.param(
            "FLOW", {_AFDB, _KENYA}, {"destination": [_UGANDA]}, False, id="any-provider-to-another"
        ),
        pytest.param(
            "FLOW",
            {_AFDB, _KENYA},
            {"origin": [_GERMANY], "destination": [_KENYA]},
            False,
            id="another-provider",
        ),
        pytest.param(
            "FLOW", {_AFDB, _KENYA}, {"destination": [_KENYA]}, True, id="any-provider-to-it"
        ),
        pytest.param("FLOW", {_AFDB, _KENYA}, {}, True, id="both-roles-open"),
        pytest.param(
            "FLOW", {_KENYA}, {"financingProvider": [_KENYA]}, True, id="the-role-by-its-name"
        ),
        pytest.param(
            "FLOW",
            {_AFDB, _KENYA},
            {"origin": [_AFDB, _KENYA], "destination": [_UGANDA]},
            False,
            id="both-nodes-in-one-role",
        ),
        pytest.param(
            "FLOW", {_KENYA}, {"observationAbout": [_FRANCE]}, True, id="a-role-it-does-not-declare"
        ),
        pytest.param(
            "UNLISTED", {_KENYA}, {"observationAbout": [_FRANCE]}, False, id="unlisted-elsewhere"
        ),
        pytest.param(
            "UNLISTED",
            {_KENYA},
            {"origin": [_FRANCE], "destination": [_UGANDA]},
            True,
            id="unlisted-with-unknown-roles",
        ),
        pytest.param(
            "SV", {_AFDB, _KENYA}, {"observationAbout": [_FRANCE]}, True, id="more-nodes-than-roles"
        ),
    ],
)
def test_an_answer_can_have_a_row_that_its_definition_leaves_room_for(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    nodes: set[str],
    entities: Mapping[str, list[str]],
    can: bool,
) -> None:
    """A row over places the answer cannot serve leaves it alone, and so does one of a variable
    that it does not serve. An answer of the row's measure that does not state its variables is
    judged by places."""
    _listing(monkeypatch)
    row = WithheldRows("cv_a", variable, nodes=frozenset(nodes), first_period="1990")

    assert can_have_one(_identity(entities), {f"dcid:{variable}"}, [row]) is can
    assert can_have_one(_identity(entities), None, [row]) is can
    assert not can_have_one(_identity(entities), {"OTHER"}, [row])


_LIFE = IdentityShapeSchema(population_type="Person", measured_property="lifeExpectancy")
_EQUIVALENT = IdentityShapeSchema(
    population_type="FinancialFlow", measured_property="grantEquivalent"
)
_OWED = IdentityShapeSchema(population_type="FinancialObligation", measured_property="amount")
_HEADLINE = "provenance/ONEOECDHeadlineODA"
_UNSTATED = IdentityShapeSchema(stat_type="measuredValue")


@pytest.mark.parametrize(
    ("variable", "shape", "source", "can"),
    [
        pytest.param("FLOW", _AID, None, True, id="its-measure"),
        pytest.param("FLOW", _LIFE, None, False, id="another-measure"),
        pytest.param("ATTRIBUTED", _AID, IdentityBindingValue(ref=CRS), False, id="one-table"),
        pytest.param(
            "ATTRIBUTED", _AID, IdentityBindingValue(ref=CRS_INCLUSIVE), True, id="a-component"
        ),
        pytest.param("FLOW", _AID, IdentityBindingValue(ref=CRS_INCLUSIVE), True, id="composite"),
        pytest.param(
            "FLOW", _EQUIVALENT, IdentityBindingValue(ref=CRS_INCLUSIVE), False, id="no-component"
        ),
        pytest.param(
            "FLOW", _LIFE, IdentityBindingValue(ref=CRS_INCLUSIVE), False, id="composite-elsewhere"
        ),
        pytest.param(
            "FLOW", _OWED, IdentityBindingValue(ref=_HEADLINE), True, id="another-population"
        ),
        pytest.param("FLOW", _OWED, IdentityBindingValue(ref=DAC1), False, id="its-population"),
        pytest.param(
            "ATTRIBUTED",
            _AID,
            IdentityBindingSet(refs=[CRS_INCLUSIVE, DAC1]),
            True,
            id="a-set-of-them",
        ),
        pytest.param("FLOW", _UNSTATED, None, True, id="no-measure-stated"),
        pytest.param("UNLISTED", _LIFE, None, True, id="unlisted"),
        pytest.param("FLOW", IdentityShapePin(id="dcid:FLOW"), None, True, id="pinned"),
        pytest.param("FLOW", IdentityShapePin(id="OTHER"), None, False, id="another-pinned"),
    ],
)
def test_a_measure_rules_out_a_row_where_the_variables_are_not_known(
    monkeypatch: pytest.MonkeyPatch, variable: str, shape: object, source: object, can: bool
) -> None:
    _listing(monkeypatch)
    identity = _identity({"observationAbout": [_FRANCE]}, shape, source)
    row = WithheldRows("cv_a", variable, nodes=frozenset({_AFDB, _KENYA}))

    assert can_have_one(identity, None, [row]) is can


def _of_france_to_every_recipient(monkeypatch: pytest.MonkeyPatch) -> Spec:
    """A composite, whose component binds the recipients that the definition leaves open."""
    dac2a.patched_coverage(monkeypatch, dac2a.HELD)
    graph, sdmx = dac2a.materialise()
    asked = ResolveOptions(include_observations=True)
    response = offline_resolve(
        dac2a.SCENARIOS["H1"]().model_copy(update={"response_options": asked}),
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(),
        materialise_graph=graph,
        materialise_sdmx=sdmx,
    )
    return the_spec(response)


def _aid(*parties: tuple[str, str]) -> Callable[[pytest.MonkeyPatch], Spec]:
    entities = [world.ParsedEntity(text=text, role_text=role) for role, text in parties]
    return lambda monkeypatch: the_spec(Doors(monkeypatch).first_answer(world.AID, *entities))


@pytest.mark.parametrize(
    "answered",
    [
        pytest.param(
            lambda patch: the_spec(Doors(patch).first_answer(world.WDI, "Kenya", "Ghana")),
            id="places",
        ),
        pytest.param(
            lambda patch: the_spec(Doors(patch).first_answer(world.WDI, "Africa")), id="a-group"
        ),
        pytest.param(_aid(("from", "France"), ("to", "Kenya")), id="a-flow"),
        pytest.param(_aid(("from", "France"), ("to", "Africa")), id="a-flow-to-a-group"),
        pytest.param(_aid(("to", "Kenya")), id="an-open-provider"),
        pytest.param(_of_france_to_every_recipient, id="a-composite"),
    ],
)
def test_every_row_an_answer_reads_is_one_its_definition_leaves_room_for(
    monkeypatch: pytest.MonkeyPatch, answered: Callable[[pytest.MonkeyPatch], Spec]
) -> None:
    """The rule reads no data, so it holds only while no read serves a place that the definition
    does not bind, or a variable that the Spec does not state."""
    spec = answered(monkeypatch)
    assert spec.resolved.observations is not None
    read = [series for series in spec.resolved.observations.series if series.points]
    assert read
    for series in read:
        # The roles the read rows have, for a variable of this world that no code index lists.
        listed = SimpleNamespace(observation_properties=tuple(e.role for e in series.entities))
        index = SimpleNamespace(statvar_by_dcid=lambda _, listed=listed: listed)
        monkeypatch.setattr(withheld_previews, "get_index", lambda index=index: index)
        nodes = frozenset(entity.ref for entity in series.entities)
        variable = series.stat_var.ref

        identity, served = spec.definition.identity, spec.resolved.served_variables
        assert can_have_one(identity, served, [WithheldRows("cv_a", variable, nodes=nodes)]), nodes
        elsewhere = frozenset(f"{node}/elsewhere" for node in nodes)
        row = WithheldRows("cv_a", variable, nodes=elsewhere)
        assert not can_have_one(identity, served, [row])
