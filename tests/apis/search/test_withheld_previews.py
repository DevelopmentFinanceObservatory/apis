"""Which previews show a source row that an operator named (`search.engine.withheld_previews`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    SeriesEntityRef,
    SeriesFacetRef,
    SeriesStatVarRef,
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import CRS, CRS_INCLUSIVE, DAC1
from search.engine import withheld_previews
from search.engine.withheld_previews import serves_one, shows_one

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
    ("provenance", "variables", "serves"),
    [
        (DAC1, ("SV",), True),
        (DAC1, ("OTHER",), False),
        (CRS_INCLUSIVE, ("OTHER",), True),
        (CRS_INCLUSIVE, (), False),
    ],
)
def test_a_composite_can_serve_a_variable_it_does_not_state(
    provenance: str, variables: tuple[str, ...], serves: bool
) -> None:
    """A composite states the variables of one of its tables."""
    facets = {"facets": {"provenance": {"ref": provenance}}}
    spec = SimpleNamespace(
        definition=SimpleNamespace(identity=SimpleNamespace(model_dump=lambda **_: facets)),
        resolved=SimpleNamespace(members=[SimpleNamespace(ref=SimpleNamespace(ref="dcid:SV"))]),
    )

    assert serves_one(cast(Spec, spec), variables) is serves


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
