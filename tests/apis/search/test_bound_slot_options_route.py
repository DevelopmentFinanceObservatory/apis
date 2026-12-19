"""The v2 describe (`dfo_apis.v2.answer.describe.describe_resolution`), which routes 4 and 7
run, counts a bound slot's other values through the engine's own dispatch: the counting flag
it binds reaches the region code on whatever thread the engine reads it on."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import search_documents
from search.engine.deps import search_deps
from search.engine.region.bound_options import counts_bound_options
from tests.apis.search.support._base_identity import make_base, subject_entity
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs
from tests.apis.search.test_bound_slot_options import _KEN, _WOMEN_AND_MEN, _nodes, _Reader
from tests.apis.v2.answer.test_route import _SKILLS
from tests.apis.v2.options_support import FailingLLM
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_a_v2_describe_counts_the_other_values_of_a_bound_slot(monkeypatch: pytest.MonkeyPatch):
    arcs = {
        name: {
            "typeOf": _nodes("StatisticalVariable"),
            "name": {"nodes": [{"value": name}]},
            "populationType": _nodes("TestPopulation"),
            "measuredProperty": _nodes("testAmount"),
            "statType": _nodes("measuredValue"),
            "measurementQualifier": _nodes("Nominal"),
            "constraintProperties": _nodes(*var.constraints),
            **{prop: _nodes(value) for prop, value in var.constraints.items()},
        }
        for name, var in _WOMEN_AND_MEN.items()
    }
    obs = {
        f"{name}|{_KEN}": [
            {
                "facetId": "f",
                "obsCount": var.years,
                "dates": [str(2000 + year) for year in range(var.years)],
                "values": [1.0] * var.years,
            }
        ]
        for name, var in _WOMEN_AND_MEN.items()
    }
    codes = {value for var in _WOMEN_AND_MEN.values() for value in var.constraints.values()}
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            **{code: {"label": code, "type": "Thing"} for code in codes},
            **{
                name: {"label": name, "type": "StatisticalVariable", "arcs": found}
                for name, found in arcs.items()
            },
        },
        obs=obs,
    )
    inner, materialise_sdmx = materialise_double_from_obs(obs)
    patch_coverage(monkeypatch, [], role_names={})
    spec_id, identity = make_base(
        identity_shape_for(
            pop_type_dcid="TestPopulation",
            meas_prop_dcid="testAmount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
        ),
        [value_slot("how", "gender", "gender", "Female")],
        entities=[subject_entity(_KEN)],
    )
    document = identity.model_dump(mode="json")
    stored = StoredDefinition(
        spec_id=spec_id,
        schema_version=1,
        identity=document,
        identity_bytes=json.dumps(document, sort_keys=True).encode(),
        identity_digest="sha256:test",
        identity_version="spec1",
    )
    deps = search_deps(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FailingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        documents=search_documents(),
        generation=FakeGeneration(token="g1"),
        materialise_graph=cast(Any, _Reader(family_arcs=arcs, inner=inner, graph=graph)),
        materialise_sdmx=materialise_sdmx,
        skills_index=cast(Any, SimpleNamespace(index=_SKILLS)),
    )

    assert not counts_bound_options()
    resolution = asyncio.run(describe_resolution(stored, context=deps, option_coverage=True))

    (part,) = resolution.parts
    assert isinstance(part, DefinitePart), part
    menus = {
        so.key.property.ref: {
            str(o.value.ref and o.value.ref.ref): o.served_rows for o in so.options
        }
        for so in part.spec.resolved.slot_options
        if so.key.property is not None
    }
    assert menus == {"gender": {"Female": 5, "Male": 3}}
