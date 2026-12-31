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
from dfo_apis.search.models.response import DefinitePart
from dfo_apis.search.models.spec.spec import Slot
from dfo_apis.search.runtime.answer_profile import current
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer import described
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_apis.v2.options import _role_listing
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import search_documents
from search.engine.deps import SearchDeps, search_deps
from search.engine.region import option_coverage, phase_answer, promote_finalize
from tests.apis.search.support._base_identity import make_base, subject_entity
from tests.apis.search.support._builders import unbound_slot, value_slot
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


def _graph_walked_dataset(
    monkeypatch: pytest.MonkeyPatch, *slots: Slot
) -> tuple[StoredDefinition, SearchDeps, _Reader]:
    """A dataset of Kenya whose family the code index does not list, its `gender` bound to
    `Female` beside `slots`, with the search dependencies that serve it and the reader its walks go through."""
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
        [value_slot("how", "gender", "gender", "Female"), *slots],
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
    reader = _Reader(family_arcs=arcs, inner=inner, graph=graph)
    deps = search_deps(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FailingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        documents=search_documents(),
        generation=FakeGeneration(token="g1"),
        materialise_graph=cast(Any, reader),
        materialise_sdmx=materialise_sdmx,
        skills_index=cast(Any, SimpleNamespace(index=_SKILLS)),
    )

    return stored, deps, reader


def test_a_v2_describe_counts_the_other_values_of_a_bound_slot(monkeypatch: pytest.MonkeyPatch):
    stored, deps, _ = _graph_walked_dataset(monkeypatch)

    assert not current().counts_bound_options
    with admitting(2):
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


@pytest.mark.parametrize(
    ("role", "asked"),
    [("gender", True), ("currency", False), ("unit", False), ("source", False), ("method", False)],
)
def test_a_role_asks_the_graph_for_a_slots_other_values_only_where_it_lists_them(
    monkeypatch: pytest.MonkeyPatch, role: str, asked: bool
):
    """The dataset leaves `age` open, which its members do not declare, so a menu of it lists
    what a sample of the family has. The reader records each read of the family's values as it
    is asked for."""
    stored, deps, reader = _graph_walked_dataset(monkeypatch, unbound_slot("how", "age", "age"))
    probed: list[str] = []
    probe = option_coverage._maybe_enrich_slot_options

    def recorded(*args: Any, **kwargs: Any) -> Any:
        probed.append(role)
        return probe(*args, **kwargs)

    for module in (phase_answer, promote_finalize):
        monkeypatch.setattr(module, "_maybe_enrich_slot_options", recorded)
    monkeypatch.setattr(described, "_stored_definition", lambda _store, _id, *, deadline: stored)

    with admitting(2):
        listing = asyncio.run(
            _role_listing(
                stored.spec_id,
                role,
                currency=None,
                inside=False,
                deps=deps,
                store=cast(Any, None),
                parts=described.DescribedParts(),
            )
        )

    # The sample of `age`, and the other values of `gender`.
    assert len(reader.samples) == (2 if asked else 0)
    assert bool(probed) is asked
    if asked:
        assert {o.value.ref.ref for o in listing.options} == {"Female", "Male"}
