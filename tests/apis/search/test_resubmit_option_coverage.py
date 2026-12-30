"""A dataset resubmit counts its options on the response, and a no-data one yields only its
response and its health."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
    ResubmitIdentityPayload,
)
from search.engine.core import resolve_events
from search.engine.region.facet_probe import facet_probe
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.state import EngineOptions
from tests.apis.search.support._base_identity import (
    make_identity,
    subject_entity,
)
from tests.apis.search.support._builders import value_slot as _value_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    member_walk_reader,
    offline_resolve,
    walk_options,
    with_member_arcs,
)
from tests.fixtures import FakeGraph, FakeLLM, _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PROBE = facet_probe(["sv"], {"observationAbout": ["country/KEN"]}, years=None)

_FERTILITY_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "fertilityRate",
    "stat_type": "measuredValue",
}
_FERTILITY_SV = "FertilityRate_Person_Female"
_GENDER_SLOT = _value_slot("how", "gender", "gender", "Female", "Female")


def _identity_entry(payload: ResubmitIdentityPayload) -> DatasetResubmitInput:
    """Wrap one resubmit identity payload into the dataset_resubmit request that
    carries it -- the single-identity shape the door answers with one part."""
    return DatasetResubmitInput(
        entries=[
            ResubmitIdentityEntry(
                variable_text="a resubmitted identity",
                identity=payload.identity,
            )
        ]
    )


def _fertility_resubmit_payload() -> ResubmitIdentityPayload:
    """A standard-promote resubmit (FertilityRate_Person_Female|country/KEN)
    with a real confirmed StatVar, so slot_options gets populated with real
    coverage."""
    entities = [subject_entity("country/KEN")]
    return ResubmitIdentityPayload(
        identity=make_identity(_FERTILITY_SHAPE, [_GENDER_SLOT], entities=entities),
    )


def _no_data_resubmit_payload() -> ResubmitIdentityPayload:
    """A fertility identity declaring none of its members' constraints elects no member,
    a no_data short-circuit."""
    entities = [subject_entity("country/KEN")]
    return ResubmitIdentityPayload(
        identity=make_identity(_FERTILITY_SHAPE, [], entities=entities),
    )


def test_a_resubmit_counts_its_options_inline():
    """A resubmit asking for option coverage states it on its Spec."""
    payload = _fertility_resubmit_payload()
    materialise_graph, materialise_sdmx = materialise_double_from_obs(
        {
            f"{_FERTILITY_SV}|country/KEN": _load_json("graph_obs.json")[
                f"{_FERTILITY_SV}|country/KEN"
            ]
        }
    )
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=payload,
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            FakeGraph(),
            EngineOptions(
                include_option_coverage=True,
                materialise_graph=with_member_arcs(materialise_graph, FakeGraph()),
                materialise_sdmx=materialise_sdmx,
            ),
        ),
    )
    assert region.status == "definite"
    covered = [
        o
        for so in region.specs[0].resolved.slot_options
        for o in so.options
        if o.coverage is not None
    ]
    assert covered


# ---------------------------------------------------------------------------
# no_data short-circuit: response + done only
# ---------------------------------------------------------------------------


def test_no_data_resubmit_yields_no_data():
    req = ResolveRequest(
        input=_identity_entry(_no_data_resubmit_payload()),
        response_options=ResolveOptions(include_option_coverage=True),
    )
    r = offline_resolve(req)
    assert r.status == "no_data"


async def _collect_kinds(request: ResolveRequest) -> list[str]:
    return [
        ev.kind
        async for ev in resolve_events(
            request,
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
            materialise_graph=member_walk_reader(FakeGraph()),
        )
    ]


def test_no_data_resubmit_yields_response_and_done_only():
    """With option coverage enabled, a no_data run yields its response and its health alone."""
    kinds = asyncio.run(
        _collect_kinds(
            ResolveRequest(
                input=_identity_entry(_no_data_resubmit_payload()),
                response_options=ResolveOptions(include_option_coverage=True),
            ),
        )
    )
    assert kinds == ["response", "done"]
