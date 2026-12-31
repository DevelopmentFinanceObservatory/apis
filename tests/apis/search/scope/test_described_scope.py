"""A dataset minted under a scope option other than its axis's first preference describes
with that option active, under its own id, through the engine's describe entry and route 4's
`base`.

The datasets are switches of `test_basis` and `test_provider` answers: aid from the United
States counted on net flows where the convention counts grant equivalents, and its health aid
to Kenya counted on bilateral flows alone where the named donor's total counts the inclusive
scope, and the reverse.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.search.models.response import DefinitePart, Resolution
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer import edits
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.scope_names import public_axis
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, offline_resolve
from tests.apis.v2.answer.test_route import _SKILLS, Definitions, Ledger, _services, call
from tests.apis.v2.options_support import FailingLLM, StoredDatasets
from tests.apis.v2.support import fake_graph_checks
from tests.data_tools.indexes.code_index.aid_identity import (
    IMPUTED_PROVENANCE,
    imputed_education_aid_identity,
)
from tests.fixtures import FakeGraph, make_resolver
from tests.version_2 import version_2

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _stored(spec: Spec) -> StoredDefinition:
    """`spec`'s definition as the registry stores it, at the identity version it was minted
    under: a version 2 definition in its public form."""
    document = spec.definition.identity.model_dump(mode="json", exclude_none=True)
    version_2 = document.get("identity_version") == 2
    recomputed = recompute_identity(edits.public_of(document) if version_2 else document)
    assert recomputed.spec_id == spec.spec_id
    return StoredDefinition(
        spec_id=recomputed.spec_id,
        schema_version=1,
        identity=json.loads(recomputed.identity_bytes) if version_2 else recomputed.identity,
        identity_bytes=recomputed.identity_bytes,
        identity_digest=recomputed.identity_digest,
        identity_version="2" if version_2 else "spec1",
    )


def _described(stored: StoredDefinition, graph: FakeGraph) -> DefinitePart:
    """The engine describe entry's part for `stored`, read as the registry gives it
    (`registry_projection`), with no model call."""
    read = runtime.registry_projection(dict(stored.identity), stored.identity_version)
    request = DescribeRequest(
        input=DescribeInput(
            entry=DescribeEntry(
                dataset_id=stored.spec_id, identity=BaseIdentity.model_validate(read)
            )
        )
    )
    response = offline_resolve(
        request,
        identity_version=2,
        graph=graph,
        llm=FailingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


@pytest.fixture(autouse=True)
def _version_2() -> Iterator[None]:
    with version_2():
        yield


def _route_4(stored: StoredDefinition, graph: FakeGraph) -> dict[str, Any]:
    """Route 4's one part for `{"base": stored.spec_id}`."""
    cell = SearchDepsCell()
    cell.set(
        search_deps(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FailingLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            documents=search_documents(),
            materialise_graph=member_walk_reader(graph),
            skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
        ),
        request_scope=nullcontext,
    )
    app = build_v2_app(
        [RouteGroup.SEARCH],
        datasets=StoredDatasets({stored.spec_id: stored}).runtime(graph=graph),
        search_deps=cell,
        edit_checks=fake_graph_checks(graph),
        search_answers=_services(Definitions(), Ledger()),
    )
    reply = asyncio.run(call(app, {"base": stored.spec_id}))
    assert reply.status == 200, reply.body
    (part,) = reply.json()["parts"]
    return part


def _assert_describes(spec: Spec, axis: str, option_id: str, graph: FakeGraph) -> None:
    """`spec`, stored, describes under its id with its members and `option_id` active on
    `axis`, through the describe entry and route 4."""
    stored = _stored(spec)

    part = _described(stored, graph)
    assert part.spec.spec_id == spec.spec_id
    assert [m.ref.ref for m in part.spec.resolved.members] == [
        m.ref.ref for m in spec.resolved.members
    ]
    scope = part.spec.resolved.scope_choices
    assert scope is not None
    assert scope.compiled.spec_id == spec.spec_id
    assert scope.entries == []
    (choice,) = (c for c in scope.choices if c.axis == axis)
    assert choice.active == option_id
    label = next(o.label for o in choice.options if o.option_id == option_id)

    answered = _route_4(stored, graph)
    assert answered["status"] == "definite"
    assert answered["dataset"]["id"] == spec.spec_id
    assert answered["members"]
    active = [
        a["label"]
        for a in answered.get("alternatives", [])
        if a["relation"] == "scope" and a["axis"] == public_axis(axis) and a.get("active")
    ]
    assert active == [label]


@pytest.mark.parametrize(
    ("cell", "option"),
    [
        pytest.param("donor-only-2019", "measure_basis:net", id="net-where-grant-equivalents"),
        pytest.param("donor-only-2016", "measure_basis:grant_equivalent", id="grant-equivalents"),
    ],
)
def test_a_dataset_switched_off_its_basis_convention_describes_with_its_basis(
    monkeypatch: pytest.MonkeyPatch, cell: str, option: str
):
    basis._cover(monkeypatch, basis._DAC1_MEMBERS)
    row = basis._CELLS[cell]
    first = basis._ask(row.variable, time=row.time, recipient=row.recipient)
    scope = first.resolved.scope_choices
    assert scope is not None
    (choice,) = (c for c in scope.choices if c.axis == "measure_basis")
    assert choice.active != option

    switched = basis._switch(scope.base.identity, option, choice.id)
    assert switched.spec_id != first.spec_id

    _assert_describes(
        switched, "measure_basis", option, basis._graph(row.variable, basis._ALL_MEMBERS)
    )


@pytest.mark.parametrize(
    ("message", "option"),
    [
        pytest.param(
            "total health aid from the United States to Kenya, 2015 to 2020",
            "provider:bilateral",
            id="bilateral-where-the-total-is-inclusive",
        ),
        pytest.param(
            "health aid from the United States to Kenya, 2015 to 2020",
            "provider:inclusive",
            id="inclusive-where-flows-are-bilateral",
        ),
    ],
)
def test_a_dataset_switched_off_its_provider_default_describes_with_its_provider_scope(
    monkeypatch: pytest.MonkeyPatch, message: str, option: str
):
    provider._cover(monkeypatch, provider._ALL_YEARS)
    first = provider._ask(message, time="2015-2020")
    choice = provider._provider(first)
    assert choice.active != option

    switched = provider._resubmit(
        provider._scope(first).base.identity, [provider._switch(option, choice)]
    )
    assert provider._provider(switched).active == option
    assert identity_spec_id(switched.definition.identity) == switched.spec_id

    _assert_describes(
        switched, "provider", option, basis._graph("health aid", provider._CRS_MEMBERS)
    )


UNBOUND = {"state": "unbound"}


def bound_to(ref: str) -> dict[str, str]:
    return {"state": "value", "ref": ref}


def with_slots(document: dict[str, Any], **bindings: dict[str, str]) -> dict[str, Any]:
    """`document` with each slot of `bindings` replaced, or added where it has none."""
    slots = {slot["property"]: slot["binding"] for slot in document["slots"]} | bindings
    return document | {
        "slots": [{"property": prop, "binding": slots[prop]} for prop in sorted(slots)]
    }


IMPUTED = imputed_education_aid_identity(source=IMPUTED_PROVENANCE)


def imputed_world(monkeypatch: pytest.MonkeyPatch) -> FakeGraph:
    """Every member of the imputed table for the United States and Kenya."""
    members = tuple(row.dcid for row in get_index().statvars if IMPUTED_PROVENANCE in row.datasets)
    flow = RoleNames(donor="financingProvider", recipient="financingRecipient")
    patch_coverage(
        monkeypatch,
        [(dcid, "imputed", basis._USA, basis._KEN, [2020]) for dcid in members],
        role_names=dict.fromkeys(members, flow),
        facet_metadata={"imputed": FacetMetadata(provenance_id=IMPUTED_PROVENANCE, unit="USD")},
    )
    return basis._graph("aid", members)


def stored_version_1(document: dict[str, Any]) -> StoredDefinition:
    minted = recompute_identity(document)
    return StoredDefinition(
        spec_id=minted.spec_id,
        schema_version=1,
        identity=minted.identity,
        identity_bytes=minted.identity_bytes,
        identity_digest=minted.identity_digest,
    )


@pytest.mark.parametrize("slot", ["dac2aAidType", "crsTypeOfFlow"])
def test_a_definition_with_a_slot_open_that_its_dataset_fixes_describes_under_its_id(
    monkeypatch: pytest.MonkeyPatch, slot: str
):
    """The answer states the one value every row of the imputed table holds."""
    stored = stored_version_1(with_slots(IMPUTED, **{slot: UNBOUND}))
    answered = _route_4(stored, imputed_world(monkeypatch))
    assert answered["status"] == "definite"
    assert answered["dataset"]["id"] == stored.spec_id
