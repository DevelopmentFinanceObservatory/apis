"""A posted version 2 definition is validated before its definition plan is read, and the
options door keys and computes every identity's options under that one plan
(`resubmit_request.options_definition_plan`, `options.surface.compute_options`,
`DefinitionPlan.read_key`)."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Reference, import_v1
from dfo_apis.search.models.options import OptionsRequest
from dfo_apis.search.models.request import ResubmitIdentityPayload
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_apis.stores.specs.v2 import Taxonomy, canonical_projection
from dfo_data_tools.indexes.binding.read_identity import ReadIdentity
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine import role_options as app
from search.engine.options import surface
from search.engine.options.options_response_cache import (
    ComputedOptions,
    OptionsResponseCache,
)
from search.engine.options.population import OptionsPopulation
from search.engine.options.resolve import ResolvedOptionsTarget
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import options_definition_plan
from tests.apis.search.support._base_identity import GDP_SHAPE
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures("_gdp_family")


@pytest.fixture
def _gdp_family() -> Iterator[None]:
    """The packaged rules with one family over the fixture's nominal GDP five-tuple."""
    taxonomy = Taxonomy.model_validate(
        {
            "families": [
                {
                    "id": "gdp",
                    "five_tuple": "EconomicActivity|amount|measuredValue|Nominal|",
                    "datasets": [],
                    "properties": ["activitySource", "naics"],
                }
            ]
        }
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        yield


def _stored() -> dict[str, Any]:
    """India's nominal GDP imported to version 2 under the test family."""
    document = identity.build_projection(
        {
            "identity_version": identity.IDENTITY_VERSION,
            "shape": GDP_SHAPE,
            "slots": [{"property": "activitySource", "binding": {"state": "unbound"}}],
            "entities": {"observationAbout": ["country/IND"]},
            "requested_window": {"kind": "all"},
        }
    )
    rules = runtime.runtime_rules()
    ref = Reference(key="gdp", spec_id=identity.spec_id_from_value(document), definition=document)
    return canonical_projection(import_v1(ref, rules.baseline, rules), rules=rules)


def test_the_options_door_reads_a_definition_s_family_once_the_definition_validates():
    """The identity core refuses an unknown family at the options door's own field, and an
    `exact` binding beside it first, before the plan reads the family."""
    stored = _stored()
    unknown = BaseIdentity.model_validate({**stored, "family": "nope"})
    with pytest.raises(EngineInputError) as caught:
        options_definition_plan(unknown)
    assert (caught.value.code, caught.value.pointer) == ("request_invalid", "/identity")
    exact = BaseIdentity.model_validate({**stored, "family": "nope", "slots": [_EXACT_NAICS]})
    with pytest.raises(EngineInputError) as caught:
        options_definition_plan(exact)
    assert caught.value.code == "exact_binding_unsupported"


def test_a_resubmit_validates_a_definition_before_it_reads_its_family():
    stored = _stored()
    posted = BaseIdentity.model_validate({**stored, "family": "nope", "slots": [_EXACT_NAICS]})
    inp = ResubmitIdentityPayload(identity=posted)
    with pytest.raises(EngineInputError) as caught:
        resolve_spec_resubmit(
            identity_version=2,
            inp=inp,
            graph=FakeGraph(),
            sdmx=None,
            coverage=None,  # type: ignore[arg-type]
        )
    assert caught.value.code == "exact_binding_unsupported"


def test_compute_options_reads_under_the_plan_its_caller_passes(monkeypatch):
    """`compute_options` reads under the plan its caller passes, the one the options
    response cache key holds, and computes none of its own."""
    identity = BaseIdentity.model_validate(_stored())
    plan = options_definition_plan(identity)
    scoped: list[object] = []

    @contextmanager
    def spy(plan):
        scoped.append(plan)
        yield

    monkeypatch.setattr(surface, "plan_scoped_reads", spy)
    monkeypatch.setattr(surface, "options_definition_plan", _unexpected)
    monkeypatch.setattr(surface, "_directional_options_set", lambda *_a, **_k: None)
    request = SimpleNamespace(identity=identity, for_=SimpleNamespace(role="origin"))
    surface.compute_options(
        request,  # type: ignore[arg-type]
        SimpleNamespace(facets=None),  # type: ignore[arg-type]
        graph=FakeGraph(),
        deadline=0.0,
        coverage=None,  # type: ignore[arg-type]
        plan=plan,
    )
    assert scoped == [plan]


def _unexpected(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("compute_options reads the plan its caller passes")


_READ = ReadIdentity(source="fake", generation="gen-a", catalogue="build-a", walk_current=True)


def test_definitions_differing_only_in_party_totals_key_and_compute_apart(monkeypatch):
    """The options door keys and computes a definition that leaves party totals out apart
    from one that keeps them: the second request computes its own options, cut as its plan
    states, and does not reuse the first's from the response cache."""
    kept, left_out = (
        BaseIdentity.model_validate({**_stored(), "party_totals": policy})
        for policy in ("kept", "left_out")
    )
    snapshot = empty_coverage_snapshot(stamp="stamp-a")
    keys: list[str] = []
    cache = OptionsResponseCache()
    stored = cache.get_or_compute

    async def recorded(key, compute, *, deadline):
        keys.append(key)
        return await stored(key, compute, deadline=deadline)

    def compute(req, target, **kwargs):
        # The plan the door passes, else the identity's own, so the test reads the cache's
        # keying alone.
        plan = kwargs.get("plan") or options_definition_plan(req.identity)
        cut = "left_out" if plan.party_totals_left_out else "kept"
        return ComputedOptions(options=cut, warnings=())  # type: ignore[arg-type]

    monkeypatch.setattr(cache, "get_or_compute", recorded)
    monkeypatch.setattr(app, "resolve_options_target", lambda body, **_k: _target(body))
    monkeypatch.setattr(app, "compute_options", compute)
    monkeypatch.setattr(
        app, "get_coverage_service", lambda: SimpleNamespace(snapshot=lambda: snapshot)
    )
    monkeypatch.setattr(app, "current_catalogue", FakeCatalogue)
    monkeypatch.setattr(app, "reader_identity", lambda _graph: _READ)
    deps = SimpleNamespace(
        graph=FakeGraph(),
        materialise_graph=object(),
        materialise_sdmx=None,
        population_memo=None,
        generation=FakeGeneration(token="g1"),
        options_response_cache=cache,
    )

    async def options(identity: BaseIdentity) -> object:
        request = OptionsRequest.model_validate(
            {"identity": identity, "for": {"role": "observationAbout", "scope": "peers"}}
        )
        computed = await app.role_options(request, deps)  # type: ignore[arg-type]
        return computed.options

    assert [asyncio.run(options(kept)), asyncio.run(options(left_out))] == ["kept", "left_out"]
    assert len(set(keys)) == 2


def _target(body: OptionsRequest) -> ResolvedOptionsTarget:
    return ResolvedOptionsTarget(
        identity=body.identity,
        population=OptionsPopulation(
            stat_var_dcids=("dcid:GDP",), declared_roles=("observationAbout",), source="graph"
        ),
        anchors=(),
        facets=None,
        requested_window=None,
        role_names_by_axis={},
    )


def test_a_plan_s_read_key_digests_every_field_or_names_why_not():
    """Each field of `DefinitionPlan` moves `read_key` or sits on `_UNREAD` with a reason, so
    a field added to the plan cannot change a read without changing the keys built on it."""
    plan = definition_plan(_stored())
    varied = {
        "query": MemberQuery({**plan.query.document, "extra": 1}),
        "family": None,
        "composite_datasets": frozenset({"provenance/Other"}),
        "party_totals_left_out": not plan.party_totals_left_out,
    }
    for field in dataclasses.fields(DefinitionPlan):
        if field.name in _UNREAD:
            continue
        assert field.name in varied, f"{field.name} neither enters read_key nor names a reason"
        other = dataclasses.replace(plan, **{field.name: varied[field.name]})
        assert other.read_key != plan.read_key, field.name


_UNREAD: dict[str, str] = {}
"""The `DefinitionPlan` fields `read_key` leaves out, each with why a read does not depend on
it. Every field changes what a read returns today."""


_EXACT_NAICS = {"property": "naics", "binding": {"state": "exact", "ref": "dcid:NAICS_11"}}
