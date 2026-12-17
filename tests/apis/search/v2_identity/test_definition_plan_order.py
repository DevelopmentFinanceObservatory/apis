"""A posted version 2 definition is validated before its definition plan is read, and the
options door computes every identity's options under its plan
(`resubmit_request.options_definition_plan`, `options.surface.compute_options`)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Reference, import_v1
from dfo_apis.search.models.doors.request import ResubmitIdentityPayload
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import Taxonomy, canonical_projection
from search.engine.options import surface
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import options_definition_plan
from tests.apis.search.support._base_identity import GDP_SHAPE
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
            inp=inp,
            graph=FakeGraph(),
            sdmx=None,
            coverage=None,  # type: ignore[arg-type]
        )
    assert caught.value.code == "exact_binding_unsupported"


def test_compute_options_reads_a_definition_under_its_plan(monkeypatch):
    """Every caller of the options response cache key computes a version 2 identity's options
    under its plan, a place-options prefetch included."""
    identity = BaseIdentity.model_validate(_stored())
    scoped: list[object] = []

    @contextmanager
    def spy(plan):
        scoped.append(plan)
        yield

    monkeypatch.setattr(surface, "plan_scoped_reads", spy)
    monkeypatch.setattr(surface, "_directional_options_set", lambda *_a, **_k: None)
    request = SimpleNamespace(identity=identity, for_=SimpleNamespace(role="origin"))
    surface.compute_options(
        request,  # type: ignore[arg-type]
        SimpleNamespace(facets=None),  # type: ignore[arg-type]
        graph=FakeGraph(),
        deadline=0.0,
        coverage=None,  # type: ignore[arg-type]
    )
    assert [plan.family.id for plan in scoped] == ["gdp"]


_EXACT_NAICS = {"property": "naics", "binding": {"state": "exact", "ref": "dcid:NAICS_11"}}
