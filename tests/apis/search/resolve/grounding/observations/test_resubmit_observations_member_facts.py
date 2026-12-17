"""Issue #881: a resubmit passes declared role facts to `_build_observations`.
The creditor/debtor fixture checks that both roles reach the builder.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import ResubmitIdentityPayload
from dfo_apis.search.resolve.grounding.observations import dispatch as preview_dispatch
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.resubmit.flow import resolve_spec_resubmit
from tests.apis.search.resolve.parts.test_resubmit_donor_role_e2e import (
    FLOW_ROLE_NAMES,
    FRA,
    KEN,
    SV_DCID,
    bilateral_arcs,
    coverage_rows_for,
    facet,
    fresh_discover,
    nodes,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_resubmit_promote_threads_member_facts_into_build_observations(monkeypatch):
    """Both roles bound (mirrors test_resubmit_donor_role_e2e.py's own case
    (b), no discovery): `include_observations=True` reaches
    `_phase_finalize`'s `_build_observations` call, patched here to capture
    its kwargs. `member_facts` must no longer be the omitted default -- it
    must carry an `ArcsMemberFacts`-backed entry for `_SV_DCID` whose
    `read_declared_roles()` reports the family's real two-role signature,
    built from `state.resolved_arcs` at zero extra graph reads."""
    resolve = {"France": FRA, "Kenya": KEN}
    observations = {
        SV_DCID: {
            (("debtor", KEN),): [facet()],
            (("creditor", FRA), ("debtor", KEN)): [facet()],
        }
    }
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        coverage_rows_for([KEN], [SV_DCID], origin_dcids=[FRA]),
        role_names={SV_DCID: FLOW_ROLE_NAMES},
    )
    fresh_sdmx = FakeSdmxClient(observations=observations, availability={})
    fresh = fresh_discover(
        sv_dcid=SV_DCID,
        sv_arcs=bilateral_arcs(),
        resolve=resolve,
        sdmx=fresh_sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert fresh.status == "definite", fresh

    resubmit_sdmx = FakeSdmxClient(observations=observations, availability={})
    graph = FakeGraph(
        nodes=nodes(
            resolve=resolve, label_dcids=["source/A"], sv_dcid=SV_DCID, sv_arcs=bilateral_arcs()
        ),
        detect={},
        resolve={},
        obs={},
    )
    fresh_spec = fresh.specs[0]
    identity_entities = dict(fresh_spec.definition.identity.entities)
    identity_entities["origin"] = [FRA]
    identity_entities["destination"] = [KEN]
    inp = ResubmitIdentityPayload(
        identity=fresh_spec.definition.identity.model_copy(update={"entities": identity_entities}),
    )

    captured_kwargs: list[dict] = []

    def _spy(*args, **kwargs):
        captured_kwargs.append(kwargs)
        return None, None

    with patch.object(preview_dispatch, "_build_observations", _spy):
        region = resolve_spec_resubmit(
            inp=inp,
            graph=graph,
            sdmx=resubmit_sdmx,
            coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
            options=walk_options(graph, EngineOptions(include_observations=True)),
        )

    assert region.status == "definite", region.no_data_reason
    assert len(captured_kwargs) == 1
    member_facts = captured_kwargs[0]["member_facts"]
    assert member_facts is not None
    assert member_facts[SV_DCID].read_declared_roles() == ("creditor", "debtor")
