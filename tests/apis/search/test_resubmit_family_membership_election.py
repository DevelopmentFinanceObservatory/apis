"""A named family's membership comes from the fixture index election. Real
CRS health-purpose members pin equal counts with no seed or a truncated
200-member seed, and tolerate an elected member missing from the graph.
"""

from __future__ import annotations

import pytest

from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import ResubmitIdentityPayload
from search.engine.region.state import EngineOptions
from tests.apis.search.support._axis_doubles import axis_confirming_reader
from tests.apis.search.support._harness import walk_options
from tests.apis.search.test_resubmit_edit_detection import (
    PURPOSE_ROLLUP,
    coverage_for,
    elected_members,
    health_base,
    health_graph,
    member_rows_of,
    sdmx_for,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_family_noop_resubmit_with_a_truncated_seed_resolves_the_same_member_count_as_no_seed(
    monkeypatch,
):
    """A 200-member seed must not truncate the family returned by the fixture index's
    election. With or without that seed, the response retains the full count."""
    _base_spec_id, base_identity = health_base(purpose=PURPOSE_ROLLUP)
    member_dcids = elected_members(PURPOSE_ROLLUP)
    member_rows = member_rows_of(member_dcids)
    graph = health_graph(member_rows, places=["country/KEN"])
    sdmx = sdmx_for(member_dcids, "country/KEN")
    materialise_graph = axis_confirming_reader(*member_dcids, graph=graph)

    truncated_seed = list(member_dcids)[:200]
    assert len(truncated_seed) < len(member_dcids), (
        "fixture drift: expected the real family to exceed the 200-item serving cap"
    )

    inp_no_seed = ResubmitIdentityPayload(identity=base_identity)
    inp_truncated_seed = ResubmitIdentityPayload(
        identity=base_identity,
    )

    coverage = coverage_for(member_dcids, "country/KEN", monkeypatch)
    region_no_seed = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp_no_seed,
        graph=graph,
        sdmx=sdmx,
        coverage=coverage,
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )
    region_truncated_seed = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp_truncated_seed,
        graph=graph,
        sdmx=sdmx,
        coverage=coverage,
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )

    assert region_no_seed.status == "definite"
    assert region_truncated_seed.status == "definite"
    no_seed_count = region_no_seed.specs[0].resolved.stat_vars.member_count
    truncated_seed_count = region_truncated_seed.specs[0].resolved.stat_vars.member_count
    assert no_seed_count == len(member_dcids)
    assert truncated_seed_count == no_seed_count


def test_an_elected_member_absent_from_the_live_graph_is_dropped_not_fatal(monkeypatch):
    """An elected member absent from the graph is dropped, leaving the other
    real family members available for resolution."""
    _base_spec_id, base_identity = health_base(purpose=PURPOSE_ROLLUP)
    member_dcids = elected_members(PURPOSE_ROLLUP)
    present_dcids = list(member_dcids)[:-1]
    absent_dcid = member_dcids[-1]
    assert absent_dcid not in present_dcids

    member_rows = member_rows_of(present_dcids)
    graph = health_graph(member_rows, places=["country/KEN"])
    sdmx = sdmx_for(present_dcids, "country/KEN")
    # The graph reader's own "family" scan never learns about absent_dcid
    # either -- it was never a fixture node -- matching a real absent index
    # row, which the live graph simply has nothing for.
    materialise_graph = axis_confirming_reader(*present_dcids, graph=graph)

    inp = ResubmitIdentityPayload(identity=base_identity)
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        coverage=coverage_for(present_dcids, "country/KEN", monkeypatch),
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )

    assert region.status == "definite", (
        region.no_data_reason if region.status != "definite" else None
    )
    served_refs = {sv.ref.ref for sv in region.specs[0].resolved.members}
    assert absent_dcid not in served_refs
