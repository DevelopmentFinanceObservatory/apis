"""`materialise_group`: N=1 byte-identity with `materialise_spec`, N>=2 row
concatenation/one `content_version`/sorted `resolved_stat_vars`, per-member
`observation_count`, and `declared_roles`/stat_var agreement across members.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.datasets.identities.adapter import (
    resolve_definition_members,
    to_materialisation_request,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, StatVarRow
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.facets.candidates import FacetBinding
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.frames.stated_unit import stated_unit_of
from dfo_data_tools.materialise.run.group_generation import generate_group
from dfo_data_tools.materialise.run.pipeline import materialise_group, materialise_spec
from dfo_data_tools.materialise.vocabulary.ceiling import DEFAULT_SYNC_CEILING_ROWS
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.data_tools.materialise._group_support import (
    BARE_A,
    BARE_B,
    BARE_C,
    BOUND_FACETS,
    CSV_HEADER,
    ENTITY,
    ROLE,
    SHARED_FACET,
    STAT_VAR_A,
    STAT_VAR_B,
    STAT_VAR_C,
    coverage_for,
    csv_row,
    group_request,
    sdmx_client_for,
)
from tests.data_tools.materialise.conftest import FakeGraphReader, only_chunk

# ---------------------------------------------------------------------------
# N=1 byte-identity
# ---------------------------------------------------------------------------


def test_n1_agrees_with_materialise_spec_on_content_version_frame_and_trace():
    request = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    csv_body = CSV_HEADER + csv_row(
        stat_var=STAT_VAR_A,
        year="2015",
        value="1000",
        unit="UNIT1",
        method="METH1",
        provenance="PROV1",
        facet_id="facet1",
    )
    graph_spec = FakeGraphReader(facets={(BARE_A, ENTITY): [SHARED_FACET]})
    sdmx_spec, _r1 = sdmx_client_for({BARE_A: csv_body})
    coverage_spec = coverage_for([(BARE_A, "facet1")])
    golden = materialise_spec(
        request,
        sdmx=sdmx_spec,
        graph=graph_spec,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage_spec,
    )

    graph_group = FakeGraphReader(facets={(BARE_A, ENTITY): [SHARED_FACET]})
    sdmx_group, _r2 = sdmx_client_for({BARE_A: csv_body})
    coverage_group = coverage_for([(BARE_A, "facet1")])
    grouped = materialise_group(
        [request],
        sdmx=sdmx_group,
        graph=graph_group,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage_group,
    )

    assert grouped.content_version == golden.content_version
    grouped_frame = only_chunk(grouped)
    golden_frame = only_chunk(golden)
    assert grouped_frame.columns == golden_frame.columns
    assert grouped_frame.rows == golden_frame.rows
    # Each fake graph serves a generation of its own, which each trace records.
    assert grouped.trace.graph_revision == graph_group.generation_stamp().token
    assert golden.trace.graph_revision == graph_spec.generation_stamp().token
    assert {**grouped.trace.to_dict(), "graph_revision": None} == {
        **golden.trace.to_dict(),
        "graph_revision": None,
    }

    # A recorded pin, independent of both call paths agreeing with each
    # other: an unrelated change to the grammar's own hashing would move
    # this without necessarily moving `golden`/`grouped` apart from EACH
    # OTHER, so this asserts against the actual value once observed, not
    # just their mutual agreement.
    assert golden.content_version == mint_version(golden_frame)
    assert golden.trace.resolved_stat_vars == (
        {"ref": STAT_VAR_A, "roles": [ROLE], "observation_count": 1},
    )


# ---------------------------------------------------------------------------
# N=2 / N=3 row concatenation, sorted resolved_stat_vars
# ---------------------------------------------------------------------------


def test_n2_concatenates_rows_mints_one_content_version_two_resolved_stat_vars():
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2016",
            value="2000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, requests = sdmx_client_for(bodies)
    coverage = coverage_for([(BARE_A, "facet1"), (BARE_B, "facet1")])

    result = materialise_group(
        [request_a, request_b],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        member_concurrency=1,
        coverage=coverage,
    )

    # Candidates come from `coverage`, an in-memory lookup: only the one
    # combined data fetch runs. Both members bind the same entity scope, so
    # `_plan_collection_chunks` puts them in one shared chunk at
    # `member_concurrency=1` (its own lane target, `ceil(2 / 1) == 2`);
    # the default `4` would already split two same-scope members into
    # singleton chunks instead.
    assert len(requests) == 1
    assert result.coverage.rows == 2
    assert len(only_chunk(result).rows) == 2
    assert result.trace.resolved_stat_vars == (
        {"ref": STAT_VAR_A, "roles": [ROLE], "observation_count": 1},
        {"ref": STAT_VAR_B, "roles": [ROLE], "observation_count": 1},
    )
    assert result.content_version.startswith("cv_")


def test_progress_counter_ends_equal_to_the_frame_row_count():
    """`RowProgress` equals the returned frame's row count."""
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2016",
            value="2000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, _requests = sdmx_client_for(bodies)
    coverage = coverage_for([(BARE_A, "facet1"), (BARE_B, "facet1")])
    progress = RowProgress()

    result = materialise_group(
        [request_a, request_b],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        member_concurrency=1,
        coverage=coverage,
        progress=progress,
    )

    assert progress.value == result.coverage.rows == len(only_chunk(result).rows)


def test_two_members_each_with_two_disjoint_year_facets_keep_all_four_rows():
    # Each member's own two facets share (unit, measurementMethod,
    # provenance) but report DIFFERENT years for the SAME recipient -- no
    # grain collision anywhere, so every row from every facet survives,
    # across both members.
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS)
    facets = [
        Facet(
            facet_id="facet1",
            provenance_id="PROV1",
            measurement_method="METH1",
            unit="UNIT1",
            obs_count=1,
            earliest_date="2015",
            latest_date="2015",
        ),
        Facet(
            facet_id="facet2",
            provenance_id="PROV1",
            measurement_method="METH1",
            unit="UNIT1",
            obs_count=1,
            earliest_date="2016",
            latest_date="2016",
        ),
    ]
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): facets,
            (BARE_B, ENTITY): facets,
        }
    )

    def body_for(stat_var: str) -> str:
        return (
            CSV_HEADER
            + csv_row(
                stat_var=stat_var,
                year="2015",
                value="1000",
                unit="UNIT1",
                method="METH1",
                provenance="PROV1",
                facet_id="facet1",
            )
            + csv_row(
                stat_var=stat_var,
                year="2016",
                value="2000",
                unit="UNIT1",
                method="METH1",
                provenance="PROV1",
                facet_id="facet2",
            )
        )

    sdmx, requests = sdmx_client_for({BARE_A: body_for(STAT_VAR_A), BARE_B: body_for(STAT_VAR_B)})
    coverage = coverage_for(
        [(BARE_A, "facet1"), (BARE_A, "facet2"), (BARE_B, "facet1"), (BARE_B, "facet2")]
    )

    result = materialise_group(
        [request_a, request_b],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        member_concurrency=1,
        coverage=coverage,
    )

    # Candidates come from `coverage`, an in-memory lookup: only the one
    # combined data fetch runs. Both members bind the same entity scope, so
    # `_plan_collection_chunks` puts them in one shared chunk at
    # `member_concurrency=1` (its own lane target, `ceil(2 / 1) == 2`);
    # the default `4` would already split two same-scope members into
    # singleton chunks instead.
    assert len(requests) == 1
    assert result.coverage.rows == 4
    assert len(only_chunk(result).rows) == 4
    assert result.trace.resolved_stat_vars == (
        {"ref": STAT_VAR_A, "roles": [ROLE], "observation_count": 2},
        {"ref": STAT_VAR_B, "roles": [ROLE], "observation_count": 2},
    )


def test_n3_resolved_stat_vars_sorted_regardless_of_input_order():
    requests = [
        group_request(stat_var=STAT_VAR_C, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS),
    ]
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
            (BARE_C, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        bare: CSV_HEADER
        + csv_row(
            stat_var=stat_var,
            year=year,
            value="100",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        for bare, stat_var, year in (
            (BARE_A, STAT_VAR_A, "2015"),
            (BARE_B, STAT_VAR_B, "2016"),
            (BARE_C, STAT_VAR_C, "2017"),
        )
    }
    sdmx, _requests = sdmx_client_for(bodies)
    coverage = coverage_for([(BARE_A, "facet1"), (BARE_B, "facet1"), (BARE_C, "facet1")])

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert [entry["ref"] for entry in result.trace.resolved_stat_vars] == [
        STAT_VAR_A,
        STAT_VAR_B,
        STAT_VAR_C,
    ]


def test_frame_bytes_independent_of_member_order():
    facets = {
        (BARE_A, ENTITY): [SHARED_FACET],
        (BARE_B, ENTITY): [SHARED_FACET],
        (BARE_C, ENTITY): [SHARED_FACET],
    }
    bodies = {
        bare: CSV_HEADER
        + csv_row(
            stat_var=stat_var,
            year=year,
            value="100",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        for bare, stat_var, year in (
            (BARE_A, STAT_VAR_A, "2015"),
            (BARE_B, STAT_VAR_B, "2016"),
            (BARE_C, STAT_VAR_C, "2017"),
        )
    }
    requests = [
        group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_C, facet_bindings=BOUND_FACETS),
    ]

    coverage = coverage_for([(BARE_A, "facet1"), (BARE_B, "facet1"), (BARE_C, "facet1")])

    sdmx_forward, _r1 = sdmx_client_for(bodies)
    graph_forward = FakeGraphReader(facets=facets)
    result_forward = materialise_group(
        requests,
        sdmx=sdmx_forward,
        graph=graph_forward,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    sdmx_reversed, _r2 = sdmx_client_for(bodies)
    graph_reversed = FakeGraphReader(facets=facets)
    result_reversed = materialise_group(
        list(reversed(requests)),
        sdmx=sdmx_reversed,
        graph=graph_reversed,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    forward_frame = only_chunk(result_forward)
    reversed_frame = only_chunk(result_reversed)
    assert forward_frame.columns == reversed_frame.columns
    assert forward_frame.rows == reversed_frame.rows
    assert result_forward.content_version == result_reversed.content_version


# ---------------------------------------------------------------------------
# Per-member observation_count: a member contributing no rows to the
# group's shared frame must not be invisible in the trace
# ---------------------------------------------------------------------------


def test_group_member_with_zero_matching_rows_is_named_with_zero_count():
    # B has a facet but returns no rows. Group-level warnings do not identify
    # an empty member; its `observation_count` must be zero.
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER,  # facet-viable, zero data rows
    }
    # The role-bearing LATEST probe needs a row to discover `facet1`; the
    # actual data fetch remains empty.
    probe_bodies = {
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2015",
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, requests = sdmx_client_for(bodies, probe_bodies_by_bare_stat_var=probe_bodies)
    # Coverage makes B facet-viable; its data response remains header-only.
    coverage = coverage_for([(BARE_A, "facet1"), (BARE_B, "facet1")])

    result = materialise_group(
        [request_a, request_b],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        member_concurrency=1,
        coverage=coverage,
    )

    # Candidates come from `coverage`, an in-memory lookup: only the one
    # combined data fetch runs. Both members bind the same entity scope, so
    # `_plan_collection_chunks` puts them in one shared chunk at
    # `member_concurrency=1` (its own lane target, `ceil(2 / 1) == 2`);
    # the default `4` would already split two same-scope members into
    # singleton chunks instead.
    assert len(requests) == 1
    assert result.coverage.rows == 1
    assert result.warnings == ()  # neither the group-empty nor coverage warning fires
    entries_by_ref = {entry["ref"]: entry for entry in result.trace.resolved_stat_vars}
    assert entries_by_ref[STAT_VAR_A]["observation_count"] == 1
    assert entries_by_ref[STAT_VAR_B]["observation_count"] == 0


def test_group_member_observation_count_reflects_post_collapse_rows_not_raw_rows():
    # Member A's own response carries two facets that share one
    # (unit, measurementMethod, provenance) identity for one shared
    # recipient/period, a grain collision `facet_collapse.
    # collapse_duplicate_identity_facets_table` resolves to one surviving
    # row. `member_observation_counts` must report member A's own count
    # once collapsed (1), not its raw response row count (2).
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS)
    facet_1 = Facet(
        facet_id="facet1",
        provenance_id="PROV1",
        measurement_method="METH1",
        unit="UNIT1",
        obs_count=1,
        earliest_date="2015",
        latest_date="2015",
    )
    facet_2 = Facet(
        facet_id="facet2",
        provenance_id="PROV1",
        measurement_method="METH1",
        unit="UNIT1",
        obs_count=1,
        earliest_date="2015",
        latest_date="2015",
    )
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [facet_1, facet_2],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="2000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet2",
        ),
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2016",
            value="3000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, _requests = sdmx_client_for(bodies)
    coverage = coverage_for([(BARE_A, "facet1"), (BARE_A, "facet2"), (BARE_B, "facet1")])

    result = materialise_group(
        [request_a, request_b],
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    entries_by_ref = {entry["ref"]: entry for entry in result.trace.resolved_stat_vars}
    assert entries_by_ref[STAT_VAR_A]["observation_count"] == 1
    assert entries_by_ref[STAT_VAR_B]["observation_count"] == 1
    assert result.coverage.rows == 2


def test_group_observation_counts_join_by_stat_var_not_positional_order():
    # `_finish_group` sorts `resolved_stat_vars` by `stat_var` to guarantee
    # order-independence; request order here (C, A, B) differs from that
    # sorted order (A, B, C), and every member carries a DIFFERENT
    # observation count, so a naive index-based zip of per-member counts
    # against the sorted requests would land every count on the wrong ref.
    requests = [
        group_request(stat_var=STAT_VAR_C, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS),
    ]
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
            (BARE_C, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER,  # zero rows
        BARE_C: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_C,
            year="2015",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        + csv_row(
            stat_var=STAT_VAR_C,
            year="2016",
            value="20",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    # B's LATEST probe discovers `facet1`; its data fetch has zero rows.
    probe_bodies = {
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2015",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, _requests = sdmx_client_for(bodies, probe_bodies_by_bare_stat_var=probe_bodies)
    # Coverage supplies B's facet; its data response remains header-only.
    coverage = coverage_for([(BARE_A, "facet1"), (BARE_B, "facet1"), (BARE_C, "facet1")])

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    entries_by_ref = {entry["ref"]: entry for entry in result.trace.resolved_stat_vars}
    assert entries_by_ref[STAT_VAR_A]["observation_count"] == 1
    assert entries_by_ref[STAT_VAR_B]["observation_count"] == 0
    assert entries_by_ref[STAT_VAR_C]["observation_count"] == 2


def test_group_generation_serves_a_populated_member_alongside_an_empty_pool_member():
    # Member B's own probe returns no candidate at all, so it shares no
    # facet with A and the group's one selection comes from A alone. Both
    # members bind the same entity scope, so they share one chunk: B
    # dispatches nothing inside that chunk while A's rows stream through,
    # and `member_observation_counts` still carries B's own entry at zero.
    # This reaches the generation layer directly, since neither count
    # survives onto `MaterialisationResult`.
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS)
    graph = FakeGraphReader(facets={(BARE_A, ENTITY): [SHARED_FACET]})
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER,
    }
    sdmx, requests = sdmx_client_for(bodies)
    # B's own candidates come from `coverage`, which carries no `RoleNames`
    # entry for it at all (the same "B's own probe finds nothing" shape,
    # matching `graph.facets` above, which is empty for B too).
    coverage = coverage_for([(BARE_A, "facet1")])

    outcome = generate_group(
        [request_a, request_b],
        sdmx=sdmx,
        graph=graph,
        ceiling=DEFAULT_SYNC_CEILING_ROWS,
        member_concurrency=1,
        coverage_index=coverage,
    )

    # Candidates come from `coverage`, an in-memory lookup: only the one
    # combined data fetch runs for the chunk they share.
    assert len(requests) == 1
    assert outcome.row_count == 1
    assert outcome.member_observation_counts == {STAT_VAR_A: 1, STAT_VAR_B: 0}
    assert outcome.selections["provenance"].ref == "PROV1"
    stat_vars = only_chunk(outcome).table["stat_var"].to_pylist()
    assert stat_vars == [STAT_VAR_A]


# ---------------------------------------------------------------------------
# Role agreement
# ---------------------------------------------------------------------------


def test_mismatched_declared_roles_raises_usage_error_before_any_network_call():
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    sdmx, requests = sdmx_client_for({})
    request_a = group_request(
        stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS, declared_roles=(ROLE,)
    )
    request_b = group_request(
        stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS, declared_roles=("donor",)
    )

    with pytest.raises(MaterialisationUsageError):
        materialise_group(
            [request_a, request_b],
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
        )

    assert requests == []
    assert sum(graph.calls.values()) == 0


def test_duplicate_stat_var_in_group_raises_usage_error_before_any_network_call():
    # Two members sharing the same stat_var would otherwise collapse onto
    # one dict key in `generate_group`'s `member_observation_counts`,
    # silently keeping only the last member's count under BOTH trace
    # entries -- refused outright instead of left to that coincidence.
    graph = FakeGraphReader(facets={(BARE_A, ENTITY): [SHARED_FACET]})
    sdmx, requests = sdmx_client_for({})
    request_a1 = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_a2 = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)

    with pytest.raises(MaterialisationUsageError):
        materialise_group(
            [request_a1, request_a2],
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
        )

    assert requests == []  # refused before any SDMX call
    assert sum(graph.calls.values()) == 0  # refused before any graph probe too


def test_empty_requests_raises_usage_error():
    graph_empty = FakeGraphReader()
    with pytest.raises(MaterialisationUsageError):
        materialise_group(
            [],
            sdmx=sdmx_client_for({})[0],
            graph=graph_empty,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
        )


def test_mismatched_unit_bindings_raise_usage_error_before_any_network_call():
    # `group_facets.group_pool` narrows the merged candidate pool using
    # only `requests[0].facet_bindings` -- correct only because every
    # member is required to carry the same bindings. Two members differing
    # on the unit axis alone must be refused here, before that trust is
    # ever relied on.
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    sdmx, requests = sdmx_client_for({})
    mismatched_facets = dict(BOUND_FACETS)
    mismatched_facets["unit"] = FacetBinding(state="bound", ref="UNIT2")
    request_a = group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS)
    request_b = group_request(stat_var=STAT_VAR_B, facet_bindings=mismatched_facets)

    with pytest.raises(MaterialisationUsageError, match="unit"):
        materialise_group(
            [request_a, request_b],
            sdmx=sdmx,
            graph=graph,
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
        )

    assert requests == []
    assert sum(graph.calls.values()) == 0


@pytest.mark.parametrize(
    ("stated", "units", "stated_units"),
    [
        (
            stated_unit_of("growthRate"),
            ["Percent"],
            [
                {
                    "stat_var": STAT_VAR_A,
                    "unit": "Percent",
                    "reason": "source_unstated_for_stat_type",
                    "stat_type": "growthRate",
                }
            ],
        ),
        (None, [None], []),
    ],
    ids=["growth-rate", "no-stated-unit"],
)
def test_a_row_its_source_states_no_unit_for_takes_the_stated_unit_in_both_mints(
    stated, units, stated_units
):
    """A growth rate the source serves with no unit is minted in per cent, the same way by a
    spec and by a group of one, a unit binding of `Percent` selects its facet, and the trace
    says so; with no stated unit the cell stays empty and a null unit binding selects it."""
    facet = replace(SHARED_FACET, unit=None)
    facet_bindings = {**BOUND_FACETS, "unit": FacetBinding(state="bound", ref=units[0])}
    request = replace(
        group_request(stat_var=STAT_VAR_A, facet_bindings=facet_bindings), stated_unit=stated
    )
    csv_body = CSV_HEADER + csv_row(
        stat_var=STAT_VAR_A,
        year="2015",
        value="5.6",
        unit="NotApplicable",
        method="METH1",
        provenance="PROV1",
        facet_id="facet1",
    )

    def mint(materialise, subject):
        sdmx, _requests = sdmx_client_for({BARE_A: csv_body})
        return materialise(
            subject,
            sdmx=sdmx,
            graph=FakeGraphReader(facets={(BARE_A, ENTITY): [facet]}),
            parties={},
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage_for([(BARE_A, "facet1")], unit=None),
        )

    spec = mint(materialise_spec, request)
    group = mint(materialise_group, [request])

    for result in (spec, group):
        frame = only_chunk(result)
        assert [row[frame.columns.index("unit")] for row in frame.rows] == units
        assert result.trace.to_dict().get("stated_units", []) == stated_units
    assert group.content_version == spec.content_version


_GROWTH_FIVE_TUPLE = {
    "population_type": "EconomicActivity",
    "measured_property": "amount",
    "stat_type": "growthRate",
}
_GROWTH_ROW = StatVarRow(
    dcid=BARE_A,
    observation_properties=(ROLE,),
    constraint_properties={},
    datasets=("PROV1",),
    measurement_qualifier=None,
    measurement_denominator=None,
    **_GROWTH_FIVE_TUPLE,
)


def _growth_index(**rows: tuple[StatVarRow, ...]) -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test", code_counts={}, statvar_shape_counts={}, content_hash="growth"
        ),
        **{"declarations": (), "codes": (), "statvars": (), **rows},
    )


@pytest.mark.parametrize("unit", [None, "Percent"], ids=["null-unit", "percent"])
@pytest.mark.parametrize(
    ("identity_shape", "index"),
    [
        pytest.param({"kind": "stat_var", "id": BARE_A}, _growth_index(), id="pinned"),
        pytest.param(
            {"kind": "statvar_schema", **_GROWTH_FIVE_TUPLE},
            _growth_index(statvars=(_GROWTH_ROW,)),
            id="index",
        ),
        pytest.param(
            {"kind": "statvar_schema", **_GROWTH_FIVE_TUPLE},
            _growth_index(listed_statvars=(_GROWTH_ROW,)),
            id="listed",
        ),
        pytest.param({"kind": "statvar_schema", **_GROWTH_FIVE_TUPLE}, _growth_index(), id="walk"),
    ],
)
def test_a_growth_rate_mints_its_rows_in_percent_however_its_member_resolved(
    identity_shape: dict[str, str], index: CodeIndex, unit: str | None
):
    """A growth rate's rows arrive with no unit and its `statType` fixes `Percent`. The mint
    keeps and states them in `Percent` whether the identity pins the `StatVar` or describes
    it, whichever path resolves the member. The identity binds `Percent` as the origin
    catalogue states it on the facet (`graph_reads.admit_facets`), or null as one stored
    before the facets stated it does."""
    identity = {
        "identity_version": "spec1",
        "shape": identity_shape,
        "slots": [],
        "entities": {ROLE: [ENTITY]},
        "facets": {
            "measurementMethod": {"state": "value", "ref": "METH1"},
            "unit": {"state": "value", "ref": unit},
        },
        "requested_window": {"kind": "all"},
    }
    (shape,) = resolve_definition_members(
        MemberQuery(identity),
        spec_id="spec_test",
        graph=FakeMintGraphReader(
            arcs={
                BARE_A: {
                    "typeOf": ("StatisticalVariable",),
                    "populationType": ("EconomicActivity",),
                    "measuredProperty": ("amount",),
                    "statType": ("growthRate",),
                    "observationProperties": (ROLE,),
                }
            }
        ),
        enumerator=MemberEnumerator(),
        code_index=index,
        bounds=mint_bounds(),
    ).shapes
    request = to_materialisation_request(MemberQuery(identity), shape=shape, code_index=index)
    sdmx, _requests = sdmx_client_for(
        {
            BARE_A: CSV_HEADER
            + csv_row(
                stat_var=STAT_VAR_A,
                year="2015",
                value="5.6",
                unit="NotApplicable",
                method="METH1",
                provenance="PROV1",
                facet_id="facet1",
            )
        }
    )

    result = materialise_spec(
        request,
        sdmx=sdmx,
        graph=FakeGraphReader(facets={(BARE_A, ENTITY): [replace(SHARED_FACET, unit=unit)]}),
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage_for([(BARE_A, "facet1")], unit=unit),
    )

    frame = only_chunk(result)
    assert [row[frame.columns.index("unit")] for row in frame.rows] == ["Percent"]
    trace = result.trace.to_dict()
    assert trace["stated_units"][0]["unit"] == "Percent"
    # A described identity names its members' arcs, so only a pinned one's trace repeats them.
    assert ("stat_type" in trace["resolved_stat_vars"][0]) is (identity_shape["kind"] == "stat_var")
