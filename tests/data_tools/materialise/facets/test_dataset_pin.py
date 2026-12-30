"""Facet selection for a member of an index-resolved family reads its elected dataset alone.

The family's provenance is pinned from the election before any candidate is compared, so
another dataset's observations on a member neither refuse the group nor win the selection,
and a member the probe finds only under provenances the code index does not record for it
is a fault naming the dataset.
"""

from __future__ import annotations

import dataclasses

import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO, UN_SYSTEM
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import (
    CoverageAdmission,
    ElectedDataset,
    bound_coverage_facets,
    bound_coverage_facets_of,
    coverage_probe,
    dataset_candidates,
    role_bearing_facet_candidates,
    role_bearing_facet_candidates_by_donor,
    role_bearing_facet_candidates_of,
    role_bearing_facets,
    role_bearing_probe,
)
from dfo_data_tools.materialise.facets.facets import (
    probe_collection_candidates,
)
from dfo_data_tools.materialise.facets.group_facets import select_group_facets
from dfo_data_tools.materialise.run.pipeline import materialise_group
from dfo_data_tools.materialise.run.served_rows import select_member_facets
from dfo_data_tools.materialise.vocabulary.errors import DatasetDisagreementError
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.materialise._group_support import (
    BARE_A,
    BARE_B,
    CSV_HEADER,
    ENTITY,
    STAT_VAR_A,
    STAT_VAR_B,
    csv_row,
    group_request,
    sdmx_client_for,
)
from tests.data_tools.materialise._scope_availability import NO_SCOPE_READ
from tests.data_tools.materialise.conftest import FakeGraphReader

_ELECTED = "provenance/Elected"
_OTHER = "provenance/Other"
_UNRECORDED = "provenance/Unrecorded"


def _facet(provenance: str, *, obs_count: int = 1) -> Facet:
    return Facet(
        facet_id=f"facet-{provenance}",
        provenance_id=provenance,
        measurement_method="METH",
        unit="UNIT",
        obs_count=obs_count,
        earliest_date="2015",
        latest_date="2015",
    )


def _member(stat_var: str, *, recorded: tuple[str, ...] = (_ELECTED,), pinned: bool = True):
    request = group_request(stat_var=stat_var, facet_bindings={}, index_sourced=True)
    if not pinned:
        return request
    return dataclasses.replace(
        request,
        dataset=ElectedDataset(
            provenance=_ELECTED, provenances=(_ELECTED,), recorded_provenances=recorded
        ),
    )


def test_a_group_whose_members_span_datasets_selects_the_elected_provenance():
    """Member B holds observations at the bound entities under another dataset the index
    records for it, and none under the elected one, so it is unpopulated."""
    requests = [_member(STAT_VAR_A), _member(STAT_VAR_B, recorded=(_ELECTED, _OTHER))]
    candidates = [[_facet(_ELECTED)], [_facet(_OTHER, obs_count=9)]]

    selections = select_group_facets(
        requests, candidates, graph=FakeGraphReader()
    ).election.selections

    assert selections["provenance"].ref == _ELECTED


def test_the_same_group_without_an_election_serves_the_broader_source_and_names_the_other():
    """With no elected dataset the members share no source, so the broader one serves its
    member and the mint names the other as unserved."""
    requests = [_member(STAT_VAR_A, pinned=False), _member(STAT_VAR_B, pinned=False)]
    candidates = [[_facet(_ELECTED)], [_facet(_OTHER, obs_count=9)]]

    group = select_group_facets(requests, candidates, graph=FakeGraphReader())

    assert group.election.selections["provenance"].ref == _OTHER
    assert group.dispatch_ids == ((), (f"facet-{_OTHER}",))
    assert group.unserved == (0,)

    coverage = build_coverage_index(
        [
            (BARE_A, f"facet-{_ELECTED}", "country/DONOR", ENTITY, [2015]),
            *[(BARE_B, f"facet-{_OTHER}", f"country/DONOR{i}", ENTITY, [2015]) for i in range(9)],
        ],
        role_names={
            bare: RoleNames(donor="donor", recipient="recipient") for bare in (BARE_A, BARE_B)
        },
        facet_metadata={
            f"facet-{provenance}": FacetMetadata(
                provenance_id=provenance,
                measurement_method="METH",
                unit="UNIT",
                observation_period="P1Y",
            )
            for provenance in (_ELECTED, _OTHER)
        },
    )
    sdmx, _requests = sdmx_client_for(
        {
            bare: CSV_HEADER
            + csv_row(
                stat_var=bare,
                year="2015",
                value="10",
                unit="UNIT",
                method="METH",
                provenance=provenance,
                facet_id=f"facet-{provenance}",
            )
            for bare, provenance in ((BARE_A, _ELECTED), (BARE_B, _OTHER))
        }
    )
    graph = FakeGraphReader()

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    counts = {entry["ref"]: entry["observation_count"] for entry in result.trace.resolved_stat_vars}
    assert counts == {STAT_VAR_A: 0, STAT_VAR_B: 1}
    (warning,) = [w for w in result.warnings if w["code"] == "coverage_below_scope"]
    assert warning["unserved_members"] == {"count": 1, "refs": [STAT_VAR_A]}


def test_a_member_selects_the_elected_provenance_over_a_larger_facet_of_another_dataset():
    request = _member(STAT_VAR_A, recorded=(_ELECTED, _OTHER))
    candidates = [_facet(_OTHER, obs_count=9), _facet(_ELECTED)]

    selections = select_member_facets(request, candidates, graph=FakeGraphReader()).selections

    assert selections["provenance"].ref == _ELECTED
    assert selections["provenance"].dispatch_facet_id == f"facet-{_ELECTED}"


def test_a_member_ranks_only_the_elected_dataset_however_many_places_another_covers():
    """The election leads with each facet's series count (`rank_candidates`), and it ranks
    only the elected dataset's facets, so another dataset covering more places never wins."""
    request = _member(STAT_VAR_A, recorded=(_ELECTED, _OTHER))
    candidates = [_facet(_OTHER, obs_count=9), _facet(_ELECTED)]

    selections = select_member_facets(
        request,
        candidates,
        graph=FakeGraphReader(),
        breadth={f"facet-{_OTHER}": 5, f"facet-{_ELECTED}": 1},
    ).selections

    assert selections["provenance"].ref == _ELECTED
    assert selections["provenance"].selection_reason == "sole_candidate"


def test_a_group_ranks_only_the_elected_dataset_however_many_places_another_covers():
    requests = [
        _member(STAT_VAR_A, recorded=(_ELECTED, _OTHER)),
        _member(STAT_VAR_B, recorded=(_ELECTED, _OTHER)),
    ]
    candidates = [
        [_facet(_OTHER, obs_count=9), _facet(_ELECTED)],
        [_facet(_OTHER, obs_count=9), _facet(_ELECTED)],
    ]

    selections = select_group_facets(
        requests,
        candidates,
        graph=FakeGraphReader(),
        breadth={f"facet-{_OTHER}": 10, f"facet-{_ELECTED}": 2},
    ).election.selections

    assert selections["provenance"].ref == _ELECTED
    assert selections["provenance"].dispatch_facet_id == f"facet-{_ELECTED}"


def test_a_member_found_only_under_an_unrecorded_provenance_is_a_fault_naming_the_dataset():
    requests = [_member(STAT_VAR_A), _member(STAT_VAR_B)]
    candidates = [[_facet(_ELECTED)], [_facet(_UNRECORDED)]]

    with pytest.raises(DatasetDisagreementError) as excinfo:
        select_group_facets(requests, candidates, graph=FakeGraphReader())

    assert excinfo.value.dataset == _ELECTED
    assert excinfo.value.stat_var == STAT_VAR_B
    assert excinfo.value.code == "internal_error"
    assert _ELECTED in str(excinfo.value)
    assert _UNRECORDED in str(excinfo.value)

    with pytest.raises(DatasetDisagreementError):
        select_member_facets(requests[1], candidates[1], graph=FakeGraphReader())


def test_an_unrecorded_provenance_beside_the_elected_one_is_left_out():
    request = _member(STAT_VAR_A)

    kept = dataset_candidates(request, [_facet(_UNRECORDED, obs_count=9), _facet(_ELECTED)])

    assert [candidate.provenance_id for candidate in kept] == [_ELECTED]


def test_a_request_with_no_elected_dataset_keeps_every_candidate():
    request = _member(STAT_VAR_A, pinned=False)
    candidates = [_facet(_UNRECORDED), _facet(_ELECTED)]

    assert dataset_candidates(request, candidates) == candidates


_CRS = "provenance/OECDCreditorReportingSystem"
_DAC2A = "provenance/OECDDAC2A"


def test_excluding_crs_on_a_role_bearing_member_serves_no_crs_facet():
    """A source-scoped role-bearing probe admits its coverage rows before it ranks facets."""
    coverage = build_coverage_index(
        [
            (BARE_A, "f-crs", "country/DONOR", ENTITY, [2014, 2015]),
            (BARE_A, "f-dac", "country/DONOR", ENTITY, [2015]),
        ],
        role_names={BARE_A: RoleNames(donor="donor", recipient="recipient")},
        facet_metadata={
            "f-crs": FacetMetadata(provenance_id=_CRS, measurement_method="M", unit="U"),
            "f-dac": FacetMetadata(provenance_id=_DAC2A, measurement_method="M", unit="U"),
        },
    )
    request = dataclasses.replace(
        group_request(stat_var=STAT_VAR_A, facet_bindings={}, index_sourced=True),
        dataset=ElectedDataset(
            provenance=_DAC2A, provenances=(_DAC2A,), recorded_provenances=(_CRS, _DAC2A)
        ),
    )

    with bound_catalogue(FakeCatalogue().scoped(frozenset({_DAC2A}))):
        (probe,) = probe_collection_candidates(
            [request],
            availability=NO_SCOPE_READ,
            settle=True,
            graph=FakeGraphReader(),
            coverage=coverage,
        )
        selections = select_member_facets(request, probe.candidates, graph=FakeGraphReader())

    assert probe.admission == CoverageAdmission(
        pairs_by_facet={"f-dac": frozenset({("country/DONOR", ENTITY)})},
        role_names=RoleNames(donor="donor", recipient="recipient"),
    )
    assert {candidate.provenance_id for candidate in probe.candidates} == {_DAC2A}
    assert selections.selections["provenance"].ref == _DAC2A
    assert selections.selections["provenance"].dispatch_facet_id == "f-dac"


def test_role_facet_candidates_ignore_source_scope_but_exclude_globally_unavailable_sources():
    """A replacement source pin sees global choices, never a disabled UN or unknown source."""
    served, other, disabled_un, unknown = (
        "provenance/Served",
        "provenance/Other",
        "undata/p/Disabled",
        "provenance/Unknown",
    )
    coverage = build_coverage_index(
        [
            (BARE_A, "f-served", "country/DONOR", ENTITY, [2015]),
            (BARE_A, "f-other", "country/DONOR", ENTITY, [2015]),
            (BARE_A, "f-un", "country/DONOR", ENTITY, [2015]),
            (BARE_A, "f-unknown", "country/DONOR", ENTITY, [2015]),
        ],
        role_names={BARE_A: RoleNames(donor="donor", recipient="recipient")},
        facet_metadata={
            "f-served": FacetMetadata(provenance_id=served),
            "f-other": FacetMetadata(provenance_id=other),
            "f-un": FacetMetadata(provenance_id=disabled_un),
            "f-unknown": FacetMetadata(provenance_id=unknown),
        },
    )
    catalogue = restrictive_catalogue(
        provenances=[
            provenance_row(served, BASE),
            provenance_row(other, BASE),
            provenance_row(disabled_un, UN_SYSTEM, segment="fixture"),
        ],
        un_system_enabled=False,
    ).scoped(frozenset({served}))

    with bound_catalogue(catalogue):
        served_facets = role_bearing_facets(stat_var=BARE_A, role_bindings={}, coverage=coverage)
        candidates = role_bearing_facet_candidates(
            stat_var=BARE_A, role_bindings={}, coverage=coverage
        )
        by_donor = role_bearing_facet_candidates_by_donor(
            stat_vars=[BARE_A], donors=["country/DONOR", "country/NONE"], coverage=coverage
        )

    assert [facet.provenance_id for facet in served_facets or []] == [served]
    assert {facet.provenance_id for facet in candidates or []} == {served, other}
    # Read by donor in one grouped pass, the choices are the same, ranked the same.
    assert by_donor == {BARE_A: {"country/DONOR": candidates, "country/NONE": []}}


def test_facet_candidates_of_many_members_read_the_index_once_per_bound_roles(monkeypatch):
    """Members sharing bound roles are read in one pass, and each answer, its order and
    its absences equal the one-member reads."""
    served, other = "provenance/Served", "provenance/Other"
    debt = "Debt_Bare_A"
    unlisted = "Unlisted_Bare_A"
    coverage = build_coverage_index(
        [
            (BARE_A, "f-served", "country/DONOR", ENTITY, [2015, 2016]),
            (BARE_A, "f-other", "country/DONOR", ENTITY, [2016]),
            (BARE_B, "f-other", "country/NOR", ENTITY, [2010]),
            (debt, "f-served", "country/NOR", ENTITY, [2016]),
        ],
        role_names={
            BARE_A: RoleNames(donor="donor", recipient="recipient"),
            BARE_B: RoleNames(donor="donor", recipient="recipient"),
            debt: RoleNames(donor="creditor", recipient="debtor"),
        },
        facet_metadata={
            "f-served": FacetMetadata(provenance_id=served),
            "f-other": FacetMetadata(provenance_id=other),
        },
    )
    catalogue = restrictive_catalogue(
        provenances=[provenance_row(served, BASE), provenance_row(other, BASE)]
    )
    bindings = {"donor": ["country/DONOR"], "creditor": ["country/NOR"]}
    members = [debt, unlisted, BARE_B, BARE_A]
    reads: list[list[str]] = []
    read = type(coverage).filter_facet_candidates

    def counted(self, *, variables, **kwargs):
        reads.append(list(variables))
        return read(self, variables=variables, **kwargs)

    with bound_catalogue(catalogue):
        one_by_one = {
            sv: role_bearing_facet_candidates(
                stat_var=sv, role_bindings=bindings, coverage=coverage, first_year=2016
            )
            for sv in members
        }
        monkeypatch.setattr(type(coverage), "filter_facet_candidates", counted)
        together = role_bearing_facet_candidates_of(
            stat_vars=members, role_bindings=bindings, coverage=coverage, first_year=2016
        )

    assert together == {sv: facets for sv, facets in one_by_one.items() if facets is not None}
    assert list(together) == [debt, BARE_B, BARE_A]
    assert together[BARE_B] == []
    assert together[debt] != []
    assert sorted(reads) == [[debt], [BARE_B, BARE_A]]


def test_role_facet_candidates_keep_known_provenance_less_method_and_unit():
    """A known unsourced facet remains a valid method or unit candidate."""
    coverage = build_coverage_index(
        [(BARE_A, "f-unsourced", "country/DONOR", ENTITY, [2015])],
        role_names={BARE_A: RoleNames(donor="donor", recipient="recipient")},
        facet_metadata={
            "f-unsourced": FacetMetadata(
                provenance_id=None,
                measurement_method="Reported",
                unit="CurrencyUSD",
            )
        },
    )
    catalogue = restrictive_catalogue(provenances=[], un_system_enabled=False)

    with bound_catalogue(catalogue):
        candidates = role_bearing_facet_candidates(
            stat_var=BARE_A, role_bindings={}, coverage=coverage
        )

    assert candidates is not None
    assert [
        (facet.provenance_id, facet.measurement_method, facet.unit) for facet in candidates
    ] == [(None, "Reported", "CurrencyUSD")]


def test_scoped_role_coverage_admits_every_origin_per_pair_everywhere_it_is_read():
    """A DFO/base overlap with one base-only pair stays pair-specific for probes and plans, and
    the base facet is admitted at the pair DFO also holds: the election chooses the origin
    (#1271)."""
    dfo, base = "provenance/DFO", "provenance/Base"
    coverage = build_coverage_index(
        [
            (BARE_A, "f-dfo", "country/NOR", ENTITY, [2015]),
            (BARE_A, "f-base", "country/NOR", ENTITY, [2015]),
            (BARE_A, "f-base", "country/USA", ENTITY, [2016]),
        ],
        role_names={BARE_A: RoleNames(donor="donor", recipient="recipient")},
        facet_metadata={
            "f-dfo": FacetMetadata(provenance_id=dfo, measurement_method="M", unit="U"),
            "f-base": FacetMetadata(provenance_id=base, measurement_method="M", unit="U"),
        },
    )
    catalogue = restrictive_catalogue(
        provenances=[provenance_row(dfo, DFO), provenance_row(base, BASE)]
    ).scoped(frozenset({dfo, base}))

    with bound_catalogue(catalogue):
        probe = coverage_probe(stat_var=BARE_A, bound={}, coverage=coverage)
        options_facets = role_bearing_facets(stat_var=BARE_A, role_bindings={}, coverage=coverage)
        served = coverage.series_years(variables=[BARE_A])

    assert probe.admission == CoverageAdmission(
        pairs_by_facet={
            "f-dfo": frozenset({("country/NOR", ENTITY)}),
            "f-base": frozenset({("country/NOR", ENTITY), ("country/USA", ENTITY)}),
        },
        role_names=RoleNames(donor="donor", recipient="recipient"),
    )
    assert {facet.provenance_id for facet in probe.candidates} == {dfo, base}
    assert {facet.provenance_id for facet in options_facets or []} == {dfo, base}
    assert served is not None
    assert set(served.keys()) == {
        (BARE_A, ENTITY, "country/NOR"),
        (BARE_A, ENTITY, "country/USA"),
    }


def test_coverage_facets_of_many_members_read_the_index_once(monkeypatch):
    """`bound_coverage_facets_of` reads every member in one pass under a source scope, and
    each answer equals the one-member read, `[]` for a member with no row."""
    served, other = "provenance/Served", "provenance/Other"
    coverage = build_coverage_index(
        [
            (BARE_A, "f-served", "country/DONOR", ENTITY, [2015, 2016]),
            (BARE_A, "f-other", "country/DONOR", ENTITY, [2016]),
            (BARE_B, "f-other", "country/DONOR", ENTITY, [2010]),
            (BARE_B, "f-served", "country/NOR", ENTITY, [2012]),
        ],
        role_names={
            BARE_A: RoleNames(donor="donor", recipient="recipient"),
            BARE_B: RoleNames(donor="donor", recipient="recipient"),
        },
        facet_metadata={
            "f-served": FacetMetadata(provenance_id=served),
            "f-other": FacetMetadata(provenance_id=other),
        },
    )
    catalogue = restrictive_catalogue(
        provenances=[provenance_row(served, BASE), provenance_row(other, BASE)]
    ).scoped(frozenset({served}))
    bound = {"donor": frozenset({"country/DONOR"})}
    members = [BARE_B, "Unlisted_Bare_A", BARE_A]
    reads: list[list[str]] = []
    read = type(coverage).filter_candidates

    def counted(self, *, variables, **kwargs):
        reads.append(list(variables))
        return read(self, variables=variables, **kwargs)

    with bound_catalogue(catalogue):
        one_by_one = {
            sv: bound_coverage_facets(stat_var=sv, bound=bound, coverage=coverage) for sv in members
        }
        monkeypatch.setattr(type(coverage), "filter_candidates", counted)
        together = bound_coverage_facets_of(stat_vars=members, bound=bound, coverage=coverage)

    assert together == one_by_one
    assert [f.provenance_id for f in together[BARE_A]] == [served]
    assert together[BARE_B] == []
    assert reads == [members]


def test_a_group_probe_reads_members_alike_in_bound_roles_together(monkeypatch):
    """Members with the same bound roles share one read of their candidates and one of each
    window's counts. A member of other roles or another entity reads its own, and under a
    source scope each count is read under the catalogue bound at the time. Every probe equals
    the one its member has alone."""
    served, other = "provenance/Served", "provenance/Other"
    no_rows, one_role = "No_Rows", "One_Role"
    pair = RoleNames(donor="donor", recipient="recipient")
    coverage = build_coverage_index(
        [
            (BARE_A, "f-served", "country/DONOR", ENTITY, [2015, 2016]),
            (BARE_A, "f-other", "country/DONOR", ENTITY, [2016]),
            (BARE_A, "f-served", "country/NOR", ENTITY, [2012]),
            (BARE_B, "f-other", "country/DONOR", ENTITY, [2010]),
            (BARE_B, "f-served", "country/DONOR", "country/ELSEWHERE", [2016]),
            (one_role, "f-served", ENTITY, "", [2016]),
        ],
        role_names={
            BARE_A: pair,
            BARE_B: pair,
            no_rows: pair,
            one_role: RoleNames(donor="recipient", recipient=None),
        },
        facet_metadata={
            "f-served": FacetMetadata(provenance_id=served),
            "f-other": FacetMetadata(provenance_id=other),
        },
    )
    requests = [
        group_request(stat_var=f"dcid:{bare}", facet_bindings={}, entity=entity)
        for bare, entity in (
            (BARE_B, ENTITY),
            (one_role, ENTITY),
            (BARE_B, "country/ELSEWHERE"),
            (no_rows, ENTITY),
            ("No_Role_Names", ENTITY),
            (BARE_A, ENTITY),
        )
    ]
    windows = [
        RequestedWindow(kind="range", start_year=2015, end_year=2020),
        RequestedWindow(kind="all"),
    ]
    scoped = restrictive_catalogue(
        provenances=[provenance_row(served, BASE), provenance_row(other, BASE)]
    ).scoped(frozenset({served}))

    def counts(members):
        return [
            None if (found := member.breadth_in(window)) is None else dict(found)
            for window in windows
            for member in members
        ]

    alone = [
        role_bearing_probe(
            stat_var=request.stat_var.removeprefix("dcid:"),
            role_bindings=request.role_bindings,
            coverage=coverage,
        )
        for request in requests
    ]
    counts_alone = counts(alone)
    with bound_catalogue(scoped):
        scoped_counts_alone = counts(alone)
    reads: list[list[str]] = []
    member_rows = CoverageIndex._member_rows

    def counted(self, *, variables, **kwargs):
        reads.append(list(variables))
        return member_rows(self, variables=variables, **kwargs)

    monkeypatch.setattr(CoverageIndex, "_member_rows", counted)

    together = probe_collection_candidates(
        requests,
        graph=FakeGraphReader(),
        availability=NO_SCOPE_READ,
        settle=True,
        coverage=coverage,
    )

    assert list(together) == alone
    by_scope = [[BARE_B, no_rows, BARE_A], [one_role], [BARE_B]]
    assert reads == by_scope
    reads.clear()
    assert counts(together) == counts_alone
    assert sorted(reads) == sorted(by_scope * len(windows))
    with bound_catalogue(scoped):
        assert counts(together) == scoped_counts_alone != counts_alone
