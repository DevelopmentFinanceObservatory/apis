"""Composite planning keeps component bounds, rows, and refusal rules."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.frames.groupby import (
    refuse_provenance_disagreement,
    refuse_stat_var_collision,
)
from dfo_apis.datasets.serving.reads import serve
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.code_index.model.composites import (
    CompositeNotServable,
    component_identities,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table
from tests.apis.datasets._composite_doubles import (
    _CRS_FACET,
    _IMPUTED_FACET,
    _IMPUTED_YEARS,
    _RECIPIENT,
    _STACKED,
    _coverage,
    _identity,
    _members,
    _populated,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.data_tools.indexes.code_index.aid_identity import (
    CRS_MEMBER_COUNT,
    CRS_PROVENANCE,
    IMPUTED_MEMBER_COUNT,
    IMPUTED_PROVENANCE,
)
from tests.data_tools.materialise.run import test_composite as composite_test


def test_the_mint_resolves_each_component_from_its_own_table():
    members = _members()

    assert {role: len(refs) for role, refs in members.items()} == {
        "bilateral": CRS_MEMBER_COUNT,
        "imputed": IMPUTED_MEMBER_COUNT,
    }
    assert not set(members["bilateral"]) & set(members["imputed"])


def _same_purpose_pair() -> tuple[str, str]:
    """A CRS member and an imputed member of one purpose code."""
    index = get_index()
    rows = {row.dcid: row for row in index.statvars}
    members = _members()
    imputed = {
        rows[member.removeprefix("dcid:")].constraint_properties.get("crsPurpose"): member
        for member in members["imputed"]
    }
    for member in members["bilateral"]:
        purpose = rows[member.removeprefix("dcid:")].constraint_properties.get("crsPurpose")
        if purpose in imputed:
            return member, imputed[purpose]
    raise AssertionError("no CRS and imputed member share a purpose code")


def test_two_tables_in_one_frame_still_refuse_a_collapse_outside_a_composite():
    crs, imputed = _same_purpose_pair()
    table = Table(
        columns=("stat_var", "time_period", "value"),
        rows=((crs, "2020", 1.0), (imputed, "2020", 2.0)),
    )

    with pytest.raises(RollupNotSummableError) as ambiguous:
        refuse_stat_var_collision(table, index=get_index(), decoded_code_systems=["crsPurpose"])
    with pytest.raises(RollupNotSummableError) as disagreeing:
        refuse_provenance_disagreement(provenance_refs=[CRS_PROVENANCE, IMPUTED_PROVENANCE])

    assert ambiguous.value.precondition == "stat_var_ambiguous"
    assert disagreeing.value.precondition == "provenance_disagreement"
    refuse_stat_var_collision(
        table, index=get_index(), decoded_code_systems=["crsPurpose"], composite=_STACKED
    )
    refuse_provenance_disagreement(provenance_refs=[_STACKED.provenance])


def test_a_composite_binding_a_slot_the_imputed_rows_do_not_declare_is_refused():
    identity = _identity()
    for slot in identity["slots"]:
        if slot["property"] == "crsCooperationModality":
            slot["binding"] = {"state": "value", "ref": "CRSCooperationModalityC01"}

    with pytest.raises(CompositeNotServable) as refused:
        component_identities(get_index(), identity)

    assert refused.value.pointer == "/slots/0"


def test_each_component_run_is_charged_only_the_rows_the_composite_keeps(monkeypatch):
    """The imputed table covers 2020 and 2021, so the bilateral run's 2019 rows are dropped
    from the composite and leave the ceiling to the imputed run."""
    populated = _populated()
    crs_rows = [
        (f"dcid:{dcid}", _RECIPIENT, year, float(value))
        for dcid, (facet, value, years) in populated.items()
        if facet == _CRS_FACET
        for year in years
    ]
    imputed_rows = [
        (f"dcid:{dcid}", _RECIPIENT, year, float(value))
        for dcid, (facet, value, years) in populated.items()
        if facet == _IMPUTED_FACET
        for year in years
    ]
    results = {
        "bilateral": composite_test.component(
            _STACKED,
            "bilateral",
            crs_rows,
            provenance=CRS_PROVENANCE,
            members=sorted({row[0] for row in crs_rows}),
        ),
        "imputed": composite_test.component(
            _STACKED,
            "imputed",
            imputed_rows,
            provenance=IMPUTED_PROVENANCE,
            members=sorted({row[0] for row in imputed_rows}),
        ),
    }
    ceilings: dict[str, int] = {}

    def _materialise(part, *, ceiling, precomputed_probe):
        role = part[0].component
        ceilings[role] = ceiling
        return results[role].result, None

    monkeypatch.setattr(serve, "origin_findings", lambda *a, **k: serve.OriginFindings((), ()))
    identity = _identity()
    components = component_identities(get_index(), identity)
    assert components is not None
    ceiling = 1_000

    serve.materialise_components(
        [request for result in results.values() for request in result.requests],
        components=components,
        ceiling=ceiling,
        materialise=_materialise,
        stored=StoredDefinition(
            spec_id="spec_test",
            schema_version=1,
            identity=identity,
            identity_bytes=b"",
            identity_digest="",
        ),
        code_index=get_index(),
        graph=FakeMintGraphReader(),
        deadline=None,
        coverage_index=_coverage(populated).snapshot().index,
    )

    kept_crs_rows = sum(1 for row in crs_rows if row[2] in _IMPUTED_YEARS)
    assert kept_crs_rows < len(crs_rows)
    assert ceilings == {"bilateral": ceiling, "imputed": ceiling - kept_crs_rows}
