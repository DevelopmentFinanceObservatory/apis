"""The code index serves the declared composites, refuses malformed ones, and derives each
composite identity's component identities (`code_index.composites.component_identities`)."""

from __future__ import annotations

import dataclasses
import gzip
import json

import pytest

import code_index.composites as composites_module
from code_index import IndexFormatError, scope_conventions
from code_index.composites import (
    CompositeNotServable,
    CompositeProvenanceRead,
    binds_composite,
    component_identities,
    component_of,
    composite_digest,
    declared_composite_digest,
)
from code_index.declarations import COMPOSITES
from code_index.loader import ServedCompositeUndeclared, parse_index
from code_index.members import pinned_refs
from code_index.query import CodeIndex
from code_index.types import CompositeReadUndeclared, YearPeriod, declared_composite_reads
from tests.code_index.aid_identity import (
    AID_TYPE,
    CRS_PROVENANCE,
    IMPUTED_MULTILATERAL,
    IMPUTED_PROVENANCE,
    education_aid_identity,
    imputed_education_aid_identity,
)
from tests.code_index.support import INDEX_FIXTURE

_STACKED, _DAC2A_STACKED, _DAC2A_BILATERAL, _SPLICED = COMPOSITES


def _payload() -> dict:
    with gzip.open(INDEX_FIXTURE) as handle:
        return json.load(handle)


def _parse(composites=COMPOSITES) -> CodeIndex:
    return parse_index(_payload(), source="fixture", composites=composites)


_INDEX = _parse()


def _with_component(composite, role, **fields):
    return dataclasses.replace(
        composite,
        components=tuple(
            dataclasses.replace(recipe, **fields) if recipe.role == role else recipe
            for recipe in composite.components
        ),
    )


def test_the_fixture_index_serves_every_declared_composite():
    assert _INDEX.composite(_STACKED.provenance) == _STACKED
    assert _INDEX.composite(_DAC2A_STACKED.provenance) == _DAC2A_STACKED
    assert _INDEX.composite(_SPLICED.provenance) == _SPLICED
    assert _INDEX.composite(CRS_PROVENANCE) is None
    # Both component tables read an absent row as zero, so the composite does too.
    assert _INDEX.absent_observation(_STACKED.provenance) == "zero"


@pytest.mark.parametrize(
    ("composites", "message"),
    [
        pytest.param(
            (_with_component(_SPLICED, "headline_ge", periods=YearPeriod(2017, None)),),
            "overlap or leave a year out",
            id="overlapping-spliced-periods",
        ),
        pytest.param(
            (_with_component(_SPLICED, "headline_ge", periods=YearPeriod(2019, None)),),
            "overlap or leave a year out",
            id="spliced-gap",
        ),
        pytest.param(
            (_with_component(_STACKED, "imputed", periods=YearPeriod(2010, None)),),
            "is stacked",
            id="stacked-periods",
        ),
        pytest.param(
            (dataclasses.replace(_STACKED, provenance=CRS_PROVENANCE),),
            "also declared as a dataset",
            id="collides-with-a-dataset",
        ),
        pytest.param(
            (
                dataclasses.replace(
                    _STACKED, components=(_STACKED.components[0], _STACKED.components[0])
                ),
            ),
            "declares components",
            id="duplicate-role",
        ),
        pytest.param(
            (_with_component(_SPLICED, "headline_net", measured_property="amount"),),
            "both a measured property and a basis",
            id="measure-and-basis",
        ),
        pytest.param(
            (_with_component(_SPLICED, "headline_net", zero_absent=True),),
            "reads absence as zero",
            id="spliced-zero-absent",
        ),
    ],
)
def test_the_loader_refuses_a_malformed_composite(composites, message):
    with pytest.raises(IndexFormatError, match=message):
        _parse(composites)


@pytest.mark.parametrize(
    ("composite", "read"),
    [
        pytest.param(
            dataclasses.replace(_STACKED, provenance="provenance/Undeclared"),
            None,
            id="served-but-undeclared",
        ),
        pytest.param(
            _with_component(_STACKED, "imputed", dataset=_STACKED.components[0].dataset),
            _STACKED.provenance,
            id="served-from-other-tables",
        ),
        pytest.param(
            dataclasses.replace(
                _DAC2A_BILATERAL,
                components=tuple(
                    dataclasses.replace(recipe, destinations=None)
                    for recipe in _DAC2A_BILATERAL.components
                ),
            ),
            _DAC2A_BILATERAL.provenance,
            id="served-with-destinations-unbound",
        ),
    ],
)
def test_the_loader_refuses_a_composite_party_reads_take_otherwise(composite, read):
    with pytest.raises(ServedCompositeUndeclared) as refused:
        _parse((composite,))

    declared = None if read is None else declared_composite_reads()[read]
    assert (refused.value.provenance, refused.value.read) == (composite.provenance, declared)


def test_a_composite_whose_component_table_the_index_lacks_is_not_served():
    absent = _with_component(_STACKED, "imputed", dataset="provenance/NotDeclared")

    index = _parse((absent,))

    assert index.composite(_STACKED.provenance) is None
    with pytest.raises(CompositeNotServable, match="serves no component table"):
        component_identities(index, education_aid_identity(source=_STACKED.provenance))


def test_the_stacked_components_are_the_crs_identity_and_its_imputed_counterpart():
    identity = education_aid_identity(source=_STACKED.provenance)

    components = component_identities(_INDEX, identity)

    assert components is not None
    assert [component.role for component in components] == ["bilateral", "imputed"]
    assert components[0].identity == education_aid_identity()
    assert components[1].identity == imputed_education_aid_identity(source=IMPUTED_PROVENANCE)


_DAC2A = "provenance/OECDDAC2A"


def _dac2a_oda_identity(netting: str, *, source: str | None = None) -> dict:
    """DAC2a ODA from the United States to Kenya on the `netting` basis, binding `source`."""
    identity: dict = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": AID_TYPE, "binding": {"state": "value", "ref": "DAC2aAidType206"}},
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
            {"property": "nettingBasis", "binding": {"state": "value", "ref": netting}},
        ],
        "entities": {"origin": ["country/USA"], "destination": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }
    if source is not None:
        identity["facets"] = {"provenance": {"state": "value", "ref": source}}
    return identity


@pytest.mark.parametrize("netting", ["Gross", "Net"])
def test_dac2a_stacks_its_total_oda_on_its_own_gross_imputed_line_on_either_basis(netting: str):
    """DAC2a publishes its imputed multilateral line gross alone, and the convention adds it
    to total ODA on either basis, so the imputed component reads the gross line from DAC2a
    itself whatever basis the composite asks for."""
    components = component_identities(
        _INDEX, _dac2a_oda_identity(netting, source=_DAC2A_STACKED.provenance)
    )

    assert components is not None
    bilateral, imputed = components
    assert bilateral.identity == _dac2a_oda_identity(netting)
    assert imputed.identity == {
        **_dac2a_oda_identity("Gross", source=_DAC2A),
        "shape": {**_dac2a_oda_identity("Gross")["shape"], "measured_property": "attributedAmount"},
        "slots": [
            {"property": AID_TYPE, "binding": {"state": "value", "ref": IMPUTED_MULTILATERAL}},
            {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
            {"property": "nettingBasis", "binding": {"state": "value", "ref": "Gross"}},
        ],
    }
    assert not imputed.recipe.zero_absent


def test_each_component_keeps_the_donor_classes_its_composite_restricts():
    """A composite whose donor side is open and restricted to official donors
    (`role_classes`) reads each component under the same restriction, so the mint reads the
    official donors of each component's table."""
    identity = _dac2a_oda_identity("Gross", source=_DAC2A_STACKED.provenance)
    identity["entities"] = {"destination": ["country/KEN"]}
    identity["open_roles"] = ["origin"]
    identity["role_classes"] = {"origin": ["official"]}

    components = component_identities(_INDEX, identity)

    assert components is not None
    assert [component.identity.get("role_classes") for component in components] == [
        {"origin": ["official"]}
    ] * len(components)


@pytest.mark.parametrize(
    ("dcid", "role"),
    [
        pytest.param(
            "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal", "bilateral"
        ),
        pytest.param("Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal", "bilateral"),
        pytest.param(
            "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal", "imputed"
        ),
    ],
)
def test_each_dac2a_row_belongs_to_the_one_component_binding_its_aid_type(dcid: str, role: str):
    """Both components of DAC2a's inclusive composite read DAC2a, so the aid type each binds
    is what tells a row's component."""
    (row,) = (row for row in _INDEX.statvars if row.dcid == dcid)

    assert component_of(_DAC2A_STACKED, row) == role


def test_an_identity_binding_no_composite_has_no_components():
    assert component_identities(_INDEX, education_aid_identity(source=CRS_PROVENANCE)) is None


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        pytest.param(
            {"kind": "range", "start_year": 2010, "end_year": 2022},
            {
                "headline_net": {"kind": "range", "start_year": 2010, "end_year": 2017},
                "headline_ge": {"kind": "range", "start_year": 2018, "end_year": 2022},
            },
            id="spanning-the-splice",
        ),
        pytest.param(
            {"kind": "range", "start_year": 2019, "end_year": 2022},
            {"headline_ge": {"kind": "range", "start_year": 2019, "end_year": 2022}},
            id="after-the-splice",
        ),
        pytest.param(
            {"kind": "all"},
            {
                "headline_net": {"kind": "range", "end_year": 2017},
                "headline_ge": {"kind": "range", "start_year": 2018},
            },
            id="all-years",
        ),
    ],
)
def test_a_spliced_component_reads_its_own_years_of_the_window(window, expected):
    identity = education_aid_identity(source=_SPLICED.provenance) | {"requested_window": window}

    components = component_identities(_INDEX, identity)

    assert components is not None
    assert {c.role: c.identity["requested_window"] for c in components} == expected


@pytest.mark.parametrize(
    ("edit", "pointer"),
    [
        pytest.param(
            lambda identity: identity["slots"][0].update(
                binding={"state": "value", "ref": "CRSCooperationModalityC01"}
            ),
            "/slots/0",
            id="bound-modality",
        ),
        pytest.param(
            lambda identity: identity.update(
                facets={
                    "provenance": {"state": "set", "refs": [_STACKED.provenance, CRS_PROVENANCE]}
                }
            ),
            "/facets/provenance",
            id="composite-in-a-set",
        ),
        pytest.param(
            lambda identity: identity.update(shape={"kind": "stat_var", "ref": "Amount_X"}),
            "/shape",
            id="pinned-shape",
        ),
    ],
)
def test_a_composite_identity_its_components_cannot_serve_is_refused(edit, pointer):
    identity = education_aid_identity(source=_STACKED.provenance)
    edit(identity)

    with pytest.raises(CompositeNotServable) as refused:
        component_identities(_INDEX, identity)

    assert refused.value.pointer == pointer


def test_a_provenance_pin_read_as_a_dataset_refuses_a_composite():
    with pytest.raises(CompositeProvenanceRead):
        pinned_refs(education_aid_identity(source=_STACKED.provenance)["facets"])


def _first_component(composite, **changes):
    first, *rest = composite.components
    return dataclasses.replace(composite, components=(dataclasses.replace(first, **changes), *rest))


@pytest.mark.parametrize(
    ("composite", "changed"),
    [
        pytest.param(
            _STACKED,
            lambda c: _first_component(c, zero_absent=not c.components[0].zero_absent),
            id="zero-absent",
        ),
        pytest.param(
            _STACKED,
            lambda c: _first_component(c, periods=YearPeriod(first=2000, last=None)),
            id="periods",
        ),
        pytest.param(_STACKED, lambda c: _first_component(c, bind={"x": "y"}), id="bind"),
        pytest.param(
            _STACKED,
            lambda c: _first_component(c, drop_unbound=frozenset({"x"})),
            id="drop-unbound",
        ),
        pytest.param(
            _SPLICED, lambda c: _first_component(c, basis=("amount", "Gross")), id="basis"
        ),
        pytest.param(
            _STACKED, lambda c: dataclasses.replace(c, components=c.components[:1]), id="components"
        ),
    ],
)
def test_the_composite_digest_moves_with_what_a_run_composes_by(composite, changed):
    digest = composite_digest(composite, index=_INDEX)
    assert composite_digest(changed(composite), index=_INDEX) != digest
    assert digest == declared_composite_digest(composite.provenance, index=_INDEX)


def test_a_provenance_no_composite_declares_has_no_declared_digest():
    assert declared_composite_digest("provenance/NotAComposite", index=_INDEX) is None


@pytest.mark.parametrize(
    ("provenance", "binds"),
    [
        pytest.param(None, False, id="unbound"),
        pytest.param({"ref": "OECD_DAC2A"}, False, id="table"),
        pytest.param({"ref": _DAC2A_BILATERAL.provenance}, True, id="composite"),
        pytest.param(
            {"refs": ["OECD_DAC2A", _DAC2A_BILATERAL.provenance]}, True, id="set-naming-one"
        ),
    ],
)
def test_binds_composite_reads_a_set_naming_one_as_a_composite(
    provenance: dict[str, object] | None, binds: bool
) -> None:
    facets = {} if provenance is None else {"provenance": provenance}
    assert binds_composite({"facets": facets}) is binds


@pytest.mark.parametrize(
    ("bound", "code"),
    [
        pytest.param(("provenance/Unbound",), "bound_table_undeclared", id="table-undeclared"),
        pytest.param(
            ("provenance/OECDDAC2A", "provenance/Other"), "several_bound_totals", id="two-totals"
        ),
    ],
)
def test_a_composite_binding_destinations_a_party_cannot_read_refuses(
    monkeypatch: pytest.MonkeyPatch, fresh_composite_reads: None, bound, code
):
    (source,) = scope_conventions.BILATERAL_SOURCES
    monkeypatch.setattr(
        scope_conventions,
        "BILATERAL_SOURCES",
        (source, dataclasses.replace(source, dataset="provenance/Other", rebound="OtherTotal")),
    )
    composite = dataclasses.replace(
        _DAC2A_BILATERAL,
        provenance="provenance/Bound",
        components=tuple(
            dataclasses.replace(_DAC2A_BILATERAL.components[0], role=f"part{at}", dataset=table)
            for at, table in enumerate(bound)
        ),
    )
    monkeypatch.setattr(composites_module, "DECLARED_COMPOSITES", {composite.provenance: composite})

    with pytest.raises(CompositeReadUndeclared) as refused:
        declared_composite_reads()

    assert (refused.value.code, refused.value.composite) == (code, composite.provenance)


@pytest.mark.parametrize(
    "window",
    [
        {"kind": "range", "start_year": 2000, "end_year": 2030, "include": ["partial"]},
        {"kind": "range", "start_year": 2000, "include": ["partial"]},
        {"kind": "all", "include": ["projected"]},
    ],
)
def test_clipping_a_window_to_a_components_periods_keeps_its_include(window):
    clipped = composites_module._clipped_window(window, YearPeriod(first=2010, last=2020))

    assert clipped is not None
    assert clipped["include"] == window["include"]
