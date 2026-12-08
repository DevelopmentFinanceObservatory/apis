"""Pins the declarations a release is built with when opt-in datasets are withheld
(`dfo_data_tools.release.parts.declarations.withhold_datasets`).

The build runs on the recorded slice (`tests.data_tools.release.recorded`), whose graph holds no IATI
node, member or transaction type, under the slice's declarations with IATI and its
`iatiTransactionType` system declared as `DECLARATIONS` declares them, as production's graph
stood when its import did not yet hold IATI.
"""

from __future__ import annotations

import dataclasses
import gzip
import json

import pyarrow as pa
import pytest

from dfo_data_tools.indexes.code_index.model.declarations import (
    KindOverride,
    WholePopulationTotal,
    WholeWindow,
)
from dfo_data_tools.indexes.code_index.model.types import (
    Concept,
    ConceptMember,
    MemberCodes,
    PartlyStatedValue,
    Quantity,
    WholeTotalSet,
)
from dfo_data_tools.release.format import conform_part
from dfo_data_tools.release.parts.declarations import (
    DECLARATIONS,
    Declarations,
    WithholdRefused,
    withhold_datasets,
)
from dfo_data_tools.release.parts.dfo import WITHHELD_SYSTEM_COVERED, build_dfo_parts, dfo_inputs
from dfo_data_tools.release.parts.platform import PlatformRefusal
from tests.data_tools.release.recorded import (
    IATI_MEMBER,
    IATI_VARIABLE,
    SLICE_BASE_PARTIES,
    iati_platform_parts,
    slice_declarations_with_iati,
    slice_platform_parts,
)

_IATI = "dataset/InternationalAidTransparencyInitiative"
_CRS = "provenance/OECDCreditorReportingSystem"
_IMPUTED = "provenance/ONEImputedMultilateralSectors"
_CRDF = "provenance/OECDClimateRelatedDevelopmentFinance"
_WEO = "provenance/IMFWorldEconomicOutlook"
_TRANSACTION_TYPE = "iatiTransactionType"


def test_a_graph_without_iati_builds_with_iati_withheld() -> None:
    declarations = withhold_datasets(slice_declarations_with_iati(), ["IATI"])

    built = build_dfo_parts(dfo_inputs(slice_platform_parts(), declarations), SLICE_BASE_PARTIES)
    document = json.loads(gzip.decompress(built.code_index_blocks))

    assert {row["id"] for row in document["datasets"]} == {_CRS, _IMPUTED}
    assert {row["code_system"] for row in document["declarations"]} == {"crsTypeOfFlow"}
    assert {row["code_system"] for row in document["codes"]} == {"crsTypeOfFlow"}
    assert built.declarations == declarations.declarations_json()


@pytest.mark.parametrize(
    "observed",
    [
        pytest.param(True, id="covered-iati-series"),
        pytest.param(False, id="unobserved-statvar-on-a-provisional-code"),
    ],
)
def test_a_graph_holding_iati_builds_with_iati_wholly_withheld(observed: bool) -> None:
    """IATI withheld leaves its members' series and every StatVar binding its transaction type
    out of the build, whatever the graph holds: here a member publishing a copy of a CRS
    StatVar that the CRS spine reaches through their shared flow code."""
    declarations = withhold_datasets(slice_declarations_with_iati(), ["IATI"])

    built = build_dfo_parts(
        dfo_inputs(iati_platform_parts(observed=observed), declarations), SLICE_BASE_PARTIES
    )
    document = json.loads(gzip.decompress(built.code_index_blocks))

    assert {row["id"]: row["members"] for row in document["datasets"]} == {
        _CRS: [_CRS],
        _IMPUTED: [_IMPUTED],
    }
    assert IATI_VARIABLE not in {row["dcid"] for row in document["statvars"]}
    published = {entry["dataset"] for row in document["parties"] for entry in row["published"]}
    assert IATI_MEMBER not in published


def test_a_kept_dataset_covering_a_statvar_of_a_removed_system_refuses() -> None:
    parts = iati_platform_parts(observed=True)
    parts = dataclasses.replace(
        parts,
        facets=conform_part(
            pa.Table.from_pylist(
                [
                    {**row, "provenance": _CRS} if row["facet_id"] == "iati-probe" else row
                    for row in parts.facets.to_pylist()
                ]
            ),
            name="facets",
        ),
    )
    declarations = withhold_datasets(slice_declarations_with_iati(), ["IATI"])

    with pytest.raises(PlatformRefusal) as refused:
        dfo_inputs(parts, declarations)

    assert (refused.value.code, refused.value.detail_code, refused.value.rows) == (
        "code_index_export_refused",
        WITHHELD_SYSTEM_COVERED,
        ((IATI_VARIABLE, "iatiTransactionType", _CRS),),
    )


def test_a_graph_without_iati_refuses_while_iati_is_declared() -> None:
    with pytest.raises(PlatformRefusal) as refused:
        build_dfo_parts(
            dfo_inputs(slice_platform_parts(), slice_declarations_with_iati()), SLICE_BASE_PARTIES
        )

    assert refused.value.code == "code_index_export_refused"


def test_withholding_iati_removes_what_iati_alone_declares() -> None:
    withheld = withhold_datasets(DECLARATIONS, ["dataset/InternationalAidTransparencyInitiative"])

    systems = {config.code_system: config for config in withheld.code_systems}
    assert [dataset.id for dataset in withheld.datasets] == [
        dataset.id for dataset in DECLARATIONS.datasets if dataset.id != _IATI
    ]
    assert systems.keys() == {config.code_system for config in DECLARATIONS.code_systems} - {
        _TRANSACTION_TYPE
    }
    assert not any(_IATI in config.declared_by_every_statvar_of for config in systems.values())
    # The CRS states a modality on its newer StatVars, so the system stays though IATI alone
    # states it on every one.
    assert systems["crsCooperationModality"].declared_by_every_statvar_of == ()
    ((quantity, before),) = zip(withheld.quantities, DECLARATIONS.quantities, strict=True)
    assert quantity.datasets == tuple(d for d in before.datasets if d != _IATI)
    assert _IATI not in quantity.caveats
    changed = [
        b.id for a, b in zip(withheld.concepts, DECLARATIONS.concepts, strict=True) if a != b
    ]
    assert changed == ["oda_loans"]


def test_withholding_prunes_each_declaration_scoped_to_the_withheld_dataset() -> None:
    window = WholeWindow(("official",), None)
    declarations = dataclasses.replace(
        slice_declarations_with_iati(),
        party_kind_overrides={
            "IATIOnly": KindOverride("total", "r", datasets=frozenset({_IATI})),
            "Both": KindOverride(
                "total", "r", datasets=frozenset({_IATI, _CRS}), reviewed=frozenset({_IATI, _CRS})
            ),
        },
        whole_totals={
            "IATIWhole": WholePopulationTotal("origin", {_IATI: window}, "r"),
            "BothWhole": WholePopulationTotal("origin", {_IATI: window, _CRS: window}, "r"),
        },
        whole_total_sets=(
            WholeTotalSet("iati", "origin", ("IATIWhole", "BothWhole")),
            WholeTotalSet("both", "origin", ("BothWhole",)),
        ),
        partly_stated_values=(
            PartlyStatedValue(_IATI, "p", "v"),
            PartlyStatedValue(_CRS, "p", "v"),
        ),
        source_code_units={(_IATI, "X"): "USD", (_CRS, "X"): "USD"},
        concepts=(
            Concept(
                id="iati_only",
                members=(ConceptMember((MemberCodes(_TRANSACTION_TYPE, ("T3",)),)),),
            ),
            Concept(
                id="shared",
                members=(
                    ConceptMember((MemberCodes("crsTypeOfFlow", ("F10",)),)),
                    ConceptMember((MemberCodes(_TRANSACTION_TYPE, ("T3",)),)),
                ),
                absent=(_TRANSACTION_TYPE, "dac2bAidType"),
            ),
            Concept(
                id="iati_codes_only",
                members=(ConceptMember((_tied("crsTypeOfFinance", "L400", tied=1),)),),
            ),
            Concept(
                id="partly_iati_codes",
                members=(
                    ConceptMember((_tied("crsTypeOfFinance", "L400", "L420", tied=1),)),
                    ConceptMember(
                        (MemberCodes("crsTypeOfFlow", ("F10",)), _tied("crsPurpose", "P1", tied=1))
                    ),
                ),
            ),
        ),
    )

    withheld = withhold_datasets(declarations, ["IATI"])

    assert withheld.party_kind_overrides == {
        "Both": KindOverride("total", "r", datasets=frozenset({_CRS}), reviewed=frozenset({_CRS}))
    }
    assert withheld.whole_totals == {
        "BothWhole": WholePopulationTotal("origin", {_CRS: window}, "r")
    }
    assert withheld.whole_total_sets == (WholeTotalSet("both", "origin", ("BothWhole",)),)
    assert withheld.partly_stated_values == (PartlyStatedValue(_CRS, "p", "v"),)
    assert withheld.source_code_units == {(_CRS, "X"): "USD"}
    assert withheld.concepts == (
        Concept(
            id="shared",
            members=(ConceptMember((MemberCodes("crsTypeOfFlow", ("F10",)),)),),
            absent=("dac2bAidType",),
        ),
        Concept(
            id="partly_iati_codes",
            members=(ConceptMember((MemberCodes("crsTypeOfFinance", ("L420",)),)),),
        ),
    )


def _tied(code_system: str, *codes: str, tied: int) -> MemberCodes:
    """An entry binding `codes`, the first `tied` of which only IATI defines."""
    return MemberCodes(code_system, codes, dataset_codes=((_IATI, codes[:tied]),))


def _invariant_on_transaction_type(declarations: Declarations) -> Declarations:
    return dataclasses.replace(
        declarations,
        datasets=tuple(
            dataclasses.replace(dataset, invariants={_TRANSACTION_TYPE: "T3"})
            if dataset.id == _IMPUTED
            else dataset
            for dataset in declarations.datasets
        ),
    )


def _scope_on_a_transaction_type_concept(declarations: Declarations) -> Declarations:
    return dataclasses.replace(
        declarations,
        concepts=(
            Concept(
                id="transacted",
                members=(ConceptMember((MemberCodes(_TRANSACTION_TYPE, ("T3",)),)),),
            ),
        ),
        quantities=(
            Quantity(
                id="flows",
                stat_type="measuredValue",
                denominator=None,
                measured_properties=("amount",),
                population_types=("FinancialFlow",),
                datasets=(_CRS, _IMPUTED, _IATI),
                scopes={_CRS: "transacted"},
            ),
        ),
    )


@pytest.mark.parametrize(
    ("names", "change", "named"),
    [
        pytest.param([_CRS], None, _CRS, id="core-dataset"),
        pytest.param(["provenance/Nowhere"], None, "provenance/Nowhere", id="undeclared"),
        pytest.param([_WEO], None, _WEO, id="listed-dataset"),
        pytest.param([_IMPUTED], None, _IMPUTED, id="read-by-a-composite"),
        pytest.param(
            ["IATI"], _invariant_on_transaction_type, _TRANSACTION_TYPE, id="system-still-named"
        ),
        pytest.param(
            ["IATI"], _scope_on_a_transaction_type_concept, "transacted", id="concept-still-scoped"
        ),
    ],
)
def test_withholding_refuses_what_a_release_must_hold(names, change, named) -> None:
    declarations = (
        slice_declarations_with_iati() if change is None else change(slice_declarations_with_iati())
    )
    declarations = dataclasses.replace(declarations, listed_datasets=(_WEO,))

    with pytest.raises(WithholdRefused, match=named):
        withhold_datasets(declarations, names)


def test_the_declarations_hash_moves_with_the_datasets_withheld() -> None:
    assert withhold_datasets(DECLARATIONS, []) is DECLARATIONS
    hashes = {
        DECLARATIONS.declarations_hash(),
        withhold_datasets(DECLARATIONS, ["IATI"]).declarations_hash(),
        withhold_datasets(DECLARATIONS, ["IATI", _CRDF]).declarations_hash(),
    }
    assert len(hashes) == 3
