"""The code index serves the declared quantities (`dfo_data_tools.indexes.code_index.model.types.Quantity`) and concepts
(`dfo_data_tools.indexes.code_index.model.types.Concept`) the export writes into it, and its code-to-code readers translate
one table's bound codes into another's (`CodeIndex.counterpart`)."""

from __future__ import annotations

import dataclasses
import gzip
import json
from collections.abc import Callable

import pytest

from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.declarations import CODE_SYSTEMS, QUANTITIES
from dfo_data_tools.indexes.code_index.model.declared_words import CONCEPTS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    Concept,
    ConceptMember,
    IndexFormatError,
    MemberCodes,
)
from dfo_data_tools.release.parts.declarations import DECLARATIONS, withhold_datasets
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, PRODUCTION_CODES, load_index

_CRS = "provenance/OECDCreditorReportingSystem"
_DAC1 = "provenance/OECDDAC1"
_DAC2A = "provenance/OECDDAC2A"
_DAC2B = "provenance/OECDDAC2B"
_IATI = "dataset/InternationalAidTransparencyInitiative"
_HUMANITARIAN = ("CRSPurposeCode720", "CRSPurposeCode730", "CRSPurposeCode740")
_LOAN_FINANCE = ("CRSTypeOfFinance420", "CRSTypeOfFinance430", "CRSTypeOfFinance500")


@pytest.fixture(scope="module")
def index() -> CodeIndex:
    return load_index(INDEX_FIXTURE)


def _document() -> dict:
    with gzip.open(INDEX_FIXTURE) as handle:
        return json.load(handle)


def test_the_recorded_index_serves_the_declared_quantities_and_concepts(index: CodeIndex):
    assert index.quantities == QUANTITIES
    assert index.concepts == CONCEPTS
    for quantity in QUANTITIES:
        assert set(quantity.datasets) <= index.datasets.keys(), quantity.id


def _production_codes() -> dict[str, str]:
    """The code rows of production's published code index (`PRODUCTION_CODES`), a graph that
    holds no IATI import and so no node IATI alone defines, such as the withdrawn finance
    type `CRSTypeOfFinance400`."""
    document = json.loads(PRODUCTION_CODES.read_text())
    return {dcid: system for system, dcids in document["codes"].items() for dcid in dcids}


@pytest.mark.parametrize("graph", ["dev", "production"])
def test_every_concept_member_names_a_code_each_recorded_graph_holds(index: CodeIndex, graph: str):
    """The export refuses a concept naming a code of an enumerated system that the graph does
    not hold (`dfo_data_tools.indexes.code_index.exchange.export_codes._check_concepts`), so each concept member must name codes
    that dev's graph (`INDEX_FIXTURE`), which holds IATI, holds, and the members production
    builds with, IATI withheld, must name codes production's graph holds. Production withholds
    IATI's `iatiTransactionType` with every member binding it, and the codes only IATI's
    ontology defines (`MemberCodes.dataset_codes`)."""
    if graph == "dev":
        codes = {row.dcid: row.code_system for row in index.codes}
        concepts = CONCEPTS
    else:
        codes = _production_codes()
        concepts = withhold_datasets(DECLARATIONS, ["IATI"]).concepts
        assert set(codes.values()) == {system.code_system for system in CODE_SYSTEMS} - {
            "iatiTransactionType"
        }
    for concept in concepts:
        for member in concept.members:
            for entry in member.codes:
                for dcid in entry.codes:
                    assert codes.get(dcid) == entry.code_system, (concept.id, dcid)


@pytest.mark.parametrize(
    ("withheld", "finance"),
    [
        pytest.param((), ("CRSTypeOfFinance400", *_LOAN_FINANCE), id="iati-held"),
        pytest.param(("IATI",), _LOAN_FINANCE, id="iati-withheld"),
    ],
)
def test_oda_loans_names_the_iati_loan_type_only_where_iati_is_held(
    withheld: tuple[str, ...], finance: tuple[str, ...]
):
    """IATI loans state finance types 410 and 411, children of the withdrawn type 400 that
    only IATI's ontology defines, so the CRS member of `oda_loans` names 400 where the release
    holds IATI and leaves it out where IATI is withheld."""
    concepts = withhold_datasets(DECLARATIONS, withheld).concepts
    (loans,) = (concept for concept in concepts if concept.id == "oda_loans")
    hash(loans)

    assert [member.bindings().get("crsTypeOfFinance") for member in loans.members] == [
        frozenset(finance),
        None,
    ]


@pytest.mark.parametrize(
    ("bindings", "dataset", "status", "target", "relation"),
    [
        pytest.param(
            {"crsTypeOfFlow": ["CRSTypeOfFlow10"]},
            _DAC2A,
            "counterpart",
            {"dac2aAidType": {"DAC2aAidType206"}},
            "exact",
            id="oda-crs-to-dac2a",
        ),
        pytest.param(
            {"dac2aAidType": ["DAC2aAidType206"]},
            _DAC1,
            "counterpart",
            {"dac1AidType": {"DAC1AidType1010"}},
            "exact",
            id="oda-dac2a-to-dac1",
        ),
        pytest.param(
            {"crsTypeOfFlow": ["CRSTypeOfFlow10"]},
            _IATI,
            "counterpart",
            {"crsTypeOfFlow": {"CRSTypeOfFlow10"}},
            "exact",
            id="oda-crs-to-iati-shares-the-code",
        ),
        pytest.param(
            {"crsTypeOfFlow": ["CRSTypeOfFlow10"]},
            _DAC2B,
            "absent",
            None,
            None,
            id="oda-crs-to-dac2b",
        ),
        pytest.param(
            {"dac2aAidType": ["DAC2aAidType216"]},
            _CRS,
            "counterpart",
            {"crsPurpose": set(_HUMANITARIAN)},
            "exact",
            id="humanitarian-dac2a-to-crs",
        ),
        pytest.param(
            {"crsPurpose": list(reversed(_HUMANITARIAN))},
            _DAC2A,
            "counterpart",
            {"dac2aAidType": {"DAC2aAidType216"}},
            "exact",
            id="humanitarian-crs-to-dac2a",
        ),
        pytest.param(
            {"dac2aAidType": ["DAC2aAidType216"]},
            _DAC1,
            "absent",
            None,
            None,
            id="humanitarian-dac2a-to-dac1",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode110"]},
            _DAC2A,
            "absent",
            None,
            None,
            id="education-crs-to-dac2a",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode110"]},
            _IATI,
            "counterpart",
            {"crsPurpose": {"CRSPurposeCode110"}},
            "exact",
            id="education-crs-to-iati",
        ),
        pytest.param(
            {"dac2aAidType": ["DAC2aAidType201"]},
            _CRS,
            "counterpart",
            {"crsTypeOfFlow": {"CRSTypeOfFlow10"}, "crsTypeOfFinance": {"CRSTypeOfFinance100"}},
            "narrower",
            id="oda-grants-dac2a-to-crs-spans-two-systems",
        ),
        pytest.param(
            {"dac2aAidType": ["DAC2aAidType218"]},
            _IATI,
            "counterpart",
            {
                "crsTypeOfFlow": {"CRSTypeOfFlow10"},
                "crsTypeOfFinance": {"CRSTypeOfFinance400", *_LOAN_FINANCE},
            },
            "narrower",
            id="oda-loans-dac2a-to-iati-reads-the-iati-loan-type",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode600"]},
            _DAC2A,
            "counterpart",
            {"dac2aAidType": {"DAC2aAidType255"}},
            "narrower",
            id="debt-relief-crs-to-dac2a",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode930"]},
            _DAC2A,
            "undeclared",
            None,
            None,
            id="refugees-crs-to-dac2a-undeclared",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode720"]},
            _DAC2A,
            "undeclared",
            None,
            None,
            id="one-humanitarian-purpose-reads-as-no-concept",
        ),
    ],
)
def test_bound_codes_translate_to_the_target_tables_counterpart(
    index: CodeIndex, bindings, dataset, status, target, relation
):
    found = index.counterpart(bindings, dataset=dataset)

    assert found.status == status
    assert found.relation == relation
    assert (found.target.bindings() if found.target else None) == target


def test_an_absence_and_an_undeclared_pair_say_which_concept_they_read(index: CodeIndex):
    absent = index.counterpart({"crsTypeOfFlow": ["CRSTypeOfFlow10"]}, dataset=_DAC2B)
    declared_elsewhere = index.counterpart({"crsPurpose": ["CRSPurposeCode930"]}, dataset=_DAC2A)
    no_concept = index.counterpart({"crsPurpose": ["CRSPurposeCode720"]}, dataset=_DAC2A)

    assert absent.concept is not None and absent.concept.id == "oda"
    assert declared_elsewhere.concept is not None
    assert declared_elsewhere.concept.id == "refugees_in_donor"
    assert no_concept.concept is None


def test_a_member_spanning_two_code_systems_binds_as_one(index: CodeIndex):
    grants = {
        "crsTypeOfFlow": ["CRSTypeOfFlow10"],
        "crsTypeOfFinance": ["CRSTypeOfFinance100"],
        "crsPurpose": list(_HUMANITARIAN),
    }
    standard_grant = {
        "crsTypeOfFlow": ["CRSTypeOfFlow10"],
        "crsTypeOfFinance": ["CRSTypeOfFinance110"],
    }

    assert index.concept_bindings(grants) == (
        {"crsPurpose": frozenset(_HUMANITARIAN)},
        {
            "crsTypeOfFinance": frozenset({"CRSTypeOfFinance100"}),
            "crsTypeOfFlow": frozenset({"CRSTypeOfFlow10"}),
        },
    )
    assert index.concept_bindings(standard_grant) == (
        {"crsTypeOfFinance": frozenset({"CRSTypeOfFinance110"})},
        {"crsTypeOfFlow": frozenset({"CRSTypeOfFlow10"})},
    )


@pytest.mark.parametrize(
    ("code", "ancestor", "within"),
    [
        ("DAC2aAidType216", "DAC2aAidType206", True),
        ("DAC2aAidType201", "DAC2aAidType206", True),
        ("DAC2aAidType212", "DAC2aAidType206", True),
        ("DAC2aAidType206", "DAC2aAidType216", False),
        ("DAC2aAidType216", "DAC2aAidType216", False),
        ("DAC2aAidType216", "DAC2aAidType201", False),
    ],
)
def test_code_within_reads_graph_parents_and_declared_nestings(
    index: CodeIndex, code: str, ancestor: str, within: bool
):
    assert index.code_within(code, ancestor) is within


def test_iati_transaction_types_are_table_local(index: CodeIndex):
    assert index.is_table_local("iatiTransactionType")
    assert not index.is_table_local("crsPurpose")


def test_the_loader_serves_a_quantity_with_the_datasets_the_index_declares():
    flows = QUANTITIES[0]
    index = parse_index(
        _document(),
        source="fixture",
        quantities=(
            dataclasses.replace(flows, datasets=(_CRS, "provenance/Unknown", _IATI)),
            dataclasses.replace(flows, id="lonely", datasets=(_DAC2A, "provenance/Gone")),
        ),
    )

    assert [quantity.datasets for quantity in index.quantities] == [(_CRS, _IATI)]
    assert index.quantities[0].scopes == {}
    assert index.quantities[0].caveats == {_IATI: ("overlapping_reporters",)}


def _concept_states_a_system_twice() -> dict:
    oda = CONCEPTS[0]
    return {"concepts": (dataclasses.replace(oda, absent=(*oda.absent, "crsTypeOfFlow")),)}


def _two_concepts_bind_the_same_codes() -> dict:
    return {"concepts": (CONCEPTS[0], dataclasses.replace(CONCEPTS[0], id="oda_again"))}


def _bindings_equal_once_stripped() -> dict:
    """Two concepts whose bindings differ only by a code an absent dataset alone defines."""
    entry = MemberCodes(
        "crsTypeOfFinance",
        ("CRSTypeOfFinance400", *_LOAN_FINANCE),
        dataset_codes=(("dataset/NotHeld", ("CRSTypeOfFinance400",)),),
    )
    return {
        "concepts": (
            Concept(id="with_400", members=(ConceptMember((entry,)),)),
            Concept(
                id="without_400",
                members=(ConceptMember((MemberCodes("crsTypeOfFinance", _LOAN_FINANCE),)),),
            ),
        )
    }


def _quantity_scoped_to_no_concept() -> dict:
    return {"quantities": (dataclasses.replace(QUANTITIES[0], scopes={_DAC2A: "no_such"}),)}


def _quantities_share_a_dataset() -> dict:
    return {"quantities": (QUANTITIES[0], dataclasses.replace(QUANTITIES[0], id="again"))}


@pytest.mark.parametrize(
    "declarations",
    [
        _concept_states_a_system_twice,
        _two_concepts_bind_the_same_codes,
        _bindings_equal_once_stripped,
        _quantity_scoped_to_no_concept,
        _quantities_share_a_dataset,
    ],
    ids=[
        "system-stated-twice",
        "same-binding",
        "same-binding-once-stripped",
        "unknown-scope",
        "shared-dataset",
    ],
)
def test_the_loader_refuses_malformed_declarations(declarations: Callable[[], dict]):
    with pytest.raises(IndexFormatError):
        parse_index(_document(), source="fixture", **declarations())


def test_the_loader_drops_a_member_or_nesting_naming_a_code_the_release_lacks(
    caplog: pytest.LogCaptureFixture,
):
    """A deploy whose declarations name a code the served release predates keeps serving:
    the member reads as undeclared and the nesting as absent, each logged."""
    missing = ConceptMember(codes=(MemberCodes("dac2aAidType", ("DAC2aAidTypeMissing",)),))
    refugees = next(concept for concept in CONCEPTS if concept.id == "refugees_in_donor")
    concepts = tuple(
        dataclasses.replace(concept, members=(*concept.members, missing))
        if concept is refugees
        else concept
        for concept in CONCEPTS
    )
    code_systems = tuple(
        dataclasses.replace(
            config,
            nested_within=(
                ("DAC2aAidType216", "DAC2aAidType206"),
                ("DAC2aAidTypeMissing", "DAC2aAidType206"),
            ),
        )
        if config.code_system == "dac2aAidType"
        else config
        for config in CODE_SYSTEMS
    )

    with caplog.at_level("WARNING", logger="dfo_data_tools.indexes.code_index.exchange.loader"):
        index = parse_index(
            _document(),
            source="fixture",
            concepts=concepts,
            code_systems=code_systems,
        )

    served = index.concept("refugees_in_donor")
    assert served is not None and served.members == refugees.members
    found = index.counterpart({"crsPurpose": ["CRSPurposeCode930"]}, dataset=_DAC2A)
    assert found.status == "undeclared"
    assert index.code_within("DAC2aAidType216", "DAC2aAidType206")
    assert index.declarations["dac2aAidType"].nested_within == (
        ("DAC2aAidType216", "DAC2aAidType206"),
    )
    assert "DAC2aAidTypeMissing" in caplog.text and "refugees_in_donor" in caplog.text


def test_the_loader_serves_a_member_less_the_codes_only_an_absent_dataset_defines():
    """An index holding no row of the dataset whose ontology alone defines a code serves the
    member without that code, as production's index, which holds no IATI, serves `oda_loans`
    without `CRSTypeOfFinance400`."""
    absent = "dataset/NotHeld"
    concepts = tuple(
        dataclasses.replace(
            concept,
            members=tuple(
                dataclasses.replace(
                    member,
                    codes=tuple(
                        dataclasses.replace(
                            entry, dataset_codes=((absent, ("CRSTypeOfFinance400",)),)
                        )
                        if entry.dataset_codes
                        else entry
                        for entry in member.codes
                    ),
                )
                for member in concept.members
            ),
        )
        for concept in CONCEPTS
    )

    index = parse_index(_document(), source="fixture", concepts=concepts)

    loans = index.concept("oda_loans")
    assert loans is not None
    assert [member.bindings().get("crsTypeOfFinance") for member in loans.members] == [
        frozenset(_LOAN_FINANCE),
        None,
    ]
