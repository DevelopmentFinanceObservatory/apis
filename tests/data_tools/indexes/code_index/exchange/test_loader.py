"""`load_index` reads the committed fixture into a `CodeIndex` with the
right shape and counts, and refuses a malformed document rather than
constructing a partial index."""

from __future__ import annotations

import gzip
import json

import pytest

from dfo_data_tools.indexes.code_index.exchange.loader import parse_measure_axes
from dfo_data_tools.indexes.code_index.model.five_tuples import (
    CrossSystemParent,
    CyclicParent,
    DuplicateDcid,
    InvalidDeclaredDefault,
    UnknownPartyParent,
)
from dfo_data_tools.indexes.code_index.model.query import (
    CodeIndex,
)
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET, IndexFormatError
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index, load_measure_axes


def test_loads_the_fixture_into_a_code_index(code_index: CodeIndex):
    assert isinstance(code_index, CodeIndex)
    assert len(code_index.codes) == 398
    assert len(code_index.statvars) == 9


def test_stamp_and_declarations_round_trip(code_index: CodeIndex):
    assert code_index.stamp.graph_endpoint == "https://dev.example/core/api"
    assert code_index.stamp.code_counts["crsPurpose"] == 289
    assert set(code_index.declarations) == {
        "crsPurpose",
        "crsTypeOfFinance",
        "crsCooperationModality",
        "crsTypeOfFlow",
    }


def test_declarations_carry_the_plain_name_and_graph_id_the_export_stamped(
    code_index: CodeIndex,
):
    assert {
        code_system: (declaration.plain_name, declaration.enum_dcid)
        for code_system, declaration in code_index.declarations.items()
    } == {
        "crsPurpose": ("sector", "CRSPurposeCodeEnum"),
        "crsTypeOfFinance": ("instrument", "CRSTypeOfFinanceEnum"),
        "crsCooperationModality": ("modality", "CRSCooperationModalityEnum"),
        "crsTypeOfFlow": ("flow", "CRSTypeOfFlowEnum"),
    }


def test_the_fixture_index_declares_a_plain_name_and_graph_id_for_every_code_system():
    index = load_index(INDEX_FIXTURE)
    for declaration in index.declarations.values():
        assert declaration.plain_name
        assert declaration.enum_dcid
    assert index.declarations["crsPurpose"].enum_dcid == "CRSPurposeCodeEnum"


def test_the_fixture_index_labels_the_flow_type_and_netting_basis_axes():
    labels = {axis.axis: axis.label for axis in load_measure_axes(INDEX_FIXTURE).axes}
    assert labels["financialFlowType"] == "flow type"
    assert labels["nettingBasis"] == "netting basis"


def test_the_fixture_index_defines_every_measure_label_and_noun_and_reads_code_definitions():
    measure_index = load_measure_axes(INDEX_FIXTURE)
    undefined = [
        label.label
        for label in (*measure_index.partition_labels, *measure_index.nouns)
        if not label.definition
    ]
    assert undefined == []
    grant = load_index(INDEX_FIXTURE).code_by_dcid("CRSTypeOfFinance110")
    assert grant is not None
    assert grant.definition


def test_the_fixture_index_loads_and_agrees_with_its_own_stamp():
    # The stamped counts catch truncated exports that still parse as JSON.
    index = load_index(INDEX_FIXTURE)

    assert sum(index.stamp.code_counts.values()) == len(index.codes)
    assert index.stamp.statvar_shape_counts == {
        system: sum(system in row.constraint_properties for row in index.statvars)
        for system in index.declarations
    }
    assert all(
        any(system in row.constraint_properties for system in index.declarations)
        for row in index.statvars
    )
    assert index.codes
    assert index.statvars


def test_reads_a_gzipped_export_identically_to_a_plain_one(tmp_path, code_index: CodeIndex):
    # Compress the same fixture to isolate gzip detection and decompression from parsing.
    compressed = tmp_path / "index.json.gz"
    compressed.write_bytes(gzip.compress(FIXTURE_PATH.read_bytes()))

    from_gzip = load_index(compressed)

    assert from_gzip.stamp == code_index.stamp
    assert from_gzip.codes == code_index.codes
    assert from_gzip.statvars == code_index.statvars
    assert from_gzip.declarations == code_index.declarations


def test_reads_a_gzipped_export_whose_name_does_not_say_so(tmp_path):
    # Gzip detection uses content, so a `.json` filename still loads.
    misnamed = tmp_path / "index.json"
    misnamed.write_bytes(gzip.compress(FIXTURE_PATH.read_bytes()))

    assert len(load_index(misnamed).codes) == 398


@pytest.mark.parametrize(
    ("block", "key"), [("stamp", "content_hash"), ("declarations", "enum_dcid")]
)
def test_refuses_a_document_missing_a_required_key(tmp_path, block, key):
    payload = json.loads(FIXTURE_PATH.read_text())
    rows = payload[block] if isinstance(payload[block], list) else [payload[block]]
    del rows[0][key]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(IndexFormatError):
        load_index(broken)


_CRS = "provenance/OECDCreditorReportingSystem"
_DAC2A = "provenance/OECDDAC2A"
_DAC2B = "provenance/OECDDAC2B"


def _scoped_party(**fields: object) -> dict[str, object]:
    """A `parties` row for a trust fund the CRS and DAC2A publish, with `fields` over it."""
    return {
        "dcid": "IMFConcessionalTrustFunds",
        "kind": "party",
        "party_class": "official",
        "totals": None,
        "types": [],
        "published": [{"dataset": _CRS, "axis": "origin"}, {"dataset": _DAC2A, "axis": "origin"}],
        **fields,
    }


@pytest.mark.parametrize(
    ("party_types", "parties", "error", "message"),
    [
        ([{"type": "DACGroup", "kind": "aggregate"}], [], IndexFormatError, "aggregate"),
        (
            [{"type": "Country", "kind": "party"}, {"type": "Country", "kind": None}],
            [],
            IndexFormatError,
            "more than once",
        ),
        (
            [],
            [{"dcid": "X", "kind": "aggregate", "totals": None, "types": [], "published": []}],
            IndexFormatError,
            "aggregate",
        ),
        ([], [{"dcid": "X", "kind": "party", "totals": None}], IndexFormatError, "no `published`"),
        (
            [],
            [{"dcid": "X", "kind": "party", "totals": None, "published": []}],
            IndexFormatError,
            "no `types`",
        ),
        ([], [_scoped_party(types="Country")], IndexFormatError, "not a list of strings"),
        ([], [_scoped_party(types=None)], IndexFormatError, "not a list of strings"),
        ([], [_scoped_party(types=["Country", 1])], IndexFormatError, "not a list of strings"),
        (
            [],
            [{"dcid": "X", "kind": "party", "totals": None, "published": [], "datasets": []}],
            IndexFormatError,
            "release format 1",
        ),
        (
            [],
            [{"dcid": "X", "kind": "party", "totals": None, "published": [], "axes": ["origin"]}],
            IndexFormatError,
            "release format 1",
        ),
        (
            [],
            [
                {
                    "dcid": "X",
                    "kind": "party",
                    "totals": None,
                    "types": [],
                    "published": [{"dataset": "provenance/P", "axis": "recipient"}],
                }
            ],
            IndexFormatError,
            "recipient",
        ),
        (
            [],
            [
                {
                    "dcid": "country/FRA",
                    "kind": "party",
                    "totals": "europe",
                    "types": [],
                    "published": [],
                }
            ],
            IndexFormatError,
            "only a total",
        ),
        (
            [],
            [
                {
                    "dcid": "DACAfrica",
                    "kind": "total",
                    "totals": "africa",
                    "types": [],
                    "published": [],
                },
                {
                    "dcid": "DACAfrica",
                    "kind": "total",
                    "totals": None,
                    "types": [],
                    "published": [],
                },
            ],
            DuplicateDcid,
            "DACAfrica",
        ),
        (
            [],
            [
                {
                    "dcid": "DACCountriesTotal",
                    "kind": "total",
                    "totals": None,
                    "sums_members": False,
                    "types": [],
                    "published": [],
                }
            ],
            IndexFormatError,
            "claims no sum",
        ),
        (
            [],
            [
                {
                    "dcid": "DACAfrica",
                    "kind": "total",
                    "totals": "africa",
                    "residuals": ["DACAfricaUnallocated"],
                    "sums_members": False,
                    "types": [],
                    "published": [],
                }
            ],
            IndexFormatError,
            "claims no sum",
        ),
        (
            [],
            [_scoped_party(dataset_kinds=[{"dataset": _DAC2A, "kind": "party"}])],
            IndexFormatError,
            "other than the row's kind",
        ),
        (
            [],
            [_scoped_party(dataset_kinds=[{"dataset": _DAC2B, "kind": "total"}])],
            IndexFormatError,
            "does not publish it",
        ),
        (
            [],
            [
                _scoped_party(
                    dataset_kinds=[
                        {"dataset": _DAC2A, "kind": "total"},
                        {"dataset": _CRS, "kind": "total"},
                    ]
                )
            ],
            IndexFormatError,
            "every dataset that publishes it",
        ),
        (
            [],
            [
                _scoped_party(
                    kind="total",
                    party_class=None,
                    totals="groups/IMF",
                    dataset_kinds=[{"dataset": _CRS, "kind": "party"}],
                )
            ],
            IndexFormatError,
            "total in every dataset",
        ),
        (
            [],
            [
                _scoped_party(
                    kind="total",
                    party_class="official",
                    dataset_kinds=[{"dataset": _CRS, "kind": "party"}],
                    whole=[{"dataset": _CRS, "covers": ["official"]}],
                )
            ],
            IndexFormatError,
            "where it takes the kind 'party'",
        ),
        ([], [_scoped_party(parent="Unknown")], UnknownPartyParent, "no party row holds"),
        ([], [_scoped_party(parent="")], IndexFormatError, "not a dcid"),
        ([], [_scoped_party(parent=["country/GBR"])], IndexFormatError, "not a dcid"),
        (
            [],
            [_scoped_party(parent="IMFConcessionalTrustFunds")],
            CyclicParent,
            "party parent relation forms a cycle",
        ),
        (
            [],
            [
                _scoped_party(dcid="A", parent="B"),
                _scoped_party(dcid="B", parent="A"),
            ],
            CyclicParent,
            "party parent relation forms a cycle",
        ),
    ],
    ids=[
        "type-kind",
        "type-twice",
        "party-kind",
        "published-missing",
        "types-missing",
        "types-a-string",
        "types-null",
        "types-not-strings",
        "legacy-datasets",
        "legacy-axes",
        "party-axis",
        "group-on-a-party",
        "party-twice",
        "no-sum-without-a-group",
        "no-sum-beside-residuals",
        "dataset-kind-equal-to-kind",
        "dataset-kind-unpublished",
        "dataset-kind-everywhere",
        "dataset-kind-on-a-group",
        "whole-where-not-a-total",
        "parent-unknown",
        "parent-empty",
        "parent-a-list",
        "parent-self",
        "parent-cycle",
    ],
)
def test_refuses_a_malformed_party_declaration(tmp_path, party_types, parties, error, message):
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["party_types"] = party_types
    payload["parties"] = parties
    broken = tmp_path / "parties.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(error, match=message):
        load_index(broken)


def test_a_party_on_both_axes_counts_on_each_only_where_a_dataset_publishes_it_there(tmp_path):
    """A private provider published as a donor in the CRS and a recipient in DAC2A, as IDA is
    an origin in one table and a destination in another: each `(dataset, axis)` pair reads as
    published and the crossed pairs do not, and a side's classes follow the pairs."""
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["party_types"] = []
    payload["parties"] = [
        {
            "dcid": "Gates",
            "kind": "party",
            "party_class": "private",
            "totals": None,
            "types": [],
            "published": [
                {"dataset": _CRS, "axis": "origin"},
                {"dataset": _DAC2A, "axis": "destination"},
            ],
        }
    ]
    document = tmp_path / "parties.json"
    document.write_text(json.dumps(payload))

    index = load_index(document)
    row = index.parties["Gates"]

    assert [
        row.publishes(axis, datasets)
        for axis, datasets in [
            ("origin", {_CRS}),
            ("destination", {_DAC2A}),
            ("origin", {_DAC2A}),
            ("destination", {_CRS}),
            ("origin", ANY_DATASET),
            ("origin", set()),
        ]
    ] == [True, True, False, False, True, False]
    assert {side for side, classes in index.side_classes.items() if "private" in classes} == {
        ("origin", _CRS),
        ("destination", _DAC2A),
    }
    with pytest.raises(ValueError, match="not on one axis"):
        row.sole_axis()


@pytest.mark.parametrize(
    ("block", "value", "message"),
    [
        ("measure_classes", [{"class": "incidence", "pattern": "(new"}], "does not compile"),
        (
            "measure_classes",
            [{"class": "prevalence", "pattern": "living", "fallback": "yes"}],
            "not a boolean",
        ),
        ("variable_aliases", {"GNI": "gross national income"}, "lowercase"),
        ("variable_aliases", {"gni": ""}, "expands to"),
        ("slot_plain_names", {"dacTypeOfFinance": " type of finance"}, "plain name"),
        (
            "stat_type_words",
            [{"pattern": "(growth", "stat_type": "growthRate"}],
            "does not compile",
        ),
    ],
    ids=["pattern", "fallback", "alias-case", "alias-empty", "slot-name", "stat-type-pattern"],
)
def test_refuses_a_malformed_authored_block(tmp_path, block, value, message):
    payload = json.loads(FIXTURE_PATH.read_text())
    payload[block] = value
    broken = tmp_path / "authored.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(IndexFormatError, match=message):
        load_index(broken)


def test_refuses_a_no_vocabulary_term_that_is_not_lowercase(tmp_path):
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["declarations"][0]["no_vocabulary_terms"] = ["Non-concessional"]
    broken = tmp_path / "terms.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(IndexFormatError, match="no_vocabulary_terms"):
        load_index(broken)


def test_refuses_a_duplicate_code_dcid(tmp_path):
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["codes"].append(dict(payload["codes"][0]))
    broken = tmp_path / "dup.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(DuplicateDcid):
        load_index(broken)


def test_refuses_a_duplicate_statvar_dcid(tmp_path):
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["statvars"].append(dict(payload["statvars"][0]))
    broken = tmp_path / "dup_sv.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(DuplicateDcid):
        load_index(broken)


def test_refuses_a_code_that_is_its_own_parent(tmp_path):
    # A self-parent would keep the breadth-first descendants walk alive indefinitely.
    payload = json.loads(FIXTURE_PATH.read_text())
    for row in payload["codes"]:
        if row["dcid"] == "CRSPurposeCode120":
            row["parent"] = "CRSPurposeCode120"
    broken = tmp_path / "self_parent.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(CyclicParent):
        load_index(broken)


def test_refuses_a_parent_cycle_between_two_codes(tmp_path):
    # CRSPurposeCode121 is CRSPurposeCode120's child, so this link closes a two-code cycle.
    payload = json.loads(FIXTURE_PATH.read_text())
    for row in payload["codes"]:
        if row["dcid"] == "CRSPurposeCode120":
            row["parent"] = "CRSPurposeCode121"
    broken = tmp_path / "cycle.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(CyclicParent):
        load_index(broken)


def test_load_index_refuses_a_parent_from_a_different_code_system(tmp_path):
    """#852: `parent` names a `specializationOf` row in the child's code system.

    The cross-system target is otherwise valid, isolating the code-system check."""
    payload = json.loads(FIXTURE_PATH.read_text())
    for row in payload["codes"]:
        if row["dcid"] == "CRSPurposeCode11110":
            row["parent"] = "CRSTypeOfFinance110"
    broken = tmp_path / "cross_system_parent.json"
    broken.write_text(json.dumps(payload))
    with pytest.raises(CrossSystemParent) as excinfo:
        load_index(broken)
    assert "CRSPurposeCode11110" in str(excinfo.value)
    assert "CRSTypeOfFinance110" in str(excinfo.value)


# --- CodeSystemDeclaration.defaults ---


def _payload_with_flow_default(*, code: str, when_bound_under: list[str]) -> dict:
    payload = json.loads(FIXTURE_PATH.read_text())
    for row in payload["declarations"]:
        if row["code_system"] == "crsTypeOfFlow":
            row["defaults"] = [
                {
                    "code": code,
                    "when_bound_under": when_bound_under,
                    "when_named": [],
                }
            ]
    return payload


def test_loads_a_well_formed_declared_default(tmp_path):
    payload = _payload_with_flow_default(
        code="CRSTypeOfFlow10", when_bound_under=["CRSTypeOfFinance100"]
    )
    doc = tmp_path / "with_default.json"
    doc.write_text(json.dumps(payload))

    index = load_index(doc)

    (default,) = index.declarations["crsTypeOfFlow"].defaults
    assert default.code == "CRSTypeOfFlow10"
    assert default.when_bound_under == ("CRSTypeOfFinance100",)
    # An empty list parses as no default.
    assert index.declarations["crsPurpose"].defaults == ()


def test_refuses_a_declared_default_whose_code_is_not_a_row_of_its_own_system(tmp_path):
    # CRSTypeOfFinance100 is a real code, but it belongs to crsTypeOfFinance,
    # not the crsTypeOfFlow system declaring the default.
    payload = _payload_with_flow_default(
        code="CRSTypeOfFinance100", when_bound_under=["CRSTypeOfFinance100"]
    )
    doc = tmp_path / "wrong_system_code.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(InvalidDeclaredDefault) as excinfo:
        load_index(doc)
    assert "CRSTypeOfFinance100" in str(excinfo.value)


def test_refuses_a_declared_default_whose_when_bound_under_names_an_unknown_dcid(tmp_path):
    payload = _payload_with_flow_default(code="CRSTypeOfFlow10", when_bound_under=["NotARealDcid"])
    doc = tmp_path / "unknown_scoping_dcid.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(InvalidDeclaredDefault) as excinfo:
        load_index(doc)
    assert "NotARealDcid" in str(excinfo.value)


def test_refuses_a_declared_default_scoped_under_its_own_code_system(tmp_path):
    # CRSTypeOfFlow21 is a real crsTypeOfFlow code -- the same system the
    # default itself declares -- so scoping under it would condition the
    # default on a binding of the very slot it defaults.
    payload = _payload_with_flow_default(
        code="CRSTypeOfFlow10", when_bound_under=["CRSTypeOfFlow21"]
    )
    doc = tmp_path / "self_scoped.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(InvalidDeclaredDefault) as excinfo:
        load_index(doc)
    assert "CRSTypeOfFlow21" in str(excinfo.value)


def test_the_fixture_index_declares_the_crs_type_of_flow_default():
    # #968: An open flow slot selects CRSTypeOfFlow10 for aid under CRSTypeOfFinance100.
    index = load_index(INDEX_FIXTURE)
    (default,) = index.declarations["crsTypeOfFlow"].defaults
    assert default.code == "CRSTypeOfFlow10"
    assert default.when_bound_under == ("CRSTypeOfFinance100",)
    assert default.when_named == ("aid",)
    assert default.when_open is False
    assert default.note is None


def test_the_fixture_index_declares_the_words_no_crs_code_expresses():
    index = load_index(INDEX_FIXTURE)
    assert {
        system: declaration.no_vocabulary_terms
        for system, declaration in index.declarations.items()
        if declaration.no_vocabulary_terms
    } == {"crsPurpose": ("climate",), "crsTypeOfFlow": ("non-concessional",)}


@pytest.mark.parametrize(
    ("code_system", "code"),
    [
        ("dac1AidType", "DAC1AidType1010"),
        ("dac2aAidType", "DAC2aAidType206"),
        ("dac2bAidType", "DAC2bAidType296"),
    ],
)
def test_the_fixture_index_declares_the_table_total_as_the_open_aid_type_default(
    code_system: str, code: str
):
    """A DAC1 or DAC2a question that names no aid type reads total ODA, a DAC2b question net
    official non-concessional flows, and the answer says so."""
    (default,) = load_index(INDEX_FIXTURE).declarations[code_system].defaults
    assert default.code == code
    assert default.when_open is True
    assert default.note


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"when_open": True}, "fires on an open slot and carries no note"),
        ({"when_open": "yes", "note": "n"}, "when_open 'yes' is not a boolean"),
        ({"note": " "}, "note ' ' is not a non-empty string"),
    ],
    ids=["open-without-note", "open-not-boolean", "blank-note"],
)
def test_refuses_a_malformed_open_slot_default(tmp_path, fields, message):
    payload = _payload_with_flow_default(
        code="CRSTypeOfFlow10", when_bound_under=["CRSTypeOfFinance100"]
    )
    for row in payload["declarations"]:
        if row["code_system"] == "crsTypeOfFlow":
            row["defaults"][0].update(fields)
    doc = tmp_path / "malformed_open_default.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(IndexFormatError, match=message):
        load_index(doc)


def test_refuses_an_open_slot_default_listed_before_a_named_one(tmp_path):
    """A default that fires on every open slot is tried last, since one listed before
    another would leave the later one no slot to fire on."""
    payload = _payload_with_flow_default(code="CRSTypeOfFlow10", when_bound_under=[])
    for row in payload["declarations"]:
        if row["code_system"] == "crsTypeOfFlow":
            named = {**row["defaults"][0], "when_named": ["aid"]}
            row["defaults"] = [{**named, "when_open": True, "note": "n"}, named]
    doc = tmp_path / "open_default_first.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(IndexFormatError, match="'CRSTypeOfFlow10', which fires on every open"):
        load_index(doc)


def test_refuses_a_declared_default_with_no_when_named_key_at_all(tmp_path):
    payload = _payload_with_flow_default(
        code="CRSTypeOfFlow10", when_bound_under=["CRSTypeOfFinance100"]
    )
    for row in payload["declarations"]:
        if row["code_system"] == "crsTypeOfFlow":
            del row["defaults"][0]["when_named"]
    doc = tmp_path / "no_when_named_key.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(IndexFormatError):
        load_index(doc)


def test_loads_a_well_formed_declared_default_with_when_named(tmp_path):
    payload = _payload_with_flow_default(
        code="CRSTypeOfFlow10", when_bound_under=["CRSTypeOfFinance100"]
    )
    for row in payload["declarations"]:
        if row["code_system"] == "crsTypeOfFlow":
            row["defaults"][0]["when_named"] = ["aid"]
    doc = tmp_path / "with_when_named.json"
    doc.write_text(json.dumps(payload))

    index = load_index(doc)

    (default,) = index.declarations["crsTypeOfFlow"].defaults
    assert default.when_named == ("aid",)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("Aid", "when_named entry 'Aid' must be a non-empty"),
        ("", "when_named entry '' must be a non-empty"),
        # Returning the invalid entry itself would confuse null with no error; the validator
        # returns its index.
        (None, "when_named entry None must be a non-empty"),
    ],
    ids=["uppercase", "empty", "null"],
)
def test_refuses_a_declared_default_with_invalid_when_named_entry(tmp_path, entry, message):
    payload = _payload_with_flow_default(
        code="CRSTypeOfFlow10", when_bound_under=["CRSTypeOfFinance100"]
    )
    for row in payload["declarations"]:
        if row["code_system"] == "crsTypeOfFlow":
            row["defaults"][0]["when_named"] = [entry]
    doc = tmp_path / "invalid_when_named.json"
    doc.write_text(json.dumps(payload))

    with pytest.raises(IndexFormatError, match=message):
        load_index(doc)


def _measure_value(dcid: str, *, same_reading_as: str | None = None) -> dict:
    return {
        "dcid": dcid,
        "axis": "measurementQualifier",
        "label": dcid.lower(),
        "synonyms": [],
        "short_name": None,
        "matchable": True,
        "same_reading_as": same_reading_as,
    }


def _price_basis_document(*values: dict) -> dict:
    return {
        "measure_axes": [
            {
                "axis": "measurementQualifier",
                "kind": "shape",
                "role": "free",
                "prefer": ["Nominal", "RealValue", "PurchasingPowerParity"],
                "label": None,
            }
        ],
        "measure_values": list(values),
        "measure_partition_labels": [],
    }


def test_measure_index_reads_an_alias_into_its_canonical_reading():
    measure_index = parse_measure_axes(
        _price_basis_document(
            _measure_value("Nominal"),
            _measure_value("RealValue"),
            _measure_value("InflationAdjusted", same_reading_as="RealValue"),
            _measure_value("PurchasingPowerParity"),
        )
    )

    assert measure_index.canonical_reading("InflationAdjusted") == "RealValue"
    assert measure_index.canonical_reading("Nominal") == "Nominal"
    assert measure_index.reading_set("RealValue") == {"RealValue", "InflationAdjusted"}
    assert measure_index.reading_set("InflationAdjusted") == {"RealValue", "InflationAdjusted"}
    assert measure_index.reading_set("Nominal") == {"Nominal"}
    assert measure_index.reading_order("measurementQualifier") == (
        "Nominal",
        "RealValue",
        "InflationAdjusted",
        "PurchasingPowerParity",
    )
    assert measure_index.reading_order("nettingBasis") == ()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        pytest.param(
            (_measure_value("InflationAdjusted", same_reading_as="RealValue"),),
            "not a 'measurementQualifier' measure value",
            id="canonical-missing",
        ),
        pytest.param(
            (
                _measure_value("Nominal"),
                _measure_value("RealValue", same_reading_as="Nominal"),
                _measure_value("InflationAdjusted", same_reading_as="RealValue"),
            ),
            "itself reads as",
            id="alias-chain",
        ),
    ],
)
def test_refuses_a_same_reading_as_that_names_no_canonical_value(values, message):
    with pytest.raises(IndexFormatError, match=message):
        parse_measure_axes(_price_basis_document(*values))


def test_the_fixture_index_files_inflation_adjusted_under_real_value():
    measure_index = load_measure_axes(INDEX_FIXTURE)

    assert measure_index.reading_order("measurementQualifier") == (
        "Nominal",
        "RealValue",
        "InflationAdjusted",
        "PurchasingPowerParity",
    )


_ODA_CRS = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode12110_Nominal"
)
_PRIVATE_FLOW_CRS = _ODA_CRS.replace("CRSTypeOfFlow10", "CRSTypeOfFlow30")
_DAC2A_ODA = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"


def test_the_loader_leaves_private_donors_out_of_official_finance_donor_sides():
    """The fixture export publishes Bloomberg Philanthropies, a private donor, on the donor
    side of the CRS and DAC2a. The index records it as excluded from DAC2a's variables and
    the CRS's ODA, and from no CRS variable of private development finance (type of flow 30),
    and drops its DAC2a donor publication, since every DAC2a variable counts official
    finance alone. The private donors' total keeps its DAC2a publication. The Postcode
    Lottery Group, a total of five private lotteries, exported with no class, reads the
    `private` class its kind override declares, so DAC2a leaves it out too."""
    index = load_index(INDEX_FIXTURE)
    bloomberg = index.parties["BloombergPhilanthropies"]

    assert [
        "BloombergPhilanthropies" in index.official_exclusions.get(key, ())
        for key in [(_DAC2A_ODA, _DAC2A), (_ODA_CRS, _CRS), (_PRIVATE_FLOW_CRS, _CRS)]
    ] == [True, True, False]
    assert [bloomberg.publishes("origin", {table}) for table in (_CRS, _DAC2A)] == [True, False]
    assert index.parties["DACPrivateDonors"].publishes("origin", {_DAC2A})
    assert index.parties["PostcodeLotteryGroup"].party_class == "private"
    assert "PostcodeLotteryGroup" in index.official_exclusions[_DAC2A_ODA, _DAC2A]
