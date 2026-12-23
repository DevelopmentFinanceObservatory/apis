"""Test dataset declaration parsing, the checks that tie declarations to StatVar rows, and
absent-observation readings.

The fixture index declares CRS, OECD DAC1, OECD DAC2a, OECD DAC2b and the opt-in imputed
multilateral sectors table, each the provider's account of a flow. DAC1 shares the CRS flow and
commitment five-tuples, DAC2a shares the CRS and DAC1 flow five-tuple and the imputed table's,
and DAC2b shares the CRS, DAC1 and DAC2a flow five-tuple.
CRS and the imputed table read an absent observation as zero, which the rows in
`fixtures/absent_observation_evidence.json` support: each is one (financingProvider,
financingRecipient, year) cell read from the dev graph's observation table, where the source
reports an explicit zero for one member of a five-tuple and no row for most others. DAC1,
DAC2a, DAC2b and an undeclared source read as unknown."""

from __future__ import annotations

import json

import pytest

from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    DatasetDeclaration,
    ImpliedValue,
    IndexFormatError,
    IndexStamp,
    NotedWord,
    PartlyStatedValue,
    PartyWord,
    StatedWord,
)
from dfo_data_tools.indexes.entity_resolution.types import KINDS
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_CRS_PROVENANCE = "provenance/OECDCreditorReportingSystem"
_IMPUTED_PROVENANCE = "provenance/ONEImputedMultilateralSectors"
_DAC1_PROVENANCE = "provenance/OECDDAC1"
_DAC2A_PROVENANCE = "provenance/OECDDAC2A"
_DAC2B_PROVENANCE = "provenance/OECDDAC2B"
_IDS_PROVENANCE = "provenance/WorldBankInternationalDebtStatistics"
_IATI = "dataset/InternationalAidTransparencyInitiative"
_EVIDENCE_PATH = FIXTURE_PATH.parent / "absent_observation_evidence.json"
_EMPTY_STAMP = IndexStamp(
    graph_endpoint="https://fake.example",
    code_counts={},
    statvar_shape_counts={},
    content_hash="",
)


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text())


def _with_imputed_dataset() -> dict:
    """The fixture plus a second, opt-in dataset holding the last row, moved to a five-tuple of
    its own. The dataset declares the ODA flow type that row carries as an invariant."""
    payload = _fixture()
    payload["datasets"].append(
        {
            "id": _IMPUTED_PROVENANCE,
            "label": "ONE Imputed Multilateral Sectors",
            "description": "A test table.",
            "opt_in": True,
            "absent_observation": "zero",
            "account": "provider",
            "rank": 10,
            "invariants": {"crsTypeOfFlow": "CRSTypeOfFlow10"},
            "members": [_IMPUTED_PROVENANCE],
        }
    )
    imputed = payload["statvars"][-1]
    imputed["datasets"] = [_IMPUTED_PROVENANCE]
    imputed["measured_property"] = "attributedAmount"
    return payload


def test_loader_parses_a_dataset_declaration(code_index: CodeIndex):
    assert code_index.datasets == {
        _CRS_PROVENANCE: DatasetDeclaration(
            id=_CRS_PROVENANCE,
            label="OECD Creditor Reporting System (CRS)",
            description="A test table.",
            opt_in=False,
            absent_observation="zero",
            account="provider",
            rank=0,
        )
    }


def test_loader_reads_each_rows_provenances_and_the_uncovered_count(code_index: CodeIndex):
    assert {row.datasets for row in code_index.statvars} == {(_CRS_PROVENANCE,)}
    assert code_index.stamp.statvars_without_coverage == 0


def test_parse_index_reads_a_document_as_load_index_reads_its_file(code_index: CodeIndex):
    parsed = parse_index(_fixture())

    assert parsed.statvars == code_index.statvars
    assert parsed.datasets == code_index.datasets
    assert parsed.stamp == code_index.stamp


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("absent_observation", "not_reported"),
        ("account", "lender"),
        ("account", None),
        ("ratio_base_axis", "recipient"),
        ("subject_axis", "recipient"),
        ("members_report_overlapping_accounts", "yes"),
    ],
)
def test_loader_rejects_a_value_outside_a_fields_vocabulary(field: str, value: object):
    payload = _fixture()
    payload["datasets"][0][field] = value

    with pytest.raises(IndexFormatError, match=f"{field}={value!r}"):
        parse_index(payload)


def test_loader_rejects_an_opt_in_that_is_not_a_boolean():
    payload = _fixture()
    payload["datasets"][0]["opt_in"] = "false"

    with pytest.raises(IndexFormatError, match="opt_in='false'"):
        parse_index(payload)


@pytest.mark.parametrize("rank", ["0", 1.5, True, None])
def test_loader_rejects_a_rank_that_is_not_an_integer(rank: object):
    payload = _fixture()
    payload["datasets"][0]["rank"] = rank

    with pytest.raises(IndexFormatError, match=rf"rank={rank!r}, which is not an integer"):
        parse_index(payload)


def test_loader_rejects_a_duplicate_provenance():
    payload = _fixture()
    payload["datasets"].append(dict(payload["datasets"][0]))

    with pytest.raises(IndexFormatError, match=r"dataset id '.*' is declared more than once"):
        parse_index(payload)


_LEDGER = "dataset/Ledger"
_LEDGER_MEMBERS = ["provenance/LedgerNorth", "provenance/LedgerSouth"]


def _with_ledger_dataset() -> dict:
    """The fixture with its one dataset declared as the Dataset `_LEDGER`, whose observations
    two provenances carry."""
    payload = _fixture()
    payload["datasets"][0].update(id=_LEDGER, members=list(_LEDGER_MEMBERS))
    for row in payload["statvars"]:
        row["datasets"] = [_LEDGER]
    return payload


def test_loader_reads_the_member_provenances_of_each_dataset():
    index = parse_index(_with_ledger_dataset())

    assert index.provenances_of(_LEDGER) == tuple(_LEDGER_MEMBERS)
    assert [index.dataset_of(member) for member in _LEDGER_MEMBERS] == [_LEDGER, _LEDGER]
    assert index.dataset_of(_CRS_PROVENANCE) == _CRS_PROVENANCE
    assert index.provenances_of(_CRS_PROVENANCE) == (_CRS_PROVENANCE,)
    assert {row.datasets for row in index.statvars} == {(_LEDGER,)}
    assert {
        dataset
        for families in index.families_by_five_tuple.values()
        for family in families
        for dataset in family.datasets
    } == {_LEDGER}


def test_loader_reads_a_late_default_and_an_absent_key_declares_none():
    payload = _with_imputed_dataset()
    payload["datasets"][-1]["default_after_others"] = True

    index = parse_index(payload)

    assert index.datasets[_IMPUTED_PROVENANCE].default_after_others is True
    assert index.datasets[_CRS_PROVENANCE].default_after_others is False


@pytest.mark.parametrize(
    ("position", "value", "match"),
    [
        (-1, "yes", "which is not a boolean"),
        (0, True, "but is not opt-in"),
    ],
    ids=["not-a-boolean", "not-opt-in"],
)
def test_loader_rejects_a_late_default_that_is_malformed_or_on_a_default_table(
    position: int, value: object, match: str
):
    payload = _with_imputed_dataset()
    payload["datasets"][position]["default_after_others"] = value

    with pytest.raises(IndexFormatError, match=match):
        parse_index(payload)


@pytest.mark.parametrize(
    "members",
    [
        [],
        "provenance/LedgerNorth",
        ["provenance/LedgerSouth", "provenance/LedgerNorth"],
        ["provenance/LedgerNorth", "provenance/LedgerNorth"],
        ["provenance/LedgerNorth", ""],
    ],
    ids=["empty", "not-a-list", "unsorted", "repeated", "empty-member"],
)
def test_loader_rejects_a_members_list_that_is_malformed(members: object):
    payload = _with_ledger_dataset()
    payload["datasets"][0]["members"] = members

    with pytest.raises(IndexFormatError, match="members="):
        parse_index(payload)


def test_loader_rejects_a_provenance_two_datasets_list_as_a_member():
    payload = _with_imputed_dataset()
    payload["datasets"][-1]["members"] = [_CRS_PROVENANCE]

    with pytest.raises(IndexFormatError, match=rf"{_CRS_PROVENANCE}.*member of datasets"):
        parse_index(payload)


def test_loader_rejects_two_datasets_of_one_rank():
    payload = _with_imputed_dataset()
    payload["datasets"][-1]["rank"] = payload["datasets"][0]["rank"]

    with pytest.raises(IndexFormatError, match=rf"{_IMPUTED_PROVENANCE}.*share rank 0"):
        parse_index(payload)


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "label",
        "description",
        "opt_in",
        "absent_observation",
        "account",
        "rank",
        "invariants",
        "members",
    ],
)
def test_loader_rejects_a_dataset_missing_a_field(field: str):
    payload = _fixture()
    del payload["datasets"][0][field]

    with pytest.raises(IndexFormatError, match=field):
        parse_index(payload)


@pytest.mark.parametrize("field", ["label", "description"])
def test_loader_rejects_a_dataset_with_an_empty_label_or_description(field: str):
    payload = _fixture()
    payload["datasets"][0][field] = ""

    with pytest.raises(IndexFormatError, match=f"no {field}"):
        parse_index(payload)


def test_loader_reads_the_words_a_dataset_states():
    payload = _fixture()
    payload["datasets"][0]["stated_words"] = [
        {"word": "bilateral", "measured_property": "amount"},
        {"word": "domestic", "measured_property": "amount", "where": {"origin": "country"}},
    ]

    index = parse_index(payload)

    assert index.datasets[_CRS_PROVENANCE].stated_words == (
        StatedWord(word="bilateral", measured_property="amount"),
        StatedWord(word="domestic", measured_property="amount", where={"origin": "country"}),
    )


@pytest.mark.parametrize(
    "row",
    [
        {"word": "", "measured_property": "amount"},
        {"word": "Bilateral", "measured_property": "amount"},
        {"word": "bilateral oda", "measured_property": "amount"},
        {"word": None, "measured_property": "amount"},
        {"word": "bilateral", "measured_property": ""},
        {"word": "bilateral", "measured_property": "amount", "where": {"sideways": "country"}},
        {"word": "bilateral", "measured_property": "amount", "where": {"destination": ""}},
        {"word": "bilateral", "measured_property": "amount", "where": {"destination": "Country"}},
        {"word": "bilateral", "measured_property": "grantEquivalent"},
    ],
    ids=[
        "empty-word",
        "uppercase",
        "two-words",
        "not-a-string",
        "empty-property",
        "unknown-axis",
        "empty-kind",
        "uppercase-kind",
        "property-no-row-has",
    ],
)
def test_loader_rejects_a_stated_word_that_is_malformed(row: dict):
    """The last row is well formed, but no row of the fixture's one dataset has that measured
    property, which `_check_datasets` refuses."""
    payload = _fixture()
    payload["datasets"][0]["stated_words"] = [row]

    with pytest.raises(IndexFormatError):
        parse_index(payload)


def test_loader_reads_the_words_and_phrases_a_dataset_notes():
    payload = _fixture()
    payload["datasets"][0]["noted_words"] = [
        {"word": "aid", "note": "Wider than aid."},
        {"word": "official development assistance", "note": "Wider than aid."},
    ]

    index = parse_index(payload)

    assert index.datasets[_CRS_PROVENANCE].noted_words == (
        NotedWord(word="aid", note="Wider than aid."),
        NotedWord(word="official development assistance", note="Wider than aid."),
    )


@pytest.mark.parametrize(
    "rows",
    [
        [{"word": "Aid", "note": "Wider than aid."}],
        [{"word": "official  aid", "note": "Wider than aid."}],
        [{"word": " aid", "note": "Wider than aid."}],
        [{"word": "non-oda, aid", "note": "Wider than aid."}],
        [{"word": "aid", "note": " "}],
        [{"word": "aid", "note": None}],
        [{"word": "aid", "note": "Wider."}, {"word": "aid", "note": "Wider still."}],
    ],
    ids=[
        "uppercase",
        "double-space",
        "leading-space",
        "separator",
        "blank-note",
        "no-note",
        "noted-twice",
    ],
)
def test_loader_rejects_a_noted_word_that_is_malformed(rows: list[dict]):
    payload = _fixture()
    payload["datasets"][0]["noted_words"] = rows

    with pytest.raises(IndexFormatError):
        parse_index(payload)


_MULTILATERALS = {
    "dcid": "DACMultilaterals",
    "kind": "total",
    "totals": None,
    "types": [],
    "published": [{"dataset": _CRS_PROVENANCE, "axis": "origin"}],
}
_MULTILATERAL = {
    "word": "multilateral",
    "measured_property": "amount",
    "axis": "origin",
    "party": "DACMultilaterals",
    "where": {"destination": "country"},
}


def test_loader_reads_the_words_a_dataset_names_a_party_for():
    payload = _fixture()
    payload["parties"] = [_MULTILATERALS]
    payload["datasets"][0]["party_words"] = [_MULTILATERAL]

    index = parse_index(payload)

    assert index.datasets[_CRS_PROVENANCE].party_words == (
        PartyWord(
            word="multilateral",
            measured_property="amount",
            axis="origin",
            party="DACMultilaterals",
            where={"destination": "country"},
        ),
    )


@pytest.mark.parametrize(
    ("row", "party"),
    [
        ({**_MULTILATERAL, "word": "Multilateral"}, _MULTILATERALS),
        ({**_MULTILATERAL, "measured_property": ""}, _MULTILATERALS),
        ({**_MULTILATERAL, "measured_property": "grantEquivalent"}, _MULTILATERALS),
        ({**_MULTILATERAL, "axis": "sideways"}, _MULTILATERALS),
        ({**_MULTILATERAL, "party": ""}, _MULTILATERALS),
        ({**_MULTILATERAL, "where": {"destination": "Country"}}, _MULTILATERALS),
        (_MULTILATERAL, None),
        (
            _MULTILATERAL,
            {**_MULTILATERALS, "published": [{"dataset": _DAC2A_PROVENANCE, "axis": "origin"}]},
        ),
        (
            _MULTILATERAL,
            {**_MULTILATERALS, "published": [{"dataset": _CRS_PROVENANCE, "axis": "destination"}]},
        ),
        (
            _MULTILATERAL,
            {
                **_MULTILATERALS,
                "types": [],
                "published": [
                    {"dataset": _CRS_PROVENANCE, "axis": "destination"},
                    {"dataset": _DAC2A_PROVENANCE, "axis": "origin"},
                ],
            },
        ),
    ],
    ids=[
        "uppercase",
        "empty-property",
        "property-no-row-has",
        "unknown-axis",
        "empty-party",
        "uppercase-kind",
        "party-not-listed",
        "party-of-another-dataset",
        "party-on-another-axis",
        "party-on-the-axis-in-another-dataset",
    ],
)
def test_loader_rejects_a_party_word_that_is_malformed(row: dict, party: dict | None):
    """The last four rows are well formed, but the `parties` block does not list the party
    for the fixture's one dataset on the word's axis, which `_check_party_words` refuses. The
    last lists the dataset and the axis, each paired with another."""
    payload = _fixture()
    payload["parties"] = [] if party is None else [party]
    payload["datasets"][0]["party_words"] = [row]

    with pytest.raises(IndexFormatError):
        parse_index(payload)


def test_loader_rejects_one_word_naming_two_parties_on_an_axis():
    """One word names one party on an axis of a measured property. The same word on the
    other axis loads."""
    payload = _fixture()
    payload["parties"] = [
        {
            **_MULTILATERALS,
            "types": [],
            "published": [
                {"dataset": _CRS_PROVENANCE, "axis": "destination"},
                {"dataset": _CRS_PROVENANCE, "axis": "origin"},
            ],
        }
    ]
    payload["datasets"][0]["party_words"] = [
        _MULTILATERAL,
        {**_MULTILATERAL, "axis": "destination", "where": {}},
    ]
    assert len(parse_index(payload).datasets[_CRS_PROVENANCE].party_words) == 2

    payload["datasets"][0]["party_words"] = [_MULTILATERAL, {**_MULTILATERAL, "where": {}}]
    with pytest.raises(IndexFormatError):
        parse_index(payload)


def test_loader_rejects_a_document_missing_the_datasets_block():
    payload = _fixture()
    del payload["datasets"]

    with pytest.raises(IndexFormatError, match="datasets"):
        parse_index(payload)


def test_loader_rejects_a_row_missing_its_datasets():
    payload = _fixture()
    del payload["statvars"][0]["datasets"]

    with pytest.raises(IndexFormatError, match="datasets"):
        parse_index(payload)


def test_loader_rejects_a_stamp_missing_its_uncovered_count():
    payload = _fixture()
    del payload["stamp"]["statvars_without_coverage"]

    with pytest.raises(IndexFormatError, match="statvars_without_coverage"):
        parse_index(payload)


def test_loader_maps_each_five_tuple_to_the_dataset_publishing_it():
    index = parse_index(_with_imputed_dataset())

    imputed = index.statvars[-1]
    assert index.datasets[_IMPUTED_PROVENANCE].opt_in is True
    assert index.datasets_by_five_tuple[row_five_tuple(imputed)] == (_IMPUTED_PROVENANCE,)
    assert index.datasets_by_five_tuple[row_five_tuple(index.statvars[0])] == (_CRS_PROVENANCE,)


# The fixture's education row with no modality, on the same five-tuple as the imputed row.
_SHARED_ROW = 6


def _sharing_one_five_tuple(*, crs_rank: int, imputed_rank: int) -> CodeIndex:
    """The fixture with the imputed dataset on CRS's five-tuple: its own row, and an education
    row both datasets publish."""
    payload = _with_imputed_dataset()
    payload["datasets"][0]["rank"] = crs_rank
    payload["datasets"][-1]["rank"] = imputed_rank
    payload["statvars"][-1]["measured_property"] = payload["statvars"][0]["measured_property"]
    payload["statvars"][_SHARED_ROW]["datasets"] = [_CRS_PROVENANCE, _IMPUTED_PROVENANCE]
    return parse_index(payload)


@pytest.mark.parametrize(
    ("crs_rank", "imputed_rank", "order"),
    [
        (0, 10, (_CRS_PROVENANCE, _IMPUTED_PROVENANCE)),
        (10, 0, (_IMPUTED_PROVENANCE, _CRS_PROVENANCE)),
    ],
    ids=["crs-first", "imputed-first"],
)
def test_two_datasets_on_one_five_tuple_load_in_rank_order(
    crs_rank: int, imputed_rank: int, order: tuple[str, ...]
):
    index = _sharing_one_five_tuple(crs_rank=crs_rank, imputed_rank=imputed_rank)

    shared = index.statvars[_SHARED_ROW]
    assert shared.datasets == (_CRS_PROVENANCE, _IMPUTED_PROVENANCE)
    assert index.datasets_by_five_tuple[row_five_tuple(shared)] == order


def test_each_dataset_pins_its_own_rows_of_a_shared_five_tuple():
    """The imputed dataset's two education rows hold one purpose and one flow type, which
    CRS's health rows on the same five-tuple do not."""
    index = _sharing_one_five_tuple(crs_rank=0, imputed_rank=10)
    five_tuple = row_five_tuple(index.statvars[_SHARED_ROW])

    assert index.dataset_pins[_IMPUTED_PROVENANCE, five_tuple] == {
        "crsPurpose": "CRSPurposeCode11110",
        "crsTypeOfFinance": "CRSTypeOfFinance110",
        "crsTypeOfFlow": "CRSTypeOfFlow10",
    }
    assert index.dataset_pins[_CRS_PROVENANCE, five_tuple] == {
        "crsTypeOfFinance": "CRSTypeOfFinance110"
    }


def test_loader_rejects_a_provenance_no_dataset_declares():
    payload = _fixture()
    payload["statvars"][0]["datasets"] = [_CRS_PROVENANCE, "provenance/ThirdSource"]

    with pytest.raises(IndexFormatError, match=r"provenance/ThirdSource.*no dataset declares"):
        parse_index(payload)


def test_loader_rejects_a_declared_dataset_with_no_row():
    payload = _with_imputed_dataset()
    payload["statvars"][-1]["datasets"] = []

    with pytest.raises(IndexFormatError, match=rf"{_IMPUTED_PROVENANCE}.*no StatVar row"):
        parse_index(payload)


@pytest.mark.parametrize("held", [None, "CRSTypeOfFlow21"], ids=["absent", "other-code"])
def test_loader_rejects_a_row_without_its_datasets_declared_invariant(held: str | None):
    """An absent property fails the invariant whatever the code system's absent reading."""
    payload = _with_imputed_dataset()
    payload["statvars"][_SHARED_ROW]["datasets"] = [_CRS_PROVENANCE, _IMPUTED_PROVENANCE]
    constraints = payload["statvars"][_SHARED_ROW]["constraint_properties"]
    if held is None:
        del constraints["crsTypeOfFlow"]
    else:
        constraints["crsTypeOfFlow"] = held

    with pytest.raises(
        IndexFormatError, match=rf"{_IMPUTED_PROVENANCE}.*crsTypeOfFlow=.*invariant"
    ):
        parse_index(payload)


def test_loader_accepts_a_row_with_no_provenance():
    payload = _fixture()
    payload["statvars"][0]["datasets"] = []

    index = parse_index(payload)

    assert index.statvars[0].datasets == ()


def test_absent_observation_returns_zero_for_crs(code_index: CodeIndex):
    assert code_index.absent_observation(_CRS_PROVENANCE) == "zero"


def test_absent_observation_returns_unknown_for_an_undeclared_provenance(code_index: CodeIndex):
    assert code_index.absent_observation("provenance/SomeOtherSource") == "unknown"


def test_a_codeindex_built_with_no_datasets_at_all_reads_unknown():
    # Direct construction defaults to unknown, so an undeclared source needs no special case.
    index = CodeIndex(stamp=_EMPTY_STAMP, declarations=(), codes=(), statvars=())
    assert index.absent_observation(_CRS_PROVENANCE) == "unknown"


def test_every_constraint_property_of_the_fixture_index_has_a_plain_name():
    """A slot is named by its plain name (`dfo_apis.search.binding.bind.slot_label`), so every
    constraint property of a StatVar row declares one, as a code system or a slot."""
    index = load_index(INDEX_FIXTURE)
    properties = {
        prop
        for row in (*index.statvars, *index.listed_statvars)
        for prop in row.constraint_properties
    }

    assert properties - index.declarations.keys() - index.slot_plain_names.keys() == set()


def test_the_fixture_index_declares_crs_the_dac_tables_and_the_opt_in_imputed_and_iati_datasets():
    index = load_index(INDEX_FIXTURE)

    assert {
        provenance: (dataset.opt_in, dataset.absent_observation, dataset.account, dataset.rank)
        for provenance, dataset in index.datasets.items()
    } == {
        _CRS_PROVENANCE: (False, "zero", "provider", 0),
        _IMPUTED_PROVENANCE: (True, "zero", "provider", 10),
        _DAC1_PROVENANCE: (False, "unknown", "provider", 20),
        _DAC2A_PROVENANCE: (False, "unknown", "provider", 30),
        _DAC2B_PROVENANCE: (False, "unknown", "provider", 40),
        _IATI: (True, "zero", "provider", 80),
    }
    assert index.datasets[_DAC1_PROVENANCE].invariants == {}
    to_countries = {"destination": "country"}
    assert {
        provenance: tuple(
            (s.word, s.measured_property, dict(s.where)) for s in dataset.stated_words
        )
        for provenance, dataset in index.datasets.items()
    } == {
        _CRS_PROVENANCE: (("bilateral", "amount", {}), ("bilateral", "grantEquivalent", {})),
        _IMPUTED_PROVENANCE: (),
        _DAC1_PROVENANCE: (),
        _DAC2A_PROVENANCE: (("bilateral", "amount", to_countries),),
        _DAC2B_PROVENANCE: (("bilateral", "amount", to_countries),),
        _IATI: (),
    }
    multilateral = ("multilateral", "amount", "origin", "DACMultilaterals", to_countries)
    assert {
        provenance: tuple(
            (n.word, n.measured_property, n.axis, n.party, dict(n.where))
            for n in dataset.party_words
        )
        for provenance, dataset in index.datasets.items()
    } == {
        _CRS_PROVENANCE: (),
        _IMPUTED_PROVENANCE: (),
        _DAC1_PROVENANCE: (),
        _DAC2A_PROVENANCE: (multilateral,),
        _DAC2B_PROVENANCE: (multilateral,),
        _IATI: (),
    }
    assert index.datasets[_DAC2A_PROVENANCE].invariants == {}
    assert index.datasets[_DAC2A_PROVENANCE].label == "OECD DAC2a"
    assert index.datasets[_DAC2B_PROVENANCE].invariants == {}
    assert index.datasets[_DAC2B_PROVENANCE].label == "OECD DAC2b"
    assert index.datasets[_CRS_PROVENANCE].invariants == {}
    assert index.datasets[_DAC1_PROVENANCE].label == "OECD DAC1"
    assert index.datasets[_IMPUTED_PROVENANCE].invariants == {
        "crsTypeOfFlow": "CRSTypeOfFlow10",
        "dac2aAidType": "DAC2aAidType106",
    }
    assert index.datasets[_CRS_PROVENANCE].label == "OECD Creditor Reporting System (CRS)"
    assert index.datasets[_IMPUTED_PROVENANCE].label == "ONE Imputed Multilateral Sectors"
    assert index.datasets[_IATI].label == "IATI"
    assert index.datasets[_IATI].invariants == {}
    assert index.house_defaults() == {
        "sector": _CRS_PROVENANCE,
        "recipient": _DAC2A_PROVENANCE,
        "donor": _DAC1_PROVENANCE,
    }
    assert index.house_case_systems() == {"crsPurpose": "sector"}


def test_every_fixture_declared_word_names_an_entity_kind_the_resolver_assigns():
    index = load_index(INDEX_FIXTURE)

    kinds = {
        kind
        for dataset in index.datasets.values()
        for declared in (*dataset.stated_words, *dataset.party_words)
        for kind in declared.where.values()
    }
    assert kinds
    assert kinds <= set(KINDS)


def test_every_fixture_row_belongs_to_the_family_its_own_keys_select():
    """Each row's constraint properties select the family that holds it
    (`CodeIndex.family_of`), and that family's datasets are the row's own. CRS, DAC1, DAC2a
    and DAC2b share five-tuples under different codes, IATI shares the CRS five-tuples and adds
    `iatiTransactionType`, and DAC2a's one `attributedAmount` row declares fewer properties
    than the imputed rows, so each such five-tuple holds one family per dataset."""
    index = load_index(INDEX_FIXTURE)

    uncovered = [row for row in index.statvars if not row.datasets]
    assert len(uncovered) == index.stamp.statvars_without_coverage
    for row in index.statvars:
        assert row.datasets == tuple(sorted(row.datasets))
        family = index.family_of(row_five_tuple(row), row.constraint_properties.keys())
        assert family is not None, row.dcid
        assert row in family.rows, row.dcid
        if row.datasets:
            assert row.datasets == tuple(sorted(family.datasets)), row.dcid
    shared = {
        tuple(family.datasets for family in families)
        for families in index.families_by_five_tuple.values()
        if len(families) > 1
    }
    assert shared == {
        ((_CRS_PROVENANCE,), (_DAC1_PROVENANCE,)),
        ((_CRS_PROVENANCE,), (_DAC1_PROVENANCE,), (_IATI,)),
        (
            (_CRS_PROVENANCE,),
            (_DAC1_PROVENANCE,),
            (_DAC2A_PROVENANCE,),
            (_DAC2B_PROVENANCE,),
            (_IATI,),
        ),
        ((_DAC1_PROVENANCE,), (_DAC2A_PROVENANCE,)),
        ((_IMPUTED_PROVENANCE,), (_DAC2A_PROVENANCE,)),
    }


_FLOWS = "FinancialFlow", "amount"
_ATTRIBUTED = "FinancialFlow", "attributedAmount"


@pytest.mark.parametrize(
    ("measure", "values", "expected"),
    [
        (
            _FLOWS,
            {"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
            [(_CRS_PROVENANCE,), (_DAC1_PROVENANCE,), (_DAC2A_PROVENANCE,), (_DAC2B_PROVENANCE,)],
        ),
        (
            _ATTRIBUTED,
            {"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
            [(_DAC2A_PROVENANCE,)],
        ),
        (_ATTRIBUTED, {"financialFlowType": "Disbursement", "nettingBasis": "Net"}, []),
    ],
    ids=["flows-gross", "attributed-gross", "attributed-net"],
)
def test_default_families_hold_the_measure_values_outside_opt_in_tables(
    measure: tuple[str, str], values: dict[str, str], expected: list[tuple[str, ...]]
):
    """`CodeIndex.default_families_on` gives the families of a five-tuple that a table which
    is not opt-in publishes and that hold every measure value, in serving order. IATI and the
    imputed table are opt-in and never appear. DAC2a's one attributed row is a gross
    disbursement, so a net one finds no default family there."""
    index = load_index(INDEX_FIXTURE)
    (five_tuple,) = {
        row_five_tuple(row)
        for row in index.statvars
        if (row.population_type, row.measured_property) == measure
        and row.measurement_qualifier == "Nominal"
        and row.measurement_denominator is None
    }

    families = index.default_families_on(five_tuple, values)

    assert [family.datasets for family in families] == expected


def test_the_fixture_index_pins_the_constant_slots_of_single_aid_type_five_tuples_only():
    """The imputed table holds one aid type, DAC1 publishes grant equivalents as a share of
    GNI for total ODA alone, DAC2a publishes its ratios for total ODA alone and one
    attributed amount, and IATI's commitments are all outgoing commitments (type 2)."""
    index = load_index(INDEX_FIXTURE)

    assert {
        (provenance, five_tuple.measured_property): pins
        for (provenance, five_tuple), pins in index.dataset_pins.items()
        if pins
    } == {
        (_IMPUTED_PROVENANCE, "attributedAmount"): {
            "crsTypeOfFlow": "CRSTypeOfFlow10",
            "dac2aAidType": "DAC2aAidType106",
        },
        (_DAC1_PROVENANCE, "grantEquivalent"): {"dac1AidType": "DAC1AidType1010"},
        (_DAC2A_PROVENANCE, "amount"): {"dac2aAidType": "DAC2aAidType206"},
        (_DAC2A_PROVENANCE, "attributedAmount"): {"dac2aAidType": "DAC2aAidType106"},
        (_IATI, "amount"): {"iatiTransactionType": "IATITransactionType2"},
    }


@pytest.mark.parametrize(
    "evidence",
    json.loads(_EVIDENCE_PATH.read_text()),
    ids=lambda evidence: evidence["provenance"],
)
def test_a_dataset_read_as_zero_reports_explicit_zeros_beside_absent_cells(evidence: dict):
    """The register reading (`AbsentObservation`) holds for a source whose data carries an
    explicit zero for one member of a (roles, time) cell while other members of the same
    five-tuple have no row there."""
    index = load_index(INDEX_FIXTURE)
    rows = {row.dcid: row for row in index.statvars}
    observed = [rows[observation["variable"]] for observation in evidence["observations"]]
    five_tuples = {row_five_tuple(row) for row in observed}
    (five_tuple,) = five_tuples
    members = {row.dcid for row in index.statvars if row_five_tuple(row) == five_tuple}

    assert {row.datasets for row in observed} == {(evidence["provenance"],)}
    assert 0.0 in {observation["value"] for observation in evidence["observations"]}
    assert members - {row.dcid for row in observed}
    assert index.absent_observation(evidence["provenance"]) == "zero"


def test_the_fixture_index_holds_the_aid_type_code_row():
    index = load_index(INDEX_FIXTURE)

    assert index.declarations["dac2aAidType"].summable is False
    aid_type = index.code_by_dcid("DAC2aAidType106")
    assert aid_type is not None
    assert aid_type.code_system == "dac2aAidType"
    assert aid_type.label == "imputed multilateral ODA"


def _ids_row(dcid: str, *, measured_property: str, resource: str | None) -> dict:
    """A listed row of the debt statistics, stating `financingResource=resource` unless
    `resource` is `None`."""
    constraints = {} if resource is None else {"financingResource": resource}
    return {
        "dcid": dcid,
        "population_type": "DebtStatistics",
        "measured_property": measured_property,
        "stat_type": "measuredValue",
        "measurement_qualifier": None,
        "measurement_denominator": None,
        "observation_properties": [],
        "constraint_properties": constraints,
        "datasets": [_IDS_PROVENANCE],
    }


def _debt_statistics(*rows: dict, partly_stated: list[dict] | None = None) -> dict:
    """The fixture plus debt statistics `rows` listed under an IDS dataset, and the
    `partly_stated_values` block when `partly_stated` is given."""
    payload = _fixture()
    payload["listed_statvars"] = list(rows)
    if partly_stated is not None:
        payload["partly_stated_values"] = partly_stated
    return payload


_DEBT_INSTRUMENT = {
    "provenance": _IDS_PROVENANCE,
    "property": "financingResource",
    "value": "DebtInstrument",
}
# One five-tuple (`service`) where a lender series states the value and a total does not, and
# one (`stock`) where both state it.
_PARTLY_STATED_ROWS = (
    _ids_row("Service_ByLender", measured_property="service", resource="DebtInstrument"),
    _ids_row("Service_Total", measured_property="service", resource=None),
    _ids_row("Stock_ByLender", measured_property="stock", resource="DebtInstrument"),
    _ids_row("Stock_Total", measured_property="stock", resource="DebtInstrument"),
)


def test_loader_parses_partly_stated_values_and_an_absent_block_declares_none():
    declared = parse_index(_debt_statistics(*_PARTLY_STATED_ROWS, partly_stated=[_DEBT_INSTRUMENT]))
    undeclared = parse_index(_debt_statistics(*_PARTLY_STATED_ROWS))

    assert declared.partly_stated_values == (
        PartlyStatedValue(
            provenance=_IDS_PROVENANCE,
            property_dcid="financingResource",
            value_dcid="DebtInstrument",
        ),
    )
    assert undeclared.partly_stated_values == ()


def test_partly_stated_on_names_the_pairs_of_a_five_tuple_a_row_leaves_unsaid():
    index = parse_index(_debt_statistics(*_PARTLY_STATED_ROWS, partly_stated=[_DEBT_INSTRUMENT]))
    by_dcid = {row.dcid: row for row in index.listed_statvars}
    service = row_five_tuple(by_dcid["Service_Total"])
    stock = row_five_tuple(by_dcid["Stock_Total"])
    crs = row_five_tuple(index.statvars[0])

    assert index.partly_stated_on(service) == {
        _IDS_PROVENANCE: frozenset({("financingResource", "DebtInstrument")})
    }
    assert index.partly_stated_on(stock) == {}
    assert index.partly_stated_on(crs) == {}


def test_partly_stated_on_ignores_a_five_tuple_whose_rows_all_leave_the_property_unsaid():
    index = parse_index(
        _debt_statistics(
            *_PARTLY_STATED_ROWS,
            _ids_row("Ratio_ByLender", measured_property="ratio", resource=None),
            _ids_row("Ratio_Total", measured_property="ratio", resource=None),
            partly_stated=[_DEBT_INSTRUMENT],
        )
    )
    ratio = row_five_tuple(index.listed_statvars[-1])

    assert index.partly_stated_on(ratio) == {}


def test_partly_stated_on_is_empty_without_a_declaration():
    index = parse_index(_debt_statistics(*_PARTLY_STATED_ROWS))
    service = row_five_tuple(index.listed_statvars[1])

    assert index.partly_stated_on(service) == {}


@pytest.mark.parametrize(
    ("rows", "declared"),
    [
        pytest.param(
            (_ids_row("Total", measured_property="service", resource=None),),
            [_DEBT_INSTRUMENT],
            id="no-row-states-the-value",
        ),
        pytest.param(
            (
                _ids_row("Lender", measured_property="service", resource="DebtInstrument"),
                _ids_row("Total", measured_property="stock", resource="DebtInstrument"),
            ),
            [_DEBT_INSTRUMENT],
            id="every-row-states-the-property",
        ),
        pytest.param(
            (
                _ids_row("Lender", measured_property="service", resource="DebtInstrument"),
                _ids_row("Total", measured_property="stock", resource=None),
            ),
            [_DEBT_INSTRUMENT],
            id="states-and-leaves-unsaid-on-different-five-tuples",
        ),
        pytest.param(
            (
                _ids_row("Lender", measured_property="service", resource="Other"),
                _ids_row("Total", measured_property="service", resource=None),
            ),
            [_DEBT_INSTRUMENT],
            id="the-property-holds-another-value",
        ),
        pytest.param(_PARTLY_STATED_ROWS, [_DEBT_INSTRUMENT, _DEBT_INSTRUMENT], id="duplicate"),
    ],
)
def test_loader_rejects_a_partly_stated_value_the_rows_do_not_bear_out(
    rows: tuple[dict, ...], declared: list[dict]
):
    with pytest.raises(IndexFormatError):
        parse_index(_debt_statistics(*rows, partly_stated=declared))


def _implied(population_type: str, measured_property: str, prop: str, value: str) -> dict:
    return {
        "population_type": population_type,
        "measured_property": measured_property,
        "property": prop,
        "value": value,
    }


# A catalogue family the index holds no row of, so only the export checks it against the graph.
_AT_BIRTH = _implied("Person", "lifeExpectancy", "age", "Years0")


def test_loader_parses_implied_values_and_reads_them_by_measure():
    payload = _fixture()
    payload["implied_values"] = [
        _AT_BIRTH,
        _implied("FinancialFlow", "amount", "crsTypeOfFlow", "CRSTypeOfFlow21"),
    ]
    index = parse_index(payload)

    assert index.implied_values[0] == ImpliedValue(
        population_type="Person",
        measured_property="lifeExpectancy",
        property_dcid="age",
        value_dcid="Years0",
    )
    assert index.implied_values_of("Person", "lifeExpectancy") == {"age": "Years0"}
    assert index.implied_values_of("FinancialFlow", "amount") == {
        "crsTypeOfFlow": "CRSTypeOfFlow21"
    }
    assert index.implied_values_of("Person", "age") == {}
    assert parse_index(_fixture()).implied_values == ()


@pytest.mark.parametrize(
    "declared",
    [
        pytest.param([_AT_BIRTH, _AT_BIRTH], id="duplicate"),
        pytest.param(
            [_implied("Person", "lifeExpectancy", "crsTypeOfFlow", "Years0")],
            id="not-a-code-of-the-property",
        ),
        # The index holds rows of the measure, and none states the value.
        pytest.param(
            [_implied("FinancialFlow", "amount", "nettingBasis", "NetOfRepayment")],
            id="no-row-of-the-measure-states-the-value",
        ),
    ],
)
def test_loader_rejects_an_implied_value_the_index_contradicts(declared: list[dict]):
    payload = _fixture()
    payload["implied_values"] = declared

    with pytest.raises(IndexFormatError):
        parse_index(payload)


def test_loader_reads_the_house_default_each_dataset_claims():
    payload = _with_imputed_dataset()
    payload["datasets"][0]["house_default_for"] = ["sector", "recipient"]
    payload["datasets"][1]["house_default_for"] = ["donor"]
    index = parse_index(payload)

    assert index.datasets[_CRS_PROVENANCE].house_default_for == ("sector", "recipient")
    assert index.house_defaults() == {
        "sector": _CRS_PROVENANCE,
        "recipient": _CRS_PROVENANCE,
        "donor": _IMPUTED_PROVENANCE,
    }
    assert parse_index(_fixture()).house_defaults() == {}


def test_loader_reads_whose_base_a_ratio_divides_by_and_an_absent_key_declares_none():
    payload = _with_imputed_dataset()
    payload["datasets"][0]["ratio_base_axis"] = "destination"
    index = parse_index(payload)

    assert index.datasets[_CRS_PROVENANCE].ratio_base_axis == "destination"
    assert index.datasets[_IMPUTED_PROVENANCE].ratio_base_axis is None


def test_loader_reads_the_broad_readings_and_an_index_without_the_block_declares_none():
    """A release exported without broad readings has no `broad_readings` block and reads as
    declaring none."""
    payload = _fixture()
    assert "broad_readings" not in payload
    assert parse_index(payload).broad_readings == ()

    payload["broad_readings"] = [
        {
            "property": "guaranteeStatus",
            "value": "PubliclyGuaranteedClaim",
            "reads_as": "PublicOrPubliclyGuaranteed",
            "unless_bound": "idsDebtorType",
            "held_with": "IDSDebtorTypePrivateSector",
            "note": "Read broadly.",
        }
    ]
    assert parse_index(payload).broad_readings == (
        BroadReading(
            property_dcid="guaranteeStatus",
            value_dcid="PubliclyGuaranteedClaim",
            reads_as="PublicOrPubliclyGuaranteed",
            unless_bound="idsDebtorType",
            held_with="IDSDebtorTypePrivateSector",
            note="Read broadly.",
        ),
    )


@pytest.mark.parametrize(
    ("crs", "imputed", "refusal"),
    [
        pytest.param(["sectors"], [], "house_default_for=\\['sectors'\\]", id="outside-vocabulary"),
        pytest.param(
            ["sector"], ["sector"], "both claim house_default_for 'sector'", id="claimed-twice"
        ),
    ],
)
def test_loader_rejects_a_house_default_outside_the_vocabulary_or_claimed_twice(
    crs: list[str], imputed: list[str], refusal: str
):
    payload = _with_imputed_dataset()
    payload["datasets"][0]["house_default_for"] = crs
    payload["datasets"][1]["house_default_for"] = imputed

    with pytest.raises(IndexFormatError, match=refusal):
        parse_index(payload)


def test_loader_reads_the_kind_of_question_a_code_system_declares():
    payload = _fixture()
    payload["declarations"][0]["house_case"] = "sector"
    index = parse_index(payload)

    assert index.declarations[payload["declarations"][0]["code_system"]].house_case == "sector"
    assert index.house_case_systems() == {payload["declarations"][0]["code_system"]: "sector"}
    assert parse_index(_fixture()).house_case_systems() == {}


def test_loader_rejects_a_house_case_outside_the_vocabulary():
    payload = _fixture()
    payload["declarations"][0]["house_case"] = "sectors"

    with pytest.raises(IndexFormatError, match="house_case='sectors'"):
        parse_index(payload)
