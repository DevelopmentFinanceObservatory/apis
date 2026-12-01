"""Pins the DFO layer: the release-backed graph reader, the base parties, the DFO parts and the
declarations.

The reader is checked against the dev mixer's recorded `/v2/node` answer for five IDS variables
(`tests/fixtures/dc_graph/visible_arcs/ids_variables.json`). The parts are built from the
recorded slice with `tests.graph_release.recorded`'s declarations and parties: two the release
holds by edges, and countries only the mixer answers, one of them a placeholder `Node` row typed
`Thing` that an edge names.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from code_index import declarations as code_index_declarations
from code_index import scope_conventions
from code_index.composites import provenance_datasets
from code_index.declarations import CRS_INCLUSIVE, WholePopulationTotal, WholeWindow
from code_index.export import SOURCE_CODE_UNIT_DRIFT, WHOLE_MARKER_IN_COMPOSITE
from code_index.loader import content_hash, parse_index
from code_index.types import NationalCurrency
from dc_graph import GraphClient, parse_arcs
from dc_graph.client import SubjectPage
from graph_release import declarations as release_declarations
from graph_release.coverage import role_map
from graph_release.declarations import DECLARATIONS, Declarations
from graph_release.dfo import (
    GRAPH_ENDPOINT,
    MissingBaseParties,
    ReleaseGraphReader,
    _parties,
    _variable_facets,
    base_party_ids,
    build_dfo_parts,
    dfo_inputs,
    read_base_parties,
    read_national_currency_blob,
    stage_dfo_parts,
)
from graph_release.format import conform_part
from graph_release.platform import PlatformRefusal
from tests.graph_release.recorded import (
    MIXER_PARTIES,
    PLACEHOLDER_PARTY,
    RELEASE_PARTIES,
    SLICE_BASE_PARTIES,
    SLICE_DECLARATIONS,
    UNHELD_PARTY,
    RecordedMixer,
    platform_parts,
    slice_platform_parts,
)

_IDS_FIXTURE = Path(__file__).parents[1] / "fixtures/dc_graph/visible_arcs/ids_variables.json"
_CRS = "provenance/OECDCreditorReportingSystem"
_WEO = "provenance/IMFWorldEconomicOutlook"
_OUTPUT_GAP = (
    "OutputGap_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption_RealValue"
    "_AsAFractionOf_ValueAdded_EconomicProduction_IncludingProductTaxes"
    "_GrossOfFixedCapitalConsumption_CyclicallyAdjusted_RealValue"
)


@pytest.fixture(scope="module")
def ids() -> dict:
    return json.loads(_IDS_FIXTURE.read_text())


@pytest.fixture(scope="module")
def ids_reader(ids: dict) -> ReleaseGraphReader:
    rows = pa.Table.from_pylist(ids["spanner_rows"])
    targets = {row["object_id"]: row for row in ids["spanner_rows"]}
    ends = sorted({*ids["variables"], *targets})
    nodes = pa.table(
        {
            "subject_id": ends,
            "name": [targets.get(end, {}).get("name") for end in ends],
            "types": pa.array(
                [targets.get(end, {}).get("types") or [] for end in ends], pa.list_(pa.string())
            ),
            "value": [targets.get(end, {}).get("value") for end in ends],
            "authored": [False] * len(ends),
        }
    )
    return ReleaseGraphReader(
        edges=conform_part(
            rows.select(["subject_id", "predicate", "object_id", "provenance"]), name="edges"
        ),
        nodes=conform_part(nodes, name="nodes"),
    )


@pytest.fixture
def mixer(ids: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    def fake_post(self, path, payload, *, deadline=None):
        return ids["mixer_response"]

    monkeypatch.setattr(GraphClient, "post", fake_post)
    return GraphClient(base_url="http://fake/core/api").node_arcs_batch(ids["variables"])


def test_reader_answers_each_arc_as_the_mixer_does(ids, ids_reader, mixer) -> None:
    def entries(arcs: dict) -> set[tuple[str, str, str]]:
        return {
            (prop, entry.get("dcid") or entry["value"], entry["provenanceId"])
            for prop, nodes in arcs.items()
            for entry in nodes["nodes"]
        }

    release = ids_reader.node_arcs_batch(ids["variables"])
    properties = sorted({prop for arcs in mixer.values() for prop in arcs})
    many = ids_reader.node_arcs_many(ids["variables"], properties=properties)

    for variable in ids["variables"]:
        assert entries(release[variable]) == entries(mixer[variable])
        assert many[variable] == {
            prop: tuple(sorted(values))
            for prop, values in parse_arcs(mixer[variable], properties).items()
        }
        assert "sourceIndicatorCode" not in many[variable]["constraintProperties"]


def test_reader_answers_nodes_without_edges_from_their_node_rows() -> None:
    parts = platform_parts()
    reader = ReleaseGraphReader(edges=parts.edges, nodes=parts.nodes)

    arcs = reader.node_arcs_many(["Count_Person", "absent"], properties=["typeOf", "name"])

    assert arcs == {
        "Count_Person": {"typeOf": ("StatisticalVariable",), "name": ("Total population",)},
        "absent": None,
    }


def test_reader_refuses_an_edge_to_a_node_the_nodes_part_lacks() -> None:
    parts = platform_parts()
    subjects = parts.edges["subject_id"].cast(pa.string())
    nodes = parts.nodes.filter(pc.invert(pc.is_in(parts.nodes["subject_id"], value_set=subjects)))

    with pytest.raises(PlatformRefusal) as refused:
        ReleaseGraphReader(edges=parts.edges, nodes=nodes)

    assert refused.value.code == "dangling_edge"


def test_reader_pages_subjects_and_narrows_them_by_filters() -> None:
    parts = platform_parts()
    reader = ReleaseGraphReader(edges=parts.edges, nodes=parts.nodes)
    every = reader.node_subjects("CRSTypeOfFlowEnum", property="typeOf", max_results=100)

    page = reader.node_subjects("CRSTypeOfFlowEnum", property="typeOf", max_results=3)
    narrowed = reader.node_subjects(
        "FinancialFlow",
        property="populationType",
        filters={"crsTypeOfFlow": "CRSTypeOfFlow10", "measuredProperty": "attributedAmount"},
        max_results=100,
    )

    assert len(every.dcids) > 3 and not every.truncated
    assert page.dcids == every.dcids[:3] and page.truncated
    assert narrowed.dcids and all(dcid.startswith("AttributedAmount_") for dcid in narrowed.dcids)
    assert not narrowed.truncated


def test_base_parties_are_the_parties_the_release_does_not_answer() -> None:
    mixer = RecordedMixer()

    parts = slice_platform_parts()
    placeholder = ReleaseGraphReader(edges=parts.edges, nodes=parts.nodes).node_arcs_many(
        [PLACEHOLDER_PARTY, UNHELD_PARTY], properties=["typeOf"]
    )

    ids = base_party_ids(dfo_inputs(parts, SLICE_DECLARATIONS))
    stored = read_base_parties(list(reversed(ids)), graph=mixer)

    assert placeholder == {PLACEHOLDER_PARTY: {"typeOf": ("Thing",)}, UNHELD_PARTY: None}
    assert ids == tuple(sorted(MIXER_PARTIES))
    assert {PLACEHOLDER_PARTY, UNHELD_PARTY} <= set(ids)
    assert mixer.calls == [ids]
    assert stored == SLICE_BASE_PARTIES
    assert json.loads(stored) == {
        party: {prop: list(values) for prop, values in sorted(arcs.items())}
        for party, arcs in MIXER_PARTIES.items()
    }


def test_national_currencies_are_each_place_s_currencies_sorted() -> None:
    class Currencies:
        def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
            assert (dcid, property) == ("CurrencyUnit", "typeOf")
            return SubjectPage(dcids=("CurrencyUSD", "CurrencyKES", "CurrencyLRD"), truncated=False)

        def node_arcs_many(self, dcids, *, properties, deadline=None):
            named = {
                "CurrencyKES": ("country/KEN",),
                "CurrencyLRD": ("country/LBR",),
                "CurrencyUSD": ("country/USA", "country/ECU", "country/LBR"),
            }
            return {dcid: {"nationalCurrencyOf": named[dcid]} for dcid in dcids}

    assert json.loads(read_national_currency_blob(Currencies())) == {
        "country/ECU": ["USD"],
        "country/KEN": ["KES"],
        "country/LBR": ["LRD", "USD"],
        "country/USA": ["USD"],
    }


def test_base_parties_refuse_a_party_the_mixer_answers_with_no_node() -> None:
    class Empty:
        def node_arcs_many(self, dcids, *, properties):
            return dict.fromkeys(dcids)

    with pytest.raises(MissingBaseParties, match="country/KGZ"):
        read_base_parties(["country/KGZ"], graph=Empty())


def test_base_parties_let_a_mixer_error_propagate() -> None:
    class Failing:
        def node_arcs_many(self, dcids, *, properties):
            raise TimeoutError("mixer read timed out")

    with pytest.raises(TimeoutError):
        read_base_parties(["country/KGZ"], graph=Failing())


def test_dfo_parts_rebuild_byte_for_byte_and_join_coverage(tmp_path: Path) -> None:
    parts = slice_platform_parts()
    inputs = dfo_inputs(parts, SLICE_DECLARATIONS)

    built = build_dfo_parts(inputs, SLICE_BASE_PARTIES)
    staged = stage_dfo_parts(built, staging_dir=tmp_path, execution_id="exec-1")
    stored = {part.ref.name: part.path.read_bytes() for part in staged}
    again = build_dfo_parts(inputs, stored["base_parties"], stored["national_currencies"])

    assert stored == built.blobs()
    assert again == built
    assert built.declarations == SLICE_DECLARATIONS.declarations_json()
    document = json.loads(gzip.decompress(built.code_index_blocks))
    stamp = document.pop("stamp")
    blocks = document
    assert stamp == {
        "graph_endpoint": GRAPH_ENDPOINT,
        "exported_at": "",
        "code_counts": {"crsTypeOfFlow": len(blocks["codes"])},
        "statvar_shape_counts": {"crsTypeOfFlow": len(blocks["statvars"])},
        "content_hash": content_hash(blocks),
        "coverage_build": None,
        "statvars_without_coverage": 0,
    }
    assert {(row["dcid"].split("_")[0], *row["provenances"]) for row in blocks["statvars"]} == {
        ("Amount", _CRS),
        ("AttributedAmount", "provenance/ONEImputedMultilateralSectors"),
    }
    parties = {
        row["dcid"]: (
            row["kind"],
            row["label"],
            sorted({entry["axis"] for entry in row["published"]}),
        )
        for row in blocks["parties"]
    }
    assert parties.keys() == {*RELEASE_PARTIES, *MIXER_PARTIES}
    assert {
        party: parties[party] for party in (*RELEASE_PARTIES, PLACEHOLDER_PARTY, UNHELD_PARTY)
    } == {
        "AsianDevelopmentBank": ("party", "Asian Development Bank", ["origin"]),
        "DACAsiaUnallocated": ("residual", "Asia, regional", ["destination"]),
        "country/KGZ": ("party", "Kyrgyzstan", ["destination"]),
        "country/TJK": ("party", "Tajikistan", ["destination"]),
    }


def test_dfo_parts_list_a_listed_datasets_statvar_that_declares_no_role() -> None:
    """The slice's WEO output gap declares no `observationProperties` role, so it has no
    coverage row, and its series still give it WEO's provenance: it is a listed row with its
    series code. The slice's IDS StatVars share five-tuples with DAC StatVars the slice does not
    export, so only WEO is listed here."""
    parts = slice_platform_parts()
    declarations = dataclasses.replace(SLICE_DECLARATIONS, listed_datasets=(_WEO,))

    built = build_dfo_parts(dfo_inputs(parts, declarations), SLICE_BASE_PARTIES)
    index = parse_index(json.loads(gzip.decompress(built.code_index_blocks)))

    assert _OUTPUT_GAP not in role_map(parts.edges, declarations.role_axes)
    assert [(row.dcid, row.provenances) for row in index.listed_statvars] == [
        (_OUTPUT_GAP, (_WEO,))
    ]
    assert index.source_code_members("NGAP_NPGDP") == {_WEO: (_OUTPUT_GAP,)}


def _build_with_pins(pins: dict) -> object:
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS, listed_datasets=(_WEO,), source_code_units=pins
    )
    return build_dfo_parts(dfo_inputs(slice_platform_parts(), declarations), SLICE_BASE_PARTIES)


def test_dfo_parts_write_a_declared_code_unit_the_release_facets_hold() -> None:
    """The output gap's WEO facet has unit `Percent`: a pin of that unit builds and loads."""
    built = _build_with_pins({(_WEO, "NGAP_NPGDP"): "Percent"})
    index = parse_index(json.loads(gzip.decompress(built.code_index_blocks)))
    assert index.source_code_unit(_WEO, "NGAP_NPGDP") == "Percent"


@pytest.mark.parametrize(
    "pins",
    [
        {(_WEO, "NGAP_NPGDP"): "CurrencyUSD"},
        {(_WEO, "NGAP_NPGDP"): "Percent", (_WEO, "NGDP"): "CurrencyUSD"},
        {(_WEO, "NGAP_NPGDP"): NationalCurrency(role="observationAbout")},
    ],
    ids=["unit-no-facet-holds", "code-not-held", "national-currency-no-currency-facet"],
)
def test_dfo_parts_refuse_a_declared_code_unit_the_release_contradicts(pins: dict) -> None:
    with pytest.raises(PlatformRefusal) as refused:
        _build_with_pins(pins)

    assert refused.value.code == "code_index_export_refused"
    assert refused.value.detail_code == SOURCE_CODE_UNIT_DRIFT


def test_variable_facets_group_each_variable_s_facet_units_by_provenance() -> None:
    series = pa.table(
        {
            "variable_measured": ["A", "A", "B"],
            "entity1": ["country/KEN", "country/KEN", "country/FRA"],
            "facet_id": ["f1", "f2", "f3"],
        }
    )
    facets = pa.table(
        {
            "facet_id": ["f1", "f2", "f3"],
            "provenance": ["d/X", "d/X", "d/Y"],
            "unit": ["CurrencyUSD", None, "Percent"],
        }
    )

    provenances, units, place_units = _variable_facets(
        series, facets, {"f1": "d/X", "f2": "d/X", "f3": "d/Y"}
    )
    assert provenances == {"A": ("d/X",), "B": ("d/Y",)}
    assert units == {
        "A": {"d/X": frozenset({"CurrencyUSD", None})},
        "B": {"d/Y": frozenset({"Percent"})},
    }
    # Places are grouped for a variable only once it is asked for, as a national-currency
    # pin asks for its code's StatVars alone.
    assert place_units.grouped == frozenset()
    assert place_units["A"] == {
        "d/X": frozenset({("country/KEN", "CurrencyUSD"), ("country/KEN", None)})
    }
    assert place_units.grouped == {"A"}
    assert place_units == {
        "A": {"d/X": frozenset({("country/KEN", "CurrencyUSD"), ("country/KEN", None)})},
        "B": {"d/Y": frozenset({("country/FRA", "Percent")})},
    }
    assert place_units.get("C") is None


def test_variable_facets_read_series_chunks_with_their_own_dictionaries() -> None:
    """A loaded release's `series` holds one chunk per file, each with its own dictionaries."""

    def chunk(variables: list[str], facets: list[str]) -> pa.Table:
        return pa.table(
            {
                "variable_measured": pa.array(variables).dictionary_encode(),
                "entity1": pa.array(["country/KEN"] * len(variables)).dictionary_encode(),
                "facet_id": pa.array(facets).dictionary_encode(),
            }
        )

    series = pa.concat_tables([chunk(["A", "B"], ["f1", "f1"]), chunk(["B", "C"], ["f2", "f2"])])

    facets = pa.table(
        {"facet_id": ["f1", "f2"], "provenance": ["d/X", "d/Y"], "unit": [None, None]}
    )
    provenances, _units, places = _variable_facets(series, facets, {"f1": "d/X", "f2": "d/Y"})
    assert provenances == {
        "A": ("d/X",),
        "B": ("d/X", "d/Y"),
        "C": ("d/Y",),
    }
    assert places["B"] == {
        "d/X": frozenset({("country/KEN", None)}),
        "d/Y": frozenset({("country/KEN", None)}),
    }


def test_parties_publish_each_dataset_between_its_first_and_last_year() -> None:
    # `Donor` is on two facets of one dataset, whose spans merge, and on a facet of a second
    # dataset with its own span. `Other` sits on a facet of a dataset the call leaves out.
    # `Recipient` is a donor in the second dataset alone.
    inputs = dataclasses.replace(
        dfo_inputs(slice_platform_parts(), SLICE_DECLARATIONS),
        coverage=pa.table(
            {
                "donor": ["Donor", "Donor", "Donor", "Other", "", "Recipient"],
                "recipient": ["Recipient", "Recipient", "Recipient", "Recipient", "Recipient", ""],
                "facet_id": ["f1", "f2", "f3", "f4", "f1", "f3"],
                "first_year": [2000, 1995, 2010, 1990, 1980, 2012],
                "last_year": [2005, 2001, 2020, 2022, 2024, 2018],
            }
        ),
        facet_provenances={"f1": "d/A", "f2": "d/A", "f3": "d/B", "f4": "d/C"},
    )

    parties = _parties(inputs, {"d/A", "d/B"})

    assert set(parties) == {"Donor", "Recipient"}
    assert parties["Donor"].years == {"d/A": (1995, 2005), "d/B": (2010, 2020)}
    assert parties["Donor"].pairs == {("d/A", "origin"), ("d/B", "origin")}
    assert parties["Recipient"].years == {"d/A": (1980, 2024), "d/B": (2010, 2020)}
    assert parties["Recipient"].pairs == {
        ("d/A", "destination"),
        ("d/B", "destination"),
        ("d/B", "origin"),
    }


def test_dfo_parts_refuse_a_party_neither_the_release_nor_the_mixer_answers() -> None:
    base = json.loads(SLICE_BASE_PARTIES)
    del base["country/TJK"]

    with pytest.raises(PlatformRefusal, match="country/TJK") as refused:
        build_dfo_parts(
            dfo_inputs(slice_platform_parts(), SLICE_DECLARATIONS),
            json.dumps(base).encode("utf-8"),
        )

    assert refused.value.code == "code_index_export_refused"


def test_dfo_parts_carry_the_export_refusals_code_and_rows() -> None:
    crs, _imputed = provenance_datasets(CRS_INCLUSIVE)
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        whole_totals={
            "DACOfficialDonors": WholePopulationTotal(
                "origin", {crs: WholeWindow(("official",), None)}, "a"
            )
        },
    )

    with pytest.raises(PlatformRefusal) as refused:
        build_dfo_parts(dfo_inputs(slice_platform_parts(), declarations), SLICE_BASE_PARTIES)

    assert (refused.value.code, refused.value.detail_code, refused.value.rows) == (
        "code_index_export_refused",
        WHOLE_MARKER_IN_COMPOSITE,
        (("DACOfficialDonors", crs, CRS_INCLUSIVE),),
    )


def test_dfo_parts_read_a_base_partys_donor_code_from_the_mixer() -> None:
    # The placeholder country stands in for a foundation the base graph alone holds: its listed
    # code reaches `export_parties` only through `read_base_parties`.
    answers = {
        **MIXER_PARTIES,
        PLACEHOLDER_PARTY: {**MIXER_PARTIES[PLACEHOLDER_PARTY], "dacCode": ("1601",)},
    }

    class Mixer:
        def node_arcs_many(self, dcids, *, properties):
            return {
                dcid: {prop: answers[dcid].get(prop, ()) for prop in properties} for dcid in dcids
            }

    base = read_base_parties(sorted(MIXER_PARTIES), graph=Mixer())
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS, private_providers={1601: PLACEHOLDER_PARTY}
    )

    built = build_dfo_parts(dfo_inputs(slice_platform_parts(), declarations), base)

    rows = {
        row["dcid"]: (row["kind"], row["party_class"])
        for row in json.loads(gzip.decompress(built.code_index_blocks))["parties"]
    }
    assert rows[PLACEHOLDER_PARTY] == ("party", "private")
    assert rows[UNHELD_PARTY] == ("party", "official")


def test_dfo_parts_carry_the_ratio_base_shape_slot_defaults_and_broad_readings() -> None:
    """The code index the release serves reads the declarations back, and a dataset that
    declares no ratio base writes no key."""
    crs, imputed = SLICE_DECLARATIONS.datasets
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        datasets=(dataclasses.replace(crs, ratio_base_axis="destination"), imputed),
        shape_slot_defaults=code_index_declarations.SHAPE_SLOT_DEFAULTS,
        broad_readings=code_index_declarations.BROAD_READINGS,
    )

    built = build_dfo_parts(dfo_inputs(slice_platform_parts(), declarations), SLICE_BASE_PARTIES)
    document = json.loads(gzip.decompress(built.code_index_blocks))
    index = parse_index(document)

    assert [row.get("ratio_base_axis") for row in document["datasets"]] == ["destination", None]
    assert "ratio_base_axis" not in document["datasets"][1]
    assert index.datasets[crs.provenance].ratio_base_axis == "destination"
    assert index.datasets[imputed.provenance].ratio_base_axis is None
    assert index.shape_slot_defaults == code_index_declarations.SHAPE_SLOT_DEFAULTS
    assert index.broad_readings == code_index_declarations.BROAD_READINGS
    assert built.declarations == declarations.declarations_json()


@pytest.mark.parametrize(
    ("field", "empty"), [("role_axes", {}), ("code_systems", ()), ("datasets", ())]
)
def test_dfo_inputs_refuse_empty_declarations(field: str, empty: object) -> None:
    declarations = dataclasses.replace(SLICE_DECLARATIONS, **{field: empty})

    with pytest.raises(ValueError, match=field):
        dfo_inputs(slice_platform_parts(), declarations)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d, m: dataclasses.replace(d, role_axes={}), id="field"),
        pytest.param(
            lambda d, m: m.setattr(code_index_declarations, "CODE_SYNONYMS", {}) or d,
            id="code-index-module-table",
        ),
        pytest.param(
            lambda d, m: m.setattr(code_index_declarations, "COMPOSITES", ()) or d,
            id="composites",
        ),
        pytest.param(
            lambda d, m: m.setattr(code_index_declarations, "CONTAINING_TOTALS", {}) or d,
            id="containing-totals",
        ),
        pytest.param(
            lambda d, m: m.setattr(scope_conventions, "SECTOR_GROUPINGS", ()) or d,
            id="scope-conventions-table",
        ),
        pytest.param(
            lambda d, m: (
                m.setattr(
                    scope_conventions,
                    "OPTION_LABELS",
                    dataclasses.replace(scope_conventions.OPTION_LABELS, sector_code="{label}"),
                )
                or d
            ),
            id="option-labels",
        ),
        pytest.param(
            lambda d, m: m.setattr(scope_conventions, "REGION_NAMES", ()) or d, id="region-names"
        ),
        pytest.param(
            lambda d, m: m.setattr(scope_conventions, "CONVENTION_CURRENCY", "EUR") or d,
            id="convention-currency",
        ),
        pytest.param(
            lambda d, m: (
                m.setattr(release_declarations, "IMPORT_ADDED_CONSTRAINT_PROPERTIES", frozenset())
                or d
            ),
            id="import-added-properties",
        ),
    ],
)
def test_declarations_hash_moves_with_every_declaration(
    change, monkeypatch, fresh_composite_reads
) -> None:
    before = DECLARATIONS.declarations_hash()

    changed: Declarations = change(DECLARATIONS, monkeypatch)

    assert changed.declarations_hash() != before
