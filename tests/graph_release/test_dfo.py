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
from code_index.export import (
    CODE_SYSTEM_WITHOUT_CODES,
    DATASET_MEMBER_CLAIMED_TWICE,
    DATASET_MEMBERS_SHARE_SERIES,
    DATASET_WITHOUT_MEMBERS,
    SOURCE_CODE_UNIT_DRIFT,
    WHOLE_MARKER_IN_COMPOSITE,
    DatasetMembers,
    ExportRefused,
    check_member_series,
)
from code_index.loader import content_hash, parse_index
from code_index.types import NationalCurrency
from dc_graph import GraphClient, SubjectPage, parse_arcs
from graph_release import declarations as release_declarations
from graph_release.coverage import role_map
from graph_release.declarations import DECLARATIONS, Declarations
from graph_release.dfo import (
    GRAPH_ENDPOINT,
    MEMBER_SERIES_WITNESSES,
    MissingBaseParties,
    ReleaseGraphReader,
    _member_series,
    _parties,
    _variable_facets,
    base_party_ids,
    build_dfo_parts,
    dfo_inputs,
    read_base_parties,
    read_national_currency_blob,
    stage_dfo_parts,
)
from graph_release.entities import EntityRecord, parse_entities
from graph_release.format import conform_part
from graph_release.platform import PlatformParts, PlatformRefusal
from tests.graph_release.recorded import (
    MIXER_PARTIES,
    PLACEHOLDER_PARTY,
    RELEASE_PARTIES,
    SLICE_BASE_PARTIES,
    SLICE_DECLARATIONS,
    UNHELD_PARTY,
    NoEntityPopulation,
    RecordedMixer,
    platform_parts,
    slice_platform_parts,
)

_IDS_FIXTURE = Path(__file__).parents[1] / "fixtures/dc_graph/visible_arcs/ids_variables.json"
_CRS = "provenance/OECDCreditorReportingSystem"
_IMPUTED = "provenance/ONEImputedMultilateralSectors"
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
    class Empty(NoEntityPopulation):
        def node_arcs_many(self, dcids, *, properties):
            return dict.fromkeys(dcids)

    with pytest.raises(MissingBaseParties, match="country/KGZ"):
        read_base_parties(["country/KGZ"], graph=Empty())


class _PopulationMixer(RecordedMixer):
    """`RecordedMixer` with one organisation no dataset holds, typed `Organization`."""

    def __init__(self, *, truncated: bool = False) -> None:
        super().__init__()
        self.truncated = truncated

    def node_subjects(self, dcid, *, property, filters=None, max_results):
        dcids = ("ExampleFoundation",) if dcid == "Organization" else ()
        return SubjectPage(dcids=dcids, truncated=self.truncated and bool(dcids))

    def node_arcs_many(self, dcids, *, properties):
        found = super().node_arcs_many(
            [dcid for dcid in dcids if dcid != "ExampleFoundation"], properties=properties
        )
        if "ExampleFoundation" in dcids:
            found["ExampleFoundation"] = {
                "alternateName": ("EF",),
                "dacCode": ("1700",),
                "name": ("Example Foundation",),
                "typeOf": ("Organization",),
            }
        return found


def test_entities_hold_an_organisation_no_dataset_holds() -> None:
    """The base-party read takes the graph's entity populations, so the `entities` part names an
    organisation whether or not a dataset carries it, and the DFO parts rebuild from the stored
    answer alone."""
    inputs = dfo_inputs(slice_platform_parts(), SLICE_DECLARATIONS)
    base = read_base_parties(base_party_ids(inputs), graph=_PopulationMixer())

    built = build_dfo_parts(inputs, base)

    assert EntityRecord(
        "ExampleFoundation", "Example Foundation", "organisation", ("EF",), "1700"
    ) in (parse_entities(built.entities))
    assert build_dfo_parts(inputs, built.base_parties) == built


def test_a_truncated_entity_population_refuses_the_build() -> None:
    with pytest.raises(PlatformRefusal) as refused:
        read_base_parties(["country/KGZ"], graph=_PopulationMixer(truncated=True))
    assert refused.value.code == "entities_refused"


def test_base_parties_let_a_mixer_error_propagate() -> None:
    class Failing(NoEntityPopulation):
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
    assert {(row["dcid"].split("_")[0], *row["datasets"]) for row in blocks["statvars"]} == {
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
    assert [(row.dcid, row.datasets) for row in index.listed_statvars] == [(_OUTPUT_GAP, (_WEO,))]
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

    class Mixer(NoEntityPopulation):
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


def test_dfo_parts_give_a_base_party_its_parent_through_an_unpublished_mixer_node() -> None:
    # Only the mixer answers either party, and the chain runs through a node no dataset
    # publishes, as the Foreign, Commonwealth and Development Office's would through a ministry.
    answers = {
        **MIXER_PARTIES,
        UNHELD_PARTY: {**MIXER_PARTIES[UNHELD_PARTY], "parentEntity": ("Ministry",)},
        "Ministry": {
            "typeOf": ("Organization",),
            "name": ("Ministry",),
            "parentEntity": (PLACEHOLDER_PARTY,),
        },
    }

    class Mixer:
        def node_subjects(self, dcid, *, property, filters=None, max_results):
            dcids = ("Ministry",) if dcid == "Organization" else ()
            return SubjectPage(dcids=dcids, truncated=False)

        def node_arcs_many(self, dcids, *, properties):
            return {
                dcid: {prop: answers[dcid].get(prop, ()) for prop in properties} for dcid in dcids
            }

    base = read_base_parties(sorted(MIXER_PARTIES), graph=Mixer())
    built = build_dfo_parts(dfo_inputs(slice_platform_parts(), SLICE_DECLARATIONS), base)

    index = parse_index(json.loads(gzip.decompress(built.code_index_blocks)))
    assert json.loads(base)["Ministry"]["parentEntity"] == [PLACEHOLDER_PARTY]
    assert index.parties[UNHELD_PARTY].parent == PLACEHOLDER_PARTY
    assert "Ministry" not in index.parties
    assert index.party_closure(PLACEHOLDER_PARTY, axis="destination", datasets=(_CRS,)) == (
        PLACEHOLDER_PARTY,
        UNHELD_PARTY,
    )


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
    assert index.datasets[crs.id].ratio_base_axis == "destination"
    assert index.datasets[imputed.id].ratio_base_axis is None
    assert index.shape_slot_defaults == code_index_declarations.SHAPE_SLOT_DEFAULTS
    assert index.broad_readings == code_index_declarations.BROAD_READINGS
    assert built.declarations == declarations.declarations_json()


_LEDGER = "dataset/Ledger"
_NORTH = "provenance/LedgerNorth"
_SOUTH = "provenance/LedgerSouth"
_SOUTH_FACET = "ledger-south"


def _ledger_release(
    *,
    part_of: tuple[tuple[str, str], ...],
    shared_series: bool = False,
    shared_place_series: bool = False,
) -> tuple[PlatformParts, Declarations]:
    """The slice with its CRS series split between two provenances, `_NORTH` and `_SOUTH` (the
    second half of its variables), the `isPartOf` edges `part_of` and a `Dataset` node
    `_LEDGER`, and the CRS declaration declared as `_LEDGER`. `shared_series` puts one
    `_NORTH` series under `_SOUTH` as well, and `shared_place_series` puts one series of a
    variable that declares no roles (so outside the coverage view, its place in `entity1`) under both."""
    parts = slice_platform_parts()
    facets = parts.facets.to_pylist()
    (crs_facet,) = [row for row in facets if row["provenance"] == _CRS]
    crs_facet["provenance"] = _NORTH
    facets.append({**crs_facet, "facet_id": _SOUTH_FACET, "provenance": _SOUTH})
    series = parts.series.to_pylist()
    crs_rows = [row for row in series if row["facet_id"] == crs_facet["facet_id"]]
    variables = sorted({row["variable_measured"] for row in crs_rows})
    south = set(variables[len(variables) // 2 :])
    assert south and len(south) < len(variables)
    for row in crs_rows:
        if row["variable_measured"] in south:
            row["facet_id"] = _SOUTH_FACET
    if shared_series:
        north = next(row for row in crs_rows if row["facet_id"] != _SOUTH_FACET)
        series.append({**north, "facet_id": _SOUTH_FACET})
    if shared_place_series:
        north = next(row for row in crs_rows if row["facet_id"] != _SOUTH_FACET)
        place = {**north, "variable_measured": "Count_Place_Keyed", "entity2": None}
        series += [place, {**place, "facet_id": _SOUTH_FACET}]
    nodes = pa.table(
        {
            "subject_id": [_LEDGER, _NORTH, _SOUTH],
            "name": ["Ledger", "Ledger north", "Ledger south"],
            "types": pa.array([["Dataset"], ["Provenance"], ["Provenance"]], pa.list_(pa.string())),
            "value": pa.array([None] * 3, pa.string()),
            "authored": [False] * 3,
        }
    )
    edges = pa.table(
        {
            "subject_id": pa.array([subject for subject, _ in part_of], pa.string()),
            "predicate": pa.array(["isPartOf"] * len(part_of), pa.string()),
            "object_id": pa.array([parent for _, parent in part_of], pa.string()),
            "provenance": pa.array(["provenance/DFOOntology"] * len(part_of), pa.string()),
        }
    )
    ledger_parts = dataclasses.replace(
        parts,
        facets=conform_part(pa.Table.from_pylist(facets), name="facets"),
        series=conform_part(pa.Table.from_pylist(series), name="series"),
        nodes=conform_part(pa.concat_tables([parts.nodes.cast(nodes.schema), nodes]), name="nodes"),
        edges=conform_part(pa.concat_tables([parts.edges.cast(edges.schema), edges]), name="edges"),
    )
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        datasets=tuple(
            dataclasses.replace(dataset, id=_LEDGER) if dataset.id == _CRS else dataset
            for dataset in SLICE_DECLARATIONS.datasets
        ),
        code_systems=tuple(
            dataclasses.replace(
                config,
                declared_by_every_statvar_of=tuple(
                    _LEDGER if dataset == _CRS else dataset
                    for dataset in config.declared_by_every_statvar_of
                ),
            )
            for config in SLICE_DECLARATIONS.code_systems
        ),
    )
    return ledger_parts, declarations


def test_dfo_parts_key_a_declared_dataset_by_the_provenances_part_of_it() -> None:
    """A declared Dataset owns the provenances whose `isPartOf` names it: its StatVar rows and
    parties carry the Dataset's id, and its row lists both members."""
    parts, declarations = _ledger_release(part_of=((_NORTH, _LEDGER), (_SOUTH, _LEDGER)))

    built = build_dfo_parts(dfo_inputs(parts, declarations), SLICE_BASE_PARTIES)
    document = json.loads(gzip.decompress(built.code_index_blocks))
    index = parse_index(document)

    assert {row["id"]: row["members"] for row in document["datasets"]} == {
        _LEDGER: [_NORTH, _SOUTH],
        "provenance/ONEImputedMultilateralSectors": ["provenance/ONEImputedMultilateralSectors"],
    }
    assert {(row["dcid"].split("_")[0], *row["datasets"]) for row in document["statvars"]} == {
        ("Amount", _LEDGER),
        ("AttributedAmount", "provenance/ONEImputedMultilateralSectors"),
    }
    published = {entry["dataset"] for row in document["parties"] for entry in row["published"]}
    assert published == {_LEDGER, "provenance/ONEImputedMultilateralSectors"}
    assert index.provenances_of(_LEDGER) == (_NORTH, _SOUTH)
    assert (index.dataset_of(_NORTH), index.dataset_of(_SOUTH)) == (_LEDGER, _LEDGER)
    assert index.dataset_of(_CRS) == _CRS


@pytest.mark.parametrize(
    ("part_of", "shared_series", "shared_place_series", "detail_code", "rows"),
    [
        pytest.param(
            ((_NORTH, _LEDGER), (_SOUTH, _LEDGER), (_IMPUTED, _LEDGER)),
            False,
            False,
            DATASET_MEMBER_CLAIMED_TWICE,
            ((_IMPUTED, _LEDGER, _IMPUTED),),
            id="declared-provenance-part-of-a-declared-dataset",
        ),
        pytest.param(
            ((_NORTH, _LEDGER), (_SOUTH, _LEDGER)),
            True,
            False,
            DATASET_MEMBERS_SHARE_SERIES,
            None,
            id="members-share-a-series",
        ),
        pytest.param(
            ((_NORTH, _LEDGER), (_SOUTH, _LEDGER)),
            False,
            True,
            DATASET_MEMBERS_SHARE_SERIES,
            None,
            id="members-share-a-place-keyed-series",
        ),
        pytest.param(
            (),
            False,
            False,
            DATASET_WITHOUT_MEMBERS,
            ((_LEDGER,),),
            id="dataset-that-is-not-opt-in-without-members",
        ),
    ],
)
def test_dfo_inputs_refuse_dataset_members_that_do_not_partition_the_dataset(
    part_of, shared_series, shared_place_series, detail_code, rows
) -> None:
    parts, declarations = _ledger_release(
        part_of=part_of, shared_series=shared_series, shared_place_series=shared_place_series
    )

    with pytest.raises(PlatformRefusal) as refused:
        dfo_inputs(parts, declarations)

    assert (refused.value.code, refused.value.detail_code) == (
        "code_index_export_refused",
        detail_code,
    )
    if rows is not None:
        assert refused.value.rows == rows
    else:
        ((dataset, *_key, first, second),) = refused.value.rows
        assert (dataset, first, second) == (_LEDGER, _NORTH, _SOUTH)


_IATI = "dataset/InternationalAidTransparencyInitiative"
_IATI_PUBLISHER = "provenance/IATIPublisher"
_IATI_FACET = "iati-publisher"


_TRANSACTION_TYPE = "IATITransactionType3"
_MODALITY = "CRSCooperationModalityA01"
_UNOBSERVED = "Amount_IATI_Unobserved"


def _iati_release(
    *,
    node: bool = False,
    covered: bool = False,
    facet_only: bool = False,
    empty_modality: bool = False,
    unobserved: bool = False,
) -> tuple[PlatformParts, Declarations]:
    """The slice under its declarations plus IATI's own and its `iatiTransactionType` system,
    whose enum the slice gives no code.

    `node` adds IATI's `Dataset` node. `covered` moves the series of one CRS variable to
    `_IATI_PUBLISHER`, a provenance part of IATI, and has that variable bind
    `_TRANSACTION_TYPE`. `facet_only` adds that provenance's facet and no series of it.
    `empty_modality` declares `crsCooperationModality` and types its one slice code,
    `_MODALITY`, which CRS StatVars bind, out of its enum. `unobserved` adds `_UNOBSERVED`, a
    copy of a CRS StatVar's arcs, so reached through the CRS flow code, that binds
    `_TRANSACTION_TYPE` and that no series measures."""
    parts = slice_platform_parts()
    nodes: list[tuple[str, str, str]] = []
    added: list[tuple[str, str, str]] = []
    facets = parts.facets.to_pylist()
    series = parts.series.to_pylist()
    old_nodes = parts.nodes.to_pylist()
    old_edges = parts.edges.to_pylist()
    if node:
        nodes.append((_IATI, "IATI", "Dataset"))
    if covered or facet_only:
        nodes.append((_IATI_PUBLISHER, "IATI publisher", "Provenance"))
        added.append((_IATI_PUBLISHER, "isPartOf", _IATI))
        (crs_facet,) = [row for row in facets if row["provenance"] == _CRS]
        facets.append({**crs_facet, "facet_id": _IATI_FACET, "provenance": _IATI_PUBLISHER})
    crs_variable = min(
        row["variable_measured"]
        for row in series
        if row["facet_id"] in {facet["facet_id"] for facet in facets if facet["provenance"] == _CRS}
    )

    def bind_transaction_type(variable: str) -> None:
        if not any(dcid == _TRANSACTION_TYPE for dcid, _, _ in nodes):
            nodes.append((_TRANSACTION_TYPE, "disbursement", "Thing"))
        if not any(row["subject_id"] == "iatiTransactionType" for row in old_nodes) and not any(
            dcid == "iatiTransactionType" for dcid, _, _ in nodes
        ):
            nodes.append(("iatiTransactionType", "IATI transaction type", "Property"))
        added.extend(
            [
                (variable, "iatiTransactionType", _TRANSACTION_TYPE),
                (variable, "constraintProperties", "iatiTransactionType"),
            ]
        )

    if covered:
        for row in series:
            if row["variable_measured"] == crs_variable:
                row["facet_id"] = _IATI_FACET
        bind_transaction_type(crs_variable)
    if unobserved:
        old_nodes += [
            {**row, "subject_id": _UNOBSERVED}
            for row in old_nodes
            if row["subject_id"] == crs_variable
        ]
        old_edges += [
            {**row, "subject_id": _UNOBSERVED}
            for row in old_edges
            if row["subject_id"] == crs_variable
        ]
        bind_transaction_type(_UNOBSERVED)
    if empty_modality:
        old_edges = [
            row
            for row in old_edges
            if (row["predicate"], row["object_id"]) != ("typeOf", "CRSCooperationModalityEnum")
        ]
        for row in old_nodes:
            if row["subject_id"] == _MODALITY:
                row["types"] = ["Thing"]
    node_rows = [
        {"subject_id": dcid, "name": name, "types": [kind], "value": None, "authored": False}
        for dcid, name, kind in nodes
    ]
    edge_rows = [
        {"subject_id": subject, "predicate": predicate, "object_id": target}
        | {"provenance": "provenance/DFOOntology"}
        for subject, predicate, target in added
    ]
    node_schema = pa.schema(
        [
            ("subject_id", pa.string()),
            ("name", pa.string()),
            ("types", pa.list_(pa.string())),
            ("value", pa.string()),
            ("authored", pa.bool_()),
        ]
    )
    iati_parts = dataclasses.replace(
        parts,
        facets=conform_part(pa.Table.from_pylist(facets), name="facets"),
        series=conform_part(pa.Table.from_pylist(series), name="series"),
        nodes=conform_part(
            pa.Table.from_pylist([*old_nodes, *node_rows], schema=node_schema), name="nodes"
        ),
        edges=conform_part(
            pa.Table.from_pylist([*old_edges, *edge_rows], schema=parts.edges.schema),
            name="edges",
        ),
    )
    (iati,) = [dataset for dataset in DECLARATIONS.datasets if dataset.id == _IATI]
    systems = ("iatiTransactionType", "crsCooperationModality" if empty_modality else None)
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        datasets=(*SLICE_DECLARATIONS.datasets, iati),
        code_systems=(
            *SLICE_DECLARATIONS.code_systems,
            *(config for config in DECLARATIONS.code_systems if config.code_system in systems),
        ),
    )
    return iati_parts, declarations


@pytest.mark.parametrize(
    ("node", "facet_only"),
    [
        pytest.param(False, False, id="no-dataset-node"),
        pytest.param(True, False, id="dataset-node"),
        pytest.param(True, True, id="publisher-facet-without-series"),
    ],
)
def test_dfo_parts_leave_out_an_opt_in_dataset_the_release_holds_no_series_of(
    node: bool, facet_only: bool
) -> None:
    """A release need not import an opt-in dataset. Without its series, whatever nodes and
    facets name it, the index leaves out the dataset and the code system its enum gives no
    code, with that system's declared parent and defaults, and loads."""
    parts, declarations = _iati_release(node=node, facet_only=facet_only)

    inputs = dfo_inputs(parts, declarations)
    built = build_dfo_parts(inputs, SLICE_BASE_PARTIES)
    document = json.loads(gzip.decompress(built.code_index_blocks))

    assert _IATI not in {row["id"] for row in document["datasets"]}
    assert "iatiTransactionType" not in {row["code_system"] for row in document["declarations"]}
    assert parse_index(document).code_by_dcid("IATITransactionTypeDisbursements") is None
    assert inputs.datasets.absent == {_IATI}


def _built_document(parts: PlatformParts, declarations: Declarations) -> dict:
    built = build_dfo_parts(dfo_inputs(parts, declarations), SLICE_BASE_PARTIES)
    return json.loads(gzip.decompress(built.code_index_blocks))


def test_dfo_parts_leave_out_an_unobserved_statvar_binding_a_code_system_with_no_codes() -> None:
    """A StatVar no series measures answers nothing, so one binding a code the index lacks is
    left out with no refusal, though a shared CRS code reaches it. Every other row, the CRS
    StatVar it copies among them, stays as in the release without it."""
    parts, declarations = _iati_release(unobserved=True)
    assert _UNOBSERVED in {row["subject_id"] for row in parts.edges.to_pylist()}

    document = _built_document(parts, declarations)

    assert parse_index(document).code_by_dcid(_TRANSACTION_TYPE) is None
    assert _UNOBSERVED not in {row["dcid"] for row in document["statvars"]}
    assert document == _built_document(*_iati_release())


@pytest.mark.parametrize(
    ("release", "system", "code"),
    [
        pytest.param(
            {"node": True, "covered": True},
            "iatiTransactionType",
            _TRANSACTION_TYPE,
            id="covered-iati-statvar",
        ),
        pytest.param(
            {"empty_modality": True},
            "crsCooperationModality",
            _MODALITY,
            id="covered-crs-statvar-binding-a-modality",
        ),
    ],
)
def test_dfo_parts_refuse_a_code_system_with_no_codes_that_a_statvar_binds(
    release, system, code
) -> None:
    """A StatVar row binding a code the index lacks would leave the code unread, so a system
    whose enum the graph gives no code refuses where a StatVar binds it, whatever dataset
    declares it."""
    parts, declarations = _iati_release(**release)
    binding = sorted(
        variable
        for variable in {row["variable_measured"] for row in parts.series.to_pylist()}
        if any(
            row["subject_id"] == variable and row["object_id"] == code
            for row in parts.edges.to_pylist()
        )
    )
    assert binding

    with pytest.raises(PlatformRefusal) as refused:
        build_dfo_parts(dfo_inputs(parts, declarations), SLICE_BASE_PARTIES)

    assert (refused.value.code, refused.value.detail_code) == (
        "code_index_export_refused",
        CODE_SYSTEM_WITHOUT_CODES,
    )
    assert set(refused.value.rows) == {(system, variable) for variable in binding}


_KEYS = 50_000


@pytest.mark.parametrize(
    ("shared", "conflicts"),
    [
        pytest.param(True, _KEYS, id="every-series-under-two-members"),
        pytest.param(False, 0, id="members-partition-the-series"),
    ],
)
def test_member_series_reads_back_at_most_the_witness_cap(shared: bool, conflicts: int) -> None:
    """A fault filing every series under two members of one dataset gives a refusal that counts
    every conflict and lists at most `MEMBER_SERIES_WITNESSES` of them, and `_member_series`
    returns no more keys than that, so the rest never become Python values."""
    key = pa.array([f"Amount_{at:05d}" for at in range(_KEYS)]).cast(
        pa.dictionary(pa.int32(), pa.string())
    )
    north = pa.array(["north"] * _KEYS).cast(key.type)
    south = pa.array(["south"] * _KEYS).cast(key.type)
    if shared:
        variables = pa.chunked_array([key, key])
        facets = pa.chunked_array([north, south])
    else:
        half = _KEYS // 2
        variables = pa.chunked_array([key])
        facets = pa.chunked_array([pa.concat_arrays([north[:half], south[half:]])])
    absent = pa.array([""] * len(variables)).cast(key.type)
    series = pa.table(
        {
            "variable_measured": variables,
            "entity1": absent,
            "extra_entities_id": absent,
            "facet_id": facets,
            "entity2": pa.nulls(len(variables), key.type),
        }
    )
    datasets = DatasetMembers(
        members={_LEDGER: (_NORTH, _SOUTH)}, dataset_of={_NORTH: _LEDGER, _SOUTH: _LEDGER}
    )

    witnesses, total = _member_series(series, {"north": _NORTH, "south": _SOUTH}, datasets)

    assert total == conflicts
    assert len({key for key, _ in witnesses}) <= MEMBER_SERIES_WITNESSES
    if not shared:
        assert witnesses == []
        check_member_series(witnesses, datasets.dataset_of, conflicts=total)
        return
    with pytest.raises(ExportRefused) as refused:
        check_member_series(witnesses, datasets.dataset_of, conflicts=total)
    assert refused.value.code == DATASET_MEMBERS_SHARE_SERIES
    assert 0 < len(refused.value.rows) <= MEMBER_SERIES_WITNESSES
    assert len(refused.value.rows) + refused.value.omitted == _KEYS
    assert {row[-2:] for row in refused.value.rows} == {(_NORTH, _SOUTH)}


_STRINGS = pa.dictionary(pa.int32(), pa.string())


def _codes(
    indices: list[int | None], values: list[str | None], index_type: pa.DataType
) -> pa.DictionaryArray:
    return pa.DictionaryArray.from_arrays(
        pa.array(indices, index_type),  # ty: ignore[invalid-argument-type]
        pa.array(values, pa.string()),
    )


@pytest.mark.parametrize(
    ("variables", "entity2", "facets", "conflicts"),
    [
        pytest.param(
            _codes([0, 1], ["V", "V"], pa.int32()),
            pa.array(["", ""]).cast(_STRINGS),
            ["north", "south"],
            1,
            id="one-string-twice-in-a-dictionary",
        ),
        pytest.param(
            pa.array(["V", "V"]).cast(_STRINGS),
            _codes([0, 1], [None, ""], pa.int32()),
            ["north", "south"],
            1,
            id="null-dictionary-value-beside-the-absent-entity",
        ),
        pytest.param(
            pa.array(["V", "V"]).cast(_STRINGS),
            _codes([None, None], ["y"], pa.uint32()),
            ["north", "south"],
            1,
            id="unsigned-indices-with-a-null-entity",
        ),
        pytest.param(
            pa.array(["V", "V", "V"]).cast(_STRINGS),
            pa.array(["", "", ""]).cast(_STRINGS),
            ["north", None, "south"],
            1,
            id="null-facet-beside-two-members",
        ),
        pytest.param(
            pa.array(["V", "V"]).cast(_STRINGS),
            pa.array(["", ""]).cast(_STRINGS),
            ["north", None],
            0,
            id="null-facet-is-no-members-row",
        ),
    ],
)
def test_member_series_reads_any_series_table_as_strings(
    variables: pa.Array, entity2: pa.Array, facets: list[str | None], conflicts: int
) -> None:
    """`_member_series` finds the conflicts the string path finds for a table whose dictionary
    repeats or nulls a value, whose indices are unsigned, or whose facet id is null."""
    absent = pa.array([""] * len(variables)).cast(_STRINGS)
    series = pa.table(
        {
            "variable_measured": variables,
            "entity1": absent,
            "extra_entities_id": absent,
            "entity2": entity2,
            "facet_id": pa.array(facets).cast(_STRINGS),
        }
    )
    datasets = DatasetMembers(
        members={_LEDGER: (_NORTH, _SOUTH)}, dataset_of={_NORTH: _LEDGER, _SOUTH: _LEDGER}
    )

    _, total = _member_series(series, {"north": _NORTH, "south": _SOUTH}, datasets)

    assert total == conflicts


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
