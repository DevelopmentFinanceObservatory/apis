"""Pins which parties the `entities` part holds, how it names and codes them, and its parse."""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace

import pytest

from dfo_data_tools.indexes.code_index.model.types import PartyKind, PartyRow, WholeMarker
from dfo_data_tools.indexes.entity_resolution.pack.entities import (
    EntityRecord,
    EntityRefused,
    entities_json,
    entity_records,
    parse_entities,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from tests._json_fields import json_fields


def _party(
    *,
    types: tuple[str, ...],
    kind: PartyKind = "party",
    axes: tuple[RoleAxis, ...] = ("origin",),
    totals: str | None = None,
    label: str | None = "label",
    whole: tuple[WholeMarker, ...] = (),
) -> PartyRow:
    """An index row; `_index` gives it the dcid it is keyed by."""
    return PartyRow(
        dcid="",
        kind=kind,
        published=tuple(("provenance/P", axis) for axis in axes),
        totals=totals,
        label=label,
        whole=whole,
        types=types,
    )


def _index(**parties: PartyRow) -> SimpleNamespace:
    return SimpleNamespace(
        parties={dcid: dataclasses.replace(row, dcid=dcid) for dcid, row in parties.items()}
    )


class _Arcs:
    def __init__(self, arcs: dict[str, dict[str, tuple[str, ...]] | None]) -> None:
        self.arcs = arcs
        self.asked: list[str] = []

    def node_arcs_many(self, dcids, *, properties):
        assert tuple(properties) == ("alternateName", "dacCode", "name", "typeOf")
        self.asked = list(dcids)
        return {dcid: self.arcs.get(dcid) for dcid in dcids}


def _arcs(
    names: tuple[str, ...] = (),
    codes: tuple[str, ...] = (),
    *,
    name: tuple[str, ...] = (),
    types: tuple[str, ...] = (),
) -> dict[str, tuple[str, ...]]:
    return {"alternateName": names, "dacCode": codes, "name": name, "typeOf": types}


def test_entities_hold_typed_parties_and_named_totals_listing_codes_of_grouped_ones():
    """An organisation or DAC residual is an entity on any axis. A total is one where a dataset
    publishes it as a donor, where it carries a whole marker (`DACAllRecipients`) or where it
    totals the bilateral destinations (`DACDevelopingCountries`); any other destination total
    (`DACAsia`) and any other party (`Kenya`) is left out. A grouped total lists only its codes
    under its dcid, and has no record without one."""
    index = _index(
        Org=_party(types=("Organization",), label="Org"),
        Residual=_party(
            types=("DACRecipientUnallocatedByCountry",), axes=("destination",), label="Residual"
        ),
        Unspecified=_party(types=("DACUnspecifiedParty",), label="Unspecified"),
        Kenya=_party(types=("Country",), axes=("destination",), label="Kenya"),
        DACOfficialDonors=_party(types=("DACGroup",), kind="total", label="official donors"),
        DACAsia=_party(types=("DACGroup",), kind="total", axes=("destination",)),
        DACAllRecipients=_party(
            types=("DACGroup",),
            kind="total",
            axes=("destination",),
            label="all recipients",
            whole=(WholeMarker("provenance/OECDDAC2A", ("official", "residual"), (1984, 2024)),),
        ),
        DACDevelopingCountries=_party(
            types=("DACGroup",), kind="total", axes=("destination",), label="developing"
        ),
        OrgTotal=_party(types=("Organization",), kind="total", label="Org total"),
        Paired=_party(types=("DACGroup",), kind="total", totals="groups/Paired"),
        UncodedPaired=_party(types=("Grouping",), kind="total", totals="groups/Uncoded"),
    )
    arcs = _Arcs(
        {
            "Org": _arcs(("O", "Org"), ("9", "10", "100")),
            "Residual": _arcs(codes=("789",)),
            "Unspecified": _arcs(),
            "DACOfficialDonors": _arcs(("Official Donors, Total",), ("20005",)),
            "DACAllRecipients": _arcs(codes=("10200",)),
            "DACDevelopingCountries": _arcs(codes=("10100",)),
            "OrgTotal": _arcs(),
            "Paired": _arcs(("Paired, Total",), ("20009", "20001")),
            "UncodedPaired": _arcs(),
        }
    )

    records = entity_records(index, arcs)

    assert records == (
        EntityRecord("DACAllRecipients", "all recipients", "aggregate", (), "10200"),
        EntityRecord("DACDevelopingCountries", "developing", "aggregate", (), "10100"),
        EntityRecord(
            "DACOfficialDonors",
            "official donors",
            "aggregate",
            ("Official Donors, Total",),
            "20005",
        ),
        EntityRecord("Org", "Org", "organisation", ("O", "Org", "10", "100"), "9"),
        EntityRecord("OrgTotal", "Org total", "organisation", (), None),
        EntityRecord("Paired", "Paired", "aggregate", ("20009",), "20001"),
        EntityRecord("Residual", "Residual", "aggregate", (), "789"),
        EntityRecord("Unspecified", "Unspecified", "aggregate", (), None),
    )
    assert "Kenya" not in arcs.asked
    assert "DACAsia" not in arcs.asked


def test_entities_hold_the_population_a_dataset_does_not_and_merge_a_declared_pair():
    """A population node no dataset holds is an entity under its graph name. A node
    `same_entity` maps to a party merges into it, which takes its aliases; a node that only
    shares a party's name and kind stays a record of its own."""
    index = _index(
        AFC=_party(types=("Organization",), label="Africa Finance Corporation"),
        ExampleFoundation=_party(types=("Organization",), label="Example Foundation"),
    )
    arcs = _Arcs(
        {
            "AFC": _arcs(("AFC",)),
            "Africa_Finance_Corporation": _arcs(
                ("Afreximbank partner",),
                name=("Africa Finance Corporation",),
                types=("Organization",),
            ),
            "ExampleFoundation": _arcs(codes=("1",)),
            "Example_Foundation": _arcs(name=("Example Foundation",), types=("Organization",)),
            "UNESCO": _arcs(name=("UNESCO",), types=("Organization",)),
            "Residual": _arcs(codes=("98",), name=("other",), types=("DACUnspecifiedParty",)),
        }
    )

    records = entity_records(
        index,
        arcs,
        population=["Africa_Finance_Corporation", "Example_Foundation", "UNESCO", "Residual"],
        same_entity={"Africa_Finance_Corporation": "AFC"},
    )

    assert records == (
        EntityRecord(
            "AFC", "Africa Finance Corporation", "organisation", ("AFC", "Afreximbank partner")
        ),
        EntityRecord("ExampleFoundation", "Example Foundation", "organisation", (), "1"),
        EntityRecord("Example_Foundation", "Example Foundation", "organisation"),
        EntityRecord("Residual", "other", "aggregate", (), "98"),
        EntityRecord("UNESCO", "UNESCO", "organisation"),
    )


def test_the_two_africa_finance_corporation_nodes_merge_into_the_one_the_datasets_publish():
    """The graph holds `AfricaFinanceCorporation`, which carries "AFC" and is the creditor the
    IDS series name, and `Africa_Finance_Corporation`, which no release series names. The
    default `SAME_ENTITY` keeps the first."""
    index = _index(
        AfricaFinanceCorporation=_party(types=("Organization",), label="Africa Finance Corporation")
    )
    arcs = _Arcs(
        {
            "AfricaFinanceCorporation": _arcs(
                ("AFC",), name=("Africa Finance Corporation",), types=("Organization",)
            ),
            "Africa_Finance_Corporation": _arcs(
                name=("Africa Finance Corporation",), types=("Organization",)
            ),
        }
    )

    records = entity_records(
        index, arcs, population=["AfricaFinanceCorporation", "Africa_Finance_Corporation"]
    )

    assert records == (
        EntityRecord(
            "AfricaFinanceCorporation", "Africa Finance Corporation", "organisation", ("AFC",)
        ),
    )


_CANNOT_MERGE = [
    pytest.param(
        _arcs(codes=("2",), name=("B",), types=("Organization",)), "DAC codes", id="codes"
    ),
    pytest.param(_arcs(name=("B",), types=("DACUnspecifiedParty",)), "kinds", id="kinds"),
]


@pytest.mark.parametrize(("b_arcs", "match"), _CANNOT_MERGE)
@pytest.mark.parametrize("party", ["A", "B"])
def test_a_declared_merge_of_two_dac_codes_or_kinds_touching_a_party_refuses(b_arcs, match, party):
    """A merge that cannot hold refuses the part when either side is a code-index party."""
    rows = {"A": _arcs(codes=("1",), name=("A",), types=("Organization",)), "B": b_arcs}
    index = _index(**{party: _party(types=rows[party]["typeOf"], label=party)})
    with pytest.raises(EntityRefused, match=match):
        entity_records(index, _Arcs(rows), population=["A", "B"], same_entity={"B": "A"})


@pytest.mark.parametrize(("b_arcs", "match"), _CANNOT_MERGE)
def test_a_declared_merge_of_two_population_nodes_that_cannot_merge_drops_the_source(
    b_arcs, match, caplog
):
    """With no code-index party on either side, the merge's source is dropped and logged, and
    the target stands."""
    arcs = _Arcs({"A": _arcs(codes=("1",), name=("A",), types=("Organization",)), "B": b_arcs})

    with caplog.at_level(
        logging.WARNING, logger="dfo_data_tools.indexes.entity_resolution.pack.entities"
    ):
        records = entity_records(_index(), arcs, population=["A", "B"], same_entity={"B": "A"})

    assert records == (EntityRecord("A", "A", "organisation", (), "1"),)
    assert [fields["dcids"] for fields in json_fields(caplog, "dcids")] == [["B"]]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(None, id="no-node"),
        pytest.param(_arcs(types=("Organization",)), id="nameless"),
        pytest.param(_arcs(codes=("12a",), name=("X",), types=("Organization",)), id="code"),
        pytest.param(_arcs(name=("X",), types=("Country",)), id="other-type"),
    ],
)
def test_a_population_node_no_party_uses_is_dropped_and_logged_when_it_cannot_build(bad, caplog):
    """One bad organisation no dataset publishes leaves the rest of the part standing."""
    arcs = _Arcs({"X": bad, "UNESCO": _arcs(name=("UNESCO",), types=("Organization",))})

    with caplog.at_level(
        logging.WARNING, logger="dfo_data_tools.indexes.entity_resolution.pack.entities"
    ):
        records = entity_records(_index(), arcs, population=["UNESCO", "X"])

    assert records == (EntityRecord("UNESCO", "UNESCO", "organisation"),)
    assert [fields["dcids"] for fields in json_fields(caplog, "dcids")] == [["X"]]


@pytest.mark.parametrize(
    ("arcs", "label", "match"),
    [
        pytest.param({}, "Org", "holds no node for entity Org", id="no-node"),
        pytest.param({"Org": _arcs()}, None, "entity Org has no graph name", id="nameless"),
        pytest.param({"Org": _arcs()}, "  ", "entity Org has no graph name", id="blank-label"),
        pytest.param({"Org": _arcs(codes=("12a",))}, "Org", "dacCode '12a'", id="non-numeric-code"),
    ],
)
def test_entities_refuse_what_the_resolver_pack_cannot_hold(arcs, label, match):
    index = _index(Org=_party(types=("Organization",), label=label))
    with pytest.raises(EntityRefused, match=match):
        entity_records(index, _Arcs(arcs))


def test_entities_part_reads_back_what_it_writes():
    records = (
        EntityRecord("A", "Á org", "organisation", ("x",), "1"),
        EntityRecord("B", "B", "aggregate", (), None),
    )
    assert parse_entities(entities_json(records)) == records


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"{}", id="not-a-list"),
        pytest.param(b'[{"dcid": "A"}]', id="missing-field"),
        pytest.param(
            b'[{"dcid": "A", "name": "A", "kind": "place", "aliases": [], "dac_code": null}]',
            id="unknown-kind",
        ),
        pytest.param(
            b'[{"dcid": "A", "name": "A", "kind": "aggregate", "aliases": [1], "dac_code": null}]',
            id="non-string-alias",
        ),
        pytest.param(
            b'[{"dcid": "A", "name": "A", "kind": "aggregate", "aliases": [], "dac_code": null},'
            b'{"dcid": "A", "name": "A", "kind": "aggregate", "aliases": [], "dac_code": null}]',
            id="duplicate-dcid",
        ),
        pytest.param(
            b'[{"dcid": "A", "name": " ", "kind": "aggregate", "aliases": [], "dac_code": null}]',
            id="blank-name",
        ),
        pytest.param(
            b'[{"dcid": "", "name": "A", "kind": "aggregate", "aliases": [], "dac_code": null}]',
            id="empty-dcid",
        ),
    ],
)
def test_entities_part_refuses_a_malformed_part(data):
    with pytest.raises(EntityRefused):
        parse_entities(data)
