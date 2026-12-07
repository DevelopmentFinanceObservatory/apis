"""`CodeIndex.enrichment_digest` moves with a party's kind, dataset kinds, class, whole markers,
publications or parent, with the declared composites' tables and with the party reading version, and with
nothing else, so an export that changes none of them re-renders no party-kind file."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model import five_tuples, query
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH

_DAC2A = "provenance/OECD_DAC2A"
_DAC2B = "provenance/OECD_DAC2B"
_WHOLE = [{"dataset": _DAC2A, "covers": ["official"], "years": [1960, 2023]}]


def _donor_in(*datasets: str) -> list[dict[str, str]]:
    """A `parties` row's `published` pairs: a donor in each of `datasets`."""
    return [{"dataset": dataset, "axis": "origin"} for dataset in datasets]


def _party(dcid: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "dcid": dcid,
        "kind": kind,
        "totals": None,
        "types": [],
        "published": _donor_in(_DAC2A),
        **extra,
    }


_ROWS = [
    _party("Gates", "party", party_class="private"),
    _party(
        "DACOfficialDonors",
        "total",
        party_class="official",
        published=_donor_in(_DAC2A, _DAC2B),
        whole=_WHOLE,
    ),
    _party("Africa", "total", totals="africa"),
    _party("DACAfricaUnallocated", "residual", party_class="residual"),
]


def _index(parties: list[dict[str, Any]], **payload_overrides: Any) -> CodeIndex:
    payload = json.loads(FIXTURE_PATH.read_text())
    payload["parties"] = parties
    payload.update(payload_overrides)
    return parse_index(payload)


def _replaced(row: int, **changes: Any) -> list[dict[str, Any]]:
    return [{**party, **changes} if at == row else party for at, party in enumerate(_ROWS)]


def test_the_digest_ignores_row_order_labels_groups_and_the_stamp():
    baseline = _index(_ROWS).enrichment_digest

    assert _index(list(reversed(_ROWS))).enrichment_digest == baseline
    assert _index(_replaced(0, label="Gates Foundation")).enrichment_digest == baseline
    assert _index(_replaced(2, totals="Africa")).enrichment_digest == baseline
    restamped = json.loads(FIXTURE_PATH.read_text())["stamp"] | {"content_hash": "another-export"}
    assert _index(_ROWS, stamp=restamped).enrichment_digest == baseline


def _marked(party_class: str | None = "official", **marker: Any) -> list[dict[str, Any]]:
    return _replaced(
        1,
        published=_donor_in(_DAC2A, _DAC2B),
        party_class=party_class,
        whole=[{**_WHOLE[0], **marker}],
    )


@pytest.mark.parametrize(
    "changed",
    [
        _replaced(3, kind="total", party_class=None),
        _replaced(0, party_class="official"),
        _marked(covers=["official", "residual"], party_class=None),
        _marked(years=[1960, 2022]),
        _marked(years=None),
        _marked(dataset=_DAC2B),
        _replaced(
            1,
            published=_donor_in(_DAC2A, _DAC2B),
            whole=[*_WHOLE, {**_WHOLE[0], "dataset": _DAC2B}],
        ),
        _replaced(1, whole=[], party_class=None),
        _ROWS[:-1],
        _replaced(
            0,
            published=_donor_in(_DAC2A, _DAC2B),
            dataset_kinds=[{"dataset": _DAC2A, "kind": "total"}],
        ),
        _replaced(1, published=_donor_in(_DAC2A, _DAC2B, "provenance/OECD_DAC1")),
        _replaced(0, published=_donor_in(_DAC2A, _DAC2B)),
        _replaced(0, parent="DACAfricaUnallocated"),
    ],
    ids=[
        "kind",
        "class",
        "covers",
        "window",
        "window_dropped",
        "dataset",
        "marker_added",
        "markers_dropped",
        "party_dropped",
        "dataset_kind",
        "marked_total_published",
        "party_published",
        "parent",
    ],
)
def test_the_digest_moves_when_a_kind_a_class_a_marker_a_window_or_a_publication_changes(
    changed: list[dict[str, Any]],
):
    assert _index(changed).enrichment_digest != _index(_ROWS).enrichment_digest


def test_the_digest_moves_when_the_party_reading_version_moves(monkeypatch: pytest.MonkeyPatch):
    """A change to how a row is read re-renders every party file though no row changed."""
    baseline = _index(_ROWS).enrichment_digest
    monkeypatch.setattr(five_tuples, "PARTY_READING_VERSION", five_tuples.PARTY_READING_VERSION + 1)

    assert _index(_ROWS).enrichment_digest != baseline


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param({"tables": (_DAC2A, _DAC2B)}, id="tables"),
        pytest.param({"marker_table": None}, id="marker-table"),
        pytest.param({"bound_total": "DACAfrica"}, id="bound-total"),
    ],
)
def test_the_digest_moves_when_a_composites_reading_moves(
    monkeypatch: pytest.MonkeyPatch, changed: dict[str, Any]
):
    """A composite provenance reads kinds and markers through its tables, the one table it
    reads markers from and the total its destination binding keeps, so a party cell on its
    rows moves with them."""
    baseline = _index(_ROWS).enrichment_digest
    reads = dict(query.declared_composite_reads())
    ref, read = next((ref, read) for ref, read in reads.items() if read.marker_table)
    monkeypatch.setattr(
        five_tuples, "declared_composite_reads", lambda: {**reads, ref: replace(read, **changed)}
    )

    assert _index(_ROWS).enrichment_digest != baseline
