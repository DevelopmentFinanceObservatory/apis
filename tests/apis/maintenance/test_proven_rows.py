"""Whether a frame's rows give the `cv_` of a v1 record (`pin_migration.proven_rows`), under the
two rules v1 has named versions by. The frames are the frame grammar's published vectors, and
each `cv1` name is the one the release that minted under `cv1` gives the vector's rows with the
lineage stated here."""

from __future__ import annotations

import importlib.resources
import io
import json
from datetime import UTC, datetime

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.maintenance.pin_migration import Outcome, PinSkipped, proven_rows
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_data_tools.materialise.output.formats import write_canonical_frame

_LINEAGE = {
    "graph_revision": "graph-rev-2024-01",
    "source_revisions": [{"source": "OECD_DAC_CRS", "revision": "rev-7"}],
}
_BASIC = {
    **_LINEAGE,
    "facets": [],
    "mint_facets": [{"axis": "provenance", "ref": "OECD_DAC2A", "basis": "bound"}],
}
_TWO_FACETS = {
    "graph_revision": "graph-rev-2024-01",
    "source_revisions": [
        {"source": "WORLD_BANK_WDI", "revision": "rev-3"},
        {"source": "IMF_GFS", "revision": "rev-1"},
        {"source": "OECD_DAC_CRS", "revision": "rev-7"},
    ],
    "mint_facets": [
        {"axis": "provenance", "ref": "OECD_DAC2A", "basis": "bound"},
        {"axis": "measurementMethod", "ref": "GrantEquivalent", "basis": "bound"},
    ],
}
_RATED = {"recipe": "fx_convert", "rate_table_version": "fx-2024-01", "members": []}
_DEFLATED = {
    "recipe": "fx_deflate_convert",
    "rate_table_version": "fx-2024-01",
    "deflator_table_version": "defl-2024-01",
    "members": [{"stat_var": "dcid:sv_a", "native_unit": "dcid:EUR"}],
}
_CONVERTED = {
    **_LINEAGE,
    "mint_facets": [
        {
            "axis": "unit",
            "ref": {"currency": "EUR", "prices": "constant", "base_year": 2023},
            "basis": "bound",
        }
    ],
}
_BASIC_NAME = "cv_b176e58ef98e9fb627e29ba6a005e65a"
_DEFLATED_NAME = "cv_4dc92947dabc481afd606a42bde10c4a"


def _vector(name: str) -> tuple[bytes, dict[str, object]]:
    """The canonical Parquet of a published frame vector's rows, and the vector."""
    root = importlib.resources.files("dfo_frame_grammar") / "vectors" / "frame"
    vector = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    sink = io.BytesIO()
    frame = Frame.build(role_keys=vector["role_keys"], rows=vector["rows"])
    write_canonical_frame((frame,), sink=sink)
    return sink.getvalue(), vector


def _stored(content_version: str, trace: dict[str, object]) -> StoredVersion:
    return StoredVersion(
        subject_id="spec_" + "1" * 32,
        subject_kind="spec",
        content_version=content_version,
        schema_version=1,
        facts=ManifestFacts(
            prepared_at=datetime(2026, 9, 1, tzinfo=UTC),
            definition={},
            coverage={},
            citation={},
            trace=trace,
            warnings=(),
        ),
    )


@pytest.mark.parametrize(
    ("vector", "trace", "name"),
    [
        ("frame-basic-single-row", {}, None),
        ("frame-basic-single-row", _BASIC, None),
        ("frame-basic-single-row", _BASIC, _BASIC_NAME),
        (
            "frame-basic-single-row",
            {"graph_revision": "graph-rev-2024-01", "mint_facets": []},
            "cv_b3258dfdcb112ff4018bc3f2442b11db",
        ),
        ("frame-basic-single-row", _TWO_FACETS, "cv_2bc382bfb068ba26c892403329485385"),
        ("frame-converted-unit", {**_CONVERTED, "conversion": [_DEFLATED]}, _DEFLATED_NAME),
        (
            "frame-converted-unit",
            {**_CONVERTED, "conversion": [_RATED]},
            "cv_326caefbda0e6836511805c05012a286",
        ),
    ],
    ids=[
        "hash-alone",
        "hash-alone-with-a-lineage-stated",
        "lineage",
        "no-source-revisions",
        "several-sources-and-facets-in-any-order",
        "deflated",
        "converted-without-a-deflator",
    ],
)
def test_rows_that_give_the_old_name_under_either_rule_are_proven(vector, trace, name):
    data, published = _vector(vector)
    old = name or str(published["expected_content_version"])

    _, rows_sha256 = proven_rows(data, stored=_stored(old, trace), source="a file")

    assert rows_sha256 == published["expected_frame_sha256"]


@pytest.mark.parametrize(
    ("vector", "trace", "name"),
    [
        ("frame-converted-unit", _BASIC, _BASIC_NAME),
        ("frame-basic-single-row", {**_BASIC, "graph_revision": "graph-rev-2"}, _BASIC_NAME),
        ("frame-basic-single-row", {**_BASIC, "conversion": [_RATED]}, _BASIC_NAME),
        ("frame-basic-single-row", {"mint_facets": _BASIC["mint_facets"]}, _BASIC_NAME),
        ("frame-basic-single-row", _LINEAGE, _BASIC_NAME),
        (
            "frame-converted-unit",
            {**_CONVERTED, "conversion": [_DEFLATED, _DEFLATED]},
            _DEFLATED_NAME,
        ),
    ],
    ids=[
        "other-rows",
        "other-lineage",
        "a-conversion-the-name-lacks",
        "no-graph-revision",
        "no-mint-facets",
        "two-conversions",
    ],
)
def test_rows_that_give_another_name_under_both_rules_are_unproven(vector, trace, name):
    data, _ = _vector(vector)

    with pytest.raises(PinSkipped) as skipped:
        proven_rows(data, stored=_stored(name, trace), source="a file")

    assert skipped.value.outcome is Outcome.ROWS_UNPROVEN
