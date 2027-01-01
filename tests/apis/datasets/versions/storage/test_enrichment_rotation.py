"""A file that can hold a party-kind cell is linked under a key salted with the code index's
`enrichment_digest`, so a change to a party's kind re-renders it; any other file keeps its key.

Two code indexes that differ in one party's kind serve the same version from one shared store.
The party-kind file each lists carries its index's digest as `enrichment_stamp`, and its
`rendering` is the same under both. A frame with no party role writes no party-kind cell, so
its file has one link under both.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from types import MappingProxyType

import pytest

from dfo_apis.datasets.versions.storage.version_store import (
    current_rendering_keys,
    enriched_rendering_key,
    rendering_key,
)
from dfo_apis.datasets.wire.records.versions import (
    carries_party_kind,
    enrichment_stamp,
)
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.vocabulary import roles
from tests.apis.datasets._v1_rows import link_digest
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE

_CHANGED_PARTY = "DACAfricaUnallocated"


@pytest.fixture(scope="module")
def index_x() -> CodeIndex:
    return get_index()


@pytest.fixture(scope="module")
def index_y(index_x: CodeIndex) -> CodeIndex:
    """The fixture index with one residual read as a party."""
    payload = json.loads(gzip.decompress(INDEX_FIXTURE.read_bytes()))
    for row in payload["parties"]:
        if row["dcid"] == _CHANGED_PARTY:
            assert row["kind"] == "residual"
            row["kind"] = "party"
            row["party_class"] = "official"
    index = parse_index(payload)
    assert index.parties[_CHANGED_PARTY] == replace(
        index_x.parties[_CHANGED_PARTY], kind="party", party_class="official"
    )
    return index


_PARQUET = {"format": "parquet", "bundle": False}


@pytest.mark.parametrize(
    ("rendering", "carries"),
    [
        pytest.param({**_PARQUET, "layout": 4}, True, id="long-layout"),
        pytest.param({**_PARQUET, "layout": "frame"}, False, id="frame-no-token"),
        *(
            pytest.param({**_PARQUET, "layout": "frame", "columns": [token]}, True, id=token)
            for token in (
                "party_kind",
                "party_class",
                "party_whole",
                "financingRecipient_party_class",
                "financingProvider_party_whole",
            )
        ),
        pytest.param(
            {**_PARQUET, "layout": "frame", "columns": ["financingRecipient_iso3"]},
            False,
            id="graph-field-token",
        ),
        pytest.param({"format": "frame"}, False, id="canonical-frame"),
    ],
)
def test_a_rendering_carries_party_cells_when_its_layout_or_a_party_field_token_writes_them(
    rendering, carries
):
    assert carries_party_kind(rendering) is carries


_EXTENDER = "financingExtender"
_EXTENDER_KINDS = {**_PARQUET, "layout": "frame", "columns": [f"{_EXTENDER}_party_kind"]}


def test_a_file_linked_party_free_under_an_earlier_party_role_set_is_not_served_now(
    monkeypatch: pytest.MonkeyPatch,
):
    """Before spec-kit 8a3b452 placed `financingExtender` on a flow axis, a frame whose one
    role was the extender held no party role, so its kind file was linked under `NO_PARTY_ROLE`
    with empty kind cells. That link answers no lookup under today's roles; the digest-salted
    and unsalted keys are the same under both."""
    digest = "d" * 64
    earlier = {role: axis for role, axis in roles.ROLE_AXES.items() if role != _EXTENDER}
    with monkeypatch.context() as before:
        before.setattr(roles, "ROLE_AXES", MappingProxyType(earlier))
        stamp = enrichment_stamp(
            _EXTENDER_KINDS, role_columns=[_EXTENDER], enrichment_digest=digest
        )
        assert stamp is None
        linked = enriched_rendering_key(_EXTENDER_KINDS, link_digest(_EXTENDER_KINDS, stamp=stamp))
        keys_before = current_rendering_keys(_EXTENDER_KINDS, digest)
        unsalted_before = rendering_key(_EXTENDER_KINDS)

    keys_now = current_rendering_keys(_EXTENDER_KINDS, digest)

    assert linked == keys_before[1]
    assert linked not in keys_now
    assert keys_now[0] == keys_before[0]
    assert rendering_key(_EXTENDER_KINDS) == unsalted_before
