"""A summed cell whose last bit moves, with the same frame and options: every name a reader holds
for a sum that is a grammar frame moves with it, so no stored name serves other bytes. The mint
door's version, the derived version's record and an analysis root's summed read are named by the
summed frame's hash. A sum that is no grammar frame (`groupby.yields_grammar_frame`) has no
version of its own: in every layout its file is a link of the version it sums, keyed by its
rendering and the sum rule (`versions.SUM_RULE`, `version_store.rendering_key`), so its name moves
with its bytes only across a change of the rule."""

from __future__ import annotations

import logging
import struct
from dataclasses import replace
from typing import Any

import httpx
import pyarrow as pa
import pytest

from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.roots import source as analysis_roots
from dfo_apis.datasets.frames.move_facts import MOVE_FACTS_FAILED_MARKER
from dfo_apis.datasets.versions.storage import version_store
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.datasets.wire.records import versions
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.materialise.output import groupby_codes, reshape
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._groupby_doubles import (
    _CSV_BODY,
    _IDENTITY,
    _MEMBER_A,
    _MEMBER_ARCS,
    _MEMBER_B,
    _RECIPIENT,
    _coverage_service,
    _spec_id_and_sidecar,
)
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.serving.reads.test_serve_groupby_collapse import _mint
from tests.apis.datasets.test_analysis_summed_roots import _aggregate
from tests.apis.datasets.test_legacy_analysis_summed_roots import (
    _BARE,
    _SUMMED,
    _derived_version,
    _post,
    _rig,
    _two_axis_code_index,
)

_MEMBER_C = "FamilyMemberC"


def _flipped(value: float) -> float:
    """`value` with the last bit of its significand flipped."""
    (bits,) = struct.unpack("<q", struct.pack("<d", value))
    return struct.unpack("<d", struct.pack("<q", bits ^ 1))[0]


def _flip_a_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """From now on, the first total of every fold stage has its last bit flipped, and so does
    every total of the whole-table row engine."""
    totals = groupby_codes.group_totals

    def flipping(*args: Any, **kwargs: Any) -> tuple[pa.Array, pa.Array | None]:
        sums, held_null = totals(*args, **kwargs)
        cells = sums.to_pylist()
        cells[0] = _flipped(cells[0])
        return pa.array(cells, pa.float64()), held_null

    summed_total = reshape.summed_total
    monkeypatch.setattr(groupby_codes, "group_totals", flipping)
    monkeypatch.setattr(reshape, "summed_total", lambda values: _flipped(summed_total(values)))


def _grammar_names() -> dict[str, Any]:
    """The names of a sum of two StatVars that is a grammar frame, on each path, and of the
    version it sums."""
    client, store, root = _rig()
    spec_id, sidecar = _spec_id_and_sidecar()
    minted = _mint(client, spec_id=spec_id, sidecar=sidecar, options={**_BARE, "groupby": _SUMMED})
    derived = _derived_version(store)
    response = _post(client, _aggregate(root, group_by=["recipient"]))
    assert response.status_code == 200, response.text
    (read,) = response.json()["derived_roots"]
    return {
        "mint": minted["content_version"],
        "derived": derived["content_version"],
        "summed_read": (read["content_version"], response.json()["frame_content_version"]),
        "base": root["content_version"],
    }


@pytest.mark.parametrize("path", ["mint", "derived", "summed_read"])
def test_a_summed_cell_that_moves_moves_the_name_of_its_grammar_frame(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    summed = _grammar_names()
    _flip_a_total(monkeypatch)
    flipped = _grammar_names()

    assert flipped["base"] == summed["base"]
    assert flipped[path] != summed[path]


def _three_member_rig() -> tuple[Any, FakeVersionRecordDatasetStore, str, dict[str, Any]]:
    """A client over a minted dataset of three StatVars whose `otherAxis`, an axis no sum
    collapses, holds `OtherX` for two and `OtherY` for the third, so a sum keeping no axis is
    two groups, the first of two StatVars, and no grammar frame."""
    base = _two_axis_code_index()
    summable, other = base.declarations.values()
    (row_a,) = (row for row in base.statvars if row.dcid == _MEMBER_A)
    index = CodeIndex(
        stamp=base.stamp,
        declarations=(summable, replace(other, summable=False)),
        codes=(
            *base.codes,
            CodeRow(
                dcid="OtherY",
                code_system="otherAxis",
                code="Y",
                label="Other value Y",
                synonyms=(),
                parent=None,
            ),
        ),
        statvars=(
            *base.statvars,
            replace(
                row_a,
                dcid=_MEMBER_C,
                constraint_properties={**row_a.constraint_properties, "otherAxis": "OtherY"},
            ),
        ),
    )
    arcs = {**_MEMBER_ARCS, "constraintProperties": ("testAxis", "otherAxis")}
    graph = FakeMintGraphReader(
        arcs={
            _MEMBER_A: {**arcs, "testAxis": ("TestAxisA",), "otherAxis": ("OtherX",)},
            _MEMBER_B: {**arcs, "testAxis": ("TestAxisB",), "otherAxis": ("OtherX",)},
            _MEMBER_C: {**arcs, "testAxis": ("TestAxisA",), "otherAxis": ("OtherY",)},
        },
        labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"},
    )
    body = (
        _CSV_BODY + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_C},{_RECIPIENT},USD,GrantEquivalent,"
        "NotApplicable,OECD_DAC2A,2020,250,,facet1\r\n"
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )
    )
    slot = {"property": "otherAxis", "binding": {"state": "set", "refs": ["OtherX", "OtherY"]}}
    identity = {**_IDENTITY, "slots": [*_IDENTITY["slots"], slot]}
    spec_id = recompute_identity(identity).spec_id
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=graph,
        sdmx_transport=transport,
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=index,
        coverage=_coverage_service(stat_vars=(_MEMBER_A, _MEMBER_B, _MEMBER_C)),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    return client, store, spec_id, {"schema_version": 1, "spec_id": spec_id, "identity": identity}


_LAYOUTS: dict[str, dict[str, Any]] = {
    "csv": {"format": "csv", "bundle": False},
    "long": {"format": "parquet", "bundle": False},
    "wide": {
        "format": "csv",
        "bundle": False,
        "pivot": {"index": "stat_var_otherAxis", "columns": "time_period"},
    },
}
"""A rendering in each layout a file of a sum that is no grammar frame can take: the long layout
as CSV and as Parquet, and a pivot. The frame layout holds a frame, so it refuses such a sum."""


def _links(store: FakeVersionRecordDatasetStore) -> set[tuple[str, str, str]]:
    """Each link the store holds: its version, key and digest."""
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT * FROM datasets.version_artifact")
    return {(row["content_version"], row["rendering_key"], row["artifact_digest"]) for row in rows}


def _summing_mint(
    client: Any, spec_id: str, sidecar: dict[str, Any], layout: str
) -> dict[str, Any]:
    return _mint(
        client, spec_id=spec_id, sidecar=sidecar, options={**_LAYOUTS[layout], "groupby": _SUMMED}
    )


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_a_summed_cell_that_moves_moves_the_bytes_of_a_sum_that_is_no_grammar_frame(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    def digests() -> set[str]:
        client, store, spec_id, sidecar = _three_member_rig()
        _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
        before = _links(store)
        assert (
            _summing_mint(client, spec_id, sidecar, layout)["content_version"]
            == next(iter(before))[0]
        )
        return {digest for _, _, digest in _links(store) - before}

    summed = digests()
    _flip_a_total(monkeypatch)
    flipped = digests()

    assert summed and flipped and not summed & flipped


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_a_sum_added_under_an_earlier_sum_rule_renders_again_in_any_layout(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """A sum that is no grammar frame is a link of the version it sums, named by that version
    and its link key, so within one sum rule it keeps its name when its bytes move. Its key
    carries the sum rule (`versions.SUM_RULE`) in every layout, so a file one store linked under
    an earlier rule serves no request under this one: the next request renders the sum again
    and links its new bytes under a key of their own."""
    client, store, spec_id, sidecar = _three_member_rig()
    _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    with monkeypatch.context() as earlier:
        for module in (versions, version_store):
            earlier.setattr(module, "SUM_RULE", "earlier_rule")
        _summing_mint(client, spec_id, sidecar, layout)
    before = _links(store)
    _flip_a_total(monkeypatch)

    _summing_mint(client, spec_id, sidecar, layout)

    (added,) = _links(store) - before
    assert added[0] in {version for version, _, _ in before}
    assert added[1] not in {key for _, key, _ in before}
    assert added[2] not in {digest for _, _, digest in before}


@pytest.mark.parametrize("columns", [[], ["recipient_type"]])
def test_a_root_whose_sum_is_no_grammar_frame_answers_the_refusal_of_its_unsummed_read(
    columns: list[str],
) -> None:
    """The root's sum refuses the frame layout, so the root is read unsummed, with or without
    columns, and the analysis refuses the StatVars it holds."""
    client, _, spec_id, sidecar = _three_member_rig()
    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {"spec_id": spec_id, "content_version": base, "rendering": {"columns": columns}}

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "stat_var_unresolved"


def test_a_sum_that_is_no_grammar_frame_refuses_the_frame_layout() -> None:
    client, _, spec_id, sidecar = _three_member_rig()
    _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)

    response = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {**_BARE, "groupby": _SUMMED},
        },
    )

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "rollup_not_summable"


def test_a_dataset_whose_sum_is_no_grammar_frame_mints_with_no_facts_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _, spec_id, sidecar = _three_member_rig()

    with caplog.at_level(logging.WARNING):
        minted = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)

    assert MOVE_FACTS_FAILED_MARKER not in caplog.text
    assert minted["move_facts"] is not None


def test_the_facts_of_a_root_whose_sum_is_no_grammar_frame_describe_its_unsummed_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file's facts make the summed read an analysis root makes, which refuses
    `unsummed_axis_values` as the root's read does, so they describe the unsummed read the root
    gets."""
    served: list[tuple[Any, Any]] = []
    resolve = analysis_roots.LiveRootSource.resolve
    read = analysis_roots.LiveRootSource.read

    def resolving(self: Any, root: Any, **kwargs: Any) -> Any:
        resolved = resolve(self, root, **kwargs)
        served.append((resolved, None))
        return resolved

    def reading(self: Any, root: Any) -> Any:
        frame = read(self, root)
        served.append((None, frame))
        return frame

    monkeypatch.setattr(analysis_roots.LiveRootSource, "resolve", resolving)
    monkeypatch.setattr(analysis_roots.LiveRootSource, "read", reading)
    client, _, spec_id, sidecar = _three_member_rig()
    minted = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    root = {"spec_id": spec_id, "content_version": minted["content_version"]}

    _post(client, _aggregate(root, group_by=["recipient"]))

    ((resolved, _), (_, frame)) = served
    stat_vars = len(set(frame.table.column("stat_var").to_pylist()))
    facts = minted["move_facts"]
    assert resolved.sum_refused == {"axis": "otherAxis", "precondition": "unsummed_axis_values"}
    assert facts["summed_read"] == {
        "refusal": resolved.sum_refused["precondition"],
        "stat_vars": stat_vars,
    }
    assert (facts["rows"], facts["stat_vars"]) == (frame.num_rows, stat_vars)
