"""A summed cell whose last bit moves, with the same frame and options: every name a reader holds
for a sum that is a grammar frame moves with it, so no stored name serves other bytes. The mint
door's version, the derived version's record and an analysis root's summed read are named by the
summed frame's hash. A sum that is no grammar frame (`groupby.yields_grammar_frame`) has no
version of its own: its file is a link of the version it sums, keyed by its rendering and
`versions.RENDER_FORMAT` (`version_store.rendering_key`), so its name moves with its bytes only
across a change of the format."""

from __future__ import annotations

import struct
from dataclasses import replace
from typing import Any

import httpx
import pyarrow as pa
import pytest

from code_index import CodeIndex, CodeRow
from datasets_api import version_store
from datasets_api.recipe_store import LiveRecipeStore
from datasets_api.version_store import LiveVersionLister
from materialise import groupby_codes, reshape
from spec_registry.identity import recompute_identity

from ._description_doubles import _FakeHeadStore
from ._graph_doubles import FakeMintGraphReader
from ._version_record_store import FakeVersionRecordDatasetStore
from .test_analysis_summed_roots import (
    _BARE,
    _SUMMED,
    _aggregate,
    _derived_version,
    _post,
    _rig,
    _two_axis_code_index,
)
from .test_definition_door import _client
from .test_serve_groupby_collapse import (
    _CSV_BODY,
    _IDENTITY,
    _MEMBER_A,
    _MEMBER_ARCS,
    _MEMBER_B,
    _RECIPIENT,
    _coverage_service,
    _mint,
    _spec_id_and_sidecar,
)

_MEMBER_C = "FamilyMemberC"


def _flipped(value: float) -> float:
    """`value` with the last bit of its significand flipped."""
    (bits,) = struct.unpack("<q", struct.pack("<d", value))
    return struct.unpack("<d", struct.pack("<q", bits ^ 1))[0]


def _flip_a_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """From now on, the first total of every fold stage has its last bit flipped, and so does
    every total of the whole-table row engine."""
    totals = groupby_codes._totals

    def flipping(*args: Any, **kwargs: Any) -> tuple[pa.Array, pa.Array | None]:
        sums, held_null = totals(*args, **kwargs)
        cells = sums.to_pylist()
        cells[0] = _flipped(cells[0])
        return pa.array(cells, pa.float64()), held_null

    summed_total = reshape.summed_total
    monkeypatch.setattr(groupby_codes, "_totals", flipping)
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


def _frameless_sum() -> tuple[tuple[str, str], str]:
    """The name of the file of a sum that is no grammar frame, its version and link key, and
    the digest of its bytes."""
    client, store, spec_id, sidecar = _three_member_rig()
    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    with store.transaction() as tx:
        before = {
            row["rendering_key"] for row in tx.fetch_all("SELECT * FROM datasets.version_artifact")
        }
    minted = _mint(client, spec_id=spec_id, sidecar=sidecar, options={**_BARE, "groupby": _SUMMED})
    with store.transaction() as tx:
        (link,) = (
            row
            for row in tx.fetch_all("SELECT * FROM datasets.version_artifact")
            if row["rendering_key"] not in before
        )
    assert minted["content_version"] == link["content_version"] == base
    return (link["content_version"], link["rendering_key"]), link["artifact_digest"]


def test_a_summed_cell_that_moves_moves_the_bytes_of_a_sum_that_is_no_grammar_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, summed = _frameless_sum()
    _flip_a_total(monkeypatch)
    _, flipped = _frameless_sum()

    assert flipped != summed


_EARLIER_FORMAT = "axis_dcid_party_kind"
"""The render format whose summed cells added three or more values in the order of their rows."""


def test_the_render_format_of_summed_cells_moves_the_name_of_a_sum_that_is_no_grammar_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Within one render format a sum that is no grammar frame keeps its name when its bytes
    move, since it is named by the version it sums and its link key: its name follows its bytes
    only across a change of `versions.RENDER_FORMAT`. The format that made its summed cells the
    correctly rounded sum (`reshape.summed_total`) gives it a name apart from the earlier one."""
    summed, _ = _frameless_sum()
    monkeypatch.setattr(version_store, "RENDER_FORMAT", _EARLIER_FORMAT)
    earlier, _ = _frameless_sum()

    assert summed[0] == earlier[0]
    assert summed[1] != earlier[1]


def test_a_root_whose_sum_is_no_grammar_frame_answers_the_refusal_of_its_unsummed_read() -> None:
    """The file of the root's sum holds no `stat_var` column, so it states no move facts, and
    the analysis refuses the root read unsummed."""
    client, _, spec_id, sidecar = _three_member_rig()
    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {"spec_id": spec_id, "content_version": base, "rendering": {"columns": []}}

    response = _post(client, _aggregate(root, group_by=["recipient"]))

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "stat_var_unresolved"
