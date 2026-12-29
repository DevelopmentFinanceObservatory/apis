"""A dataset version stored before versions counted their reporters takes the verdict and the
policy stamp when it is minted again.

The mint, or the collapse, counts its own rows and stores `reporters_combined` or
`reporters_summed` with the version, in its column and its body, under the overlap policy's key.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, cast

import pytest

from dfo_apis.datasets.analysis.runner.requests import overlap_policy_key
from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from tests.apis.datasets._groupby_doubles import (
    _APART,
    _FOUR,
    _RECIPIENT,
    _SECOND_RECIPIENT,
    _THIRD_RECIPIENT,
    _Declared,
    _ledger_code_index,
    _ledger_coverage_service,
    _ledger_graph,
    _ledger_sdmx_transport,
    _ledger_spec,
)
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.maintenance.recorded_versions import mint_record, recording_dependencies

_SUM = {"groupby": {"by": ["recipient"], "op": "sum"}}


@dataclass(frozen=True)
class _Rig:
    deps: MintDeps
    store: FakeVersionRecordDatasetStore
    policy: str


def _rig(declared: _Declared) -> _Rig:
    store = FakeVersionRecordDatasetStore()
    code_index = _ledger_code_index(declared, absent_zero=True)
    deps = recording_dependencies(
        store=store,
        artifacts=_InventoryRecordingArtifactStore(inventory=LiveArtifactInventory(store=store)),
        graph=_ledger_graph(declared=declared),
        transport=_ledger_sdmx_transport(declared),
        code_index=code_index,
        coverage=_ledger_coverage_service(declared),
    )
    return _Rig(deps, store, overlap_policy_key(overlapping_reporters(code_index)))


_REPORTER_CODES = ("reporters_summed", "reporters_combined")


def _without_reporter_warnings(rig: _Rig, spec_id: str, content_version: str) -> None:
    """Rewrite the version row as an image that counted no reporters stored it, holding
    neither reporter warning and no policy stamp."""
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings, immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        assert row is not None
        kept = [
            warning
            for warning in cast("list[dict]", row["warnings"])
            if warning["code"] not in _REPORTER_CODES
        ]
        body = cast("dict", row["immutable_body"])
        body = {
            **body,
            "warnings": [w for w in body["warnings"] if w["code"] not in _REPORTER_CODES],
        }
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s, immutable_body = %s, "
            "reporter_policy_key = NULL WHERE subject_id = %s AND content_version = %s",
            (json.dumps(kept), json.dumps(body), spec_id, content_version),
        )


def _policy_stamp(rig: _Rig, spec_id: str, content_version: str) -> str | None:
    """The overlap policy key the version row's reporter verdict was counted under."""
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT reporter_policy_key FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    return row["reporter_policy_key"]


def _stored_warnings(rig: _Rig, spec_id: str, content_version: str) -> tuple[Any, Any]:
    with rig.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings, immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    return row["warnings"], cast("dict", row["immutable_body"])["warnings"]


def _reporter_codes(warnings: list) -> list[tuple[str, int | None]]:
    return [
        (warning["code"], warning.get("reporting_organisation_count"))
        for warning in warnings
        if warning["code"] in ("reporters_summed", "reporters_combined")
    ]


@pytest.mark.parametrize(
    ("declared", "recipients", "verdict"),
    [
        pytest.param(
            _APART,
            (_RECIPIENT, _SECOND_RECIPIENT),
            [("reporters_combined", 2)],
            id="keeping-them-apart",
        ),
        pytest.param(
            _FOUR,
            (_RECIPIENT, _SECOND_RECIPIENT, _THIRD_RECIPIENT),
            [("reporters_summed", 2)],
            id="summed",
        ),
    ],
)
def test_a_collapse_minted_again_stores_its_verdict_and_policy_stamp(
    declared: _Declared,
    recipients: tuple[str, ...],
    verdict: list[tuple[str, int | None]],
) -> None:
    """A collapse stored before versions counted their reporters holds no reporter warning
    and no stamp. A mint that renders it again counts its
    input rows, so the version's row takes that verdict and the current policy's stamp, in
    its column and its body."""
    spec_id, sidecar = _ledger_spec(recipients=recipients)
    rig = _rig(declared)
    options = {"bundle": False, **_SUM}
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options=options)
    content_version = minted["content_version"]
    fresh = copy.deepcopy(_stored_warnings(rig, spec_id, content_version))
    assert _reporter_codes(fresh[0]) == verdict
    _without_reporter_warnings(rig, spec_id, content_version)

    again = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options=options)

    assert again["content_version"] == content_version
    column, body = _stored_warnings(rig, spec_id, content_version)
    assert _reporter_codes(column) == _reporter_codes(body) == verdict
    assert (column, body) == fresh
    assert _policy_stamp(rig, spec_id, content_version) == rig.policy


def test_a_raw_version_minted_again_stores_its_verdict_and_policy_stamp() -> None:
    """A version stored with no reporter verdict and no stamp, minted again, takes the verdict
    the build counts and the current policy's stamp."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    rig = _rig(_APART)
    minted = mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    content_version = minted["content_version"]
    fresh = copy.deepcopy(_stored_warnings(rig, spec_id, content_version))
    _without_reporter_warnings(rig, spec_id, content_version)

    mint_record(rig.deps, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})

    assert _stored_warnings(rig, spec_id, content_version) == fresh
    assert _policy_stamp(rig, spec_id, content_version) == rig.policy
