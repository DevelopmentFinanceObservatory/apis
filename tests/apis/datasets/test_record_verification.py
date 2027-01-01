"""Verification names a persisted pair and preserves the runner's no-write admission."""

import hashlib
import json
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as, caller_class
from dfo_apis.datasets.analysis.runner.requests import DerivedRoot
from tests.apis.datasets._deps_doubles import Unwired, fake_deps


def test_legacy_record_verifies_the_named_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    from dfo_apis.datasets.execution import verify

    pair = FrameRef(spec_id="ops_" + "a" * 32, content_version="ocv_" + "b" * 32)
    observed = []

    def compare(body, *, source, stores, bounds, charge, trace_id):
        assert caller_class() == CallerClass.outside
        assert body.verify is True
        assert body.latest is False
        assert body.tree == DerivedRoot.model_validate(pair.model_dump())
        assert source.recipe(spec_id=pair.spec_id, content_version=pair.content_version) == {}
        assert trace_id == "trace"
        return SimpleNamespace(outcome="same")

    def recipe(*, spec_id, content_version):
        observed.append(FrameRef(spec_id=spec_id, content_version=content_version))
        return SimpleNamespace(body={})

    current = SimpleNamespace(
        recipe_store=SimpleNamespace(read_recipe=recipe), materialise_ledger=None
    )
    monkeypatch.setattr(verify, "analysis_stores", lambda *args, **kwargs: None)
    monkeypatch.setattr(verify, "held_file", lambda stores, ref: object() if ref == pair else None)
    monkeypatch.setattr(verify, "analysis_bounds", lambda *args: None)
    monkeypatch.setattr(verify, "verify_analysis", compare)
    with admitting_as(CallerClass.background):
        result = verify.verify_record(
            deps=cast(Any, Unwired("definition deps")),
            current=cast(Any, current),
            services=cast(Any, Unwired("native build services")),
            spec_id=pair.spec_id,
            content_version=pair.content_version,
            trace_id="trace",
        )

    assert result.outcome == "same"
    assert observed == [pair]


@pytest.mark.parametrize(
    "saved_value, scenario",
    [(50.0, "same"), (51.0, "different"), (50.0, "withdrawn"), (50.0, "missing-period")],
)
def test_native_record_replays_its_archived_input(monkeypatch, saved_value, scenario):
    from io import BytesIO

    from dfo_frame_grammar import stream_frame_sha256

    from dfo_apis.datasets.analysis.builds import stored_inputs
    from dfo_apis.datasets.analysis.runner.requests import RootRecipeMissing
    from dfo_apis.datasets.execution.verify import verify_record
    from dfo_apis.datasets.serving.builds.build import BuildServices
    from dfo_apis.stores.artifacts.store import Tier
    from dfo_apis.stores.database.stored_facts import (
        BUILD,
        CALCULATION_RULES,
        FACTS_FORMAT,
        BuildFacts,
    )
    from dfo_apis.stores.database.v2_versions import RecordedFile, Version, Withdrawal
    from dfo_apis.stores.database.version_id import derived_version_id
    from dfo_data_tools.materialise.output.formats import write_canonical_frame
    from tests.apis.datasets._frame_chunks import frame_of_rows
    from tests.apis.datasets.serving.builds._support import build_deps

    source_id = "spec_" + "b" * 32
    source_version = "cv_" + "b" * 32
    unrelated_version = "cv_" + "c" * 32
    dataset_id = "spec_" + "a" * 32
    columns = ("stat_var", "recipient", "time_period", "value", "unit")
    kenya = ("dcid:SV", "country/KEN", "2019", 50.0, "USD")
    uganda = ("dcid:SV", "country/UGA", "2019", 7.0, "USD")
    prior = frame_of_rows(columns, [kenya, uganda])
    saved = frame_of_rows(columns, [("dcid:SV", "country/KEN", "2019", saved_value, "USD")])
    rows_sha256 = stream_frame_sha256(iter((saved,)))
    version_id = derived_version_id(
        dataset_id=dataset_id,
        rows_sha256=rows_sha256,
        inputs={"data": source_version},
        resolved_periods=None,
    )
    objects = {}
    now = datetime.now(UTC)

    def recorded(dataset, version, frame, *, inputs=None):
        sink = BytesIO()
        write_canonical_frame([frame], sink=sink)
        data = sink.getvalue()
        objects[version] = data
        return Version(
            dataset_id=dataset,
            version_id=version,
            built_at=now,
            read_at=now,
            release="saved-release",
            release_read_at=now,
            files={"parquet": RecordedFile(version, len(data), hashlib.sha256(data).hexdigest())},
            facts={
                "facts_format": FACTS_FORMAT,
                BUILD: BuildFacts(rules=CALCULATION_RULES).document,
                "rows_sha256": stream_frame_sha256(iter((frame,))),
                "coverage": {"rows": frame.num_rows},
            },
            inputs=inputs or {},
        )

    records = {
        source_version: recorded(source_id, source_version, prior),
        version_id: recorded(dataset_id, version_id, saved, inputs={"data": source_version}),
        unrelated_version: recorded(source_id, unrelated_version, saved),
    }
    definitions: dict[str, dict[str, object]] = {
        source_id: {
            "identity_version": 2,
            "shape": {"variable": "MalariaGrantDisbursements"},
            "facets": {"provenance": "OECD_DAC2A"},
            "roles": {"recipient": ["country/KEN", "country/UGA"]},
            "window": {"kind": "all"},
        },
        dataset_id: {
            "identity_version": 2,
            "inputs": {"data": source_id},
            "steps": [
                {
                    "as": "kept",
                    "op": "filter",
                    "input": "data",
                    "where": {"column": "recipient", "in": ["country/KEN"]},
                }
            ],
        },
    }
    if scenario == "missing-period":
        definitions[dataset_id]["steps"] = [
            {
                "as": "kept",
                "op": "rank",
                "input": "data",
                "order": "desc",
                "limit": 1,
                "period": "latest",
            }
        ]
    requested = []

    def get_versions(_tx, ids):
        requested.extend(ids)
        return {key: records[key] for key in ids}

    def get_definitions(_tx, ids):
        return set(), {
            key: SimpleNamespace(identity_bytes=json.dumps(definitions[key])) for key in ids
        }

    bytes_read = []

    def read(name):
        bytes_read.append(name)
        return objects[name]

    store = SimpleNamespace(transaction=lambda **_: nullcontext())
    monkeypatch.setattr(
        stored_inputs.v2_versions, "get_version", lambda tx, key: get_versions(tx, [key])[key]
    )
    monkeypatch.setattr(stored_inputs.v2_versions, "get_versions", get_versions)
    monkeypatch.setattr(stored_inputs.v2_versions, "get_withdrawal", lambda *_: None)

    def withdrawals(_tx, ids):
        if scenario == "withdrawn" and bytes_read:
            return [Withdrawal(source_version, "operator", "test withdrawal", now, None)]
        return []

    monkeypatch.setattr(stored_inputs.v2_versions, "withdrawals_of", withdrawals)
    monkeypatch.setattr(stored_inputs, "read_stored_definitions", get_definitions)
    deps = build_deps(cast(Any, store))
    services = BuildServices(
        store=cast(Any, store),
        objects=cast(Any, Unwired("write bucket")),
        reads={Tier.working: cast(Any, SimpleNamespace(exists=objects.__contains__, read=read))},
    )
    current = fake_deps()

    def verify_selected():
        return verify_record(
            deps=deps,
            current=current,
            services=services,
            spec_id=dataset_id,
            content_version=version_id,
            trace_id=None,
        )

    if scenario == "missing-period":
        with pytest.raises(RootRecipeMissing, match="recorded latest period"):
            verify_selected()
        assert bytes_read == []
        return

    result = verify_selected()
    assert requested == [version_id, source_version]
    assert bytes_read == [source_version]
    if scenario == "withdrawn":
        assert result.outcome == "roots_unavailable"
        assert result.frame_content_version is None
        assert result.output_digest is None
        [refusal] = result.unavailable_roots
        assert refusal.code == "snapshot_revoked"
        assert refusal.spec_id == source_id
        assert refusal.content_version == source_version
        return

    assert result.outcome == scenario
    assert result.stored == FrameRef(spec_id=dataset_id, content_version=version_id)
    assert result.stored_frame_content_version == version_id
    assert (result.frame_content_version == version_id) == (scenario == "same")
    assert result.stored_output_digest == rows_sha256
    assert (result.output_digest == rows_sha256) == (scenario == "same")
