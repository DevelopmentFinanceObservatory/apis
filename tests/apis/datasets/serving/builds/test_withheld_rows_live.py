# ruff: noqa: F811 (tests take the imported fixtures by name)
"""The source rows an operator names with `admin takedown --rows`, and the builds that read one,
against a migrated Postgres clone. The feed holds `_STAT_VAR` for Kenya in 2015 and 2016."""

from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.withheld import checked_rows
from dfo_apis.datasets.serving.builds import build as build_module
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.maintenance.takedown_command import named_rows
from dfo_apis.stores.database import dataset_blocks, v2_versions, withheld_rows
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_data_tools.materialise.output.formats import write_canonical_frame
from tests.apis.datasets._v1_rows import store_version
from tests.apis.datasets.serving.builds._support import (
    _STAT_VAR,
    _built,
    _claimed,
    build_deps,
    publish_registered,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import (
    _build,
    _dataset,
    _sql,
    jobs,  # noqa: F401 (fixture)
    objects,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _V1,
    _count_rows,
    _v1_record,
    lift,  # noqa: F401 (fixture)
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

# A version of another dataset, taken down.
_ELSEWHERE = "spec_" + "7" * 32
_TAKEN_DOWN = "cv_" + "7" * 32
_NAMED = "variable={variable};nodes=country/KEN;periods={periods}"


def _block() -> None:
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        _ELSEWHERE,
        _TAKEN_DOWN,
    )


def _name(store, *, variable: str = _STAT_VAR, periods: str = "2016") -> None:
    rows = named_rows(_NAMED.format(variable=variable, periods=periods))
    with store.transaction() as tx:
        v2_versions.lock_retention(tx, exclusive=True)
        withheld_rows.replace_rows(
            tx, _TAKEN_DOWN, [replace(rows, version_id=_TAKEN_DOWN)], set_by="ops"
        )


def _lift(store) -> None:
    with store.transaction() as tx:
        dataset_blocks.lift(tx, _ELSEWHERE, lifted_by="ops", reason="corrected")


def _only(year: int) -> dict[str, object]:
    return {"kind": "range", "start_year": year, "end_year": year}


def test_every_build_that_reads_a_named_row_is_refused_until_the_lift(store, jobs, objects):
    deps = build_deps(store)
    both_years, sound = register_definition(deps), register_definition(deps, window=_only(2015))
    first = _build(store, jobs, objects, _claimed(jobs, both_years))
    _block()
    _name(store)
    uploaded = set(objects.names())

    refused = _build(store, jobs, objects, _claimed(jobs, both_years))
    published = _build(store, jobs, objects, _claimed(jobs, sound))

    assert refused.status == "failed" and refused.problem is not None
    assert (refused.problem["code"], refused.problem["status"]) == ("version_withdrawn", 410)
    assert _TAKEN_DOWN in str(refused.problem["detail"])
    # The version that stands stays the latest, and the refused rows reached no bucket.
    assert _dataset(store, both_years).latest_version == first.result_version
    assert published.status == "succeeded", published.problem
    assert {name.split("/")[0] for name in set(objects.names()) - uploaded} == {
        published.result_version
    }

    _lift(store)
    assert _build(store, jobs, objects, _claimed(jobs, both_years)).status == "succeeded"


def test_a_row_named_while_a_build_runs_refuses_its_publication(store, jobs, objects, monkeypatch):
    dataset = register_definition(build_deps(store))
    _block()
    publish = build_module.publish_version

    def named_first(*args, **kwargs):
        _name(store)
        return publish(*args, **kwargs)

    monkeypatch.setattr(build_module, "publish_version", named_first)

    refused = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert refused.status == "failed" and refused.problem is not None
    assert refused.problem["code"] == "version_withdrawn"
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


@pytest.mark.parametrize(
    ("variables", "known", "outcome"),
    [
        (frozenset({_STAT_VAR}), False, Refused),
        (None, False, Refused),
        (frozenset({"OTHER"}), False, Published),
        (frozenset({_STAT_VAR}), True, Published),
    ],
    ids=["same-variable", "variables-unknown", "other-variable", "compared"],
)
def test_publication_compares_what_the_build_did_not(store, jobs, variables, known, outcome):
    """Its rows are freed by then, so one named since counts by its variable alone."""
    dataset = register_definition(build_deps(store))
    _block()
    _name(store)
    with store.transaction() as tx:
        entries: frozenset[WithheldRows] = withheld_rows.refusing(tx, read_at=None)
    checked = checked_rows(entries if known else (), [variables])

    published = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=datetime.now(UTC), rows_checked=checked),
        serving=None,
    )

    assert isinstance(published, outcome)


def _store_v1(store, objects, dataset: str) -> None:
    """Record `_V1` of `dataset`, a version read from the source, with the canonical file of its
    Kenya rows for 2015 and 2016."""
    store_version(store, _v1_record(dataset, _V1))
    _count_rows()
    rows = [
        {
            "stat_var": f"dcid:{_STAT_VAR}",
            "recipient": "dcid:country/KEN",
            "time_period": period,
            "unit": "dcid:USDollar",
            "measurementMethod": "dcid:GrantEquivalent",
            "provenance": "dcid:OECD_DAC2A",
            "value": 1.0,
        }
        for period in ("2015", "2016")
    ]
    sink = io.BytesIO()
    write_canonical_frame((Frame.build(role_keys=["recipient"], rows=rows),), sink=sink)
    digest = f"sha256:{hashlib.sha256(sink.getvalue()).hexdigest()}"
    objects.root.mkdir(parents=True, exist_ok=True)
    (objects.root / digest).write_bytes(sink.getvalue())
    _sql(
        "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, 1)",
        digest,
    )
    _sql(
        "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
        "VALUES (%s, 'working', 'w', %s)",
        digest,
        digest,
    )
    _sql(
        "INSERT INTO datasets.version_artifact (subject_id, content_version, artifact_digest, "
        "rendering_key, rendering, media_type) VALUES (%s, %s, %s, 'k', "
        "'{\"format\": \"frame\"}', 'application/vnd.apache.parquet')",
        dataset,
        _V1,
        digest,
    )


def test_a_lift_names_the_rows_that_another_block_keeps_in_force(store, lift):
    other = "spec_" + "8" * 32
    _block()
    _name(store)
    assert lift(_ELSEWHERE)[1]["rows_still_withheld"] == {}
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        other,
        _TAKEN_DOWN,
    )

    for flags in ((), ("--apply",)):
        left = lift(_ELSEWHERE, *flags)[1]["rows_still_withheld"][_TAKEN_DOWN]
        assert left["blocked"] == [other]
        assert [each["variable"] for each in left["rows"]] == [_STAT_VAR]
    assert lift(other, "--apply")[1]["rows_still_withheld"] == {}
