"""Route 8 builds of derived datasets, on a live database: the inputs built first inside the
job, the request the steps make, the derived version id and its publication."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import csv
import dataclasses
import functools
import io
import json
import os
import re
import shlex
import threading
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
import pyarrow as pa
import pytest
from dfo_frame_grammar import build_frame_from_arrow, unit_cell_from_json
from dfo_spec_kit.identity import mint_spec_id
from fastapi.testclient import TestClient
from httpx import Response
from pg8000.exceptions import DatabaseError

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_analysis_engine.verbs.leave_out import Covered
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.analysis import counted_twice
from dfo_apis.datasets.analysis.builds import (
    absent_years,
    base_definitions,
    derived_version,
    measure_changes,
    stored_versions,
    variable_names,
)
from dfo_apis.datasets.analysis.builds import build as derived_build
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.version_descriptions import DescriptionReads
from dfo_apis.datasets.analysis.builds.version_frames import read_version_frame
from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.execution.v2_jobs import run_build_job, run_file_job, tree_estimate
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.runtime import delivery
from dfo_apis.datasets.serving.builds import price_basis, takedown, wrong_figures
from dfo_apis.datasets.serving.builds.build import release_read_time
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    StaleReason,
    dataset_stale_reason,
)
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import (
    CALLER_QUEUED_MAX,
    CALLER_QUEUED_TOTAL_MAX,
    JOB_KINDS,
    JOB_MAX_ATTEMPTS,
    UPKEEP_SHARE,
    LiveJobStore,
    insert_file_job,
    rebuild_mode,
)
from dfo_apis.datasets.serving.operations.store import fail_abandoned_operations
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads.other_amounts import names_read
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.maintenance import mark_stale, upkeep
from dfo_apis.maintenance.mark_stale import Selection, run_mark_stale
from dfo_apis.maintenance.takedown_command import named_rows
from dfo_apis.presentation.components.chart import draw_chart, frame_view
from dfo_apis.search.models.request import RawTextInput, ResolveRequest
from dfo_apis.stores.database import dataset_blocks, pinned_map, v2_versions, withheld_rows
from dfo_apis.stores.database.build_record import BuildRecord
from dfo_apis.stores.database.migrate import MIGRATIONS_DIR
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.stored_facts import (
    BUILD_RULES,
    CALCULATION_RULES,
    ZeroFacts,
    build_facts,
    cautions_of,
)
from dfo_apis.stores.database.version_id import derived_version_id
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.errors import SpecRegistryUnavailable
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.inputs import resolved_inputs
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import canonicalize, prepare_definition
from dfo_apis.v2 import builds
from dfo_apis.v2.citation_links import CitedVersion, landing_page
from dfo_apis.v2.component_render import (
    Card,
    attach_drawing,
    read_drawings,
    version_payload,
)
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.versions import wire_time
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.types import YearPeriod
from dfo_data_tools.indexes.origin_catalogue.tables import series_prices
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import SeriesAmount
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run import dependencies
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.job_output import failure_fields
from dfo_data_tools.release.format import SOURCE_REVISIONS_PART
from search.engine.core import resolve_async
from search.engine.deps import SearchDepsCell, pipeline_deps
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._identity_documents import identity_document
from tests.apis.datasets._statvar_feed import (
    _CSV_HEADER,
    _FACET,
    _STAT_VAR,
    _csv_row,
)
from tests.apis.datasets.render.test_render_groupby_declaration import (
    _HELD_COVERAGE,
    _NORTH,
    _PURPOSE_HEALTH,
    _SOUTH,
    _ledger_index,
)
from tests.apis.datasets.serving.builds._support import (
    REFRESH_DATE,
    assert_expiry_within_working_objects,
    build_deps,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.answer.offline import offline_app
from tests.apis.v2.support import contract, schema_errors, stored_facts_errors
from tests.apis.v2.test_versions_live import (
    _JSON,
    _NO_WAIT,
    _V2_DEFINITION,
    _enable_v2_identity,
    _imported,
    _rig,
    _shorten,
    _sql,
    _store_definition,
    inline_builds_left,
)
from tests.data_tools.release.support import release_with
from tests.service_accounts import service_headers
from tests.version_2 import with_no_admission_policy

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
        left = inline_builds_left()
    finally:
        pool.close_all()
    assert not left, f"inline builds still running after the test: {left}"


@pytest.fixture
def rig(store, tmp_path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """The versions rig, whose own definition is of version 1, over the contract's taxonomy."""
    made = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    app = build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=made.runtime)
    made.client = TestClient(app, follow_redirects=False)
    return made


@pytest.fixture(autouse=True)
def _at_current_prices(monkeypatch):
    """Every figure of the rig is in dollars, and its variables state no prices."""
    declared, dollars = price_basis.declared_amount, SeriesAmount("USD", "current")
    monkeypatch.setattr(price_basis, "declared_amount", lambda names: declared(names) or dollars)


def _restamp(*version_ids: str) -> None:
    """Store with each base version the amounts of the series that its manifest names and the digest
    of what is declared for them, as its build does, where a test gives it the manifest of another
    series. It has no words for its units, since those of its build are of the first series."""
    for version_id in version_ids:
        [(dataset_id, manifest)] = _sql(
            "SELECT dataset_id, manifest FROM datasets.v2_version WHERE id = %s", version_id
        )
        known = price_basis.native_prices(
            dataset_id,
            identity=manifest["definition"]["identity"],
            trace=manifest["trace"],
            code_index=None,
        )
        _sql(
            "UPDATE datasets.v2_version SET facts = jsonb_set(jsonb_set(facts, '{build,amounts}', "
            "%s::jsonb), '{build,declared}', to_jsonb(%s::text)) #- '{build,units}' WHERE id = %s",
            json.dumps(price_basis.stored_amounts(known).document),
            series_prices.declared_digest(names_read(BuildRecord(manifest))),
            version_id,
        )


def _base(rig) -> str:
    """Store `_V2_DEFINITION` as the registry's version 2 row of the rig's version 1 query, so
    route 8 builds it."""
    _, dataset_id, definition = _imported(rig)
    _store_definition(rig.store, dataset_id, definition)
    return dataset_id


def _derived(rig, derive: dict) -> str:
    response = rig.client.post("/v2/datasets", json={"derive": derive})
    assert response.status_code in (200, 201), response.text
    return response.json()["id"]


def _build(rig, dataset_id: str, rebuild: str | None = None):
    body = {} if rebuild is None else {"rebuild": rebuild}
    return rig.client.post(
        f"/v2/datasets/{dataset_id}/versions", content=json.dumps(body), headers=_JSON
    )


def _rank(source: str, name: str = "top") -> dict:
    return {"as": name, "op": "rank", "input": source, "by": "value"}


def _compared(source: str, of: str) -> list[dict]:
    """The steps that subtract the amounts, none below zero, of `of`, which can be the rows of `source`."""
    held = {"column": "value", "comparison": ">=", "value": 0}
    return [
        {"as": "held", "op": "filter", "input": of, "where": held},
        {"as": "c", "op": "compare", "input": source, "of": "held", "operation": "difference"},
    ]


def test_a_calculation_from_a_stored_version_with_a_withheld_row_is_refused(rig, monkeypatch):
    """The input was stored before the row was named, and no takedown reached it. The refused build
    computes nothing, and answers for the next ones until the input has another version or the row is
    lifted."""
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    [(variable,)] = _sql(
        "SELECT v.manifest #>> '{trace,resolved_stat_vars,0,ref}' FROM datasets.v2_version v"
    )
    taken_down = "cv_" + "7" * 32
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        "spec_" + "7" * 32,
        taken_down,
    )
    sound = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid", "sound")]})
    _withhold(rig, taken_down, variable, nodes="country/ZZZ")
    allowed = _build(rig, sound)
    _withhold(rig, taken_down, variable)
    computed: list[str] = []
    refused_id = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})

    def refused_twice() -> int:
        """The jobs of the calculation after two more requests, both refused."""
        for _ in range(2):
            refused = _build(rig, refused_id)
            assert (refused.status_code, refused.json()["code"]) == (410, "version_withdrawn")
            assert taken_down in refused.json()["detail"]
        [(jobs,)] = _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", refused_id)
        return jobs

    with monkeypatch.context() as patched:
        patched.setattr(
            derived_build, "evaluate_derived", lambda *_, **__: computed.append("evaluated")
        )
        patched.setattr(derived_build, "labels_under", lambda *_, **__: computed.append("labels"))
        assert refused_twice() == 1
        # The same rows under another id, as a new version of the input.
        _sql(
            "WITH made AS (INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, "
            "release, release_read_at, facts, files, inputs, manifest, expires_at) SELECT %s, "
            "dataset_id, built_at, read_at, release, release_read_at, facts, files, inputs, manifest, "
            "expires_at FROM datasets.v2_version WHERE dataset_id = %s RETURNING id, dataset_id) "
            "SELECT 1 FROM made",
            "cv_" + "6" * 32,
            base,
        )
        _sql(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            "cv_" + "6" * 32,
            base,
        )
        assert refused_twice() == 2
        # A mark makes a build of the input due. The calculation asks for it once, since the source
        # still gives the row and that build is refused too.
        _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", base)
        assert refused_twice() == 3
        # A withdrawn input is not asked for while its own next build is spaced, also where nothing
        # recorded refuses that build.
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'ops', 'licence withdrawn')",
            "cv_" + "6" * 32,
        )
        _sql(
            "UPDATE datasets.v2_dataset SET stale_at = NULL, head_kept_at = now() "
            "WHERE dataset_id = %s",
            base,
        )
        _sql(
            "UPDATE datasets.operation SET updated_at = updated_at - interval '1 hour' "
            "WHERE dataset = %s",
            base,
        )
        [(asked,)] = _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", base)
        assert refused_twice() == 3
        # The same for a calculation with no refusal of its own, whose job fails before it builds.
        _sql("DELETE FROM datasets.operation WHERE dataset = %s", refused_id)
        for _ in range(2):
            refused = _build(rig, refused_id)
            assert (refused.status_code, refused.json()["code"]) == (410, "version_withdrawn")
        assert _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", base) == [
            (asked,)
        ]
        # A mark, which a lift sets as well, ends the wait of the input.
        _sql(
            "UPDATE datasets.v2_dataset SET stale_at = now(), head_kept_at = NULL "
            "WHERE dataset_id = %s",
            base,
        )

    assert allowed.status_code == 201, allowed.text
    assert computed == []
    _sql(
        "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
        "lift_reason = 'corrected'"
    )
    answered = _build(rig, refused_id)
    assert answered.status_code == 201, answered.text


def test_a_calculation_reads_the_source_of_a_refused_input_once(rig, monkeypatch):
    """The input has no version, since its own build reads a named row."""
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    taken_down = "cv_" + "7" * 32
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        "spec_" + "7" * 32,
        taken_down,
    )
    _withhold(rig, taken_down, _STAT_VAR)
    reads: list[str] = []
    build = v2_jobs.build_and_publish
    monkeypatch.setattr(
        v2_jobs,
        "build_and_publish",
        lambda **given: reads.append(given["job"].dataset) or build(**given),
    )

    refused = [_build(rig, following) for _ in range(2)]

    assert [(each.status_code, each.json()["code"]) for each in refused] == [
        (410, "version_withdrawn")
    ] * 2
    assert reads == [base]


def _withhold(rig, version_id: str, variable: str, **parts: str) -> None:
    value = ";".join([f"variable={variable}", *(f"{name}={each}" for name, each in parts.items())])
    rows = replace(named_rows(value), version_id=version_id)
    with rig.store.transaction() as tx:
        v2_versions.lock_retention(tx, exclusive=True)
        withheld_rows.replace_rows(tx, version_id, [rows], set_by="ops")


@pytest.mark.parametrize("legacy", [False, True], ids=["public", "legacy"])
def test_a_derived_build_builds_its_input_first_and_publishes_with_its_inputs(rig, legacy):
    base = rig.dataset if legacy else _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [(input_cv, input_facts)] = _sql(
        "SELECT v.id, v.facts FROM datasets.v2_dataset d "
        "JOIN datasets.v2_version v ON v.id = d.latest_version WHERE d.dataset_id = %s",
        base,
    )
    assert facts["inputs"] == {"aid": input_cv}
    [(stored,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", facts["id"])
    assert not stored_facts_errors(stored), stored_facts_errors(stored)
    assert facts["resolved_periods"]["period"] == str(input_facts["coverage"]["to"])
    assert facts["resolved_periods"]["rule"] == "half1"
    [(inputs, resolved)] = _sql(
        "SELECT inputs, resolved_periods FROM datasets.v2_version WHERE id = %s", facts["id"]
    )
    assert inputs == {"aid": input_cv}
    # A derived row names its inputs and stores no manifest; a base row names none and stores
    # one, which prices a sum of it by its recorded groups (`StoredVersions.fold_groups`).
    assert sorted(
        _sql(
            "SELECT inputs = '{}'::jsonb, manifest IS NULL FROM datasets.v2_version "
            "WHERE id IN (%s, %s)",
            facts["id"],
            input_cv,
        )
    ) == [(False, True), (True, False)]
    # The manifest counts the rows of each statistical variable, which tells whether a step reads
    # the version summed (`StoredInputs.several_variables`).
    [(trace,)] = _sql("SELECT manifest -> 'trace' FROM datasets.v2_version WHERE id = %s", input_cv)
    assert recorded_contributors(trace) == [_STAT_VAR]
    assert facts["id"] == derived_version_id(
        dataset_id=derived,
        rows_sha256=facts["rows_sha256"],
        inputs=inputs,
        resolved_periods=resolved,
    )
    assert facts["coverage"]["rows"] == 1
    for version_id in (facts["id"], input_cv):
        assert_expiry_within_working_objects(rig.store, version_id)
    # The derived job built its input inside its own slot, as the input's own job.
    assert sorted(
        _sql("SELECT dataset, state FROM datasets.operation WHERE kind = 'build'")
    ) == sorted([(derived, "done"), (base, "done")])

    again = _build(rig, derived)

    assert again.status_code == 200, again.text
    assert again.json()["id"] == facts["id"]


def test_a_filter_that_keeps_nothing_says_that_the_version_is_empty(rig, caplog):
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    named = {"column": "recipient", "in": ["country/NGA"]}
    kept = {"as": "one", "op": "filter", "input": "aid", "where": named}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [kept]})
    caplog.set_level("INFO", logger=delivery.logger.name)

    built = _build(rig, derived)

    assert built.status_code == 201, built.text
    assert built.json()["coverage"]["rows"] == 0
    assert "empty_result" in [each["code"] for each in built.json()["warnings"]]
    lines = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    assert [line["door"] for line in lines if "door" in line] == ["calculation_request"]


def test_routes_6_and_10_state_what_a_calculation_is_at_every_depth(rig, monkeypatch):
    """What a calculation reads of a dataset comes from the definitions, before any build and in
    the same number of statements at every depth. What a version states of itself its build made from
    the base version at the bottom, so a read of it takes as many statements at every depth."""
    from dfo_apis.stores.database import store as store_module

    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000})
    shares = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM, _EACH_SHARE]})
    ranked = {**_rank("shares"), "output": "position", "per_period": True}
    ranked |= {"limit": "all", "period": "all"}
    ranks = _derived(rig, {"inputs": {"shares": shares}, "steps": [ranked]})
    kenya = {"column": "recipient", "in": ["country/KEN"]}
    kept = {"as": "one", "op": "filter", "input": "ranks", "where": kenya}
    one = _derived(rig, {"inputs": {"ranks": ranks}, "steps": [kept]})
    asked: list[str] = []
    fetch_all = store_module._LiveTransaction.fetch_all
    monkeypatch.setattr(
        store_module._LiveTransaction,
        "fetch_all",
        lambda self, sql, params=(): asked.append(sql) or fetch_all(self, sql, params),
    )

    def read(path: str) -> tuple[dict, int]:
        asked.clear()
        answer = rig.client.get(path)
        assert answer.status_code == 200, answer.text
        return answer.json(), len(asked)

    chain = [read(f"/v2/datasets/{each}") for each in (base, shares, ranks, one)]

    for body, _count in chain:
        assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    columns = [body["as_input"].pop("columns") for body, _count in chain]
    states = [{column["name"]: column["state"] for column in each} for each in columns]
    # The filter to Kenya leaves a key of one member.
    assert [[c["name"] for c in each if "one_member" in c] for each in columns] == [
        [],
        [],
        [],
        ["recipient"],
    ]
    assert states[0] == {"provider": "single", "recipient": "key"}
    assert states[1:] == [{"recipient": "key"}] * 3
    points = {"kind": "points", "spans": False, "one_period": False}
    assert [body["as_input"] for body, _count in chain] == [
        {**points, "depth": 0},
        {**points, "values": "shares", "depth": 1},
        {**points, "values": "positions", "depth": 2},
        {**points, "values": "positions", "depth": 3},
    ]
    assert len({count for _body, count in chain[1:]}) == 1

    built = _build(rig, one)
    assert built.status_code == 201, built.text
    deep = f"/v2/datasets/{one}/versions/{built.json()['id']}"
    facts, statements = read(deep)
    [(stored,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", facts["id"])
    stated = ("sentence", "citation", "dimensions", "series", "preview")
    assert {name: facts[name] for name in stated} == {name: stored[name] for name in stated}
    assert statements == read(f"/v2/datasets/{shares}/versions/{_latest(rig, shares)}")[1]
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [(cited,)] = _sql(
        "SELECT v.facts -> 'citation' FROM datasets.v2_dataset d "
        "JOIN datasets.v2_version v ON v.id = d.latest_version WHERE d.dataset_id = %s",
        base,
    )
    assert cited and facts["citation"] == cited
    # The operation, the measure and the name of what it keeps, which the code index has.
    assert all(words in facts["sentence"] for words in ("Kept", "share of", "for Kenya"))
    [column] = facts["dimensions"]
    assert column["axis"] == "destination" and "count" not in column
    assert column["name"] in facts["preview"][0]
    assert read(f"/v2/datasets/{one}")[0]["variables"] == 1


def test_a_calculation_passes_on_the_caution_of_its_input_at_every_depth(rig):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    caution = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "detail": "The data covers less than was asked for.",
        "params": {"reasons": ["countries_with_data"]},
    }
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{warnings}', %s::jsonb) "
        "RETURNING id",
        json.dumps([caution]),
    )
    ranked = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    again = _derived(rig, {"inputs": {"top": ranked}, "steps": [_rank("top", "once_more")]})

    built = _build(rig, again)

    assert built.status_code == 201, built.text
    facts = built.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [(first,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", facts["inputs"]["top"])
    for warnings, name in ((first["warnings"], "aid"), (facts["warnings"], "top")):
        [passed] = [w for w in warnings if w["code"] == "coverage_below_scope"]
        assert (passed["params"], passed["inputs"]) == (caution["params"], [name])


def test_a_total_names_the_recipient_its_input_has_no_figure_of_at_every_depth(rig):
    asked = ("country/ETH", "country/GHA", "country/KEN", "country/SOM", "country/UGA")
    absent = "country/SOM"
    _, base = _recipients(rig, {ref: 1000 for ref in asked if ref != absent}, named=asked)
    total = {"op": "aggregate", "by": [], "period": "all", "operation": "sum"}
    first = _derived(
        rig, {"inputs": {"aid": base}, "steps": [{**total, "as": "t", "input": "aid"}]}
    )
    second = _derived(
        rig, {"inputs": {"sum": first}, "steps": [{**total, "as": "u", "input": "sum"}]}
    )

    built = _build(rig, second)

    assert built.status_code == 201, built.text
    facts = built.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [(under,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", facts["inputs"]["sum"])
    for stated, name in ((under, "aid"), (facts, "sum")):
        [caution] = [w for w in stated["warnings"] if w["code"] == "coverage_below_scope"]
        assert caution["params"]["reasons"] == ["places_without_data"]
        assert [place["id"] for place in caution["params"]["places"]] == [absent]
        assert caution["inputs"] == [name]
        assert caution["params"]["places"][0]["label"] in caution["detail"]


type _Filed = tuple[str, str, str, int, float]
"""One row: the purpose's variable, who filed it, the recipient, the year and the value."""


def _two_purposes(
    rig, monkeypatch: pytest.MonkeyPatch, base: str, rows: Sequence[_Filed], *, adds_up: bool
) -> None:
    """Have the built version of `base` hold `rows` and keep two purposes apart. `adds_up` is
    whether the purposes are declared to add up. Where they are not, the source does not say that a
    code with no row is zero."""
    source = "OECD_DAC2A"  # The provenance the input's definition names.
    frame = frame_of_rows(
        (
            *("stat_var", "financingProvider", "financingRecipient", "time_period", "value"),
            *("measurementMethod", "provenance", "reporting_organisation", "unit"),
        ),
        [
            (f"dcid:{code}", "country/USA", place, str(year), value, None, source, by, "USD")
            for code, by, place, year, value in rows
        ],
    )
    base_version = _latest(rig, base)

    def read(version, *, reads):
        # A stored calculation is read back as its build wrote it.
        of_base = version.version_id == base_version
        return frame if of_base else read_version_frame(version, reads=reads)

    monkeypatch.setattr(stored_versions, "read_version_frame", read)
    _sql(
        "UPDATE datasets.v2_version SET manifest = "
        "jsonb_set(manifest, '{trace,resolved_stat_vars}', %s::jsonb) WHERE id = %s",
        json.dumps([{"ref": "dcid:SV_health"}, {"ref": "dcid:SV_malaria"}]),
        base_version,
    )
    _restamp(base_version)
    base_lines = base_definitions.base_lines

    def with_purposes(*args, **kwargs):
        lines = base_lines(*args, **kwargs)
        return dataclasses.replace(
            lines, keys=lines.keys | {"crsPurpose"}, slots=frozenset({"crsPurpose"})
        )

    monkeypatch.setattr(base_definitions, "base_lines", with_purposes)
    index = _ledger_index(absent_zero=adds_up, dataset=source, flows=True)
    index.parties = current_release().views.code_index.parties
    purpose = dataclasses.replace(index.declarations["crsPurpose"], summable=adds_up)
    index.declarations = {**index.declarations, "crsPurpose": purpose}
    rig.deps = dataclasses.replace(
        rig.deps,
        code_index=index,
        coverage=FakeCoverageService(_HELD_COVERAGE),
    )


@pytest.mark.parametrize("stored", [False, True], ids=["read", "stored-sum"])
@pytest.mark.parametrize(
    ("last_year", "adds_up"),
    [(2023, True), (2024, True), (2024, False)],
    ids=["every-code-known", "one-unknown", "one-unknown-of-codes-not-declared-summable"],
)
def test_a_sum_over_codes_two_organisations_file_is_refused_or_states_every_caution(
    rig, monkeypatch, last_year, adds_up, stored
):
    """The input keeps two purposes apart: North files one up to 2023, and South files the other up
    to `last_year`. It has no figure of Uganda, which its definition names. `adds_up` is whether the
    purposes are declared to add up. Where they are not, the source does not say that a code with no
    row is zero."""
    _, base = _recipients(rig, {"country/KEN": 1000}, named=("country/KEN", "country/UGA"))
    assert _build(rig, base).status_code == 201
    filed = [
        (code, by, "country/KEN", year, 4.0)
        for code, by, end in (("SV_health", _NORTH, 2023), ("SV_malaria", _SOUTH, last_year))
        for year in range(2021, end + 1)
    ]
    _two_purposes(rig, monkeypatch, base, filed, adds_up=adds_up)
    if stored:
        by_purpose = {**_SUM, "by": ["crsPurpose", "recipient"]}
        base = _derived(rig, {"inputs": {"aid": base}, "steps": [by_purpose]})
        apart = _build(rig, base)
        assert apart.status_code == 201, apart.text
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM]})

    built = _build(rig, derived)

    if last_year == 2024 and adds_up:
        assert built.status_code == 422, built.text
        assert built.json()["code"] == "rollup_not_summable"
        assert _sql("SELECT 1 FROM datasets.v2_version WHERE dataset_id = %s", derived) == []
        return
    assert built.status_code == 201, built.text
    facts = built.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    absent = [
        warning
        for warning in facts["warnings"]
        if warning.get("params", {}).get("reasons") == ["codes_without_data"]
    ]
    if not adds_up:
        [warning] = absent
        [code] = warning["params"]["codes"]
        assert code["id"] == _PURPOSE_HEALTH.dcid.removeprefix("dcid:")
        assert [place["id"] for place in warning["params"]["places"]] == ["country/KEN"]
        return
    assert not absent
    # Its card says how many variables the input's rows were added from.
    described = _described(rig, facts["id"])
    [summed] = [step for step in described["steps"] if step["op"] == "sum_variables"]
    assert summed["summed"]["count"] == 2
    assert not any("spec_" in text for text in _said(described))
    cautions = {warning["code"]: warning for warning in facts["warnings"]}
    assert cautions.keys() == {"reporters_summed", "coverage_below_scope"}
    # The calculation itself adds the two organisations' rows, and its input lacks Uganda.
    assert "inputs" not in cautions["reporters_summed"]
    if not stored:
        # The sum of the two purposes is under a name of its own, and flows add up over years.
        every = {**_SUM, "by": ["recipient"], "period": "all"}
        years = _build(rig, _derived(rig, {"inputs": {"aid": base}, "steps": [every]}))
        assert years.status_code == 201, years.text
        assert "amounts_overlap" not in [each["code"] for each in years.json()["warnings"]]
    assert cautions["coverage_below_scope"]["inputs"] == ["aid"]
    [place] = cautions["coverage_below_scope"]["params"]["places"]
    assert place["id"] == "country/UGA"


def test_the_files_name_the_amounts_recorded_on_a_code_itself_apart_from_its_total(
    rig, monkeypatch
):
    """The code index of the release holds neither purpose, so the test says which has others below
    it."""
    _, base = _recipients(rig, {"country/KEN": 1000}, named=("country/KEN",))
    assert _build(rig, base).status_code == 201
    filed = [(code, _NORTH, "country/KEN", 2023, 4.0) for code in ("SV_health", "SV_malaria")]
    _two_purposes(rig, monkeypatch, base, filed, adds_up=True)
    health = _PURPOSE_HEALTH.dcid
    monkeypatch.setattr(variable_names, "_parts_on_itself", lambda code, *_, **__: code == health)
    named = derived_version.read_build_fields

    def with_labels(enrichment, refs, *, deadline):
        refs = [*refs]
        return {**named(enrichment, refs, deadline=deadline), health: {"label": "Health"}}

    monkeypatch.setattr(derived_version, "read_build_fields", with_labels)

    built = _build(
        rig,
        _derived(rig, {"inputs": {"aid": base}, "steps": [{**_SUM, "by": ["crsPurpose"]}]}),
    )

    assert built.status_code == 201, built.text
    assert "Health, no further detail given" in [each["label"] for each in built.json()["series"]]


_EVERY = {
    "as": "total",
    "op": "aggregate",
    "input": "sum",
    "by": ["period"],
    "operation": "sum",
}
_BEFORE = {
    "as": "early",
    "op": "filter",
    "where": {"column": "period", "comparison": "<=", "value": 2023},
}


def _keeps(source: str, place: str) -> dict:
    where = {"column": "recipient", "in": [place]}
    return {"as": "kept", "op": "filter", "input": source, "where": where}


def _lacking(facts: dict) -> list[dict]:
    """The params of each caution in `facts` that a sum lacks codes."""
    found = [each.get("params", {}) for each in facts.get("warnings") or []]
    return [params for params in found if params.get("reasons") == ["codes_without_data"]]


@pytest.mark.parametrize(
    ("steps", "places"),
    [
        ([_EVERY], ["country/KEN"]),
        ([{**_BEFORE, "input": "sum"}, {**_EVERY, "input": "early"}], []),
        ([_keeps("sum", "country/UGA")], []),
        ([_keeps("sum", "country/KEN")], ["country/KEN"]),
    ],
    ids=["summed", "summed-to-2023", "of-another", "of-the-one"],
)
def test_the_codes_a_stored_sum_lacks_are_stated_once_where_the_rows_read_lack_them(
    rig, monkeypatch, steps, places
):
    """Kenya has no figure on health in 2024."""
    _, base = _recipients(rig, {"country/KEN": 1000, "country/UGA": 1000})
    assert _build(rig, base).status_code == 201
    filed = [
        (code, by, place, year, 4.0)
        for code, by in (("SV_health", _NORTH), ("SV_malaria", _SOUTH))
        for place in ("country/KEN", "country/UGA")
        for year in range(2021, 2025)
        if (code, place, year) != ("SV_health", "country/KEN", 2024)
    ]
    _two_purposes(rig, monkeypatch, base, filed, adds_up=False)
    summed = _derived(
        rig, {"inputs": {"aid": base}, "steps": [{**_SUM, "by": ["recipient", "period"]}]}
    )
    stored = _build(rig, summed)
    assert stored.status_code == 201, stored.text
    [lacking] = _lacking(stored.json())
    assert [place["id"] for place in lacking["places"]] == ["country/KEN"]
    derived = _derived(rig, {"inputs": {"sum": summed}, "steps": steps})

    built = _build(rig, derived)

    assert built.status_code == 201, built.text
    found = [[place["id"] for place in params["places"]] for params in _lacking(built.json())]
    assert found == ([places] if places else [])


@pytest.mark.parametrize(
    ("total", "chosen", "named"),
    [("DACAfrica", False, []), ("DACAsia", False, ["DACAsia"]), ("DACAfrica", True, ["DACAfrica"])],
    ids=["left-out", "kept", "rows-chosen-by-value"],
)
@pytest.mark.parametrize("stored", [False, True], ids=["read", "stored-sum"])
def test_a_group_total_that_a_sum_leaves_out_is_not_said_to_lack_a_code(
    rig, monkeypatch, stored, total, chosen, named
):
    """In 2024 the total has one purpose alone, and the countries have both. The sum leaves it out
    where they are inside it. A row that a later step cuts off by its value may have the total all
    the same."""
    _, base = _recipients(rig, {"country/GHA": 1000, "country/KEN": 1000, total: 2000})
    assert _build(rig, base).status_code == 201
    filed = [
        (code, by, place, year, 2.0)
        for code, by in (("SV_health", _NORTH), ("SV_malaria", _NORTH))
        for place in ("country/GHA", "country/KEN")
        for year in range(2021, 2025)
    ]
    filed += [("SV_health", _NORTH, total, year, 4.0) for year in range(2021, 2024)]
    filed += [("SV_malaria", _NORTH, total, year, 4.0) for year in range(2021, 2025)]
    _two_purposes(rig, monkeypatch, base, filed, adds_up=False)
    where = {"column": "value", "comparison": ">", "value": 1}
    kept = [{"as": "kept", "op": "filter", "input": "total", "where": where}] if chosen else []
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM, *kept]})
    if stored:
        assert _build(rig, derived).status_code == 201
        again = {**_SUM, "by": ["period"], "input": "sum"}
        derived = _derived(rig, {"inputs": {"sum": derived}, "steps": [again]})

    built = _build(rig, derived)

    assert built.status_code == 201, built.text
    found = [place["id"] for params in _lacking(built.json()) for place in params["places"]]
    assert found == named


_DEBT = "Amount_FinancialPosition_AmountOutstanding_Nominal"


def _of_series(rig, monkeypatch: pytest.MonkeyPatch, *variables: str, unit: str = "USD") -> str:
    """A dataset with 4 `unit` in 2015 and in 2016 of each of `variables`, which its definition names."""
    _, base = _recipients(rig, {"country/KEN": 1000})
    assert _build(rig, base).status_code == 201
    base_version = _latest(rig, base)
    frame = frame_of_rows(
        (
            *("stat_var", "financingProvider", "financingRecipient", "time_period", "value"),
            *("measurementMethod", "provenance", "unit"),
        ),
        [
            (f"dcid:{variable}", "country/DEU", "country/KEN", year, 4.0, None, "OECD_DAC2A", unit)
            for variable in variables
            for year in ("2015", "2016")
        ],
    )

    def read(version, *, reads):
        of_base = version.version_id == base_version
        return frame if of_base else read_version_frame(version, reads=reads)

    monkeypatch.setattr(stored_versions, "read_version_frame", read)
    _sql(
        "UPDATE datasets.v2_version SET manifest = "
        "jsonb_set(manifest, '{trace,resolved_stat_vars}', %s::jsonb) WHERE id = %s",
        json.dumps([{"ref": f"dcid:{variable}"} for variable in variables]),
        base_version,
    )
    _restamp(base_version)
    return base


def test_a_stored_quotient_of_constant_figures_labelled_current_opens_and_its_next_build_refuses(
    rig, monkeypatch
):
    """Its definition states current US dollars, which no conversion made of constant figures."""
    real, current = "worldBank/NY_GDP_MKTP_KD", "worldBank/NY_GDP_MKTP_CD"
    _, first = _recipients(rig, {"country/KEN": 1000})
    assert _build(rig, first).status_code == 201
    with rig.store.transaction() as tx:
        stated = json.loads(read_stored_definitions(tx, [first])[1][first].identity_bytes)
    stated["roles"] = {"provider": stated["roles"]["provider"]}
    second, canonical = prepare_definition(stated, rules=enabled_rules())
    _store_definition(rig.store, second, json.loads(canonical))
    assert _build(rig, second).status_code == 201
    converted = unit_cell_from_json({"currency": "USD", "prices": "current"})
    frames = {}
    for dataset, variable, unit in ((first, real, converted), (second, current, "USDollar")):
        version = _latest(rig, dataset)
        frames[version] = frame_of_rows(
            ("stat_var", "financingRecipient", "time_period", "value", "unit"),
            [(f"dcid:{variable}", "country/KEN", "2016", 4.0, unit)],
        )
        _sql(
            "UPDATE datasets.v2_version SET manifest = "
            "jsonb_set(manifest, '{trace,resolved_stat_vars}', %s::jsonb) WHERE id = %s",
            json.dumps([{"ref": f"dcid:{variable}"}]),
            version,
        )

    def read(version, *, reads):
        found = frames.get(version.version_id)
        return read_version_frame(version, reads=reads) if found is None else found

    monkeypatch.setattr(stored_versions, "read_version_frame", read)
    ratio = {"as": "ratio", "op": "share", "input": "a", "of": "b", "operation": "quotient"}
    derived = _derived(
        rig, {"inputs": {"a": first, "b": second}, "steps": [{**ratio, "by": "recipient"}]}
    )
    with monkeypatch.context() as before:
        dollars = SeriesAmount("USD", "current")
        before.setattr(price_basis, "declared_amount", lambda _names: dollars)
        _restamp(*frames)
        built = _build(rig, derived)
    assert built.status_code == 201, built.text
    _restamp(*frames)
    _sql(_STALE_MARK, derived)

    refused = _build(rig, derived)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["cause"]) == (
        "derive_step_invalid",
        "cross_frame_unit_mismatch",
    )
    assert "a is in US dollars at constant prices" in problem["detail"]
    opened = rig.client.get(f"/v2/datasets/{derived}/versions/{built.json()['id']}")
    assert opened.status_code == 200, opened.text


def test_a_stored_calculation_gains_one_caution_of_a_base_year_that_cannot_be_checked(
    rig, monkeypatch
):
    """It takes the two series together in two steps, and was stored before a build said so."""
    _, farming = _recipients(rig, {"country/KEN": 1000})
    graph = cast("FakeMintGraphReader", rig.deps.graph)
    graph._arcs = {**graph._arcs, "country/VEN": {"name": ("Venezuela",)}}
    assert _build(rig, farming).status_code == 201
    with rig.store.transaction() as tx:
        stated = json.loads(read_stored_definitions(tx, [farming])[1][farming].identity_bytes)
    stated["roles"]["recipient"] = ["country/GHA", "country/KEN"]
    output, canonical = prepare_definition(stated, rules=enabled_rules())
    _store_definition(rig.store, output, json.loads(canonical))
    assert _build(rig, output).status_code == 201
    frames = {}
    for dataset, variable, value in (
        (farming, "worldBank/NV_AGR_TOTL_KN", 4.0),
        (output, "worldBank/NY_GDP_MKTP_KN", 16.0),
    ):
        version = _latest(rig, dataset)
        frames[version] = frame_of_rows(
            ("stat_var", "observationAbout", "financingRecipient", "time_period", "value", "unit"),
            [(f"dcid:{variable}", "country/VEN", "country/KEN", "2016", value, None)],
        )
        trace = {
            "resolved_stat_vars": [{"ref": f"dcid:{variable}"}],
            "facets": [{"axis": "unit", "ref": None}],
        }
        _sql(
            "UPDATE datasets.v2_version SET manifest = "
            "jsonb_set(manifest, '{trace}', manifest->'trace' || %s::jsonb) WHERE id = %s",
            json.dumps(trace),
            version,
        )

    def read(version, *, reads):
        found = frames.get(version.version_id)
        return read_version_frame(version, reads=reads) if found is None else found

    monkeypatch.setattr(stored_versions, "read_version_frame", read)
    two = {"input": "farming", "of": "output", "by": "recipient"}
    steps = [
        {"as": "ratio", "op": "share", "operation": "quotient", **two},
        {"as": "gap", "op": "compare", "operation": "difference", **two},
        {"as": "both", "op": "join", "input": "ratio", "of": "gap", "by": "recipient"},
    ]
    derived = _derived(rig, {"inputs": {"farming": farming, "output": output}, "steps": steps})

    def of_base_year(version: str) -> list[dict]:
        shown = rig.client.get(f"/v2/datasets/{version_of[version]}/versions/{version}")
        assert shown.status_code == 200, shown.text
        assert not schema_errors("VersionFacts", shown.json())
        assert "build" not in shown.json()
        warnings = shown.json().get("warnings", [])
        return [each for each in warnings if "base year" in each["detail"]]

    with monkeypatch.context() as before:
        before.setattr(price_basis, "base_year_not_checked", lambda _amount: frozenset())
        _restamp(*frames)
        built = _build(rig, derived)
    assert built.status_code == 201, built.text
    _restamp(*frames)
    stored = built.json()["id"]
    version_of = {stored: derived}
    assert of_base_year(stored) == []
    earlier = {"rules": SHARED_AMOUNTS_RULES - 1}
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{build,check}', %s::jsonb) "
        "WHERE id = %s",
        json.dumps(earlier),
        stored,
    )

    job = _deliver(rig, _queued(rig, derived, "ops", mode=f"rebuild:{stored}").id)

    assert (job.status, job.result_version) == ("succeeded", stored), job.problem
    [caution] = of_base_year(stored)
    assert (caution["code"], caution["severity"]) == ("amounts_overlap", "warn")
    assert "for Venezuela" in caution["detail"] and "params" not in caution
    assert _facts_of(stored)["build"]["check"] == {"rules": SHARED_AMOUNTS_RULES}

    kept = {"as": "kept", "op": "filter", "input": "both"}
    kept |= {"where": {"column": "recipient", "in": ["country/KEN"]}}
    over = _derived(rig, {"inputs": {"both": derived}, "steps": [kept]})
    assert _build(rig, over).status_code == 201
    version = _latest(rig, over)
    version_of[version] = over
    assert len(of_base_year(version)) == 1


@pytest.mark.parametrize("depth", [0, 1, 2], ids=["own-step", "step-of-its-input", "two-deep"])
def test_a_build_that_adds_the_years_of_a_debt_fails_and_stores_nothing(rig, monkeypatch, depth):
    """However deep the faulty calculation is, the problem points at the caller's own input and
    names that calculation once."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    refusing = _derived(rig, {"inputs": {"debt": base}, "steps": [{**every_year, "input": "debt"}]})
    asked = refusing
    for name in ("sum", "ranked")[:depth]:
        asked = _derived(rig, {"inputs": {name: asked}, "steps": [_rank(name)]})

    built = _build(rig, asked)

    assert built.status_code == 422, built.text
    problem = built.json()
    assert (problem["code"], problem["cause"]) == ("derive_step_invalid", "stock_added_over_years")
    assert not schema_errors("Problem", problem), schema_errors("Problem", problem)
    at = ("/derive/steps/0", "/derive/inputs/sum", "/derive/inputs/ranked")
    assert problem["pointer"] == at[depth]
    assert problem["params"].get("dataset") == (refusing if depth else None)
    assert problem["params"]["periods"] == ["2015", "2016"]
    assert problem["params"]["step"] == "total"
    assert [each["id"] for each in problem["params"]["members"]] == [_DEBT]
    assert all(each in problem["detail"] for each in problem["params"].get("amounts", ()))
    assert _DEBT not in problem["detail"]
    assert problem["detail"].count("An input of this calculation") == bool(depth)
    assert problem["detail"].endswith("again without the fault.") == bool(depth)
    assert "input sum" not in problem["detail"]
    assert _sql("SELECT 1 FROM datasets.v2_version WHERE dataset_id = %s", refusing) == []


def _stored_before_the_rule(rig, monkeypatch: pytest.MonkeyPatch, definition: dict) -> str:
    """Build `definition` as before a build refused a certain fault, and return the dataset."""
    derived = _derived(rig, definition)
    with monkeypatch.context() as before:
        before.setattr(derived_build, "certain_faults", lambda _evaluation: [])
        built = _build(rig, derived)
    assert built.status_code == 201, built.text
    return derived


@pytest.mark.parametrize("fixed", [False, True], ids=["followed", "fixed"])
@pytest.mark.parametrize("deep", [False, True], ids=["its-input", "under-its-input"])
def test_no_new_calculation_reads_a_stored_version_that_counts_twice(rig, monkeypatch, deep, fixed):
    """The new one only ranks, so none of its own steps adds anything."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    read = faulty
    if deep:
        with monkeypatch.context() as before:
            before.setattr(derived_build, "certain_fault", lambda *_, **__: None)
            read = _derived(rig, {"inputs": {"sum": faulty}, "steps": [_rank("sum")]})
            assert _build(rig, read).status_code == 201
    target = {"dataset": read, "version": _latest(rig, read)} if fixed else read
    new = _derived(rig, {"inputs": {"totals": target}, "steps": [_rank("totals", "again")]})

    refused = _build(rig, new)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert not schema_errors("Problem", problem), schema_errors("Problem", problem)
    assert (problem["code"], problem["cause"]) == ("derive_step_invalid", "stock_added_over_years")
    assert (problem["pointer"], problem["params"]["dataset"]) == ("/derive/inputs/totals", faulty)
    assert "counts the same money more than once" in problem["detail"]
    assert _sql("SELECT 1 FROM datasets.v2_version WHERE dataset_id = %s", new) == []
    # A version stored over the faulty one is still built again as it was.
    if deep:
        stored = _latest(rig, read)
        job = _deliver(rig, _queued(rig, read, "ops", mode=f"rebuild:{stored}").id)
        assert (job.status, job.result_version) == ("succeeded", stored), job.problem


def _in_a_wrong_unit(version: str, *, warned: bool) -> None:
    """Have the stored `version` be one of a definition that asks for purchasing-power dollars as
    current US dollars, with the warning of a build that says so or from before one did."""
    [(manifest, warnings)] = _sql(
        "SELECT manifest, facts->'warnings' FROM datasets.v2_version WHERE id = %s", version
    )
    identity = manifest["definition"]["identity"]
    unit = {"state": "value", "request": {"currency": "USD", "prices": "current"}}
    identity["facets"] = {**(identity.get("facets") or {}), "unit": unit}
    caution = {
        "code": "unit_not_as_stated",
        "severity": "degraded",
        "detail": "The figures are in another unit. Read worldBank/NY_GDP_MKTP_CD.",
    }
    if warned:
        # The definition of a rebuilt version can be recorded in another form.
        del identity["facets"]
    _sql(
        "UPDATE datasets.v2_version SET manifest = %s::jsonb, "
        "facts = facts || jsonb_build_object('warnings', %s::jsonb) WHERE id = %s",
        json.dumps(manifest),
        json.dumps([*(warnings or []), *([caution] if warned else [])]),
        version,
    )
    _restamp(version)


@pytest.mark.parametrize("warned", [True, False], ids=["warned", "from-before-the-warning"])
def test_only_a_calculation_that_has_a_version_reads_figures_in_a_wrong_unit(
    rig, monkeypatch, warned
):
    base = _of_series(rig, monkeypatch, "worldBank/NY_GDP_MKTP_PP_CD")
    before = _derived(rig, {"inputs": {"gdp": base}, "steps": [_rank("gdp")]})
    assert _build(rig, before).status_code == 201
    stored = _latest(rig, before)
    _in_a_wrong_unit(_latest(rig, base), warned=warned)

    for name, read in (("gdp", base), ("ranked", before)):
        new = _derived(rig, {"inputs": {name: read}, "steps": [_rank(name, "again")]})
        refused = _build(rig, new)
        assert refused.status_code == 422, refused.text
        problem = refused.json()
        assert not schema_errors("Problem", problem), schema_errors("Problem", problem)
        assert problem["pointer"] == f"/derive/inputs/{name}"
        assert problem["params"]["dataset"] == base
        assert "worldBank/NY_GDP_MKTP_CD" in problem["detail"]
        assert "derive that calculation again" not in problem["detail"]

    _with_other_figures(monkeypatch)
    _sql(_STALE_MARK, before)
    again = _build(rig, before)
    assert again.status_code == 201, again.text
    assert _latest(rig, before) != stored
    if warned:
        # The definition asks for no unit any more, so a refresh takes the caution away.
        _sql(_STALE_MARK, base)
        assert _build(rig, base).is_success
        assert _build(rig, new).status_code == 201


def test_the_request_that_an_expired_version_answers_with_brings_its_figure_back(rig, monkeypatch):
    """The version that a pinned chart draws is a ranking of a sum that counts twice, and that sum
    and its base have expired as well, with their files gone."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    drawn = _derived(rig, {"inputs": {"sum": faulty}, "steps": [_rank("sum")]})
    with monkeypatch.context() as before:
        before.setattr(derived_build, "certain_fault", lambda *_, **__: None)
        assert _build(rig, drawn).status_code == 201
    version = _latest(rig, drawn)
    figures = _values_of(rig, version)
    for (stored,) in _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' RETURNING files #>> '{parquet,object}'"
    ):
        (rig.files.objects.root / stored).unlink()

    # Without the version's id it is a new calculation.
    assert _build(rig, faulty).status_code == 422
    expired = rig.client.get(f"/v2/datasets/{drawn}/versions/{version}")
    assert (expired.status_code, expired.json()["code"]) == (410, "version_expired")
    [request] = expired.json()["next"]
    assert request["body"] == {"rebuild": version}
    rebuilt = rig.client.post(request["href"], content=json.dumps(request["body"]), headers=_JSON)

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == version
    assert _values_of(rig, version) == figures
    shown = rig.client.get(f"/v2/datasets/{drawn}/versions/{version}")
    assert shown.status_code == 200, shown.text
    [caution] = [each for each in shown.json()["warnings"] if each["code"] == "amounts_overlap"]
    assert caution["inputs"] == ["sum"]


def test_a_rebuild_gives_a_stored_version_the_caution_it_lacks(rig, monkeypatch):
    """The version has not expired, and no build stated such cautions when it was stored. Its files
    stay, a written workbook too, and so do its file jobs."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    derived = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    stored = _latest(rig, derived)
    _sql(
        "UPDATE datasets.v2_version "
        "SET facts = (facts - 'warnings') #- '{build,findings}' WHERE id = %s",
        stored,
    )
    with rig.store.transaction() as tx:
        workbook = insert_file_job(tx, dataset=derived, version_id=stored, kind="xlsx")
    run_file_job(
        job=rig.runtime.job_store.claim(workbook.id, submission_count=workbook.submission_count),
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )

    def files_and_jobs() -> tuple[list[tuple], list[tuple]]:
        files = "SELECT files, facts->'files' FROM datasets.v2_version WHERE id = %s"
        jobs = (
            "SELECT id, kind, state, submission_count FROM datasets.operation "
            "WHERE dataset = %s AND kind IN ('xlsx', 'bundle') ORDER BY id"
        )
        return _sql(files, stored), _sql(jobs, derived)

    before = files_and_jobs()
    assert "xlsx" in before[0][0][0]
    assert {(kind, state) for _, kind, state, _ in before[1]} == {
        ("xlsx", "done"),
        ("bundle", "pending"),
    }

    job = _deliver(rig, _queued(rig, derived, "ops", mode=f"rebuild:{stored}").id)

    assert (job.status, job.result_version) == ("succeeded", stored), job.problem
    assert files_and_jobs() == before
    [(warnings,)] = _sql(
        "SELECT facts->'warnings' FROM datasets.v2_version WHERE dataset_id = %s", derived
    )
    [caution] = [each for each in warnings if each["code"] == "amounts_overlap"]
    assert caution["params"]["cause"] == "stock_added_over_years"
    assert caution["params"]["periods"] == ["2015", "2016"]


# What the warning of a stored total may not name: a step or an input of its definition.
_NAMED = re.compile(r"\b(step|input|aid|total)\b")


def _mixed_total(rig, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """A total of the taxes of Kenya and Ghana in local currency, stored before a build refused it and
    checked under earlier rules, with the warning that a check then gave, and its version."""
    base = _of_series(rig, monkeypatch, "worldBank/GC_TAX_TOTL_CN")
    base_version, read = _latest(rig, base), stored_versions.read_version_frame
    taxes = frame_of_rows(
        ("stat_var", "observationAbout", "financingRecipient", "time_period", "value", "unit"),
        [
            ("dcid:worldBank/GC_TAX_TOTL_CN", place, "country/KEN", "2016", value, None)
            for place, value in (("country/KEN", 4.0), ("country/GHA", 5.0))
        ],
    )
    monkeypatch.setattr(
        stored_versions,
        "read_version_frame",
        lambda version, *, reads: (
            taxes if version.version_id == base_version else read(version, reads=reads)
        ),
    )
    _sql(
        "UPDATE datasets.v2_version SET manifest = "
        "jsonb_set(manifest, '{trace,facets}', %s::jsonb) WHERE id = %s",
        json.dumps([{"axis": "unit", "ref": None}]),
        base_version,
    )
    _restamp(base_version)
    total = {**_SUM, "by": ["recipient"], "period": "all"}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [total]})
    with monkeypatch.context() as before:
        before.setattr(
            StoredVersions,
            "compared_unit",
            lambda _s, unit, known: ComparedUnit(unit),
        )
        built = _build(rig, derived)
    assert built.status_code == 201, built.text
    stored = built.json()["id"]
    warning = {
        "code": "unit_conversion_unavailable",
        "severity": "degraded",
        "detail": "It adds up amounts in several currencies.",
    }
    _sql(
        "UPDATE datasets.v2_version SET facts = facts #- '{build,check}' "
        "|| jsonb_build_object('warnings', %s::jsonb) WHERE id = %s",
        json.dumps([warning]),
        stored,
    )
    return derived, stored


def test_a_stored_sum_of_yearly_percentages_is_given_again_and_nothing_new_is_built_on_it(
    rig, monkeypatch
):
    base = _of_series(rig, monkeypatch, "Amount_Flow_Unlisted", unit="Percent")
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    total = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    over = _derived(rig, {"inputs": {"totals": total}, "steps": [_rank("totals")]})
    with monkeypatch.context() as before:
        before.setattr(stored_versions, "is_ratio", lambda _unit: False)
        built = _build(rig, total)
        assert _build(rig, over).status_code == 201
    assert built.status_code == 201, built.text
    stored, ranked = built.json()["id"], _latest(rig, over)
    figures = _values_of(rig, stored)
    _sql(
        "UPDATE datasets.v2_version "
        "SET facts = (facts - 'warnings') #- '{build,check}' #- '{build,findings}'"
    )

    new = _derived(rig, {"inputs": {"totals": total}, "steps": [_rank("totals", "again")]})
    refused = _build(rig, new)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert not schema_errors("Problem", problem), schema_errors("Problem", problem)
    assert problem["cause"] == "composed_unit_sum_unsupported"
    assert (problem["pointer"], problem["params"]["dataset"]) == ("/derive/inputs/totals", total)

    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        stored,
    )
    rebuilt = _build(rig, total, rebuild=stored)
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, stored), rebuilt.text
    # The caution of a check that could not be made has no `params` either.
    [caution] = [each for each in rebuilt.json()["warnings"] if not each.get("params")]
    assert caution["code"] == "unit_not_as_stated"
    assert "Percentages" in caution["detail"] and not _NAMED.search(caution["detail"])
    assert _values_of(rig, stored) == figures

    # A stored calculation over it passes the caution on, and does not say a check was not made.
    again = _build(rig, over, rebuild=ranked)
    assert again.json()["id"] == ranked, again.text
    [passed_on] = [each for each in again.json()["warnings"] if not each.get("params")]
    assert (passed_on["code"], passed_on["inputs"]) == ("unit_not_as_stated", ["totals"])
    assert caution["detail"] in passed_on["detail"]

    _sql(_STALE_MARK, total)
    assert _build(rig, total).json()["cause"] == "composed_unit_sum_unsupported"
    builds = _builds_of(total)
    assert _build(rig, total).json()["cause"] == "composed_unit_sum_unsupported"
    assert _builds_of(total) == builds


@pytest.mark.parametrize("given_again", [True, False], ids=["same-figures", "other-figures"])
@pytest.mark.parametrize("fixed", [False, True], ids=["followed", "fixed"])
def test_no_new_calculation_reads_a_stored_total_of_two_currencies(
    rig, monkeypatch, fixed, given_again
):
    total, stored = _mixed_total(rig, monkeypatch)
    figures = _values_of(rig, stored)
    if not given_again:
        _with_other_figures(monkeypatch)
    target = {"dataset": total, "version": stored} if fixed else total
    new = _derived(rig, {"inputs": {"totals": target}, "steps": [_rank("totals")]})

    refused = _build(rig, new)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert not schema_errors("Problem", problem), schema_errors("Problem", problem)
    assert (problem["code"], problem["pointer"]) == ("derive_step_invalid", "/derive/inputs/totals")
    assert problem["cause"] == "cross_frame_unit_mismatch"
    shown = rig.client.get(f"/v2/datasets/{total}/versions/{stored}")
    assert shown.status_code == 200, shown.text
    assert not schema_errors("VersionFacts", shown.json())
    [caution] = shown.json()["warnings"]
    assert caution["code"] == "unit_not_as_stated"
    assert not _NAMED.search(caution["detail"]), caution["detail"]
    assert _facts_of(stored)["build"]["check"] == {"rules": SHARED_AMOUNTS_RULES}
    assert _values_of(rig, stored) == figures


@pytest.mark.parametrize("passing", [True, False], ids=["tried-again", "not-made"])
def test_a_total_of_two_currencies_stays_refused_where_its_check_fails(rig, monkeypatch, passing):
    """The version keeps the warning it was stored with, whose code is an earlier one."""
    total, stored = _mixed_total(rig, monkeypatch)
    new = _derived(rig, {"inputs": {"totals": total}, "steps": [_rank("totals")]})
    build = v2_jobs.build_derived

    def failing(**kwargs):
        if kwargs["job"].dataset != total:
            return build(**kwargs)
        if passing:
            raise GraphReadError("down")
        raise v2_jobs.DefinitionNotBuildable("No such column.")

    monkeypatch.setattr(v2_jobs, "build_derived", failing)

    refused = _build(rig, new)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["cause"], problem["params"]["dataset"]) == ("cross_frame_unit_mismatch", total)
    kept = [each["code"] for each in _facts_of(stored)["warnings"]]
    assert "unit_conversion_unavailable" in kept


def test_an_expired_total_of_two_currencies_is_given_again_and_no_next_one_is_tried(
    rig, monkeypatch
):
    total, stored = _mixed_total(rig, monkeypatch)
    figures = _values_of(rig, stored)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        stored,
    )

    rebuilt = _build(rig, total, rebuild=stored)

    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, stored), rebuilt.text
    [caution] = rebuilt.json()["warnings"]
    assert caution["code"] == "unit_not_as_stated"
    assert not _NAMED.search(caution["detail"]), caution["detail"]
    assert _values_of(rig, stored) == figures
    _sql(_STALE_MARK, total)
    assert _build(rig, total).json()["cause"] == "unit_heterogeneous"
    builds = _builds_of(total)
    assert _build(rig, total).json()["cause"] == "unit_heterogeneous"
    assert _builds_of(total) == builds


def _with_other_figures(monkeypatch: pytest.MonkeyPatch, figure: float = 8.0) -> None:
    """Have every version read by a build hold `figure` in each row."""
    read = stored_versions.read_version_frame

    def others(version, *, reads):
        frame = read(version, reads=reads)
        table = frame.table
        values = pa.array([figure] * table.num_rows, type=table.schema.field("value").type)
        at = table.column_names.index("value")
        return dataclasses.replace(frame, table=table.set_column(at, "value", values))

    monkeypatch.setattr(stored_versions, "read_version_frame", others)


@pytest.mark.parametrize("same", [True, False], ids=["same-figures", "other-figures"])
def test_a_rebuild_of_a_stored_version_that_counts_twice_keeps_only_its_own_figures(
    rig, monkeypatch, same
):
    """The version is one that was stored before a build refused such a step."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    with monkeypatch.context() as before:
        before.setattr(derived_build, "certain_faults", lambda _evaluation: [])
        first = _build(rig, derived)
    assert first.status_code == 201, first.text
    stored = first.json()["id"]
    own_csv = "SELECT files #>> '{csv,object}' FROM datasets.v2_version WHERE id = %s"
    [(lost,)] = _sql(own_csv, stored)
    (rig.files.objects.root / lost).unlink()
    if not same:
        _with_other_figures(monkeypatch)

    rebuilt = _build(rig, derived, stored)

    if not same:
        assert rebuilt.status_code == 422, rebuilt.text
        assert rebuilt.json()["cause"] == "stock_added_over_years"
        versions = _sql("SELECT id FROM datasets.v2_version WHERE dataset_id = %s", derived)
        assert versions == [(stored,)]
        return
    assert rebuilt.status_code == 201, rebuilt.text
    facts = rebuilt.json()
    assert facts["id"] == stored
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [caution] = [each for each in facts["warnings"] if each["code"] == "amounts_overlap"]
    assert "counts the same money more than once" in caution["detail"]
    assert caution["params"]["inputs"] == ["aid"]


_FLOW = "Amount_Flow_Unlisted"


def _definitions_down(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the graph fail the read of the definition of `_FLOW`."""
    graph = cast("FakeMintGraphReader", rig.deps.graph)
    answers = graph.node_arcs_many

    def down(dcids, **kwargs):
        if _FLOW in dcids and "constraintProperties" in kwargs["properties"]:
            raise GraphReadError("the graph answered 503")
        return answers(dcids, **kwargs)

    monkeypatch.setattr(graph, "node_arcs_many", down)


def _define_flow(rig) -> None:
    graph = cast("FakeMintGraphReader", rig.deps.graph)
    graph._arcs = {
        **graph._arcs,
        _FLOW: {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("FinancialFlow",),
            "measuredProperty": ("amount",),
            "statType": ("measuredValue",),
        },
    }


def test_a_failed_read_of_definitions_does_not_hold_back_new_figures(rig, monkeypatch):
    base = _of_series(rig, monkeypatch, _FLOW)
    _define_flow(rig)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    first = _build(rig, derived)
    assert first.status_code == 201, first.text
    _with_other_figures(monkeypatch)
    _definitions_down(rig, monkeypatch)
    _sql(_STALE_MARK, derived)

    second = _build(rig, derived)

    assert second.status_code == 201, second.text
    assert _latest(rig, derived) == second.json()["id"] != first.json()["id"]
    assert "amounts_overlap" in [each["code"] for each in second.json()["warnings"]]


def _age(dataset_id: str, age: str) -> None:
    """Have the head of `dataset_id` as built an `age` ago."""
    _sql(
        "UPDATE datasets.v2_dataset SET head_read_at = t.at, head_sources_read_at = t.at, "
        "head_activation_read_at = t.at, "
        "head_kept_at = CASE WHEN head_kept_at IS NOT NULL THEN t.at END FROM (SELECT now() - %s::interval AS at) AS t "
        "WHERE dataset_id = %s",
        age,
        dataset_id,
    )
    for tried_at in ("{build,check,tried_at}", "{build,cautions_tried,tried_at}"):
        _sql(
            "UPDATE datasets.v2_version SET facts = jsonb_set(facts, %s::text[], "
            "to_jsonb(now() - %s::interval)) "
            "WHERE dataset_id = %s AND facts #> %s::text[] IS NOT NULL",
            tried_at,
            age,
            dataset_id,
            tried_at,
        )


def _build_due(rig, dataset_id: str, *, served: str) -> None:
    """Ask for `dataset_id`, which answers with its stale head `served`, and run the build that
    leaves."""
    answer = _build(rig, dataset_id)
    assert (answer.status_code, answer.json()["id"]) == (200, served), answer.text
    [(job_id,)] = _sql(
        "SELECT id FROM datasets.operation "
        "WHERE dataset = %s AND kind = 'build' AND state = 'pending'",
        dataset_id,
    )
    final = _deliver(rig, job_id)
    assert final.status == "succeeded", final.problem


def _expire(version_id: str) -> None:
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        version_id,
    )


def _facts_of(version_id: str) -> dict:
    [(facts,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", version_id)
    return facts


def test_a_calculation_queued_without_an_estimate_states_the_rows_it_reads(rig):
    derived = _derived(rig, {"inputs": {"aid": _base(rig)}, "steps": [_rank("aid")]})

    job = _deliver(rig, _queued(rig, derived, "ops", rows=0).id)

    assert job.status == "succeeded"
    assert job.estimate.rows > 0


def test_a_stale_version_2_dataset_is_rebuilt_after_a_version_1_search(rig):
    """The worker's build runs where no version to issue is stated."""
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    assert _build(rig, derived).status_code == 201
    for dataset in (base, derived):
        _age(dataset, "2 days")
        assert _stale(rig, dataset)

    def search_then_rebuild() -> tuple[dict, str]:
        with offline_app(cell=(cell := SearchDepsCell())):
            answer = asyncio.run(
                resolve_async(
                    ResolveRequest(input=RawTextInput(query="fertility rate in Kenya")),
                    identity_version="spec1",
                    **pipeline_deps(cell.get()),
                )
            )
        rebuilt = _deliver(rig, _queued(rig, derived, "ops").id)
        return answer.model_dump(mode="json")["parts"][0]["spec"]["definition"][
            "identity"
        ], rebuilt.status

    identity, rebuilt = with_no_admission_policy(search_then_rebuild)

    assert (identity["identity_version"], rebuilt) == ("spec1", "succeeded")
    for dataset in (base, derived):
        assert not _stale(rig, dataset)


def test_a_worker_builds_and_bundles_version_2_datasets(rig):
    """The build is of a stale calculation, whose base is a
    stale version 2 dataset too."""
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    version = _build(rig, derived).json()["id"]
    for dataset in (base, derived):
        _age(dataset, "2 days")
    [(bundle, submitted)] = _sql(
        "SELECT id, submission_count FROM datasets.operation "
        "WHERE kind = 'bundle' AND dataset = %s AND state = 'pending'",
        derived,
    )

    run_file_job(
        job=rig.runtime.job_store.claim(bundle, submission_count=submitted),
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )
    built = _deliver(rig, _queued(rig, derived, "ops").id)

    bundled = rig.runtime.job_store.get(bundle)
    assert (bundled.status, built.status) == ("succeeded", "succeeded"), (
        bundled.problem,
        built.problem,
    )
    with rig.store.transaction() as tx:
        stored = v2_versions.get_version(tx, version)
    tier, name = file_location(stored, "bundle")
    with rig.runtime.files.open(tier, name) as stream, zipfile.ZipFile(stream) as archive:
        readme = archive.read("README.md").decode()
    sent = [shlex.split(line) for line in re.findall(r"`(curl [^`]+/v2?/[^`]+)`", readme)]
    answers = []
    for _, *options, url in sent:
        address = urlsplit(url)
        path = f"{address.path}?{address.query}"
        if "-d" in options:
            name, _, value = options[options.index("-H") + 1].partition(": ")
            body = options[options.index("-d") + 1]
            answers.append(rig.client.post(path, content=body, headers={name: value}))
        else:
            answers.append(rig.client.get(path))
    assert _latest(rig, derived) == version
    data = f"/v2/datasets/{derived}/versions/{version}/data"
    assert [(answer.status_code, answer.headers["location"]) for answer in answers] == [
        (303, f"{data}?format=bundle"),
        (303, f"{data}?format=csv"),
    ]
    for dataset in (base, derived):
        assert not _stale(rig, dataset)


def test_a_caution_the_graph_did_not_settle_is_read_again_by_a_later_build(rig, monkeypatch):
    """The graph fails the read of a variable the index lacks, and answers it later: a flow, whose
    years add up. A calculation over the first has its caution, and loses it the same way."""
    base = _of_series(rig, monkeypatch, _FLOW)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    over = _derived(rig, {"inputs": {"sum": derived}, "steps": [_rank("sum")]})
    with monkeypatch.context() as failing:
        _definitions_down(rig, failing)
        first = _build(rig, over)
    assert first.status_code == 201, first.text
    facts = first.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [caution] = [each for each in facts["warnings"] if each["code"] == "amounts_overlap"]
    assert caution["inputs"] == ["sum"]
    assert not _stale(rig, over)
    _age(derived, "20 minutes")
    _age(over, "20 minutes")
    assert _stale(rig, over)
    _define_flow(rig)

    _build_due(rig, over, served=facts["id"])

    for dataset in (derived, over):
        assert not _stale(rig, dataset)
        [(warnings,)] = _sql(
            "SELECT facts->'warnings' FROM datasets.v2_version WHERE dataset_id = %s", dataset
        )
        assert "amounts_overlap" not in [each["code"] for each in warnings or []]


def _recipients(
    rig,
    values: dict[str, float],
    *,
    named: tuple[str, ...] | None = None,
    years: Mapping[str, int] | None = None,
    types: Mapping[str, tuple[str, ...]] | None = None,
    next_year: Mapping[str, float] | None = None,
) -> tuple[str, str]:
    """Register the version 1 dataset of what Germany gave each recipient of `values` in 2016, or
    in its year of `years`, and in the year after where `next_year` has it, and its version 2
    equivalent, both served by `rig`. Return their ids. Their definitions name the recipients
    `named`, of which those outside `values` have no row. The graph gives each recipient its
    `types`."""
    donor = "country/DEU"
    given = {recipient: (years or {}).get(recipient, 2016) for recipient in values}
    amounts = [(donor, each, given[each], value) for each, value in values.items()]
    amounts += [(donor, each, given[each] + 1, value) for each, value in (next_year or {}).items()]
    return _flows(rig, amounts, donors=[donor], recipients=list(named or values), types=types)


def _donors(
    rig,
    values: Mapping[str, Mapping[int, float]],
    *,
    types: Mapping[str, tuple[str, ...]] | None = None,
) -> str:
    """The version 2 dataset (`_flows`) of what each donor of `values` gave Kenya in each year."""
    amounts = [
        (donor, "country/KEN", year, value)
        for donor, given in values.items()
        for year, value in given.items()
    ]
    return _flows(rig, amounts, donors=list(values), recipients=["country/KEN"], types=types)[1]


def _flows(
    rig,
    amounts: Sequence[tuple[str, str, int, float]],
    *,
    donors: list[str],
    recipients: list[str],
    types: Mapping[str, tuple[str, ...]] | None,
) -> tuple[str, str]:
    """Register the version 1 dataset of `amounts`, each what a donor gave a recipient in a year,
    and its version 2 equivalent, as `_recipients` describes them."""
    pairs = dict.fromkeys((donor, recipient) for donor, recipient, *_ in amounts)
    graph = FakeMintGraphReader(
        arcs={
            _STAT_VAR: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("financingProvider", "financingRecipient"),
                "measuredProperty": ("amount",),
            },
            "OECD_DAC2A": {"name": ("OECD DAC2a",), "lastDataRefreshDate": (REFRESH_DATE,)},
            "USD": {"typeOf": ("UnitOfMeasure",)},
            "GrantEquivalent": {"typeOf": ("MeasurementMethod",)},
            **{place: {"typeOf": of} for place, of in (types or {}).items()},
        },
        facets={(_STAT_VAR, recipient): [_FACET] for _, recipient in pairs},
    )
    # The fake's reverse subject pages have a different type, but this test only uses forward reads.
    reader = cast("GraphReader", graph)
    index = build_coverage_index(
        [
            (
                _STAT_VAR,
                "facet1",
                donor,
                recipient,
                [year for *pair, year, _ in amounts if pair == [donor, recipient]],
            )
            for donor, recipient in pairs
        ],
        role_names={
            _STAT_VAR: RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    body = _CSV_HEADER.replace(",recipient,", ",financingProvider,financingRecipient,") + "".join(
        _csv_row(
            recipient=f"{donor},{recipient}",
            year=str(year),
            value=str(value),
        )
        for donor, recipient, year, value in amounts
    )
    sdmx = SdmxClient(
        base_url="https://datacommons.one.org/core/api",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                text=body,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        ),
    )
    rig.deps = dataclasses.replace(
        rig.deps,
        graph=reader,
        enrichment=EnrichmentLookup(reader),
        coverage=FakeCoverageService(index),
        sdmx=sdmx,
    )
    rig.runtime = dataclasses.replace(rig.runtime, definition_deps=lambda: rig.deps)
    rig.client = TestClient(
        build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=rig.runtime)
    )
    base = recompute_identity(
        identity_document(
            _STAT_VAR,
            entities={"financingProvider": donors, "financingRecipient": recipients},
            facets={
                "provenance": "OECD_DAC2A",
                "measurementMethod": "GrantEquivalent",
                "unit": "USD",
            },
        )
    )
    rig.deps.registry.register_definition(
        identity_definition=base.identity, schema_version=1, supplied_spec_id=base.spec_id
    )
    public = public_definition(dict(base.identity))
    public["roles"] = {"provider": donors, "recipient": recipients}
    peer, canonical = prepare_definition(public, rules=enabled_rules())
    assert peer != base.spec_id
    # A definition row holds the canonical public definition its id hashes.
    _store_definition(rig.store, peer, json.loads(canonical))
    return base.spec_id, peer


def test_a_share_states_its_two_amounts_wherever_a_reader_finds_it(rig):
    """The version, its page of rows and its CSV have them, and a calculation over it does not."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000})
    shares = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM, _EACH_SHARE]})

    created = _build(rig, shares)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert not stored_facts_errors(_facts_of(facts["id"]))
    [entry] = _build(rig, _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM]})).json()[
        "series"
    ]
    assert (facts["amounts_unit"]["label"], entry["latest"]["value"]) == (entry["unit"], 6000)
    assert [each["name"] for each in facts["dimensions"]] == ["financingRecipient"]
    expected = [(100 / 6, 1000, 6000), (50, 3000, 6000), (100 / 3, 2000, 6000)]
    page = rig.client.get(f"/v2/datasets/{shares}/versions/{facts['id']}/data?format=json").json()
    assert not schema_errors("RowPage", page), schema_errors("RowPage", page)
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, facts["id"])
    with rig.runtime.files.open(*file_location(version, "csv")) as source:
        lines = list(csv.DictReader(io.StringIO(source.read().decode("utf-8-sig"))))
    for rows in (facts["preview"], page["items"], lines):
        found = [
            tuple(float(row[name]) for name in ("value", "part_value", "whole_value"))
            for row in rows
        ]
        assert found == [pytest.approx(each) for each in expected]

    top = {**_rank("shares"), "limit": 1}
    ranked = _build(rig, _derived(rig, {"inputs": {"shares": shares}, "steps": [top]})).json()
    assert "amounts_unit" not in ranked
    [row] = ranked["preview"]
    assert (row["value"], "part_value" in row) == (50, False)


_EARLIER_RULES = "UPDATE datasets.v2_version SET facts = facts #- '{build,rules}' WHERE id = %s"


def test_a_calculation_leaves_out_the_group_totals_of_a_party_its_input_does_not_name(
    rig, monkeypatch
):
    """Germany's aid, whose definition names no recipient: a sum of it adds the countries alone. A
    version that earlier rules computed over every row is built again, and a rebuild of it by its id
    gives the version of today's rules and says so."""
    values = {"country/GHA": 1000, "country/KEN": 3000, "DACAsia": 6000}
    _, peer = _recipients(rig, values)
    # A build registers the definition it builds.
    assert _build(rig, peer).status_code == 201
    with rig.store.transaction() as tx:
        canonical = json.loads(read_stored_definitions(tx, [peer])[1][peer].identity_bytes)
    canonical["roles"] = {"provider": canonical["roles"]["provider"]}
    base, stated = prepare_definition(canonical, rules=enabled_rules())
    _store_definition(rig.store, base, json.loads(stated))
    assert _build(rig, base).json()["coverage"]["rows"] == 3

    by_recipient = {"inputs": {"aid": base}, "steps": [_EACH_SHARE | {"of": "aid"}]}
    refused = rig.client.post("/v2/datasets", json={"derive": by_recipient})
    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "derive_step_invalid"
    # The definition names a variable, which can open no party.
    assert "next" not in refused.json()

    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM]})
    with monkeypatch.context() as every_row:
        every_row.setattr(stored_versions, "unstated_parties", lambda *_args, **_kwargs: ())
        old = _build(rig, derived).json()["id"]
    _sql(_EARLIER_RULES, old)
    assert _values_of(rig, old) == [10000]
    assert _stale(rig, derived)

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert _values_of(rig, facts["id"]) == [4000]
    assert [party["id"] for party in facts["party_totals_left_out"]] == ["DACAsia"]
    [warning] = facts["warnings"]
    assert warning["code"] == "members_left_out"
    assert (warning["params"]["input"], warning["params"]["rows"]) == ("aid", 1)
    assert not _stale(rig, derived)

    [(lost,)] = _sql("SELECT files #>> '{csv,object}' FROM datasets.v2_version WHERE id = %s", old)
    (rig.files.objects.root / lost).unlink()
    rebuilt = _build(rig, derived, old)
    assert rebuilt.status_code == 201, rebuilt.text
    other = rebuilt.json()
    assert (other["id"], other["requested"]) == (facts["id"], old)
    assert (other["rows_changed"], other["changed"]) == (True, ["build_rule"])
    assert _latest(rig, derived) == facts["id"]


# `aid` less nothing, through its peer: the peer holds the same amounts, so their difference is 0.
_LESS_NOTHING = [
    {"as": "nothing", "op": "compare", "input": "aid", "of": "peer", "operation": "difference"},
    {
        "as": "combined",
        "op": "compare",
        "input": "aid",
        "of": "nothing",
        "operation": "difference",
    },
]


@pytest.mark.parametrize(
    "extra, expected_status, chained",
    [
        ("DACAllRecipients", 201, False),
        ("country/ZZZ", 422, False),
        ("DACAllRecipients", 201, True),
    ],
    ids=["total", "unknown", "compared"],
)
def test_legacy_rank_checks_each_recipient_kind(rig, extra, expected_status, chained):
    values = {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000, extra: 9000}
    base, peer = _recipients(rig, values)
    inputs = {"aid": base}
    steps = []
    rank_input = "aid"
    if chained:
        inputs["peer"] = peer
        rank_input = "combined"
        steps.extend(_LESS_NOTHING)
    steps.append({**_rank(rank_input), "limit": 2})
    derived = _derived(rig, {"inputs": inputs, "steps": steps})

    created = _build(rig, derived)

    assert created.status_code == expected_status, created.text
    if expected_status == 422:
        assert created.json()["code"] == "requested_option_unavailable"
        assert _sql(
            "SELECT state FROM datasets.operation WHERE kind = 'build' AND dataset = %s", derived
        ) == [("failed",)]
        return
    version = created.json()
    assert version["resolved_periods"]["period"] == "2016"
    source = rig.client.get(
        f"/v2/datasets/{base}/versions/{version['inputs']['aid']}/data?format=json"
    )
    assert source.status_code == 200, source.text
    assert {row["financingRecipient"]: row["value"] for row in source.json()["items"]} == values
    response = rig.client.get(f"/v2/datasets/{derived}/versions/{version['id']}/data?format=json")
    assert response.status_code == 200, response.text
    rows = response.json()["items"]
    assert {row["financingRecipient"]: row["value"] for row in rows} == {
        "country/KEN": 3000,
        "country/NGA": 2000,
    }
    if chained:
        assert all("financingProvider" not in row for row in rows)
    else:
        assert all(row["financingProvider"] == "country/DEU" for row in rows)
    assert all(row["status"] is None for row in rows)
    # Route 11's rows are the CSV's rows, with its enrichment columns, an empty cell as null.
    with rig.store.transaction() as tx:
        stored = v2_versions.get_version(tx, version["id"])
    assert stored is not None
    with rig.runtime.files.open(*file_location(stored, "csv")) as source:
        header, *lines = csv.reader(io.TextIOWrapper(source, encoding="utf-8", newline=""))
    assert {"financingRecipient_label", "financingRecipient_party_kind"} <= set(header)
    assert [list(row) for row in rows] == [header] * len(lines)
    assert [
        [
            cell if isinstance(cell, str) else "" if cell is None else str(cell)
            for cell in row.values()
        ]
        for row in rows
    ] == lines


def test_a_sum_of_the_same_data_under_two_ids_is_refused(rig):
    base, peer = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    step = {"as": "both", "op": "compare", "input": "aid", "of": "peer", "operation": "sum"}
    derived = _derived(rig, {"inputs": {"aid": base, "peer": peer}, "steps": [step]})

    created = _build(rig, derived)

    assert created.status_code == 422, created.text
    problem = created.json()
    assert (problem["cause"], problem["pointer"]) == ("series_counted_twice", "/derive/steps/0")
    assert problem["params"]["inputs"] == ["aid", "peer"]
    assert problem["params"]["periods"] == ["2016"]


def test_a_share_by_a_map_restores_and_names_the_recipients_with_no_match(rig):
    _, aid = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000})
    given = {"dataset": aid, "version": _build(rig, aid).json()["id"]}
    countries = {code: {"typeOf": ("Country", "Place")} for code in ("country/GHA", "country/KEN")}
    people = _population(rig, {"country/GHA": 10, "country/KEN": 20}, countries)
    step = {
        "as": "each",
        "op": "share",
        "input": "aid",
        "of": "people",
        "by": {"recipient": "place"},
        "operation": "quotient",
    }
    derived = _derived(rig, {"inputs": {"aid": given, "people": people}, "steps": [step]})
    saved = rig.client.get(f"/v2/datasets/{derived}").json()["definition"]

    restored = rig.client.post("/v2/datasets", json={"id": derived, "definition": saved})
    created = _build(rig, derived)

    assert restored.status_code == 200, restored.text
    assert saved["steps"] == [{**step, "match": "keyed"}]
    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts)
    assert _values_of(rig, facts["id"]) == [100, 150]
    assert facts["unit"].keys() == {"numerator", "denominator"}
    _described(rig, facts["id"])
    [warning] = facts["warnings"]
    assert (warning["code"], warning["severity"]) == ("members_left_out", "warn")
    [member] = warning["params"].pop("members")
    assert member["id"] == "country/NGA"
    assert warning["params"] == {"kind": "unmatched", "step": "each", "input": "aid", "count": 1}


def _overlap(rig, created) -> dict:
    """The one warning of the version route 8 `created`, that it counts an amount twice, which its
    row stores as it is served."""
    facts = created.json()
    assert not schema_errors("VersionFacts", facts)
    [(stored,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", facts["id"])
    assert not stored_facts_errors(stored)
    [warning] = facts["warnings"]
    assert stored["warnings"] == [warning]
    assert (warning["code"], warning["severity"]) == ("places_or_donors_overlap", "warn")
    return warning


def _values_of(rig, version_id: str) -> list[float]:
    """The values the version `version_id` stored, smallest first."""
    with rig.store.transaction() as tx:
        record = v2_versions.get_version(tx, version_id)
    assert record is not None
    frame = read_version_frame(record, reads=rig.runtime.build_services.reads)
    return sorted(frame.table.column("value").to_pylist())


def _figures_of(rig, version_id: str) -> list[tuple[str, float]]:
    """The period and value of each row the version `version_id` stored."""
    with rig.store.transaction() as tx:
        record = v2_versions.get_version(tx, version_id)
    assert record is not None
    frame = read_version_frame(record, reads=rig.runtime.build_services.reads)
    return [(row["time_period"], row["value"]) for row in frame.table.to_pylist()]


_SUM = {"as": "total", "op": "aggregate", "input": "aid", "by": "period", "operation": "sum"}
_EACH_SHARE = {"as": "part", "op": "share", "input": "aid", "of": "total", "by": "recipient"}


@pytest.mark.parametrize(
    "steps, expected",
    [
        ([_SUM], [(None, 6000)]),
        ([{**_SUM, "operation": "mean"}], [(None, 2000)]),
        (
            [{**_EACH_SHARE, "of": "aid", "match": "pooled"}],
            [("country/GHA", 100 / 6), ("country/KEN", 50), ("country/NGA", 100 / 3)],
        ),
        (
            [_SUM, _EACH_SHARE],
            [("country/GHA", 100 / 6), ("country/KEN", 50), ("country/NGA", 100 / 3)],
        ),
    ],
    ids=["sum", "mean", "share", "share-of-sum"],
)
def test_a_step_that_adds_recipients_up_leaves_out_the_total_they_add_up_to(rig, steps, expected):
    values = {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000}
    base, _ = _recipients(rig, {**values, "DACAfrica": 6000})
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": steps})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    version_facts = created.json()
    assert not schema_errors("VersionFacts", version_facts)
    [(stored,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", version_facts["id"])
    assert not stored_facts_errors(stored)
    # The version says which rows it leaves out.
    for facts in (version_facts, stored):
        assert facts["warnings"]
        for warning in facts["warnings"]:
            assert (warning["code"], warning["severity"]) == ("members_left_out", "warn")
            assert [member["id"] for member in warning["params"]["members"]] == ["DACAfrica"]
            assert (warning["params"]["kind"], warning["params"]["rows"]) == ("total", 1)
    with rig.store.transaction() as tx:
        record = v2_versions.get_version(tx, version_facts["id"])
    assert record is not None
    frame = read_version_frame(record, reads=rig.runtime.build_services.reads)
    rows = sorted(
        ((row.get("financingRecipient"), row["value"]) for row in frame.table.to_pylist()),
        key=str,
    )
    assert rows == [(member, pytest.approx(value)) for member, value in expected]
    assert not [name for name in frame.columns if "_party_" in name]


@pytest.mark.parametrize("ranked", [False, True], ids=["sum", "rank-of-a-sum"])
def test_a_sum_over_a_party_of_no_known_kind_fails_with_the_steps_refusal(rig, ranked):
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/ZZZ": 9000})
    steps = [{**_SUM, "by": ["provider", "period"]}, _rank("total")] if ranked else [_SUM]
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": steps})

    refused = _build(rig, derived)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["cause"]) == ("derive_step_invalid", "place_levels_mixed")
    assert "country/ZZZ" in problem["detail"]
    assert "filter step on recipient" in problem["detail"]
    assert _sql(
        "SELECT state FROM datasets.operation WHERE kind = 'build' AND dataset = %s", derived
    ) == [("failed",)]


@pytest.mark.parametrize("named", [True, False], ids=["named-recipients", "every-recipient-kept"])
@pytest.mark.parametrize("ranked", [False, True], ids=["sum", "rank-of-a-sum"])
def test_a_sum_leaves_out_a_total_its_members_miss_and_states_the_gap(
    rig, monkeypatch, ranked, named
):
    base, peer = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "DACAfrica": 9000})
    if not named:
        assert _build(rig, peer).status_code == 201
        with rig.store.transaction() as tx:
            canonical = json.loads(read_stored_definitions(tx, [peer])[1][peer].identity_bytes)
        canonical["roles"] = {"provider": canonical["roles"]["provider"]}
        base, stated = prepare_definition(canonical, rules=enabled_rules())
        _store_definition(rig.store, base, json.loads(stated))
        assert _build(rig, base).json()["coverage"]["rows"] == 3
        # A definition that names a variable opens no party, so the read of it says so here.
        kept = {**json.loads(stated), "open_roles": ["recipient"], "party_totals": "kept"}
        monkeypatch.setattr(
            stored_versions.StoredVersions, "_definition", lambda _source, _dataset_id: kept
        )
    steps = [{**_SUM, "by": ["provider", "period"]}, _rank("total")] if ranked else [_SUM]

    created = _build(rig, _derived(rig, {"inputs": {"aid": base}, "steps": steps}))

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts)
    assert _values_of(rig, facts["id"]) == [4000]
    [warning] = facts["warnings"]
    assert warning["code"] == "members_left_out"
    assert [each["id"] for each in warning["params"]["members"]] == ["DACAfrica"]
    assert "9,000" in warning["detail"] and "4,000" in warning["detail"]


# Two countries of Africa, and then the total of Africa.
_COUNTRIES = {"column": "recipient", "in": ["country/GHA", "country/KEN"]}
_WITH_ITS_TOTAL = [
    {"as": "countries", "op": "filter", "input": "aid", "where": _COUNTRIES},
    {**_SUM, "as": "members", "input": "countries"},
    _keeps("aid", "DACAfrica"),
    {**_SUM, "as": "whole", "input": "kept"},
    {"as": "t", "op": "compare", "input": "members", "of": "whole", "operation": "sum"},
]


def test_a_total_added_to_the_sum_of_its_members_is_named_with_its_own_figure(rig):
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "DACAfrica": 9000})
    created = _build(rig, _derived(rig, {"inputs": {"aid": base}, "steps": _WITH_ITS_TOTAL}))

    assert created.status_code == 201, created.text
    assert _values_of(rig, created.json()["id"]) == [13000]
    params = _overlap(rig, created)["params"]
    assert "DACAfrica" in [member["id"] for member in params["members"]]
    assert params["shared"]["id"] in ("country/GHA", "country/KEN")
    # The unit is in the words that the base's version gives its series.
    of_base = _build(rig, base).json()
    [unit] = {each["unit"] for each in of_base["series"]}
    assert (of_base["unit"]["ref"], of_base["unit"]["label"]) == ("USD", unit)
    covering = params["covering"]
    assert (covering["member"]["id"], covering["value"]) == ("DACAfrica", 9000)
    assert covering["unit"] == unit


def test_a_version_whose_check_could_not_be_made_says_so(rig, monkeypatch: pytest.MonkeyPatch):
    """The time of the check is over before it compares two places."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "DACAfrica": 9000})
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": _WITH_ITS_TOTAL})
    monkeypatch.setattr(counted_twice, "CHECK_BUDGET_S", 0.0)

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    assert "params" not in _overlap(rig, created)


def test_a_check_cut_short_is_tried_three_times_then_each_day_until_one_settles_it(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """One series, whose places alone can overlap. The build that ends the check names two."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "DACAfrica": 9000})
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": _WITH_ITS_TOTAL})
    with monkeypatch.context() as slow:
        slow.setattr(counted_twice, "CHECK_BUDGET_S", 0.0)
        version = _build(rig, derived).json()["id"]
        for tries in (1, 2):
            check = _facts_of(version)["build"]["check"]
            # The first build wrote the row, whose `built_at` is the time of its try.
            assert (check["tries"], "tried_at" in check) == (tries, tries > 1)
            assert not _stale(rig, derived)
            _age(derived, "20 minutes")
            assert _stale(rig, derived)
            _build_due(rig, derived, served=version)
    facts = _facts_of(version)
    assert facts["build"]["check"]["tries"] == 3
    [unmade] = facts["warnings"]
    assert unmade["code"] == "places_or_donors_overlap" and "params" not in unmade
    _age(derived, "20 hours")
    assert not _stale(rig, derived)
    _age(derived, "25 hours")
    assert _stale(rig, derived)

    _build_due(rig, derived, served=version)

    settled = _facts_of(version)
    assert "tries" not in settled["build"]["check"]
    [named] = settled["warnings"]
    assert named["code"] == "places_or_donors_overlap" and named["params"]["members"]
    served = rig.client.get(f"/v2/datasets/{derived}/versions/{version}").json()
    assert "build" not in served
    assert not schema_errors("VersionFacts", served), schema_errors("VersionFacts", served)


def test_a_calculation_is_built_again_with_the_input_whose_check_was_cut_short(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """Its own check is made to the end, and the input settles first, at the same version."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "DACAfrica": 9000})
    summed = _derived(rig, {"inputs": {"aid": base}, "steps": _WITH_ITS_TOTAL})
    with monkeypatch.context() as slow:
        slow.setattr(counted_twice, "CHECK_BUDGET_S", 0.0)
        assert _build(rig, summed).status_code == 201
    where = {"column": "value", "comparison": ">", "value": 1}
    kept = {"as": "kept", "op": "filter", "input": "sum", "where": where}
    over = _derived(rig, {"inputs": {"sum": summed}, "steps": [kept]})
    version = _build(rig, over).json()["id"]
    unnamed = [each for each in _facts_of(version)["warnings"] if "params" not in each]
    assert [each["inputs"] for each in unnamed] == [["sum"]]
    _age(summed, "20 minutes")
    _build_due(rig, summed, served=_latest(rig, summed))
    assert "tries" not in _facts_of(_latest(rig, summed))["build"]["check"]
    _age(over, "20 minutes")
    assert _stale(rig, over)

    _build_due(rig, over, served=version)

    settled = _facts_of(version)
    assert "tries" not in settled["build"]["check"]
    assert all("params" in each for each in settled["warnings"])


@pytest.mark.parametrize("fixed", [False, True], ids=["followed", "fixed"])
def test_an_input_checked_under_earlier_rules_is_checked_again_before_it_is_read(
    rig, monkeypatch, fixed
):
    """It adds the years of a debt, and was stored with no word of it."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    stored = _latest(rig, faulty)
    _sql(
        "UPDATE datasets.v2_version "
        "SET facts = (facts - 'warnings') #- '{build,check}' #- '{build,findings}' WHERE id = %s",
        stored,
    )
    target = {"dataset": faulty, "version": stored} if fixed else faulty
    new = _derived(rig, {"inputs": {"totals": target}, "steps": [_rank("totals")]})

    refused = _build(rig, new)

    assert refused.status_code == 422, refused.text
    assert refused.json()["cause"] == "stock_added_over_years"
    assert _sql("SELECT 1 FROM datasets.v2_version WHERE dataset_id = %s", new) == []
    if fixed:
        assert "check" in _facts_of(stored)["build"]


@pytest.mark.parametrize("over_cap", [False, True], ids=["guest", "guest-over-the-cap"])
def test_a_stored_calculation_with_a_certain_fault_is_served_and_gets_its_caution(
    rig, monkeypatch, over_cap
):
    """It adds the years of a debt, and was stored with no word of it."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    stored = _latest(rig, faulty)
    _sql(
        "UPDATE datasets.v2_version "
        "SET facts = (facts - 'warnings') #- '{build,check}' #- '{build,findings}' WHERE id = %s",
        stored,
    )
    if over_cap:
        monkeypatch.setattr(v2_jobs, "ANONYMOUS_ROWS", 0)

    _build_due(rig, faulty, served=stored)

    [caution] = [
        each for each in _facts_of(stored)["warnings"] if each["code"] == "amounts_overlap"
    ]
    assert caution["params"]["cause"] == "stock_added_over_years"
    assert not _stale(rig, faulty)
    assert _build(rig, faulty).json()["id"] == stored
    assert _sql(
        "SELECT request_identity->>'mode', caller FROM datasets.operation "
        "WHERE dataset = %s AND kind = 'build' ORDER BY created_at",
        faulty,
    )[1:] == [(f"rebuild:{stored}", None)]


def test_a_calculation_over_one_that_gains_a_certain_fault_answers_and_gains_the_caution(
    rig, monkeypatch
):
    """Both were stored under earlier rules, and the input, which adds the years of a debt, is
    checked first. A build of the next version would be refused for it."""
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    over = _derived(rig, {"inputs": {"sum": faulty}, "steps": [_rank("sum")]})
    with monkeypatch.context() as before:
        before.setattr(derived_build, "certain_fault", lambda *_, **__: None)
        assert _build(rig, over).status_code == 201
    under, ranking = _latest(rig, faulty), _latest(rig, over)
    for version in (under, ranking):
        _sql(
            "UPDATE datasets.v2_version SET facts = (facts - 'warnings') #- '{build,check}' "
            "#- '{build,findings}' #- '{build,input_cautions}' WHERE id = %s",
            version,
        )
    _build_due(rig, faulty, served=under)
    assert _stale(rig, over)

    _build_due(rig, over, served=ranking)

    [caution] = [
        each for each in _facts_of(ranking)["warnings"] if each["code"] == "amounts_overlap"
    ]
    assert caution["params"]["cause"] == "stock_added_over_years"
    assert not _stale(rig, over)
    served = _build(rig, over)
    assert (served.status_code, served.json()["id"]) == (200, ranking)


def _refused_head(rig, monkeypatch: pytest.MonkeyPatch, *, fixed: bool = False) -> tuple[str, str]:
    """A dataset that adds the years of a debt, with a head stored under earlier rules, and a new
    version due. Returns it with the head. `fixed` fixes its input to a version."""
    base = _of_series(rig, monkeypatch, _DEBT)
    target = {"dataset": base, "version": _build(rig, base).json()["id"]} if fixed else base
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": target}, "steps": [every_year]}
    )
    stored = _latest(rig, faulty)
    _sql(
        "UPDATE datasets.v2_version "
        "SET facts = (facts - 'warnings') #- '{build,check}' #- '{build,findings}' WHERE id = %s",
        stored,
    )
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", faulty)
    return faulty, stored


def _refusal_of(dataset_id: str) -> dict | None:
    [(refusal,)] = _sql(
        "SELECT head_refused FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id
    )
    return refusal


def test_an_average_counts_the_years_its_donor_reported_and_keeps_those_of_its_version(
    rig, monkeypatch
):
    """Germany gives Kenya and Uganda an amount each, in 2016 and 2017. A version made under earlier
    rules, which averaged the rows alone, is due a next version."""
    kenya, uganda = "country/KEN", "country/UGA"
    _, base = _recipients(rig, {kenya: 10.0, uganda: 4.0}, years={uganda: 2017})
    mean = {**_SUM, "by": "recipient", "period": "all", "operation": "mean"}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [mean]})
    with monkeypatch.context() as earlier:
        earlier.setattr(absent_years, "reported_with", lambda *_: ())
        first = _build(rig, derived).json()["id"]
        assert _values_of(rig, first) == [4.0, 10.0]
    _sql(_EARLIER_RULES, first)
    monkeypatch.setattr(absent_years, "reported_with", lambda *_: (_STAT_VAR,))

    second = _build(rig, derived).json()["id"]

    assert second != first
    assert _values_of(rig, second) == [2.0, 5.0]
    # A rebuild of the first by its id counts the years as today's rules do too.
    again = _build(rig, derived, rebuild=first)
    assert again.status_code == 201, again.text
    assert (again.json()["id"], again.json()["changed"]) == (second, ["build_rule"])
    facts = _facts_of(second)
    assert not stored_facts_errors(facts)
    # In what years a recipient had aid is not known here, which its entry records.
    assert [*facts["build"]["years_reported"].values()] == [
        {
            "donors": {"country/DEU": [[2016, 2017]]},
            "recipients": {kenya: None, uganda: None},
        }
    ]
    zeros = [each.finding.as_zero for each in cautions_of(facts)]
    assert [zero for zero in zeros if zero is not None] == [ZeroFacts(step=mean["as"])]
    served = _build(rig, derived)
    assert (served.status_code, served.json()["id"]) == (200, second)
    assert "build" not in served.json()
    [caution] = [w for w in served.json()["warnings"] if w["code"] == "date_coverage_partial"]
    assert caution["params"]["counted_as_zero"] is True
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        second,
    )
    rig.deps = dataclasses.replace(
        rig.deps, coverage=FakeCoverageService(build_coverage_index([], role_names={}))
    )
    rebuilt = _build(rig, derived, rebuild=second)
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, second), rebuilt.text
    assert _values_of(rig, second) == [2.0, 5.0]


def _reported_to(year: int, *recipients: str) -> FakeCoverageService:
    """The coverage of a release in which the rows of `_recipients` go on to `year`."""
    return FakeCoverageService(
        build_coverage_index(
            [(_STAT_VAR, "facet1", "country/DEU", each, [2016, year]) for each in recipients],
            role_names={
                _STAT_VAR: RoleNames(donor="financingProvider", recipient="financingRecipient")
            },
            facet_metadata={
                "facet1": FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )


def test_a_release_that_leaves_the_rows_as_they_are_changes_no_year_counted_as_zero(
    rig, monkeypatch
):
    """Germany gives Kenya an amount in 2016 and reports 2017 too. The next release gives the source
    another revision and the same rows."""
    monkeypatch.setattr(
        dependencies,
        "run_imported_data",
        lambda *, stat_vars, provenances: current_release().imported_data,
    )
    monkeypatch.setattr(absent_years, "reported_with", lambda *_: (_STAT_VAR,))
    kenya = "country/KEN"
    _, base = _recipients(rig, {kenya: 10.0})
    rig.deps = dataclasses.replace(rig.deps, coverage=_reported_to(2017, kenya))
    until = {"column": "period", "comparison": "<=", "value": 2017}
    years = {"as": "years", "op": "filter", "input": "aid", "where": until}
    over_years = {**_SUM, "input": "years", "by": "recipient", "period": "all"}
    mean, lowest = (
        _derived(rig, {"inputs": {"aid": base}, "steps": [years, {**over_years, "operation": of}]})
        for of in ("mean", "min")
    )
    first = _build(rig, mean).json()["id"]
    assert _values_of(rig, first) == [5.0]
    source, under = _latest(rig, base), current_release()
    assert under.activation is not None
    later = release_with(
        read_timestamp=(release_read_time(under) + timedelta(days=1)).isoformat(),
        import_execution_id="exec-2",
        activation=under.activation + 1,
    )

    with bound_release(later):
        second = _build(rig, lowest)
        _sql(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
            "built_at = now() - interval '31 days' WHERE id = %s",
            first,
        )
        rebuilt = _build(rig, mean, rebuild=first)

    assert _sql("SELECT release FROM datasets.v2_version WHERE id = %s", source) == [
        (under.release_id,)
    ]
    assert _latest(rig, base) == source
    assert second.status_code == 201, second.text
    assert _values_of(rig, second.json()["id"]) == [0.0]
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, first), rebuilt.text


def _altered(version: dict[str, Any]) -> list[dict[str, Any]]:
    return copy.deepcopy(
        [each for each in version.get("warnings", ()) if each["code"] == "one_year_members"]
    )


def _leave_out_notes(version: dict[str, Any]) -> list[dict[str, Any]]:
    return [each for each in version.get("warnings", ()) if each["code"] == "leave_out_notes"]


def test_a_sum_that_leaves_a_member_out_is_rebuilt_by_what_its_version_recorded(rig, monkeypatch):
    """A later index has Uganda under Kenya. A rebuild sums as its version did, and the next
    version leaves both out."""
    ghana, kenya, nigeria, uganda = (f"country/{code}" for code in ("GHA", "KEN", "NGA", "UGA"))
    _, base = _recipients(
        rig,
        {ghana: 3.0, kenya: 10.0, nigeria: 5.0, uganda: 4.0},
        years={nigeria: 2017, uganda: 2017},
        types=dict.fromkeys((ghana, kenya, nigeria, uganda), ("Country",)),
    )
    without = {**_SUM, "leave_out": [{"column": "recipient", "values": [kenya]}]}
    change = {"as": "change", "op": "growth", "input": "total", "operation": "difference"}
    change["period"] = {"from": 2016, "to": 2017}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [without, change]})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    first = created.json()["id"]
    assert _values_of(rig, first) == [6.0]
    [recorded] = _facts_of(first)["build"]["left_out"]
    assert (recorded["member"], recorded.get("refs")) == (kenya, None)
    read = rig.client.get(f"/v2/datasets/{derived}/versions/{first}").json()
    [note] = _leave_out_notes(created.json())
    assert [each["id"] for each in note["params"]["members"]] == [kenya]
    assert note["params"]["periods_without_figures"] == ["2017"]
    assert _leave_out_notes(read) == [note]
    assert read["one_year_members"] == created.json()["one_year_members"]
    [entry] = read["one_year_members"]
    [group] = entry["groups"]
    assert (entry["step"], entry["role"]) == ("total", "financingRecipient")
    assert (entry["inputs"], entry["end_is_latest"]) == (["aid"], True)
    assert (group["start_only"]["count"], group["start_only"]["amount"]) == (1, 3.0)
    assert (group["end_only"]["count"], group["end_only"]["amount"]) == (2, 9.0)
    [altered] = _altered(read)
    named = [(each["id"], each["lacks"]) for each in altered["params"].pop("members")]
    assert named == [(nigeria, "2016"), (uganda, "2016"), (ghana, "2017")]
    assert altered["params"] == {"step": "total", "from": "2016", "to": "2017", "changes": 1}

    # The same change over the sum as a stored calculation states the same members.
    total = _derived(rig, {"inputs": {"aid": base}, "steps": [without]})
    over = {"inputs": {"total": total}, "steps": [change]}
    apart = _derived(rig, over)
    of_stored = _build(rig, apart).json()
    assert of_stored["one_year_members"] == [{**entry, "step": "total", "inputs": ["total"]}]
    _sql("UPDATE datasets.v2_version SET facts = facts - 'one_year_members' WHERE id = %s", first)
    assert _stale(rig, derived)
    assert _build(rig, derived).json()["id"] == first
    assert _facts_of(first)["one_year_members"] == [
        {name: value for name, value in entry.items() if name != "end_is_latest"}
    ]
    assert _altered(_facts_of(first)) == _altered(created.json())
    assert not _stale(rig, derived)
    # A stored sum that cannot be computed again leaves the members not known.
    [summed] = of_stored["inputs"].values()
    _sql(_EARLIER_RULES, summed)
    fixed = _derived(rig, {**over, "inputs": {"total": {"dataset": total, "version": summed}}})
    unknown = _build(rig, fixed)
    assert unknown.status_code == 201, unknown.text
    assert unknown.json()["one_year_members"] is None
    assert not stored_facts_errors(_facts_of(unknown.json()["id"]))

    held = rig.deps
    rig.deps = dataclasses.replace(held, coverage=_reported_to(2018, ghana, nigeria))
    [later_release] = rig.client.get(f"/v2/datasets/{derived}/versions/{first}").json()[
        "one_year_members"
    ]
    assert later_release == {**entry, "end_is_latest": False}
    rig.deps = held

    monkeypatch.setattr(
        stored_versions,
        "left_out_covers",
        lambda *_: lambda _roots: lambda _column, member: Covered(refs=frozenset({member, uganda})),
    )
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        first,
    )
    rebuilt = _build(rig, derived, rebuild=first)
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, first), rebuilt.text
    assert _leave_out_notes(rebuilt.json()) == [note]

    _sql(_EARLIER_RULES, first)
    newer = _build(rig, derived).json()
    later = newer["id"]
    assert later != first
    # Kenya and what it now covers have a figure in each of the two years.
    assert _leave_out_notes(newer) == []
    assert _values_of(rig, later) == [2.0]


def test_the_change_of_each_recipient_but_one_builds_and_rebuilds_with_the_same_rows(
    rig, monkeypatch
):
    ghana, kenya, nigeria = (f"country/{code}" for code in ("GHA", "KEN", "NGA"))
    _, base = _recipients(
        rig,
        {ghana: 3.0, kenya: 10.0, nigeria: 5.0},
        next_year={ghana: 6.0, kenya: 50.0, nigeria: 4.0},
        types=dict.fromkeys((ghana, kenya, nigeria), ("Country",)),
    )
    left_out = [{"column": "recipient", "values": [kenya]}]
    each = {**_SUM, "as": "each", "by": ["recipient", "period"], "leave_out": left_out}
    change = {"as": "change", "op": "growth", "input": "each", "operation": "difference"}
    change["period"] = {"from": 2016, "to": 2017}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [each, change]})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    version = created.json()["id"]
    assert _values_of(rig, version) == [-1.0, 3.0]
    stored = rig.client.get(f"/v2/datasets/{derived}").json()
    assert stored["definition"]["steps"][0]["leave_out"] == left_out
    read = rig.client.get(f"/v2/datasets/{derived}/versions/{version}").json()
    assert _leave_out_notes(created.json()) == _leave_out_notes(read) == []
    [recorded] = _facts_of(version)["build"]["left_out"]
    assert (recorded["member"], recorded["listed"]) == (kenya, True)
    assert not stored_facts_errors(_facts_of(version))
    assert not _stale(rig, derived)

    monkeypatch.setattr(
        stored_versions,
        "left_out_covers",
        lambda *_: lambda _roots: lambda _column, member: Covered(refs=frozenset({member, ghana})),
    )
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        version,
    )
    rebuilt = _build(rig, derived, rebuild=version)
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, version), rebuilt.text
    assert _values_of(rig, version) == [-1.0, 3.0]


def test_a_sum_without_a_recipient_that_has_no_figure_says_so_and_is_rebuilt_as_it_was(rig):
    ghana, kenya, uganda = (f"country/{code}" for code in ("GHA", "KEN", "UGA"))
    _, base = _recipients(
        rig,
        {ghana: 3.0, kenya: 10.0},
        named=(ghana, kenya, uganda),
        types=dict.fromkeys((ghana, kenya, uganda), ("Country",)),
    )

    def without(*recipients: str) -> str:
        step = {**_SUM, "leave_out": [{"column": "recipient", "values": [*recipients]}]}
        return _derived(rig, {"inputs": {"aid": base}, "steps": [step]})

    derived = without(kenya, uganda)
    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    version = created.json()["id"]
    assert _values_of(rig, version) == [3.0]
    [note] = _leave_out_notes(created.json())
    assert [each["id"] for each in note["params"]["members_without_figures"]] == [uganda]
    # The graph here gives the two countries no name, and the code index does.
    assert "Kenya and Uganda" in note["detail"], note["detail"]
    assert "periods_without_figures" not in note["params"]
    read = rig.client.get(f"/v2/datasets/{derived}/versions/{version}").json()
    assert _leave_out_notes(read) == [note]
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        version,
    )
    rebuilt = _build(rig, derived, rebuild=version)
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, version), rebuilt.text
    assert _leave_out_notes(rebuilt.json()) == [note]

    refused = _build(rig, without(uganda))
    assert refused.status_code == 422, refused.text
    assert (refused.json()["code"], refused.json()["cause"]) == (
        "derive_step_invalid",
        "left_out_member_absent",
    )
    assert uganda in refused.json()["detail"]


def test_a_stored_total_divides_by_another_over_the_years_it_counts_as_zero(rig, monkeypatch):
    """Germany gives Kenya an amount in 2016 and Uganda one in 2017. A total made under earlier
    rules, over the years with a row alone, is built again before a calculation reads it."""
    kenya, uganda = "country/KEN", "country/UGA"
    _, base = _recipients(rig, {kenya: 10.0, uganda: 30.0}, years={uganda: 2017})
    monkeypatch.setattr(absent_years, "reported_with", lambda *_: (_STAT_VAR,))
    whole = {**_SUM, "by": [], "period": "all"}
    years = {"as": "years", "op": "filter", "input": "aid"}
    years |= {"where": {"column": "period", "in": ["2016", "2017"]}}
    kept = {"as": "kept", "op": "filter", "input": "years"}
    kept |= {"where": {"column": "recipient", "in": [kenya]}}
    steps = [years, kept, {**whole, "input": "kept"}]
    one = _derived(rig, {"inputs": {"aid": base}, "steps": steps})
    every = _derived(rig, {"inputs": {"aid": base}, "steps": [whole]})
    with monkeypatch.context() as earlier:
        earlier.setattr(stored_versions, "counted_years", lambda *_, **__: None)
        first = _build(rig, one).json()["id"]
    _sql(_EARLIER_RULES, first)
    share = {"as": "part", "op": "share", "input": "one", "of": "every"}
    of_all = _derived(rig, {"inputs": {"one": one, "every": every}, "steps": [share]})

    built = _build(rig, of_all)

    assert built.status_code == 201, built.text
    assert _figures_of(rig, built.json()["id"]) == [("2016/2017", 25.0)]
    zeros = [w for w in built.json()["warnings"] if w["code"] == "date_coverage_partial"]
    assert [each["inputs"] for each in zeros] == [["every"], ["one"]]
    said = " ".join(each["detail"] for each in zeros)
    # Each side is a total of its own.
    assert said.count("counts a year with no recorded aid as zero") == 2
    second = _latest(rig, one)
    assert second != first
    assert _figures_of(rig, second) == [("2016/2017", 10.0)]
    assert not _stale(rig, one)


@pytest.mark.parametrize(
    ("kind", "rules"), [("base", BUILD_RULES), ("calculation", CALCULATION_RULES)]
)
def test_a_version_of_earlier_rules_is_due_one_build_that_states_todays(rig, kind, rules):
    """The rules change none of its rows, so the build gives the same version."""
    _, base = _recipients(rig, {"country/KEN": 10.0})
    dataset = base if kind == "base" else _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM]})
    version = _build(rig, dataset).json()["id"]
    assert not _stale(rig, dataset)
    _sql(_EARLIER_RULES, version)
    assert _stale(rig, dataset)
    builds = _builds_of(dataset)

    built = [_build(rig, dataset) for _ in range(2)]

    assert [each.json()["id"] for each in built] == [version, version]
    assert _builds_of(dataset) == builds + 1
    assert _facts_of(version)["build"]["rules"] == rules
    assert not _stale(rig, dataset)


def _builds_of(dataset_id: str) -> int:
    [(count,)] = _sql(
        "SELECT count(*) FROM datasets.operation WHERE kind = 'build' AND dataset = %s", dataset_id
    )
    return count


def test_a_refused_next_version_is_answered_without_a_build_until_what_it_reads_changes(
    rig, monkeypatch
):
    faulty, stored = _refused_head(rig, monkeypatch)
    emitted: list[tuple[str, dict]] = []
    monkeypatch.setattr(upkeep, "emit", lambda event, **fields: emitted.append((event, fields)))

    refused = _build(rig, faulty)

    assert (refused.status_code, refused.json()["cause"]) == (422, "stock_added_over_years")
    assert _latest(rig, faulty) == stored
    refusal = _refusal_of(faulty)
    assert refusal is not None and set(refusal["inputs"]) == {"aid"}
    # The stored version says why too.
    [(check,)] = _sql(
        "SELECT id FROM datasets.operation WHERE dataset = %s AND state = 'pending' "
        "AND kind = 'build'",
        faulty,
    )
    assert _deliver(rig, check).status == "succeeded"
    assert any("cause" in each.get("params", {}) for each in _facts_of(stored)["warnings"])

    builds = _builds_of(faulty)
    again = _build(rig, faulty)
    due = upkeep.stale_live_datasets(rig.store, lambda _tx: [faulty], serving=None)

    first, second = ({**each.json(), "trace_id": None} for each in (refused, again))
    assert (again.status_code, second) == (422, first)
    assert (_builds_of(faulty), due, _stale(rig, faulty)) == (builds, [], True)
    assert [fields["datasets"] for _event, fields in emitted] == [[faulty]]

    # A later release, or other rules, could judge it otherwise and build it again.
    for member, value in (
        ("activation", 1),
        ("rules", 0),
        ("build_rules", 0),
        ("declared", "other"),
        ("input_cautions", {refusal["inputs"]["aid"]: "other"}),
    ):
        for document, builds_due in ((refusal, []), ({**refusal, member: value}, ["latest"])):
            _sql(
                "UPDATE datasets.v2_dataset SET head_refused = %s::jsonb WHERE dataset_id = %s",
                json.dumps(document),
                faulty,
            )
            due = upkeep.stale_live_datasets(rig.store, lambda _tx: [faulty], serving=None)
            assert [mode for _dataset, mode in due] == builds_due, member
    assert len(emitted) == 6
    assert _build(rig, faulty).status_code == 422
    assert _builds_of(faulty) == builds + 1


def _fault_corrected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(derived_build, "certain_faults", lambda _evaluation: [])


def _old_image_marks(tx, dataset_id: str) -> None:
    """The mark of an image that does not know the refusal and keeps the time of an earlier mark."""
    tx.execute(
        "UPDATE datasets.v2_dataset SET stale_at = COALESCE(stale_at, now()), head_kept_at = NULL "
        "WHERE dataset_id = %s",
        (dataset_id,),
    )


_MARKS: dict[str, Callable[..., object]] = {
    "one": v2_versions.mark_stale,
    "by-version": lambda tx, dataset_id: v2_versions.mark_stale_where_latest(
        tx, [v2_versions.get_dataset(tx, dataset_id).latest_version]
    ),
    "command": lambda tx, dataset_id: v2_versions.mark_heads_stale(
        tx, [dataset_id], before=v2_versions.database_now(tx)
    ),
    "old-image": _old_image_marks,
}


@pytest.mark.parametrize("mark", _MARKS.values(), ids=_MARKS)
def test_a_mark_lifts_the_refusal_and_the_next_build_computes(rig, monkeypatch, mark):
    faulty, _ = _refused_head(rig, monkeypatch)
    assert _build(rig, faulty).status_code == 422
    if mark is _old_image_marks:
        _sql("UPDATE datasets.v2_dataset SET stale_at = NULL WHERE dataset_id = %s", faulty)
    _fault_corrected(monkeypatch)
    assert _build(rig, faulty).status_code == (200 if mark is _old_image_marks else 422)

    with rig.store.transaction() as tx:
        mark(tx, faulty)
    built = _build(rig, faulty)

    assert built.status_code < 300, built.text
    assert _refusal_of(faulty) is None
    assert not _stale(rig, faulty)


@pytest.mark.parametrize("mark", _MARKS.values(), ids=_MARKS)
def test_a_mark_that_commits_while_the_refused_build_runs_lifts_the_refusal(rig, monkeypatch, mark):
    faulty, _ = _refused_head(rig, monkeypatch)
    old_image = mark is _old_image_marks
    if old_image:
        # Stale with no mark, whose time that image would keep.
        _sql(
            "UPDATE datasets.v2_dataset SET stale_at = NULL, head_activation = NULL, "
            "head_activation_read_at = NULL "
            "WHERE dataset_id = %s",
            faulty,
        )
    build = v2_jobs.build_derived
    with contextlib.ExitStack() as opened:

        def marked_meanwhile(**kwargs):
            mark(opened.enter_context(rig.store.transaction()) if old_image else tx, faulty)
            opened.close()
            return build(**kwargs)

        if not old_image:
            # The transaction of the mark is older than the build.
            tx = opened.enter_context(rig.store.transaction())
            v2_versions.database_now(tx)
        with monkeypatch.context() as during:
            during.setattr(v2_jobs, "build_derived", marked_meanwhile)
            assert _build(rig, faulty).status_code == 422
    _fault_corrected(monkeypatch)
    built = _build(rig, faulty)

    assert built.status_code < 300, built.text
    assert not _stale(rig, faulty)


@pytest.mark.parametrize("first", ["refusal", "mark"])
def test_a_mark_and_a_refusal_that_wait_for_each_other_leave_no_refusal_older_than_the_mark(
    rig, monkeypatch, first
):
    faulty, _ = _refused_head(rig, monkeypatch)
    job = _queued(rig, faulty, "ops")
    build, seen = v2_jobs.build_derived, []

    def reading(**kwargs):
        seen.append(_stale_at(faulty))
        return build(**kwargs)

    monkeypatch.setattr(v2_jobs, "build_derived", reading)

    def mark():
        with rig.store.transaction() as tx:
            v2_versions.mark_stale(tx, faulty)

    def refuse():
        _deliver(rig, job.id)

    if first == "refusal":
        _in_order(monkeypatch, refuse, mark, at=(v2_versions, "refuse_head"))
        assert _refusal_of(faulty) is None
        assert _stale_at(faulty) > seen[0]
    else:
        # The build waits for the mark before it reads, so its refusal knows what the mark brought.
        _in_order(monkeypatch, mark, refuse, at=(v2_versions, "mark_stale"))
        assert seen == [_stale_at(faulty)]
        assert _build(rig, faulty).status_code == 422
        assert len(seen) == 1
    assert rig.runtime.job_store.get(job.id).status == "failed"


def test_a_refusal_for_an_input_is_as_old_as_the_build_of_that_input(rig, monkeypatch):
    faulty, _ = _refused_head(rig, monkeypatch, fixed=True)
    began = _clock()
    with rig.store.transaction() as tx:
        v2_versions.mark_stale(tx, faulty)

    def refused(*_args, **_kwargs):
        raise v2_jobs.InputBuildFailed(_FAULT, input_name="aid", read_at=began)

    with monkeypatch.context() as earlier:
        earlier.setattr(v2_jobs, "input_versions", refused)
        assert _build(rig, faulty).status_code == 422
    _fault_corrected(monkeypatch)

    assert _build(rig, faulty).status_code < 300


def test_an_attempt_that_lost_its_job_records_no_refusal(rig, monkeypatch):
    faulty, _ = _refused_head(rig, monkeypatch)
    job = _queued(rig, faulty, "ops")

    def claimed_again(**_kwargs):
        _sql(
            "UPDATE datasets.operation SET attempt_count = attempt_count + 1 WHERE id = %s", job.id
        )
        raise v2_jobs.SharedAmountsRefused(_FAULT)

    monkeypatch.setattr(v2_jobs, "build_derived", claimed_again)

    assert _deliver(rig, job.id).state == "running"
    assert _refusal_of(faulty) is None
    assert _pending(faulty) == []


def test_a_refused_dataset_that_no_one_draws_gets_the_check_that_is_due(rig, monkeypatch):
    faulty, stored = _refused_head(rig, monkeypatch)
    assert _build(rig, faulty).status_code == 422
    [check] = _pending(faulty)

    def down(**_kwargs):
        raise GraphReadError("the graph answered 503")

    with monkeypatch.context() as passing:
        passing.setattr(v2_jobs, "build_derived", down)
        assert _deliver(rig, check).status == "failed"
    assert _build(rig, faulty).status_code == 422
    assert _pending(faulty) == []
    _age(faulty, "20 minutes")

    asked = [_build(rig, faulty).status_code for _ in range(2)]

    assert asked == [422, 422]
    [again] = _pending(faulty)
    assert _deliver(rig, again).status == "succeeded"
    assert any("cause" in each.get("params", {}) for each in _facts_of(stored)["warnings"])


def test_a_refused_calculation_whose_input_is_due_builds_the_input_and_computes_nothing(
    rig, monkeypatch
):
    faulty, _ = _refused_head(rig, monkeypatch)
    assert _build(rig, faulty).status_code == 422
    refusal = _refusal_of(faulty)
    [base] = _sql(
        "SELECT dataset_id FROM datasets.v2_version WHERE id = %s", refusal["inputs"]["aid"]
    )[0]
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", base)
    builds = _builds_of(base)

    def computed(**_kwargs):
        raise AssertionError("the calculation was computed again")

    monkeypatch.setattr(v2_jobs, "build_derived", computed)
    refused = _build(rig, faulty)

    assert (refused.status_code, refused.json()["cause"]) == (422, "stock_added_over_years")
    assert _builds_of(base) == builds + 1


def test_a_calculation_over_a_refused_one_keeps_its_version_for_the_same_cause(rig, monkeypatch):
    base = _of_series(rig, monkeypatch, _DEBT)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    faulty = _stored_before_the_rule(
        rig, monkeypatch, {"inputs": {"aid": base}, "steps": [every_year]}
    )
    with monkeypatch.context() as before:
        before.setattr(derived_build, "certain_fault", lambda *_, **__: None)
        over = _derived(rig, {"inputs": {"totals": faulty}, "steps": [_rank("totals")]})
        assert _build(rig, over).status_code == 201
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", faulty)

    assert _build(rig, over).status_code == 422
    builds = _builds_of(over)
    again = _build(rig, over)

    assert (again.status_code, again.json()["cause"]) == (422, "stock_added_over_years")
    assert again.json()["pointer"].endswith("/inputs/totals")
    assert _refusal_of(over)["inputs"] == {"totals": None}
    assert _builds_of(over) == builds

    # A mark on the calculation alone, later than the refusal of its input, takes one job.
    input_builds = _builds_of(faulty)
    with rig.store.transaction() as tx:
        v2_versions.mark_stale(tx, over)
    assert [_build(rig, over).status_code for _ in range(2)] == [422, 422]
    assert (_builds_of(over), _builds_of(faulty)) == (builds + 1, input_builds)


@pytest.mark.parametrize(
    ("at", "failure"),
    [
        ("build_derived", GraphReadError("the graph answered 503")),
        (
            "input_versions",
            v2_jobs.InputBuildFailed(
                {"code": "upstream_unavailable", "status": 503, "detail": "Down."},
                input_name="aid",
            ),
        ),
    ],
    ids=["its-own", "of-an-input"],
)
def test_a_build_that_fails_for_a_passing_cause_holds_nothing(rig, monkeypatch, at, failure):
    faulty, _ = _refused_head(rig, monkeypatch)

    def down(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(v2_jobs, at, down)

    assert _build(rig, faulty).status_code >= 500
    assert _refusal_of(faulty) is None


def _pending(dataset_id: str) -> list[str]:
    found = _sql(
        "SELECT id FROM datasets.operation "
        "WHERE dataset = %s AND kind = 'build' AND state = 'pending'",
        dataset_id,
    )
    return [job_id for (job_id,) in found]


def _run_out_of_memory(rig, job_id: str) -> None:
    """End the queued job as a worker's second attempt that ran out of memory does."""
    job = rig.runtime.job_store.get(job_id)
    claimed = rig.runtime.job_store.claim(job_id, submission_count=job.submission_count)
    _sql(
        "UPDATE datasets.operation SET oom_attempts = 1, memory_fraction = 0.99, "
        "claimed_at = now() - interval '1 day' WHERE id = %s",
        job_id,
    )
    settled = rig.runtime.job_store.settle_lapsed(
        job_id, attempt=claimed.attempt_count, new_submission=False
    )
    assert settled.status == "failed"


_PASSING, _LASTING = "passing", "lasting"
_FAULT = {
    "status": 422,
    "code": "derive_step_invalid",
    "cause": "stock_added_over_years",
    "action": "fix",
    "detail": "Adds the years of a stock.",
}


@pytest.mark.parametrize("fixed", [False, True], ids=["followed", "fixed"])
@pytest.mark.parametrize(
    ("end", "kind"),
    [
        (None, None),
        ("other-figures", _LASTING),
        ("input-gone", _LASTING),
        ("out-of-memory", _LASTING),
        ("swept", _PASSING),
        (v2_jobs.DefinitionNotBuildable("No such column."), _LASTING),
        (v2_jobs.SharedAmountsRefused(_FAULT), _LASTING),
        (v2_jobs.InputBuildFailed(v2_jobs.VERSION_GONE, input_name="sum"), _LASTING),
        (v2_jobs.InputBuildFailed(v2_jobs.INTERNAL_ERROR, input_name="sum"), _PASSING),
        (GraphReadError("the graph answered 503"), _PASSING),
        (RuntimeError("no one expects this"), _PASSING),
    ],
    ids=[
        "given-again",
        "other-figures",
        "input-gone",
        "out-of-memory",
        "swept-past-the-deadline",
        "not-buildable",
        "surely-counted-twice",
        "input-of-no-row",
        "input-failed",
        "graph-down",
        "unknown-error",
    ],
)
def test_a_check_of_a_stored_version_ends_in_a_record_and_leaves_the_version_served(
    rig, monkeypatch, end, kind, fixed
):
    base = _of_series(rig, monkeypatch, _FLOW)
    _define_flow(rig)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    summed = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    assert _build(rig, summed).status_code == 201
    target = {"dataset": summed, "version": _latest(rig, summed)} if fixed else summed
    over = _derived(rig, {"inputs": {"sum": target}, "steps": [_rank("sum")]})
    stored = _build(rig, over).json()["id"]
    _sql("UPDATE datasets.v2_version SET facts = facts #- '{build,check}' WHERE id = %s", stored)
    before = _facts_of(stored)
    assert _build(rig, over).json()["id"] == stored
    [check] = _pending(over)

    with monkeypatch.context() as ending:
        if isinstance(end, Exception):

            def fail(*_args, **_kwargs):
                raise end

            of_input = isinstance(end, v2_jobs.InputBuildFailed)
            ending.setattr(v2_jobs, "_recorded_versions" if of_input else "build_derived", fail)
        if end in ("other-figures", "input-gone"):
            _with_other_figures(ending, 9.0)
        if end == "input-gone":
            _sql(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
                "built_at = now() - interval '31 days' WHERE dataset_id = %s",
                summed,
            )
        if end == "out-of-memory":
            _run_out_of_memory(rig, check)
        elif end == "swept":
            _sql(
                "UPDATE datasets.operation SET dispatched_at = now() - interval '2 days', "
                "submitted_at = now() - interval '2 days' WHERE id = %s",
                check,
            )
            swept = fail_abandoned_operations(
                store=rig.store, deadline=timedelta(days=1), kinds=JOB_KINDS
            )
            assert swept == 1
        else:
            _deliver(rig, check)

    # The two records, and no other change of the version or its dataset.
    after = _facts_of(stored)
    assert after["build"].pop("cautions_tried", {}).get("tries", 0) == (kind is not None)
    record, cautions = after["build"].pop("check"), after.pop("warnings", [])
    findings = after["build"].pop("findings", [])
    expected = {"rules": SHARED_AMOUNTS_RULES}
    if kind == _PASSING:
        assert record.pop("tried_at")
        expected = {"rules": 0, "tries": 1, "tried_under": SHARED_AMOUNTS_RULES}
    assert record == expected
    stated, _ = before.pop("warnings", []), before["build"].pop("findings", None)
    assert [each["kind"] for each in findings] == ["amounts_not_checked"] * (kind == _LASTING)
    added = [each for each in cautions if each not in stated]
    assert [each["code"] for each in added] == ["amounts_overlap"] * (kind == _LASTING)
    if kind is not None:
        assert after == before
    shown = rig.client.get(f"/v2/datasets/{over}/versions/{stored}")
    assert shown.status_code == 200, shown.text
    assert not schema_errors("VersionFacts", shown.json())
    assert not _stale(rig, over)

    _age(over, "25 hours")
    later = _build(rig, over)
    assert (later.status_code, later.json()["id"]) == (200, stored)
    assert len(_pending(over)) == (kind == _PASSING)


def test_the_daily_refresh_checks_an_earlier_version_that_a_card_is_fixed_to(rig, monkeypatch):
    """It adds the years of a debt, and was stored with no word of it. The dataset has a later
    version, and the card shows the caution of the one it is fixed to."""
    faulty, stored = _refused_head(rig, monkeypatch)
    later = "cv_" + "f" * 32
    check = {"rules": SHARED_AMOUNTS_RULES}
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs, manifest) SELECT %s, dataset_id, built_at, read_at, "
        "release, release_read_at, jsonb_set(facts, '{build,check}', %s::jsonb), files, inputs, "
        "manifest FROM datasets.v2_version WHERE id = %s",
        later,
        json.dumps(check),
        stored,
    )
    _sql(
        "UPDATE datasets.v2_dataset SET latest_version = %s, stale_at = NULL WHERE dataset_id = %s",
        later,
        faulty,
    )
    tasks = FakeTaskClient()

    def refresh() -> tuple[int, int]:
        return upkeep.run_refresh_live_components(
            store=rig.store, task_client=tasks, job_store=rig.runtime.job_store
        )

    def row() -> tuple:
        [found] = _sql(
            "SELECT files, built_at, expires_at, inputs, facts ->> 'rows_sha256' "
            "FROM datasets.v2_version WHERE id = %s",
            stored,
        )
        return tuple(found)

    assert refresh() == (0, 0)
    hold = "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) VALUES (%s, %s, %s)"
    for version in (stored, later):
        _sql(hold, version, "component", "comp_" + "0" * 26)
    before = row()
    block = (
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'test')"
    )
    _sql(block, faulty, "cv_" + "e" * 32)
    assert refresh() == (0, 0)
    _sql("DELETE FROM datasets.dataset_block WHERE dataset_id = %s", faulty)

    assert refresh() == (1, 0)

    [(job_id, _)] = [each[:2] for each in tasks.enqueued]
    job = rig.runtime.job_store.get(job_id)
    assert (job.mode, job.priority) == (f"rebuild:{stored}", "background")
    assert _deliver(rig, job_id).status == "succeeded"
    assert (row(), _latest(rig, faulty)) == (before, later)
    component = SimpleNamespace(
        id="comp_" + "0" * 26,
        revision=1,
        kind="note",
        current=True,
        owner_kind="user",
        drawn_version=stored,
        drawn_on=stored,
        frame_spec_id=None,
        frame_content_version=None,
        editing_state={},
    )
    component.editing_state["source"] = {"dataset": faulty, "version": stored}
    card = {**component.editing_state, "drawn_on": {"version": stored}}
    with rig.runtime.request_scope():
        [drawn], reads, _ = read_drawings([Card(component)], runtime=rig.runtime, describe=False)
        attach_drawing(
            card,
            Card(component),
            drawn,
            runtime=rig.runtime,
            legacy_frames=lambda: None,
            reads=reads,
        )
    assert [each["params"]["cause"] for each in card["warnings"] if "params" in each] == [
        "stock_added_over_years"
    ]
    assert refresh() == (0, 0)


def test_a_pass_queues_the_oldest_checks_up_to_its_limit_and_a_full_backlog_fails_nothing(
    rig, monkeypatch
):
    summed = _derived(rig, {"inputs": {"aid": _base(rig)}, "steps": [_SUM]})
    due = [_due_check(rig), (summed, _build(rig, summed).json()["id"])]
    for days, (_, version) in zip((1, 2), due, strict=True):
        _sql(
            "UPDATE datasets.v2_version SET cited_at = now(), expires_at = NULL, "
            "facts = facts #- '{build,check}', "
            "built_at = now() - make_interval(days => %s) WHERE id = %s",
            days,
            version,
        )
    newer, older = ((dataset, f"rebuild:{version}") for dataset, version in due)
    assert upkeep.pinned_checks_due(rig.store) == [older, newer]
    monkeypatch.setattr(upkeep, "PINNED_CHECKS_BATCH", 1)
    assert upkeep.pinned_checks_due(rig.store) == [older]

    full = LiveJobStore(store=rig.store, backlog_max=0, deadline_seconds=60)
    tasks = FakeTaskClient()
    assert upkeep.enqueue_pinned_checks(rig.store, jobs=full, task_client=tasks) == (0, 0)


def test_recover_queues_a_check_in_the_place_that_live_builds_leave_for_it(rig, monkeypatch):
    """The share has two places. Live builds find one of them, and a check the other."""
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    checked, version = _due_check(rig)
    _sql(
        "UPDATE datasets.v2_version SET cited_at = now(), expires_at = NULL WHERE id = %s", version
    )
    jobs = LiveJobStore(store=rig.store, backlog_max=2 * UPKEEP_SHARE, deadline_seconds=60)
    monkeypatch.setattr(upkeep, "LiveJobStore", lambda *, store: jobs)
    tasks = FakeTaskClient()
    live = [(f"spec_{number:032x}", "latest") for number in range(3)]

    assert upkeep.enqueue_live_refresh(live, jobs=jobs, task_client=tasks) == (1, 0)
    assert jobs.upkeep_waits()
    assert upkeep.queue_pinned_checks(rig.store, task_client=tasks) == (1, 0)
    assert len(_pending(checked)) == 1
    assert jobs.upkeep_waits(check=True)


def _due_check(rig) -> tuple[str, str]:
    """A calculation stored under earlier rules, and its version."""
    over = _derived(rig, {"inputs": {"aid": _base(rig)}, "steps": [_rank("aid")]})
    stored = _build(rig, over).json()["id"]
    _sql("UPDATE datasets.v2_version SET facts = facts #- '{build,check}' WHERE id = %s", stored)
    return over, stored


def _in_order(
    monkeypatch: pytest.MonkeyPatch,
    first: Callable[[], object],
    second: Callable[[], object],
    *,
    at: tuple[object, str],
) -> None:
    """Run `first` until it has called the function `at`, inside its transaction, then `second` until
    a session waits for a lock, and then both to their ends."""
    module, name = at
    function = getattr(module, name)
    holds, go_on = threading.Event(), threading.Event()
    failed: list[BaseException] = []

    def paused(*args, **kwargs):
        done = function(*args, **kwargs)
        if threading.current_thread() is threads[0]:
            holds.set()
            assert go_on.wait(30)
        return done

    def running(work: Callable[[], object]) -> Callable[[], None]:
        def run() -> None:
            try:
                work()
            except BaseException as error:
                failed.append(error)

        # A thread has no release of its own.
        return functools.partial(contextvars.copy_context().run, run)

    threads = [threading.Thread(target=running(work), daemon=True) for work in (first, second)]
    monkeypatch.setattr(module, name, paused)
    threads[0].start()
    try:
        assert holds.wait(30), failed
        threads[1].start()
        deadline = time.monotonic() + 20
        while not _sql(
            "SELECT 1 FROM pg_stat_activity "
            "WHERE wait_event_type = 'Lock' AND datname = current_database()"
        ):
            assert threads[1].is_alive(), failed
            assert time.monotonic() < deadline, "the second never waited for the first"
            time.sleep(0.01)
    finally:
        go_on.set()
    for thread in threads:
        thread.join(30)
        assert not thread.is_alive()
    assert not failed, failed


@pytest.mark.parametrize("first", ["takedown", "check"])
@pytest.mark.parametrize(
    "failure",
    [
        None,
        v2_jobs.DefinitionNotBuildable("No such column."),
        GraphReadError("the graph answered 503"),
    ],
    ids=["given-again", "lasting", "passing"],
)
def test_a_takedown_while_a_check_runs_leaves_the_version_withdrawn(
    rig, monkeypatch, failure, first
):
    over, stored = _due_check(rig)
    before = _facts_of(stored)
    job = _queued(rig, over, "ops", mode=f"rebuild:{stored}")
    if failure is not None:

        def fail(**_kwargs):
            raise failure

        monkeypatch.setattr(v2_jobs, "build_derived", fail)

    def check():
        _deliver(rig, job.id)

    def takedown():
        _take_down(rig, stored)

    if first == "takedown":
        _in_order(monkeypatch, takedown, check, at=(v2_versions, "drop_figures"))
    else:
        _in_order(monkeypatch, check, takedown, at=(v2_versions, "restate"))

    ended = rig.runtime.job_store.get(job.id)
    given = failure is None and first == "check"
    assert ended.status == ("succeeded" if given else "failed")
    if first == "takedown":
        after = _facts_of(stored)
        assert "check" not in after["build"]
        assert after.get("warnings") == before.get("warnings")
    shown = rig.client.get(f"/v2/datasets/{over}/versions/{stored}")
    assert (shown.status_code, shown.json()["code"]) == (410, "version_withdrawn")
    assert "warnings" not in shown.json()
    asked = _build(rig, over)
    assert (asked.status_code, asked.json()["code"]) == (410, "version_withdrawn")
    assert _pending(over) == []


def test_a_takedown_and_the_sweep_of_an_abandoned_check_and_file_both_end(rig, monkeypatch):
    over, stored = _due_check(rig)
    check = _queued(rig, over, "ops", mode=f"rebuild:{stored}")
    with rig.store.transaction() as tx:
        file = insert_file_job(tx, dataset=over, version_id=stored, kind="bundle")
    _sql(
        "UPDATE datasets.operation SET dispatched_at = now() - interval '2 days', "
        "submitted_at = now() - interval '2 days' WHERE id = ANY(%s)",
        [check.id, file.id],
    )

    # The takedown holds the version when the sweep comes to it, and then ends the file job.
    _in_order(
        monkeypatch,
        lambda: _take_down(rig, stored),
        lambda: fail_abandoned_operations(
            store=rig.store, deadline=timedelta(days=1), kinds=JOB_KINDS
        ),
        at=(v2_versions, "lock_versions"),
    )

    ended = [rig.runtime.job_store.get(each.id).status for each in (check, file)]
    assert ended == ["failed", "failed"]
    shown = rig.client.get(f"/v2/datasets/{over}/versions/{stored}")
    assert (shown.status_code, shown.json()["code"]) == (410, "version_withdrawn")


def test_the_sweep_passes_over_a_file_job_that_a_takedown_holds(rig, monkeypatch):
    over, stored = _due_check(rig)
    [(base, under)] = _sql(
        "SELECT dataset_id, id FROM datasets.v2_version WHERE id = "
        "(SELECT inputs ->> 'aid' FROM datasets.v2_version WHERE id = %s)",
        stored,
    )
    _sql("DELETE FROM datasets.operation WHERE state = 'pending'")
    with rig.store.transaction() as tx:
        files = [
            insert_file_job(tx, dataset=dataset, version_id=version, kind="bundle").id
            for dataset, version in ((over, stored), (base, under))
        ]
    _sql(
        "UPDATE datasets.operation SET dispatched_at = now() - interval '2 days', "
        "submitted_at = now() - interval '2 days' WHERE id = ANY(%s)",
        files,
    )
    end, held, swept = takedown.fail_live_file_jobs, [], []

    def sweep_once():
        swept.append(
            fail_abandoned_operations(store=rig.store, deadline=timedelta(days=1), kinds=JOB_KINDS)
        )

    def swept_meanwhile(tx, **kwargs):
        ended = end(tx, **kwargs)
        held.extend(ended)
        if ended and not swept:
            # A thread has one transaction at a time.
            sweep = threading.Thread(target=sweep_once, daemon=True)
            sweep.start()
            sweep.join(5)
            assert not sweep.is_alive(), "the sweep waits for the takedown"
        return ended

    monkeypatch.setattr(takedown, "fail_live_file_jobs", swept_meanwhile)
    _take_down(rig, under)

    # The sweep ended the one that the takedown had not come to.
    assert (swept, len(held)) == ([1], 1)
    codes = dict(_sql("SELECT id, refusal_code FROM datasets.operation WHERE id = ANY(%s)", files))
    [other] = set(files) - set(held)
    assert (codes[held[0]], codes[other]) == ("version_withdrawn", "internal_error")


_NO_COLUMN = v2_jobs.DefinitionNotBuildable("No such column.")
_DOWN = GraphReadError("the graph answered 503")


@pytest.mark.parametrize(
    ("failures", "record"),
    [
        ((_DOWN, _DOWN), {"rules": 0, "tries": 1, "tried_under": SHARED_AMOUNTS_RULES}),
        ((_NO_COLUMN, _NO_COLUMN), {"rules": SHARED_AMOUNTS_RULES}),
        ((_DOWN, _NO_COLUMN), {"rules": SHARED_AMOUNTS_RULES}),
        ((_NO_COLUMN, _DOWN), {"rules": SHARED_AMOUNTS_RULES}),
    ],
    ids=["both-passing", "both-lasting", "passing-first", "lasting-first"],
)
def test_two_workers_that_end_the_check_of_one_version_at_once_leave_one_record(
    rig, monkeypatch, failures, record
):
    """Two images run at once during a deployment, and each has builds of its own."""
    over, stored = _due_check(rig)
    jobs = [
        _queued(rig, over, "ops", mode=f"rebuild:{stored}", rule=rule).id
        for rule in ("before", "after")
    ]
    raised = dict(zip(jobs, failures, strict=True))

    def fail(*, job, **_kwargs):
        raise raised[job.id]

    monkeypatch.setattr(v2_jobs, "build_derived", fail)

    _in_order(
        monkeypatch,
        lambda: _deliver(rig, jobs[0]),
        lambda: _deliver(rig, jobs[1]),
        at=(v2_versions, "restate"),
    )

    assert [rig.runtime.job_store.get(each).status for each in jobs] == ["failed", "failed"]
    facts = _facts_of(stored)
    assert {k: v for k, v in facts["build"]["check"].items() if k != "tried_at"} == record
    cautions = [each for each in facts.get("warnings", []) if each["code"] == "amounts_overlap"]
    assert len(cautions) == ("tries" not in record)


def test_a_guest_waits_for_the_check_of_a_large_input_and_is_not_charged_for_it(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    built = _build(rig, following).json()
    _stored_rows(built["inputs"]["aid"], 1_000_000)
    _sql(
        "UPDATE datasets.v2_version SET facts = facts #- '{build,check}' WHERE id = %s", built["id"]
    )
    fixed = _fixed_derive(rig, (following, built["id"]))

    accepted = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_JSON, "Prefer": "wait=4"}
    )

    assert accepted.status_code == 202, accepted.text
    waiting = rig.runtime.job_store.get(accepted.json()["id"])
    check = rig.runtime.job_store.get(waiting.waiting_on)
    assert (check.mode, check.status, check.caller) == (f"rebuild:{built['id']}", "queued", None)
    assert _deliver(rig, check.id).status == "succeeded"
    assert _deliver(rig, waiting.id).status == "succeeded"
    assert "check" in _facts_of(built["id"])["build"]


@pytest.mark.parametrize("passing", [False, True], ids=["lasting", "passing"])
@pytest.mark.parametrize("fixed", [False, True], ids=["followed", "fixed"])
def test_a_calculation_reads_an_input_whose_check_failed_as_it_stands(
    rig, monkeypatch, fixed, passing
):
    base = _of_series(rig, monkeypatch, _FLOW)
    _define_flow(rig)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    summed = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    assert _build(rig, summed).status_code == 201
    stored = _latest(rig, summed)
    _sql("UPDATE datasets.v2_version SET facts = facts #- '{build,check}' WHERE id = %s", stored)
    target = {"dataset": summed, "version": stored} if fixed else summed
    over = _derived(rig, {"inputs": {"sum": target}, "steps": [_rank("sum")]})
    build = v2_jobs.build_derived

    def failing(**kwargs):
        if kwargs["job"].dataset == summed:
            raise (
                GraphReadError("down")
                if passing
                else v2_jobs.DefinitionNotBuildable("No such column.")
            )
        return build(**kwargs)

    with monkeypatch.context() as ending:
        ending.setattr(v2_jobs, "build_derived", failing)
        answer = _build(rig, over)

    assert answer.status_code == 201, answer.text
    version = answer.json()["id"]
    facts = _facts_of(version)
    [caution] = [each for each in facts["warnings"] if each["code"] == "amounts_overlap"]
    assert caution["inputs"] == ["sum"] and "params" not in caution
    assert facts["build"]["check"].get("tries", 0) == passing
    assert _latest(rig, summed) == stored

    if passing:
        # The next checks of both settle it.
        for each in (summed, over):
            _age(each, "20 minutes")
        _build_due(rig, over, served=version)
        settled = _facts_of(version)
        assert "tries" not in settled["build"]["check"]
        assert not [each for each in settled.get("warnings", []) if "inputs" in each]


def test_a_fixed_input_that_expired_and_gives_other_figures_ends_a_new_calculation(
    rig, monkeypatch
):
    base = _of_series(rig, monkeypatch, _FLOW)
    _define_flow(rig)
    every_year = {**_SUM, "by": ["recipient"], "period": "all"}
    summed = _derived(rig, {"inputs": {"aid": base}, "steps": [every_year]})
    assert _build(rig, summed).status_code == 201
    stored = _latest(rig, summed)
    fixed = _fixed_derive(rig, (summed, stored))
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        stored,
    )
    _with_other_figures(monkeypatch)

    answer = _build(rig, fixed)

    assert (answer.status_code, answer.json()["code"]) == (410, "version_expired"), answer.text


def test_a_sum_of_the_years_of_a_ratio_is_refused_by_what_its_inputs_are_when_posted(rig):
    """The people of a place are held at one date, which the version of their dataset says."""
    _, aid = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    places = {code: {"typeOf": ("Country", "Place")} for code in ("country/GHA", "country/KEN")}
    counted = dict.fromkeys(places, 10)
    people = _population(rig, counted, places, stat_var="worldBank/SP_POP_TOTL")
    by = {"recipient": "place"}
    steps = [
        {"as": "each", "op": "share", "input": "aid", "of": "people", "by": by},
        {**_SUM, "input": "each", "by": ["recipient"], "period": "all"},
    ]

    def refused() -> dict:
        derive = {"inputs": {"aid": aid, "people": people}, "steps": steps}
        answer = rig.client.post("/v2/datasets", json={"derive": derive})
        assert answer.status_code == 422, answer.text
        assert not schema_errors("Problem", answer.json())
        return answer.json()

    before = refused()
    assert _build(rig, people).status_code == 201
    after = refused()

    assert before["cause"] == after["cause"] == "composed_unit_sum_unsupported"
    assert before["pointer"] == after["pointer"] == "/derive/steps/1/input"
    assert "Add up aid and people over the same years" in before["detail"]
    assert "held at one date" in after["detail"]


def test_a_step_call_the_engine_finds_invalid_is_a_server_fault(rig, monkeypatch, caplog):
    base, _ = _recipients(rig, {"country/GHA": 1000})
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM]})

    def invalid(*args, **kwargs):
        raise AnalysisRefused(Refusal(code=RefusalCode.OP_SPEC_INVALID, message="bad", fix={}))

    monkeypatch.setattr(derived_build, "compute_plan", invalid)

    failed = _build(rig, derived)

    assert failed.status_code == 500, failed.text
    assert failed.json()["code"] == "internal_error"
    assert any(record.levelname == "ERROR" and record.exc_info for record in caplog.records)


def _population(
    rig, values: dict[str, float], places: dict[str, dict], *, stat_var: str = "Count_Person"
) -> str:
    """Register the version 1 dataset of the population `stat_var` of each place of `values` in
    2016, served by `rig` over a graph with the arcs of `places`. Return its id. A read that names
    no place gets the countries of `values`, since no list of the places with data answers."""
    graph = FakeMintGraphReader(
        arcs={
            **{
                each: {"typeOf": ("StatisticalVariable",), "measuredProperty": ("count",)}
                for each in ("Count_Person", stat_var)
            },
            "OECD_DAC2A": {"lastDataRefreshDate": (REFRESH_DATE,)},
            "USD": {"typeOf": ("UnitOfMeasure",)},
            "GrantEquivalent": {"typeOf": ("MeasurementMethod",)},
            **places,
        },
        facets={(stat_var, place): [_FACET] for place in values},
        child_places={("Earth", "Country"): list(values)},
    )
    reader = cast("GraphReader", graph)
    index = build_coverage_index(
        [(stat_var, "facet1", ABSENT_ENTITY, place, [2016]) for place in values],
        role_names={stat_var: RoleNames(donor=None, recipient="observationAbout")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    body = _CSV_HEADER.replace(",recipient,", ",observationAbout,") + "".join(
        _csv_row(recipient=place, year="2016", value=str(value)).replace(_STAT_VAR, stat_var)
        for place, value in values.items()
    )
    sdmx = SdmxClient(
        base_url="https://datacommons.one.org/core/api",
        transport=httpx.MockTransport(
            lambda request: (
                httpx.Response(503)
                if "/availability/" in request.url.path
                else httpx.Response(
                    200,
                    text=body,
                    headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
                )
            )
        ),
    )
    rig.deps = dataclasses.replace(
        rig.deps,
        graph=reader,
        enrichment=EnrichmentLookup(reader),
        coverage=FakeCoverageService(index),
        sdmx=sdmx,
    )
    rig.runtime = dataclasses.replace(rig.runtime, definition_deps=lambda: rig.deps)
    rig.client = TestClient(
        build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=rig.runtime)
    )
    base = recompute_identity(
        identity_document(
            stat_var,
            entities={"observationAbout": list(values)},
            facets={
                "provenance": "OECD_DAC2A",
                "measurementMethod": "GrantEquivalent",
                "unit": "USD",
            },
        )
    )
    rig.deps.registry.register_definition(
        identity_definition=base.identity, schema_version=1, supplied_spec_id=base.spec_id
    )
    return base.spec_id


@pytest.mark.parametrize(
    "extra_types, expected_status, chained",
    [
        (("Country", "Place"), 201, False),
        (("City", "Place"), 422, False),
        ((), 422, False),
        (("Country", "Place"), 201, True),
        (("City", "Place"), 422, True),
    ],
    ids=["countries", "mixed", "unknown", "compared-countries", "compared-mixed"],
)
def test_population_rank_checks_graph_place_types(rig, extra_types, expected_status, chained):
    extra = "country/ZZZ"
    values = {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000, extra: 9000}
    places = {
        place: {"typeOf": extra_types if place == extra else ("Country", "Place")}
        for place in values
    }
    base_id = _population(rig, values, places)
    built = _build(rig, base_id)
    assert built.status_code == 201, built.text
    base_version_id = built.json()["id"]
    with rig.store.transaction() as tx:
        base_version = v2_versions.get_version(tx, base_version_id)
    assert base_version is not None
    reads = rig.runtime.build_services.reads
    frame = read_version_frame(base_version, reads=reads)
    assert "observationAbout_type" not in frame.columns
    assert {row["observationAbout"]: row["value"] for row in frame.table.to_pylist()} == values

    inputs = {"population": base_id}
    read = {"population": base_version_id}
    steps = []
    rank_input = "population"
    # The places from the largest down, then those of each less its women.
    ranked = {extra: 9000, "country/KEN": 3000, "country/NGA": 2000, "country/GHA": 1000}
    if chained:
        women = {"country/GHA": 100, "country/KEN": 2800, "country/NGA": 500, extra: 8900}
        inputs["peer"] = _population(rig, women, places, stat_var="Count_Person_Female")
        peer = _build(rig, inputs["peer"])
        assert peer.status_code == 201, peer.text
        read["peer"] = peer.json()["id"]
        ranked = {"country/NGA": 1500, "country/GHA": 900, "country/KEN": 200, extra: 100}
        rank_input = "combined"
        steps.append(
            {
                "as": rank_input,
                "op": "compare",
                "input": "population",
                "of": "peer",
                "operation": "difference",
            }
        )
    steps.append({**_rank(rank_input), "limit": 2})
    derived = _derived(rig, {"inputs": inputs, "steps": steps})

    created = _build(rig, derived)

    assert created.status_code == expected_status, created.text
    if expected_status == 422:
        assert created.json()["code"] == "requested_option_unavailable"
        assert _sql(
            "SELECT state FROM datasets.operation WHERE kind = 'build' AND dataset = %s", derived
        ) == [("failed",)]
        return
    version = created.json()
    assert version["resolved_periods"]["period"] == "2016"
    assert version["inputs"] == read
    with rig.store.transaction() as tx:
        record = v2_versions.get_version(tx, version["id"])
    assert record is not None
    frame = read_version_frame(record, reads=reads)
    assert "observationAbout_type" not in frame.columns
    assert {row["observationAbout"]: row["value"] for row in frame.table.to_pylist()} == dict(
        list(ranked.items())[:2]
    )
    # The rows are stored by place, so a rank that gives positions tells the order.
    every = {"period": "all", "per_period": True, "limit": "all", "output": "position"}
    steps[-1] = {**_rank(rank_input), **every}
    placed = _build(rig, _derived(rig, {"inputs": inputs, "steps": steps}))
    assert placed.status_code == 201, placed.text
    with rig.store.transaction() as tx:
        record = v2_versions.get_version(tx, placed.json()["id"])
    assert record is not None
    rows = read_version_frame(record, reads=reads).table.to_pylist()
    assert {row["observationAbout"]: row["value"] for row in rows} == {
        place: position for position, place in enumerate(ranked, start=1)
    }


def test_a_share_of_a_total_over_places_of_several_levels_is_refused_until_they_are_filtered(rig):
    values = {"country/GHA": 1000, "country/KEN": 3000, "africa": 9000}
    types = {"africa": ("Continent", "Place")}
    places = {place: {"typeOf": types.get(place, ("Country", "Place"))} for place in values}
    people = _population(rig, values, places)
    share = {"as": "part", "op": "share", "by": "place", "match": "pooled"}
    countries = {"column": "place", "in": ["country/GHA", "country/KEN"]}
    kept = {"as": "kept", "op": "filter", "input": "people", "where": countries}
    derives = [
        _derived(rig, {"inputs": {"people": people}, "steps": steps})
        for steps in (
            [{**share, "input": "people", "of": "people"}],
            [kept, {**share, "input": "kept", "of": "kept"}],
        )
    ]

    refused, created = (_build(rig, derived) for derived in derives)

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["cause"]) == ("derive_step_invalid", "place_levels_mixed")
    assert "filter step on place" in problem["detail"]
    assert created.status_code == 201, created.text
    assert _values_of(rig, created.json()["id"]) == [25, 75]


_GDP = {
    "country/USA": 26_000,
    "country/CHN": 18_300,
    "country/JPN": 4_300,
    "country/DEU": 4_200,
    "country/IND": 3_400,
    "country/GBR": 3_100,
    "Earth": 102_000,
    "worldBank/EMU": 14_600,
    "worldBank/HIC": 63_000,
}
_LARGEST = ["country/USA", "country/CHN", "country/JPN", "country/DEU", "country/IND"]


def _gdp(rig) -> str:
    """The GDP in 2016 of six countries, the world and two groups of the World Bank."""
    types = {"Earth": ("Place",)}
    places = {
        place: {
            "typeOf": types.get(
                place, ("Country", "Place") if "country/" in place else ("ProvisionalNode",)
            )
        }
        for place in _GDP
    }
    return _population(rig, _GDP, places)


def _rows_of(rig, version_id: str) -> list[dict]:
    with rig.store.transaction() as tx:
        record = v2_versions.get_version(tx, version_id)
    assert record is not None
    return read_version_frame(record, reads=rig.runtime.build_services.reads).table.to_pylist()


def _at_level(column: str, source: str, level: str = "Country", **stated: object) -> dict:
    where = {"column": column, "place_level": level, **stated}
    return {"as": "kept", "op": "filter", "input": source, "where": where}


@pytest.mark.parametrize("stored", [False, True], ids=["in-one-step", "over-a-stored-filter"])
def test_the_largest_economies_are_countries_alone(rig, stored):
    countries, top = _at_level("place", "gdp"), {**_rank("kept"), "limit": 5}
    if stored:
        inner = _derived(rig, {"inputs": {"gdp": _gdp(rig)}, "steps": [countries]})
        kept = _build(rig, inner)
        assert kept.status_code == 201, kept.text
        rows = _rows_of(rig, kept.json()["id"])
        assert {row["observationAbout"] for row in rows} == {
            place for place in _GDP if "country/" in place
        }
        assert "observationAbout_type" not in rows[0]
        derive = {"inputs": {"kept": inner}, "steps": [top]}
    else:
        derive = {"inputs": {"gdp": _gdp(rig)}, "steps": [countries, top]}
    derived = _derived(rig, derive)

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    rows = _rows_of(rig, facts["id"])
    assert {row["observationAbout"]: row["value"] for row in rows} == {
        place: _GDP[place] for place in _LARGEST
    }
    assert "observationAbout_type" not in rows[0]
    rebuilt = _build(rig, derived, facts["id"])
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, facts["id"]), rebuilt.text


def test_every_country_is_ranked_and_a_share_divides_by_the_countries_alone(rig):
    gdp, countries = _gdp(rig), _at_level("place", "gdp")
    every = {"period": "all", "per_period": True, "limit": "all", "output": "position"}
    share = {"as": "part", "op": "share", "input": "kept", "of": "kept", "by": "place"}
    built = [
        _build(rig, _derived(rig, {"inputs": {"gdp": gdp}, "steps": [countries, step]}))
        for step in ({**_rank("kept"), **every}, {**share, "match": "pooled"})
    ]

    for created in built:
        assert created.status_code == 201, created.text
    placed, shares = (_rows_of(rig, created.json()["id"]) for created in built)
    assert {row["observationAbout"]: row["value"] for row in placed} == {
        place: position for position, place in enumerate([*_LARGEST, "country/GBR"], start=1)
    }
    assert sum(row["value"] for row in shares) == pytest.approx(100)


def test_a_total_over_a_stored_level_adds_its_places_and_counts_none_twice(rig):
    """The groups that the stored step leaves out include the countries."""
    inner = _derived(
        rig, {"inputs": {"gdp": _gdp(rig)}, "steps": [_at_level("place", "gdp", strict=True)]}
    )
    total = {**_SUM, "input": "kept"}

    created = _build(rig, _derived(rig, {"inputs": {"kept": inner}, "steps": [total]}))

    assert created.status_code == 201, created.text
    facts = created.json()
    assert _values_of(rig, facts["id"]) == [
        sum(value for place, value in _GDP.items() if "country/" in place)
    ]
    assert not {"places_or_donors_overlap", "amounts_overlap"} & {
        warning["code"] for warning in facts.get("warnings", ())
    }


@pytest.mark.parametrize("strict", [False, True])
def test_a_place_of_unknown_level_is_left_out_unless_the_filter_is_strict(rig, strict):
    values = {"country/GHA": 1000, "country/KEN": 3000, "country/ZZZ": 9000}
    types = {"country/GHA": ("Country",), "country/KEN": ("Country",)}
    places = {place: {"typeOf": types.get(place, ())} for place in values}
    people = _population(rig, values, places)
    derived = _derived(
        rig,
        {"inputs": {"people": people}, "steps": [_at_level("place", "people", strict=strict)]},
    )

    created = _build(rig, derived)

    if strict:
        assert created.status_code == 422, created.text
        problem = created.json()
        assert (problem["code"], problem["cause"]) == (
            "derive_step_invalid",
            "filter_predicate_type_mismatch",
        )
        assert "Leave strict out" in problem["detail"]
        return
    assert created.status_code == 201, created.text
    assert _values_of(rig, created.json()["id"]) == [1000, 3000]
    [warning] = [each for each in created.json()["warnings"] if each["code"] == "members_left_out"]
    assert not schema_errors("Warning", warning)
    assert (warning["params"]["kind"], warning["params"]["count"]) == ("level_unknown", 1)
    assert [node["id"] for node in warning["params"]["members"]] == ["country/ZZZ"]


# Two official and two private donors, with two totals of the official ones. Who is in the second
# total is not known, so a sum of donors keeps it beside them.
_GIVEN = {
    "country/DEU": {2019: 10, 2020: 100},
    "country/FRA": {2019: 20, 2020: 200},
    "Arcadia": {2019: 5, 2020: 50},
    "ComicRelief": {2019: 1, 2020: 7},
    "DACCountriesTotal": {2019: 30, 2020: 300},
    "DACOfficialDonors": {2019: 30, 2020: 300},
}
_CLASS = "provider_party_class"
_BY_CLASS = {"as": "each", "op": "aggregate", "input": "aid", "by": _CLASS}
_BY_DONOR = {**_BY_CLASS, "by": ["provider", _CLASS]}
_OFFICIAL = {"column": _CLASS, "in": ["official"]}


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([_BY_CLASS], {("official", "2020"): 300, ("private", "2020"): 57}),
        (
            [{**_BY_CLASS, "period": "all"}],
            {("official", "2019/2020"): 330, ("private", "2019/2020"): 63},
        ),
        (
            [_BY_CLASS, {"as": "g", "op": "growth", "input": "each", "operation": "relative"}],
            {("official", "2019/2020"): 9, ("private", "2019/2020"): 8.5},
        ),
        ([_BY_CLASS, _rank("each")], {("official", "2020"): 300, ("private", "2020"): 57}),
        (
            [_BY_DONOR, {**_rank("each"), "limit": 1, "partition_by": _CLASS}],
            {("official", "2020"): 200, ("private", "2020"): 50},
        ),
        (
            [
                _BY_DONOR,
                {"as": "s", "op": "share", "input": "each", "of": "each", "by": _CLASS}
                | {"match": "pooled"},
            ],
            {("official", "2020"): 300 / 3.57, ("private", "2020"): 57 / 3.57},
        ),
        (
            [
                _BY_CLASS,
                {"as": "o", "op": "filter", "input": "each", "where": _OFFICIAL},
                {"as": "c", "op": "compare", "input": "each", "of": "o"},
            ],
            {("official", "2020"): 0},
        ),
    ],
    ids=["sum", "all-years", "growth", "rank", "rank-within", "share", "compare"],
)
def test_a_calculation_by_the_class_of_donor_counts_no_group_total(rig, steps, expected):
    aid = _donors(rig, _GIVEN)

    created = _build(rig, _derived(rig, {"inputs": {"aid": aid}, "steps": steps}))

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts)
    latest = max(year for _, year in expected)
    rows = _rows_of(rig, facts["id"])
    found = {(r[_CLASS], r["time_period"]): r["value"] for r in rows if r["time_period"] == latest}
    assert found == {line: pytest.approx(value) for line, value in expected.items()}
    left_out = [
        each["params"] for each in facts["warnings"] if each["params"].get("kind") == "total"
    ]
    assert {party["id"] for each in left_out for party in each["members"]} == {
        "DACCountriesTotal",
        "DACOfficialDonors",
    }
    assert "places_or_donors_overlap" not in {each["code"] for each in facts["warnings"]}


@pytest.mark.parametrize("apart", [True, False], ids=["two-classes", "a-class-and-all"])
def test_adding_the_sums_of_two_classes_is_told_from_adding_one_twice(rig, apart):
    given = {donor: _GIVEN[donor] for donor in _GIVEN if not donor.startswith("DAC")}
    aid = _donors(rig, given)
    total = {"op": "aggregate", "by": "period"}
    steps = [
        {"as": "o", "op": "filter", "input": "aid", "where": _OFFICIAL},
        {"as": "p", "op": "filter", "input": "aid", "where": {**_OFFICIAL, "in": ["private"]}},
        {"as": "official", "input": "o", **total},
        {"as": "other", "input": "p" if apart else "aid", **total},
        {"as": "c", "op": "compare", "input": "official", "of": "other", "operation": "sum"},
    ]
    derive = {"inputs": {"aid": aid}, "steps": [s for s in steps if apart or s["as"] != "p"]}

    created = _build(rig, _derived(rig, derive))

    if not apart:
        assert created.json()["cause"] == "series_counted_twice"
        return
    assert created.status_code == 201, created.text
    assert _values_of(rig, created.json()["id"]) == [36, 357]
    assert "warnings" not in created.json()


def test_a_calculation_by_the_class_of_donor_says_what_each_line_is(rig):
    aid = _donors(rig, _GIVEN)
    first = _derived(rig, {"inputs": {"aid": aid}, "steps": [_BY_CLASS]})
    headed = {**_BY_CLASS, "by": "financingProvider_party_class"}
    assert _derived(rig, {"inputs": {"aid": aid}, "steps": [headed]}) == first

    facts = _build(rig, first).json()

    assert [each["label"] for each in facts["series"]] == [
        "Official providers",
        "Private providers",
    ]
    assert "One figure for each class of provider and year." in facts["sentence"]
    [dimension] = facts["dimensions"]
    assert (dimension["name"], dimension["noun"]["plural"]) == (_CLASS, "classes of provider")
    rows = rig.client.get(f"/v2/datasets/{first}/versions/{facts['id']}/data?format=json").json()
    described = {key: value for key, value in rows["items"][0].items() if key.startswith(_CLASS)}
    assert described == {_CLASS: "official", f"{_CLASS}_label": "Official providers"}

    kept = {"as": "o", "op": "filter", "input": "each", "where": _OFFICIAL}
    over = _build(rig, _derived(rig, {"inputs": {"each": first}, "steps": [kept]})).json()
    assert over["title"].endswith("for official providers.")
    assert {row[_CLASS]: row["value"] for row in _rows_of(rig, over["id"])} == {"official": 300}


def test_a_donor_of_unknown_type_has_a_line_of_its_own_and_is_named_by_a_filter(rig):
    types = dict.fromkeys(("country/DEU", "country/FRA"), ("Country",))
    aid = _donors(
        rig,
        {donor: _GIVEN[donor] for donor in ("country/DEU", "country/FRA", "Arcadia")},
        types={**types, "Arcadia": ()},
    )
    by_type = {**_BY_CLASS, "by": "provider_type"}
    kept = {"as": "k", "op": "filter", "input": "aid"}

    def built(step: dict, where: dict | None = None):
        steps = [step if where is None else {**step, "where": where}]
        dataset = _derived(rig, {"inputs": {"aid": aid}, "steps": steps})
        return dataset, _build(rig, dataset)

    dataset, created = built(by_type)
    rows = _rows_of(rig, created.json()["id"])
    assert {row["provider_type"]: row["value"] for row in rows if row["time_period"] == "2020"} == {
        "Country": 300,
        "untyped": 50,
    }
    again = _build(rig, dataset, rebuild=created.json()["id"])
    assert again.json()["id"] == created.json()["id"]

    _, countries = built(kept, {"column": "provider_type", "in": ["Country"]})
    assert _values_of(rig, countries.json()["id"]) == [10, 20, 100, 200]
    [warning] = countries.json()["warnings"]
    assert not schema_errors("Warning", warning)
    assert warning["params"]["kind"] == "class_unknown"
    assert [member["id"] for member in warning["params"]["members"]] == ["Arcadia"]

    _, refused = built(kept, {"column": "provider_type", "in": ["Country", "Ministry"]})
    assert refused.status_code == 422, refused.text
    assert refused.json()["cause"] == "filter_predicate_type_mismatch"
    detail = refused.json()["detail"]
    assert "value 2 of the stored in" in detail and "Ministry" not in detail
    assert "The rows have 'Country', 'untyped'." in detail


def _left_out(facts: dict, kind: str) -> set[str]:
    return {
        member["id"]
        for each in facts.get("warnings", ())
        if each["params"].get("kind") == kind
        for member in each["params"]["members"]
    }


def test_a_class_of_donor_has_one_figure_by_every_route(rig):
    """The total of 3000 holds donors that are not declared, so it can hold the two beside it."""
    given = {donor: {2020: _GIVEN[donor][2020]} for donor in ("country/DEU", "country/FRA")}
    aid = _donors(
        rig,
        {**given, "DACOfficialDonors": {2020: 3000}, "Arcadia": {2020: 5}},
    )
    kept = {"as": "k", "op": "filter", "input": "aid", "where": _OFFICIAL}
    total = {"as": "t", "op": "aggregate", "by": "period"}
    routes = {
        "by": [_BY_CLASS, {**kept, "input": "each"}],
        "filter": [kept, {**total, "input": "k"}],
        "listed": [kept],
    }

    facts = {
        name: _build(rig, _derived(rig, {"inputs": {"aid": aid}, "steps": steps})).json()
        for name, steps in routes.items()
    }

    assert {name: _values_of(rig, each["id"]) for name, each in facts.items()} == {
        "by": [300],
        "filter": [300],
        "listed": [100, 200],
    }
    for each in facts.values():
        assert _left_out(each, "total") == {"DACOfficialDonors"}
        assert "places_or_donors_overlap" not in {one["code"] for one in each["warnings"]}


def test_a_total_of_recipients_is_left_out_by_its_type_though_a_total_of_donors_goes_too(rig):
    """The one figure of Kenya from the donors together shows that their 5000 to Africa has it."""
    dac, africa, kenya = "DACCountriesTotal", "DACAfrica", "country/KEN"
    germany = "country/DEU"
    amounts = [
        (germany, kenya, 2020, 100),
        (germany, africa, 2020, 400),
        (dac, kenya, 2020, 100),
        (dac, africa, 2020, 5000),
    ]
    _, aid = _flows(
        rig,
        amounts,
        donors=[germany, dac],
        recipients=[kenya, africa],
        types={kenya: ("Country",), africa: ("DACGroup",)},
    )
    step = {**_BY_CLASS, "by": "recipient_type"}

    facts = _build(rig, _derived(rig, {"inputs": {"aid": aid}, "steps": [step]})).json()

    rows = _rows_of(rig, facts["id"])
    assert {row["recipient_type"]: row["value"] for row in rows} == {"Country": 100}
    assert _left_out(facts, "total") == {dac, africa}


def test_a_filter_on_a_class_names_a_total_of_none_that_is_a_years_only_figure(rig):
    aid = _donors(rig, {"country/DEU": {2020: 100}, "DACCountriesTotal": {2019: 90, 2020: 100}})
    steps = [{"as": "k", "op": "filter", "input": "aid", "where": _OFFICIAL}]

    facts = _build(rig, _derived(rig, {"inputs": {"aid": aid}, "steps": steps})).json()

    assert _values_of(rig, facts["id"]) == [100]
    assert _left_out(facts, "class_unknown") == {"DACCountriesTotal"}
    assert _left_out(facts, "total") == {"DACCountriesTotal"}


def _typed_donors(rig) -> str:
    return _donors(
        rig,
        {donor: _GIVEN[donor] for donor in ("country/DEU", "country/FRA", "Arcadia")},
        types={
            "country/DEU": ("Country",),
            "country/FRA": ("AdministrativeArea1", "Country"),
            "Arcadia": (),
        },
    )


@pytest.mark.parametrize("stored", [False, True], ids=["in-one-step", "over-a-stored-sum"])
def test_a_filter_names_the_line_of_unknown_type_it_drops(rig, stored):
    by_type = {**_BY_CLASS, "by": "provider_type"}
    where = {"column": "provider_type", "in": ["Country"]}
    kept = {"as": "k", "op": "filter", "input": "each", "where": where}
    derive = {"inputs": {"aid": _typed_donors(rig)}, "steps": [by_type, kept]}
    if stored:
        each = _derived(rig, {**derive, "steps": [by_type]})
        derive = {"inputs": {"each": each}, "steps": [kept]}

    facts = _build(rig, _derived(rig, derive)).json()

    assert not schema_errors("VersionFacts", facts)
    assert _values_of(rig, facts["id"]) == [10, 20, 100, 200]
    [warning] = facts["warnings"]
    assert warning["params"]["kind"] == "class_unknown"
    assert warning["params"]["members"] == [
        {"id": "untyped", "label": "Providers of no known type"}
    ]


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ({"column": "provider_type", "in": ["Country"]}, [10, 20, 100, 200]),
        ({"column": "provider_type", "in": ["AdministrativeArea1"]}, [20, 200]),
        ({"column": "provider_type", "in": ["untyped"]}, [5, 50]),
        ({"column": "provider_type", "in": ["Country", "Ministry"]}, "'Country', 'untyped'"),
        ({"column": _CLASS, "in": ["official", "residual"]}, "'official', 'private'"),
        ({"column": _CLASS, "in": ["residual"]}, "'official', 'private'"),
    ],
    ids=["listed", "one-of-two", "untyped", "one-absent", "class-absent", "class-alone"],
)
def test_a_filter_keeps_each_donor_whose_cell_lists_a_value_and_refuses_one_no_row_has(
    rig, where, expected
):
    steps = [{"as": "k", "op": "filter", "input": "aid", "where": where}]

    created = _build(rig, _derived(rig, {"inputs": {"aid": _typed_donors(rig)}, "steps": steps}))

    if isinstance(expected, str):
        problem = created.json()
        assert problem["cause"] == "filter_predicate_type_mismatch"
        assert expected in problem["detail"]
        return
    assert _values_of(rig, created.json()["id"]) == expected
    unknown = set() if "untyped" in where["in"] else {"Arcadia"}
    assert _left_out(created.json(), "class_unknown") == unknown


def test_the_class_and_type_of_donor_count_only_the_pairs_there_are(rig):
    """A type and a class each make nine pairs, of which the donors have three."""
    aid = _donors(
        rig,
        {"country/DEU": {2020: 10}, "Arcadia": {2020: 20}, "DACOtherMultilaterals": {2020: 40}},
        types={
            "country/DEU": ("Country",),
            "Arcadia": ("Foundation",),
            "DACOtherMultilaterals": ("Group",),
        },
    )
    step = {**_BY_CLASS, "by": ["provider_type", _CLASS]}

    created = _build(rig, _derived(rig, {"inputs": {"aid": aid}, "steps": [step]}))

    assert created.status_code == 201, created.text
    rows = _rows_of(rig, created.json()["id"])
    assert {(row["provider_type"], row[_CLASS]): row["value"] for row in rows} == {
        ("Country", "official"): 10,
        ("Foundation", "private"): 20,
        ("Group", "residual"): 40,
    }
    assert "warnings" not in created.json()


@pytest.mark.parametrize("stored", [False, True], ids=["in-one-step", "over-a-stored-filter"])
def test_the_latest_year_is_counted_over_the_recipients_at_the_level(rig, stored):
    """The groups have a later year than the countries, and there are more of them."""
    countries = {"country/GHA": 1000, "country/KEN": 3000}
    groups = {f"africa{at}": 9000 for at in range(3)}
    _, aid = _recipients(
        rig,
        {**countries, **groups},
        years=dict.fromkeys(groups, 2017),
        types=dict.fromkeys(countries, ("Country", "Place"))
        | dict.fromkeys(groups, ("ProvisionalNode",)),
    )
    kept, top = _at_level("recipient", "aid"), _rank("kept")
    if stored:
        inner = _derived(rig, {"inputs": {"aid": aid}, "steps": [kept]})
        derive = {"inputs": {"kept": inner}, "steps": [top]}
    else:
        derive = {"inputs": {"aid": aid}, "steps": [kept, top]}

    created = _build(rig, _derived(rig, derive))

    assert created.status_code == 201, created.text
    assert created.json()["resolved_periods"]["period"] == "2016"
    assert _values_of(rig, created.json()["id"]) == [1000, 3000]


def test_a_filter_on_a_level_reads_the_type_of_one_place_too(rig):
    people = _population(rig, {"Earth": 9000}, {"Earth": {"typeOf": ("Place",)}})
    steps = [_at_level("place", "people"), {**_rank("kept"), "period": 2016}]

    refused = _build(rig, _derived(rig, {"inputs": {"people": people}, "steps": steps}))

    assert refused.status_code == 422, refused.text
    assert "keeps none" in refused.json()["detail"]


@pytest.mark.parametrize(
    ("where", "status", "code", "pointer"),
    [
        ({"column": "place", "place_level": "Region"}, 400, "request_invalid", "/where"),
        (
            {"column": "place", "place_level": "City", "in": ["country/GHA"]},
            400,
            "request_invalid",
            "/where",
        ),
        (
            {"column": "period", "place_level": "Country"},
            422,
            "filter_predicate_type_mismatch",
            "/where",
        ),
        (
            {"column": "recipient", "place_level": "Country"},
            422,
            "role_ambiguous",
            "/where/column",
        ),
    ],
    ids=["unknown-level", "level-and-codes", "no-place", "no-such-column"],
)
def test_a_filter_on_a_level_that_no_build_can_make_is_refused(rig, where, status, code, pointer):
    people = _population(rig, {"country/GHA": 1000}, {"country/GHA": {"typeOf": ("Country",)}})
    step = {"as": "kept", "op": "filter", "input": "people", "where": where}

    refused = rig.client.post(
        "/v2/datasets", json={"derive": {"inputs": {"people": people}, "steps": [step]}}
    )

    assert refused.status_code == status, refused.text
    problem = refused.json()
    assert code in (problem["code"], problem.get("cause"))
    assert problem["pointer"] == f"/derive/steps/0{pointer}"


# The base has one line of 1,000 in 2015 and 2,000 in 2016.
@pytest.mark.parametrize(
    ("step", "rows", "latest"),
    [
        ({"op": "aggregate", "by": [], "period": "all"}, [("2015/2016", 3000)], None),
        (
            {"op": "aggregate", "by": [], "period": "all", "operation": "max"},
            [("2016", 2000)],
            None,
        ),
        (
            {"op": "rank", "by": "value", "period": {"last": 2}, "operation": "mean"},
            [("2015/2016", 1500)],
            "2016",
        ),
        (
            {"op": "rank", "by": "value", "period": {"from": 2010, "to": "latest"}},
            [("2015/2016", 3000)],
            "2016",
        ),
        (
            {
                "op": "rank",
                "by": "value",
                "period": "all",
                "per_period": True,
                "limit": "all",
                "output": "position",
            },
            [("2015", 1), ("2016", 1)],
            None,
        ),
        (
            {
                "op": "filter",
                "where": {"column": "period", "comparison": "<", "value": "latest"},
            },
            [("2015", 1000)],
            "2016",
        ),
    ],
    ids=[
        "sum",
        "largest",
        "rank-by-a-mean",
        "years-with-no-figure",
        "positions",
        "before-the-latest",
    ],
)
def test_a_step_over_several_years_builds_and_rebuilds(rig, step, rows, latest):
    derived = _derived(
        rig, {"inputs": {"aid": _base(rig)}, "steps": [{"as": "s", "input": "aid", **step}]}
    )

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert sorted((row["period"], row["value"]) for row in facts["preview"]) == rows
    assert (facts.get("resolved_periods") or {}).get("period") == latest
    # The rank from 2010 has 2 of its 7 years, and its one series lacks no year that another has.
    # Every other step has each year it asks for. The index and the graph have no definition of the
    # variable, so a sum of its years says that it may be an amount at one date.
    warnings = {warning["code"]: warning for warning in facts.get("warnings", [])}
    sums = step["op"] != "filter" and "operation" not in step and "per_period" not in step
    assert ("amounts_overlap" in warnings) is sums
    warnings.pop("amounts_overlap", None)
    missing = [warning["params"] for warning in warnings.values()]
    assert [(found["years"], found["years_present"], "count" in found) for found in missing] == (
        [(7, 2, False)] if (step.get("period") or {}) == {"from": 2010, "to": "latest"} else []
    )
    rebuilt = _build(rig, derived, facts["id"])
    assert (rebuilt.status_code, rebuilt.json()["id"]) == (201, facts["id"]), rebuilt.text


def test_a_rank_of_each_year_apart_builds_over_few_years_and_says_how_few(rig):
    years = {"country/GHA": 2014, "country/KEN": 2015, "country/NGA": 2016}
    _, aid = _recipients(rig, dict.fromkeys(years, 1000.0), years=years)
    step = {**_rank("aid"), "period": "all", "per_period": True}

    created = _build(rig, _derived(rig, {"inputs": {"aid": aid}, "steps": [step]}))

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert facts["coverage"]["rows"] == 3
    [warning] = facts["warnings"]
    assert warning["code"] == "combinations_missing"
    assert warning["params"] == {"step": "top", "input": "aid", "present": 3, "expected": 9}


def test_a_rank_that_starts_after_the_latest_year_names_its_period(rig):
    years = {"from": 2030, "to": "latest"}
    derived = _derived(
        rig, {"inputs": {"aid": _base(rig)}, "steps": [{**_rank("aid"), "period": years}]}
    )

    failed = _build(rig, derived)

    assert failed.status_code == 422, failed.text
    problem = failed.json()
    assert (problem["code"], problem["cause"]) == (
        "derive_step_invalid",
        "period_ends_before_it_starts",
    )
    assert "Choose an earlier from" in problem["detail"]
    assert problem["params"] == {"step": "top", "from": "2030", "to": "2016"}


def test_a_dataset_that_names_no_place_ranks_and_shares_every_place(rig):
    values = {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 4000}
    _population(rig, values, {place: {"typeOf": ("Country", "Place")} for place in values})
    definition = {
        "identity_version": 2,
        "shape": {"variable": "Count_Person"},
        "facets": {
            "provenance": "OECD_DAC2A",
            "measurement_method": "GrantEquivalent",
            "unit": "USD",
        },
        "window": {"kind": "all"},
    }
    stored = rig.client.post("/v2/datasets", json={"definition": definition})
    assert stored.status_code == 201, stored.text
    total = {"as": "total", "op": "aggregate", "input": "all", "by": "period"}
    share = {
        "as": "part",
        "op": "share",
        "input": "all",
        "of": "total",
        "operation": "quotient",
        "by": "place",
    }

    for steps, expected in (
        ([{**_rank("all"), "limit": 2}], {"country/NGA": 4000, "country/KEN": 3000}),
        ([total, share], {"country/GHA": 0.125, "country/KEN": 0.375, "country/NGA": 0.5}),
    ):
        derived = _derived(rig, {"inputs": {"all": stored.json()["id"]}, "steps": steps})
        created = _build(rig, derived)

        assert created.status_code == 201, created.text
        with rig.store.transaction() as tx:
            record = v2_versions.get_version(tx, created.json()["id"])
        assert record is not None
        frame = read_version_frame(record, reads=rig.runtime.build_services.reads)
        assert {r["observationAbout"]: r["value"] for r in frame.table.to_pylist()} == expected


def test_a_rank_of_a_growth_ranks_each_members_whole_span(rig):
    base = _base(rig)
    grown = {"as": "grown", "op": "growth", "input": "aid"}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [grown, _rank("grown")]})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    # The base holds 1,000 in 2015 and 2,000 in 2016, and the growth starts at 2015.
    assert facts["coverage"]["rows"] == 1
    assert [(row["period"], row["value"]) for row in facts["preview"]] == [("2015/2016", 1000.0)]
    assert facts["resolved_periods"]["period"] == "2016"


def test_a_change_between_two_measures_says_so_in_every_version_over_it(rig, monkeypatch):
    """The rig's dataset is declared to change its measure between its two years."""
    headline = next(composite for composite in COMPOSITES if composite.kind == "spliced")
    components = [
        dataclasses.replace(recipe, periods=YearPeriod(first=first, last=last))
        for recipe, first, last in zip(headline.components, (None, 2016), (2015, None), strict=True)
    ]
    spliced = dataclasses.replace(headline, provenance="OECD_DAC2A", components=tuple(components))
    monkeypatch.setattr(measure_changes, "DECLARED_COMPOSITES", {"OECD_DAC2A": spliced})
    base = _base(rig)
    grown = {"as": "grown", "op": "growth", "input": "aid"}

    growth = _derived(rig, {"inputs": {"aid": base}, "steps": [grown]})
    ranked = _derived(rig, {"inputs": {"change": growth}, "steps": [_rank("change")]})
    one_year = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})

    for dataset_id in (growth, ranked):
        facts = _build(rig, dataset_id).json()
        assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
        [warning] = [each for each in facts["warnings"] if each["code"] == "measures_mixed"]
        assert warning["params"]["spans"] == [{"from": 2015, "to": 2016}]
        assert "inputs" not in warning
    assert "measures_mixed" not in str(_build(rig, one_year).json().get("warnings"))


def test_a_growth_to_a_year_records_the_start_it_chose_and_rebuilds_from_it(rig):
    base = _base(rig)
    grown = {"as": "grown", "op": "growth", "input": "aid", "period": {"to": 2016}}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [grown]})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    assert [(row["period"], row["value"]) for row in facts["preview"]] == [("2015/2016", 1000.0)]
    assert facts["resolved_periods"] == {"from": {"grown": "2015"}}
    [(inputs, resolved)] = _sql(
        "SELECT inputs, resolved_periods FROM datasets.v2_version WHERE id = %s", facts["id"]
    )
    assert resolved == {"from": {"grown": "2015"}}
    assert facts["id"] == derived_version_id(
        dataset_id=derived,
        rows_sha256=facts["rows_sha256"],
        inputs=inputs,
        resolved_periods=resolved,
    )

    rebuilt = _build(rig, derived, facts["id"])

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == facts["id"]


@pytest.mark.parametrize("period", [{"to": 2015}, {"from": 2016}, {}], ids=str)
def test_a_growth_with_no_earlier_year_is_refused(rig, period):
    """The base has 2015 and 2016. A growth without a `to` ends at the latest year, and one without
    a `from` starts at the first year that half the lines have."""
    base = _base(rig)
    only = {
        "as": "one",
        "op": "filter",
        "input": "aid",
        "where": {"column": "period", "comparison": ">=", "value": 2016},
    }
    grown = {"as": "grown", "op": "growth", "input": "aid", "period": period}
    steps = [grown] if period else [only, {**grown, "input": "one"}]
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": steps})

    refused = _build(rig, derived)

    assert refused.status_code == 422, refused.text
    said = refused.json()
    assert (said["code"], said["cause"]) == ("derive_step_invalid", "period_ends_before_it_starts")
    first = "2015" if period == {"to": 2015} else "2016"
    assert said["params"] == {"step": "grown", "from": first, "to": first}


def test_a_rebuild_of_a_derived_version_replaces_its_lost_file_and_rebuilds_its_expired_input(rig):
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    facts = _build(rig, derived).json()
    input_cv = facts["inputs"]["aid"]
    [(parquet,)] = _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s RETURNING files #>> '{parquet,object}'",
        input_cv,
    )
    (rig.files.objects.root / parquet).unlink()
    own_csv = "SELECT files #>> '{csv,object}' FROM datasets.v2_version WHERE id = %s"
    [(lost,)] = _sql(own_csv, facts["id"])
    (rig.files.objects.root / lost).unlink()

    rebuilt = _build(rig, derived, facts["id"])

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == facts["id"]
    [(refreshed,)] = _sql(
        "SELECT files #>> '{parquet,object}' FROM datasets.v2_version "
        "WHERE id = %s AND expires_at > now()",
        input_cv,
    )
    assert refreshed != parquet
    [(replaced,)] = _sql(own_csv, facts["id"])
    assert replaced != lost and (rig.files.objects.root / replaced).is_file()


def _mapped_to_two_recipients(rig) -> tuple[str, str]:
    """A version 1 dataset of one recipient, and a version 2 one of two, to map it to. Only the
    second has the recipient as a key, so a compare that takes its lines gives other rows."""
    original, _, definition = _imported(rig)
    two = {**definition, "roles": {"recipient": ["country/KEN", "country/UGA"]}}
    target, canonical = prepare_definition(two, rules=enabled_rules())
    _store_definition(rig.store, target, json.loads(canonical))
    return original, target


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_rebuild_uses_the_recorded_owner_for_input_lines(rig, nested):
    original, target = _mapped_to_two_recipients(rig)
    assert _build(rig, original).status_code == 201
    steps = _compared("a", "b")
    derived = _derived(rig, {"inputs": {"a": original, "b": original}, "steps": steps})
    if nested:
        derived = _derived(rig, {"inputs": {"a": derived, "b": derived}, "steps": steps})
    built = _build(rig, derived)
    assert built.status_code == 201, built.text
    recorded = built.json()["id"]

    assert _build(rig, target).status_code == 201
    with rig.store.transaction() as tx:
        assert v2_versions.insert_id_mapping(
            tx,
            v2_versions.IdMapping(old_id=original, new_id=target, kind="spec_v1", support="single"),
        )
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        recorded,
    )

    rebuilt = _build(rig, derived, recorded)

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["inputs"] == built.json()["inputs"]
    assert rebuilt.json()["id"] == recorded


def test_a_restored_compare_reads_its_fixed_derives_recorded_lines(rig):
    original, target = _mapped_to_two_recipients(rig)
    assert _build(rig, original).status_code == 201
    steps = _compared("a", "b")
    inner = _derived(rig, {"inputs": {"a": original, "b": original}, "steps": steps})
    assert _build(rig, inner).status_code == 201
    outer = _fixed_derive(rig, (inner, _latest(rig, inner)), (original, _latest(rig, original)))
    saved = rig.client.get(f"/v2/datasets/{outer}").json()["definition"]
    assert _build(rig, target).status_code == 201
    with rig.store.transaction() as tx:
        assert v2_versions.insert_id_mapping(
            tx,
            v2_versions.IdMapping(old_id=original, new_id=target, kind="spec_v1", support="single"),
        )

    restored = rig.client.post("/v2/datasets", json={"id": outer, "definition": saved})

    assert restored.status_code == 200, restored.text
    assert restored.json()["definition"] == saved


def test_a_rebuild_keeps_the_lines_left_out_its_version_recorded_and_its_id(rig):
    """A version recorded under another rule, with a line left out: its rebuild reads under the
    recorded period, which resolves neither, and records the rule and lines as the version
    did, so it returns the same `cv_`."""
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    facts = _build(rig, derived).json()
    [(inputs, resolved)] = _sql(
        "SELECT inputs, resolved_periods FROM datasets.v2_version WHERE id = %s", facts["id"]
    )
    left_out = {
        **resolved,
        "rule": "half2",
        "left_out": [{"input": "aid", "label": "country/UGA"}],
    }
    recorded = derived_version_id(
        dataset_id=derived,
        rows_sha256=facts["rows_sha256"],
        inputs=inputs,
        resolved_periods=left_out,
    )
    # The same version, as recorded by a build under the rule `half2` that left Uganda out.
    _sql(
        "INSERT INTO datasets.v2_version SELECT (jsonb_populate_record(NULL::datasets.v2_version, "
        "to_jsonb(v) || jsonb_build_object('id', %s::text, 'resolved_periods', %s::jsonb))).* "
        "FROM datasets.v2_version v WHERE id = %s",
        recorded,
        json.dumps(left_out),
        facts["id"],
    )

    rebuilt = _build(rig, derived, recorded)

    assert rebuilt.status_code in (200, 201), rebuilt.text
    assert rebuilt.json()["id"] == recorded
    [(stored,)] = _sql("SELECT resolved_periods FROM datasets.v2_version WHERE id = %s", recorded)
    assert stored == left_out


_STALE_MARK = "UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s"


def _latest(rig, dataset_id: str) -> str:
    [(latest,)] = _sql(
        "SELECT latest_version FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id
    )
    return latest


def _stale(rig, dataset_id: str) -> bool:
    response = rig.client.get(f"/v2/datasets/{dataset_id}")
    assert response.status_code == 200, response.text
    return response.json()["latest_version"]["stale"]


def _known_by_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """The build knows its one source by the bound release's import, as for a DFO source."""
    monkeypatch.setattr(
        dependencies,
        "run_imported_data",
        lambda *, stat_vars, provenances: current_release().imported_data,
    )


def _later_release():
    """A release that read the graph a day after the bound one, named by a later pointer, and
    gives the rig's source another revision."""
    bound = current_release()
    assert bound.activation is not None
    later = release_read_time(bound) + timedelta(days=1)
    document = json.dumps({"revisions": {"OECD_DAC2A": "sha256:dac2a-later"}}).encode()
    return release_with(
        read_timestamp=later.isoformat(),
        blobs={SOURCE_REVISIONS_PART: document},
        activation=bound.activation + 1,
    )


def _with_years(rig, years: tuple[int, ...]) -> None:
    """Serve the rig's source with `years` of rows from now on."""
    deps = build_deps(rig.store, years=years)
    rig.runtime = dataclasses.replace(rig.runtime, definition_deps=lambda: deps)
    rig.deps = deps
    app = build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=rig.runtime)
    rig.client = TestClient(app, follow_redirects=False)


def _restore_rank(rig, value: str | dict[str, str]) -> str:
    canonical = canonicalize(
        {"identity_version": 2, "inputs": {"aid": value}, "steps": [_rank("aid")]},
        rules=enabled_rules(),
    )
    body = {"id": mint_spec_id(canonical), "definition": json.loads(canonical)}
    response = rig.client.post("/v2/datasets", json=body)
    assert response.status_code == 201, response.text
    assert response.json()["id"] == body["id"]
    assert response.json()["definition"] == body["definition"]
    return response.json()["id"]


def _old_pair(rig, base: str, first: str) -> tuple[str, str]:
    old, cv = "spec_" + "f" * 32, "cv_" + "e" * 32
    with rig.store.transaction() as tx:
        assert v2_versions.insert_id_mapping(
            tx, v2_versions.IdMapping(old_id=old, new_id=base, kind="spec_v1", support="single")
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(old, cv, base, first, "single")
        )
    return old, cv


@pytest.mark.parametrize("with_pin", [False, True], ids=["unmapped-version", "also-pinned"])
def test_a_fixed_input_keeps_its_native_version_after_its_dataset_moves(rig, with_pin):
    original, target, definition = _imported(rig)
    _store_definition(rig.store, target, definition)
    assert _build(rig, original).status_code == 201
    first = _latest(rig, original)
    # Compare two aliases of the same version. The v1 definition has no dimensions to rank by.
    fixed = _fixed_derive(rig, (original, first), (original, first))
    saved = rig.client.get(f"/v2/datasets/{fixed}").json()["definition"]
    before = tree_estimate(fixed, deps=rig.deps, store=rig.store)
    assert not before.uncounted

    if with_pin:
        assert _build(rig, target).status_code == 201
    with rig.store.transaction() as tx:
        assert v2_versions.insert_id_mapping(
            tx,
            v2_versions.IdMapping(old_id=original, new_id=target, kind="spec_v1", support="single"),
        )
        if with_pin:
            assert pinned_map.insert_pinned_mapping(
                tx,
                pinned_map.PinnedMapping(original, first, target, _latest(rig, target), "single"),
            )

    restored = rig.client.post("/v2/datasets", json={"id": fixed, "definition": saved})
    assert restored.status_code == 200, restored.text
    assert restored.json()["id"] == fixed
    assert restored.json()["definition"] == saved
    assert tree_estimate(fixed, deps=rig.deps, store=rig.store) == before
    built = _build(rig, fixed)
    assert built.status_code == 201, built.text
    assert built.json()["inputs"] == {"f0": first, "f1": first}

    # The mapped dataset remains usable. Quarantining the original must still refuse
    # a restore that reads its version, even if a competing pin points elsewhere.
    _sql(
        "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
        "incoming_bytes) VALUES ('spec', %s, %s, %s)",
        original,
        b"held",
        b"incoming",
    )
    refused = rig.client.post("/v2/datasets", json={"id": fixed, "definition": saved})
    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "identity_quarantined"


def test_a_version_under_another_old_id_cannot_override_a_pin_for_the_same_target(rig):
    original, target, definition = _imported(rig)
    _store_definition(rig.store, target, definition)
    assert _build(rig, original).status_code == 201
    assert _build(rig, target).status_code == 201
    first, kept = _latest(rig, original), _latest(rig, target)
    other = "spec_" + "a" * 32
    native = {"dataset": original, "version": first}
    legacy = {"dataset": other, "version": first}
    current = {"dataset": original, "version": kept}
    absent = {"dataset": other, "version": "cv_" + "b" * 32}
    with rig.store.transaction() as tx:
        for old in (original, other):
            assert v2_versions.insert_id_mapping(
                tx,
                v2_versions.IdMapping(old_id=old, new_id=target, kind="spec_v1", support="single"),
            )
        # Without a pin, neither an unrelated owner nor a missing row supplies a version.
        unresolved = resolved_inputs(tx, {"legacy": legacy, "absent": absent})
        assert unresolved["legacy"] == {"dataset": target, "version": first}
        assert unresolved["absent"] == {"dataset": target, "version": absent["version"]}

        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(other, first, target, kept, "single")
        )
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(other, kept, target, absent["version"], "single")
        )
        resolved = resolved_inputs(tx, {"native": native, "legacy": legacy, "current": current})

    assert resolved["native"] == native
    assert resolved["legacy"] == resolved["current"] == {"dataset": target, "version": kept}


def test_a_restored_derive_builds_a_mapped_input_without_an_old_registry_row(rig):
    base = _base(rig)
    old = "spec_" + "a" * 32
    with rig.store.transaction() as tx:
        assert v2_versions.insert_id_mapping(
            tx, v2_versions.IdMapping(old_id=old, new_id=base, kind="spec_v1", support="single")
        )
    following = _restore_rank(rig, old)

    built = _build(rig, following)

    assert built.status_code == 201, built.text
    assert built.json()["inputs"] == {"aid": _latest(rig, base)}
    assert _stale(rig, following) is False
    assert _build(rig, following).status_code == 200
    assert _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", old) == [(0,)]


@pytest.mark.parametrize("restored", [False, True], ids=["native", "mapped"])
@pytest.mark.parametrize("levels", [1, 2], ids=["derived", "derived-of-derived"])
def test_an_input_refreshed_under_a_new_release_stales_its_follower_and_not_a_fixed_derive(
    rig, monkeypatch: pytest.MonkeyPatch, levels, restored
):
    _known_by_release(monkeypatch)
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    if restored:
        old, cv = _old_pair(rig, base, first)
        following = _restore_rank(rig, old)
        fixed = _restore_rank(rig, {"dataset": old, "version": cv})
    else:
        following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
        fixed = _derived(
            rig, {"inputs": {"aid": {"dataset": base, "version": first}}, "steps": [_rank("aid")]}
        )
    for _ in range(levels - 1):
        following = _derived(rig, {"inputs": {"inner": following}, "steps": [_rank("inner")]})
        fixed = _derived(rig, {"inputs": {"inner": fixed}, "steps": [_rank("inner")]})
    for dataset_id in (following, fixed):
        assert _build(rig, dataset_id).status_code == 201
    assert (_stale(rig, following), _stale(rig, fixed)) == (False, False)
    # A new release serves the source with another year of rows, and the input rebuilds.
    _with_years(rig, (2015, 2016, 2017))
    with bound_release(_later_release()):
        assert _stale(rig, base) is True
        assert _build(rig, base).status_code == 201
        second = _latest(rig, base)

        stale = (_stale(rig, following), _stale(rig, fixed))
        builds = (_build(rig, following), _build(rig, fixed))

        assert second != first
        assert stale == (True, False)
        assert builds[0].status_code == 201, builds[0].text
        assert builds[1].status_code == 200, builds[1].text
        assert _stale(rig, following) is False
        assert _stale(rig, fixed) is False


def test_a_stale_input_makes_its_follower_stale_until_route_8_builds_it(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    assert _build(rig, following).status_code == 201
    _sql(_STALE_MARK, base)

    reported = _stale(rig, following)
    built = _build(rig, following)

    assert (reported, built.status_code != 200) == (True, True)
    assert _stale(rig, following) is False


def test_a_follower_of_a_short_input_is_served_while_its_repair_is_queued(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    built = _build(rig, following)
    assert built.status_code == 201
    _shorten(base)

    served = _build(rig, following)

    assert (served.status_code, served.json()["id"]) == (200, built.json()["id"])
    assert _stale(rig, following) is True
    assert _sql(
        "SELECT dataset, priority FROM datasets.operation WHERE kind = 'build' AND state = 'pending'"
    ) == [(following, "background")]


def test_a_repair_that_can_never_succeed_is_queued_once_a_retry_window(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """Its cost is over the ceiling, so the worker refuses it before it builds."""
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    cv = _build(rig, following).json()["id"]
    _shorten(base)
    monkeypatch.setattr(v2_jobs, "CEILING_ROWS", 0)
    jobs = (
        "SELECT state FROM datasets.operation WHERE kind = 'build' AND dataset = %s "
        "AND caller IS NULL AND priority = 'background' ORDER BY created_at"
    )

    def ask() -> list[tuple]:
        served = _build(rig, following)
        assert (served.status_code, served.json()["id"]) == (200, cv)
        return _sql(jobs, following)

    assert ask() == [("pending",)]
    ((job_id,),) = _sql(
        "SELECT id FROM datasets.operation "
        "WHERE kind = 'build' AND state = 'pending' AND dataset = %s",
        following,
    )
    ended = rig.run_worker(job_id)
    assert ended.status == "failed" and ended.problem["code"] == "too_many_rows"
    assert ask() == [("failed",)]

    _sql("UPDATE datasets.v2_dataset SET head_kept_at = now() - interval '16 minutes'")
    assert ask() == [("failed",), ("pending",)]


def _chain(rig, base: str, aliases: int, depth: int = 3) -> str:
    """A derive `depth` levels over `base` whose every level names the level below under
    `aliases` input names."""
    dataset_id = base
    for _ in range(depth):
        inputs = {f"in{n}": dataset_id for n in range(aliases)}
        dataset_id = _derived(rig, {"inputs": inputs, "steps": [_rank("in0")]})
    return dataset_id


def _statements(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every SQL statement a live transaction runs from now on."""
    from dfo_apis.stores.database import store as store_module

    ran: list[str] = []
    cls = store_module._LiveTransaction
    execute, fetch_all = cls.execute, cls.fetch_all

    def counted_execute(self, sql, params=()):
        ran.append(sql)
        return execute(self, sql, params)

    def counted_fetch_all(self, sql, params=()):
        ran.append(sql)
        return fetch_all(self, sql, params)

    monkeypatch.setattr(cls, "execute", counted_execute)
    monkeypatch.setattr(cls, "fetch_all", counted_fetch_all)
    return ran


def test_a_stored_derive_reads_each_dataset_once_whatever_its_aliases(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """Depth three, each level naming the one below under one input name or under eight: a
    build estimate, stored-version read and route 6 run the same statements for both."""
    # Eight aliases count the base's rows and requests 512 times.
    for limit in ("ANONYMOUS_ROWS", "ANONYMOUS_REQUESTS", "CEILING_ROWS", "CEILING_REQUESTS"):
        monkeypatch.setattr(v2_jobs, limit, 10**9)
    for module in (builds, v2_jobs):
        monkeypatch.setattr(module, "within_sync_budget", lambda *a, **k: True)
    base = _base(rig)
    single, eight = _chain(rig, base, 1), _chain(rig, base, 8)
    for dataset_id in (single, eight):
        built = _build(rig, dataset_id)
        deadline = time.monotonic() + 120
        while built.status_code == 202 and time.monotonic() < deadline:
            time.sleep(0.5)
            built = _build(rig, dataset_id)
        assert built.status_code in (200, 201), built.text
    ran = _statements(monkeypatch)
    counts = {}
    costs = {}
    for dataset_id in (single, eight):
        ran.clear()
        costs[dataset_id] = tree_estimate(dataset_id, deps=rig.deps, store=rig.store).estimate
        assert _build(rig, dataset_id).status_code == 200
        assert _stale(rig, dataset_id) is False
        counts[dataset_id] = len(ran)

    assert counts[eight] == counts[single]
    assert costs[eight].rows == 512 * costs[single].rows
    assert costs[eight].requests == 512 * costs[single].requests


def test_a_first_build_reads_its_lineage_once_and_its_inputs_before_it_holds_memory(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """At every depth a build opens as many transactions, asks once whether its dataset has a
    version, and reads the descriptions of its inputs and the names its filters keep before the
    permit of its run."""
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    kept = {"column": "recipient", "in": ["country/KEN"]}
    opened: list[str] = []
    held: list[bool] = []
    builders: list[int] = []

    def recorded(owner: object, name: str, told: Callable[..., str | None]) -> None:
        inner = getattr(owner, name)

        def call(*args, **kwargs):
            if held and (said := told(*args)):
                opened.append(f"{said}, permit {held[-1]}")
            return inner(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)

    # The request that waits for the job reads it from another thread while the build runs.
    recorded(
        LiveDatasetStore,
        "transaction",
        lambda *_: "transaction" if threading.get_ident() in builders else None,
    )
    recorded(v2_versions, "has_version", lambda *_: "has_version")
    recorded(v2_versions, "get_descriptions", lambda *_: "descriptions")
    recorded(
        EnrichmentLookup,
        "lookup",
        lambda _, refs, *__: (
            "names" if set(refs) <= {"MalariaGrantDisbursements", "country/KEN"} else "cells"
        ),
    )
    permit_of, build = derived_build.derived_permit, v2_jobs.build_derived

    def derived_permit(deps):
        @contextlib.contextmanager
        def permit(price):
            with permit_of(deps)(price):
                held.append(True)
                try:
                    yield
                finally:
                    held.pop()

        return permit

    def built(**kwargs):
        opened.clear()
        builders.append(threading.get_ident())
        held.append(False)
        try:
            return build(**kwargs)
        finally:
            held.clear()
            builders.clear()
            reads.append(sorted(opened))

    monkeypatch.setattr(derived_build, "derived_permit", derived_permit)
    monkeypatch.setattr(v2_jobs, "build_derived", built)
    reads: list[list[str]] = []
    dataset = base
    for depth in range(3):
        step = {"as": f"kept{depth}", "op": "filter", "input": "aid", "where": kept}
        dataset = _derived(rig, {"inputs": {"aid": dataset}, "steps": [step]})
        assert _build(rig, dataset).status_code == 201

    assert len(reads) == 3
    assert reads[0] == reads[1] == reads[2]
    assert "transaction, permit True" in reads[0]
    # The names of the rows' own cells rest on the run, so the graph is read for them inside it.
    assert [each for each in reads[0] if not each.startswith("transaction")] == [
        "cells, permit True",
        "descriptions, permit False",
        "has_version, permit True",
        "names, permit False",
    ]


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([_rank("aid")], id="evaluation"),
        pytest.param(
            [{"as": "grown", "op": "growth", "input": "aid", "period": {"to": 2016}}],
            id="growth-start",
        ),
    ],
)
def test_a_derived_build_over_its_memory_price_is_refused_before_it_reads_an_input(
    rig, monkeypatch: pytest.MonkeyPatch, steps
):
    """The analysis price of the input reads and the evaluation passes the class cap of the
    process's ledger: the build is refused, and no input's Parquet is read."""

    base = _base(rig)
    assert _build(rig, base).status_code == 201
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": steps})
    monkeypatch.setattr(rig.deps, "materialise_ledger", ByteLedger.single(1024))
    reads: list[str] = []
    read = stored_versions.read_version_frame

    def counted(version, **kwargs):
        reads.append(version.version_id)
        return read(version, **kwargs)

    monkeypatch.setattr(stored_versions, "read_version_frame", counted)

    refused = _build(rig, derived)

    assert (refused.status_code, refused.json()["code"]) == (422, "too_many_rows"), refused.text
    assert reads == []


def test_an_input_recording_no_row_count_is_priced_by_its_parquet_footer(rig):
    from dfo_apis.datasets.analysis.builds.version_frames import version_rows

    base = _base(rig)
    assert _build(rig, base).status_code == 201
    version_id = _latest(rig, base)
    [(recorded,)] = _sql(
        "SELECT (facts #>> '{coverage,rows}')::int FROM datasets.v2_version WHERE id = %s",
        version_id,
    )
    _stored_rows(version_id, None)
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, version_id)
    assert version is not None

    rows = version_rows(version, reads=rig.runtime.build_services.reads)

    assert rows == recorded > 0


def _take_down(rig, version_id: str):
    from dfo_apis.datasets.serving.builds.takedown import take_down
    from dfo_apis.stores.artifacts.store import Tier

    return take_down(
        rig.store,
        {Tier.working: rig.runtime.build_services.objects, Tier.pinned: rig.runtime.files.pinned},
        version_id=version_id,
        reason="test",
        withdrawn_by="test",
    )


def test_a_takedown_after_a_derived_build_withdraws_the_derived_version(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    derived_cv = _build(rig, following).json()["id"]
    base_cv = _latest(rig, base)
    registered = _sql(
        "SELECT tier, object_name, inputs FROM datasets.version_write WHERE version_id = %s "
        "ORDER BY object_name",
        derived_cv,
    )
    files = _sql("SELECT files FROM datasets.v2_version WHERE id = %s", derived_cv)[0][0]

    outcome = _take_down(rig, base_cv)

    assert derived_cv in outcome.withdrawn
    assert rig.client.get(f"/v2/datasets/{following}/versions/{derived_cv}").status_code == 410
    # The derived attempt registered its names under its own cv_, naming its input.
    assert registered == [
        ("working", name, [base_cv]) for name in sorted(file["object"] for file in files.values())
    ]


def test_a_derived_build_after_a_lift_issues_its_version_again_with_its_input(rig):
    from dfo_apis.datasets.serving.builds.takedown import lift_block

    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    derived_cv = _build(rig, following).json()["id"]
    base_cv = _latest(rig, base)
    paths = [
        f"/v2/datasets/{dataset}/versions/{version}"
        for dataset, version in ((base, base_cv), (following, derived_cv))
    ]
    _take_down(rig, base_cv)
    lift = functools.partial(
        lift_block, rig.store, base, lifted_by="test", reason="test", serving=None, apply=True
    )
    lift()
    # The source gives the rows taken down, and no lift named them.
    assert _build(rig, following).status_code == 410
    assert [rig.client.get(path).status_code for path in paths] == [410, 410]
    lift(reissue=[base_cv])

    built = _build(rig, following)

    assert (built.status_code, built.json()["id"]) == (201, derived_cv), built.text
    assert [rig.client.get(path).status_code for path in paths] == [200, 200]


@pytest.mark.parametrize("base_first", [True, False])
def test_a_calculation_taken_down_by_name_stays_closed_after_the_lift_of_its_base(
    rig, monkeypatch, base_first
):
    from dfo_apis.datasets.serving.builds.takedown import lift_block

    _known_by_release(monkeypatch)
    base = _base(rig)
    top = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    top_cv = _build(rig, top).json()["id"]
    named = [_latest(rig, base), top_cv]
    for version_id in named if base_first else reversed(named):
        _take_down(rig, version_id)
    _with_years(rig, (2015, 2016, 2017))
    with bound_release(_later_release()):
        lift_block(rig.store, base, lifted_by="ops", reason="fixed", serving=None, apply=True)

        assert _build(rig, base).status_code == 201
        assert _build(rig, top).status_code == 410


def _refused_once(rig, dataset_id: str) -> None:
    """Two requests for the dataset are refused, and the first alone runs a build."""
    for _ in range(2):
        refused = _build(rig, dataset_id)
        assert (refused.status_code, refused.json()["code"]) == (410, "version_withdrawn")
    [(jobs,)] = _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", dataset_id)
    assert jobs == 1


def test_the_rows_taken_down_are_refused_to_a_definition_that_leaves_a_facet_unstated(rig):
    from dfo_apis.datasets.serving.builds.takedown import lift_block

    base = _base(rig)
    first = _build(rig, base).json()
    facets = {k: v for k, v in _V2_DEFINITION["facets"].items() if k != "measurement_method"}
    definition = {**_V2_DEFINITION, "facets": facets}
    other, _ = prepare_definition(definition, rules=enabled_rules())
    _store_definition(rig.store, other, definition)
    _take_down(rig, first["id"])
    _refused_once(rig, other)

    lift_block(rig.store, base, lifted_by="ops", reason="fixed", serving=None, apply=True)
    built = _build(rig, other)
    assert (built.status_code, built.json()["rows_sha256"]) == (201, first["rows_sha256"])


def test_a_derived_build_after_its_input_is_taken_down_publishes_nothing(rig):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    _take_down(rig, _latest(rig, base))
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    jobs = _sql("SELECT count(*) FROM datasets.operation")

    built = _build(rig, following)

    assert built.status_code == 410, built.text
    assert built.json()["code"] == "version_withdrawn"
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE dataset_id = %s", following) == [
        (0,)
    ]
    # The input's dataset is blocked, so the request left no job.
    assert _sql("SELECT count(*) FROM datasets.operation") == jobs


@pytest.mark.parametrize(
    ("change", "stale_base"),
    [
        ("stale_at = now()", StaleReason.MARKED),
        (
            "head_read_at = now() - interval '8 days', "
            "head_sources_read_at = now() - interval '8 days', "
            "head_activation_read_at = now() - interval '8 days'",
            StaleReason.DFO_WINDOW,
        ),
        ("latest_version = %(other)s", None),
        (None, StaleReason.RELEASE),
    ],
    ids=["marked-stale", "past-its-window", "changed-input", "release-move"],
)
def test_no_way_a_head_turns_stale_brings_a_blocked_dataset_back(
    rig, monkeypatch: pytest.MonkeyPatch, change, stale_base
):
    """A base dataset and one that follows it, each with a version that stands, once a takedown
    of an earlier base version has blocked the base. Whatever turns their heads stale, neither
    builds. A changed input leaves the base fresh, so its stored version is served."""
    _known_by_release(monkeypatch)
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    assert _build(rig, following).status_code == 201
    first, other = _latest(rig, base), "cv_" + "7" * 32
    # Fixed to a version of the base that stands: the block of its dataset still refuses it.
    fixed = _derived(
        rig, {"inputs": {"aid": {"dataset": base, "version": first}}, "steps": [_rank("aid")]}
    )
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs, expires_at) SELECT %s, dataset_id, built_at, "
        "read_at, release, release_read_at, facts, files, '{}', expires_at "
        "FROM datasets.v2_version WHERE id = %s",
        other,
        first,
    )
    with rig.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            (base, "cv_" + "8" * 32),
        )
    if change is not None:
        given = (other, base) if "%(other)s" in change else (base,)
        _sql(
            f"UPDATE datasets.v2_dataset SET {change.replace('%(other)s', '%s')} "
            "WHERE dataset_id = %s",
            *given,
        )
    release = _later_release() if change is None else current_release()

    def reason(dataset_id: str) -> StaleReason | None:
        with rig.store.transaction() as tx:
            head = v2_versions.get_head(tx, dataset_id)
            assert head is not None
            return dataset_stale_reason(
                tx,
                head,
                serving=ServingRelease.of(release),
                now=v2_versions.database_now(tx),
            )

    assert reason(base) == stale_base
    assert reason(following) == StaleReason.INPUT
    counts = "SELECT (SELECT count(*) FROM datasets.operation), count(*) FROM datasets.v2_version"
    before = _sql(counts)

    with bound_release(release):
        answers = {name: _build(rig, name) for name in (base, following, fixed)}

    if stale_base is None:
        served = answers.pop(base)
        assert (served.status_code, served.json()["id"]) == (200, other)
    for answer in answers.values():
        assert answer.status_code == 410, answer.text
        assert answer.json()["code"] == "version_withdrawn"
    assert _sql(counts) == before


def test_a_derived_build_over_the_ceiling_in_sum_is_refused(rig, monkeypatch: pytest.MonkeyPatch):
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"a": base, "b": base}, "steps": _compared("a", "b")})
    one = tree_estimate(base, deps=rig.deps, store=rig.store).estimate
    assert one.rows > 0
    monkeypatch.setattr(v2_jobs, "CEILING_ROWS", one.rows)

    refused = _build(rig, derived)

    assert refused.json()["code"] == "too_many_rows", refused.text
    assert tree_estimate(derived, deps=rig.deps, store=rig.store).estimate.rows == 2 * one.rows
    assert _build(rig, base).status_code == 201


def test_a_derived_job_frees_its_slot_while_another_callers_input_build_runs(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    # Another caller's worker build of the input is queued.
    input_job, inserted = rig.runtime.job_store.create_or_join(
        kind="build",
        dataset=base,
        mode="latest",
        build_rule=rig.runtime.build_rule,
        estimate=Estimate(rows=1, requests=1),
        inline=False,
        caller="user:" + "b" * 32,
    )
    assert inserted and input_job.state == "pending"

    accepted = rig.client.post(
        f"/v2/datasets/{following}/versions",
        content="{}",
        headers={**_JSON, "Prefer": "wait=1"},
    )

    assert accepted.status_code == 202, accepted.text
    job = accepted.json()
    assert job["status"] == "queued"
    _wait_until(lambda: rig.builds_running == 0)
    [(state, submissions, claimed)] = _sql(
        "SELECT state, submission_count, claimed_at FROM datasets.operation WHERE id = %s",
        job["id"],
    )
    assert (state, submissions, claimed) == ("pending", 1, None)
    assert rig.runtime.job_store.get(input_job.id).state == "pending"


def _queued(
    rig,
    dataset_id: str,
    caller: str,
    *,
    mode: str = "latest",
    rule: str | None = None,
    rows: int = 1,
):
    """A worker build of `dataset_id` that `caller` queued, estimated at `rows`."""
    job, inserted = rig.runtime.job_store.create_or_join(
        kind="build",
        dataset=dataset_id,
        mode=mode,
        build_rule=rule or rig.runtime.build_rule,
        estimate=Estimate(rows=rows, requests=1),
        inline=False,
        caller=caller,
    )
    assert inserted and job.state == "pending"
    return job


def _deliver(rig, job_id: str):
    """Claim the queued job as the worker's delivery would, run it, and return the job."""
    job = rig.runtime.job_store.get(job_id)
    claimed = rig.runtime.job_store.claim(job_id, submission_count=job.submission_count)
    assert claimed is not None
    run_build_job(
        job=claimed,
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )
    return rig.runtime.job_store.get(job_id)


class _FailingLookup:
    """An `EnrichmentLookup` whose graph read fails, past its byte cap or upstream: its first
    read, or, with `second`, its read by name alone of the nodes the first left unnamed."""

    def __init__(self, error: Exception, *, second: bool) -> None:
        self.error = error
        self.second = second

    def lookup(self, refs, *, deadline=None):
        if self.second:
            return {ref: {} for ref in refs}
        raise self.error

    def names(self, refs, *, deadline=None):
        raise self.error


@pytest.mark.parametrize("second", [False, True], ids=["first-read", "second-read"])
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(GraphReadError("the graph answered 503"), id="upstream"),
        pytest.param(
            GraphCapExceededError("too big", cap_kind="bytes", observed=10, cap=1),
            id="past-the-cap",
        ),
    ],
)
def test_a_derived_build_whose_label_read_fails_fails_for_a_retry_and_publishes_nothing(
    rig, monkeypatch: pytest.MonkeyPatch, error, second
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    job = _queued(rig, following, "user:" + "c" * 32)
    monkeypatch.setattr(rig.deps, "enrichment", _FailingLookup(error, second=second))

    final = _deliver(rig, job.id)

    assert final.problem is not None
    assert (final.status, final.problem["action"]) == ("failed", "retry")
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE dataset_id = %s", following) == [
        (0,)
    ]


class _NoContainers(EnrichmentLookup):
    """An `EnrichmentLookup` that cannot read which places a place is inside."""

    def containers(self, refs, *, deadline=None):
        raise GraphReadError("the graph answered 503")


def test_a_build_that_cannot_read_which_places_overlap_fails_for_a_retry(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """California is inside the United States by the graph alone."""
    state, country = "geoId/06", "country/USA"
    base = _population(
        rig,
        {state: 39, country: 330},
        {
            state: {"typeOf": ("AdministrativeArea1",), "containedInPlace": (country,)},
            country: {"typeOf": ("Country",)},
        },
    )
    assert _build(rig, base).status_code == 201
    total = {"as": "total", "op": "aggregate", "input": "all", "by": "period", "operation": "sum"}
    derived = _derived(rig, {"inputs": {"all": base}, "steps": [total]})
    job = _queued(rig, derived, "user:" + "c" * 32)
    with monkeypatch.context() as patched:
        patched.setattr(rig.deps, "enrichment", _NoContainers(rig.deps.graph))

        final = _deliver(rig, job.id)

    assert final.problem is not None
    assert (final.status, final.problem["action"]) == ("failed", "retry")
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE dataset_id = %s", derived) == [(0,)]

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    assert _overlap(rig, created)["params"]["shared"]["id"] == state


def test_a_derived_job_deferred_past_the_attempt_cap_still_retries_a_lapse_and_builds(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    input_job = _queued(rig, base, "user:" + "b" * 32)
    derived_job = _queued(rig, following, "user:" + "c" * 32)
    for _ in range(JOB_MAX_ATTEMPTS + 1):
        deferred = _deliver(rig, derived_job.id)
        assert (deferred.state, deferred.waiting_on) == ("pending", input_job.id)
    assert _deliver(rig, input_job.id).status == "succeeded"
    # The next attempt runs and stops: its lease lapses.
    queued = rig.runtime.job_store.get(derived_job.id)
    assert rig.runtime.job_store.claim(derived_job.id, submission_count=queued.submission_count)
    _sql(
        "UPDATE datasets.operation SET claimed_at = now() - interval '1 hour' WHERE id = %s",
        derived_job.id,
    )

    final = rig.run_worker(derived_job.id)

    assert final.status == "succeeded", final.problem
    assert (final.attempt_count, final.deferrals) == (JOB_MAX_ATTEMPTS + 3, JOB_MAX_ATTEMPTS + 1)


def test_a_derived_job_whose_input_build_meets_a_release_swap_waits_for_that_build(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """The derived job runs its input's build itself. A swap refuses that build its bytes, so
    the input's job goes back on the queue and the derived job waits on it."""
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    derived_job = _queued(rig, following, "user:" + "c" * 32)
    ledger = ByteLedger.single(rig.deps.settings.materialise_build_charge_bytes)
    monkeypatch.setattr(rig.deps, "materialise_ledger", ledger)
    monkeypatch.setattr(
        rig.deps,
        "settings",
        rig.deps.settings.model_copy(update={"materialise_wait_seconds": 0.05}),
    )

    with ledger.exclusive():
        waiting = _deliver(rig, derived_job.id)

    assert (waiting.status, waiting.deferrals) == ("queued", 1)
    input_job = rig.runtime.job_store.get(waiting.waiting_on)
    assert (input_job.dataset, input_job.status, input_job.deferrals) == (base, "queued", 1)
    assert _deliver(rig, input_job.id).status == "succeeded"
    assert _deliver(rig, derived_job.id).status == "succeeded"


def test_the_input_jobs_finish_dispatches_the_derived_job_waiting_on_it(rig):
    services = dataclasses.replace(
        rig.runtime.build_services,
        dispatch=functools.partial(
            dispatch_job_if_due, job_store=rig.runtime.job_store, task_client=rig.tasks
        ),
    )
    rig.runtime = dataclasses.replace(rig.runtime, build_services=services)
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    input_job = _queued(rig, base, "user:" + "b" * 32)
    derived_job = _queued(rig, following, "user:" + "c" * 32)
    deferred = _deliver(rig, derived_job.id)
    assert (deferred.state, deferred.dispatched_at) == ("pending", None)

    assert _deliver(rig, input_job.id).status == "succeeded"

    assert (derived_job.id, deferred.submission_count) in rig.tasks.enqueued
    assert rig.runtime.job_store.get(derived_job.id).dispatched_at is not None
    assert _deliver(rig, derived_job.id).status == "succeeded"


def _wait_until(check, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "the condition did not hold in time"
        time.sleep(0.05)


@pytest.mark.parametrize("moved", [False, True], ids=["unchanged", "moved"])
def test_a_calculation_is_recorded_under_a_later_release_that_moves_none_of_its_inputs(
    rig, monkeypatch: pytest.MonkeyPatch, moved
):
    _known_by_release(monkeypatch)
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    assert _build(rig, following).status_code == 201
    built_under = current_release().activation
    later = ServingRelease.of(_later_release())
    assert built_under is not None and later.activation == built_under + 1
    if not moved:
        later = dataclasses.replace(later, revision=current_release().source_revision)

    due = upkeep.stale_live_datasets(rig.store, lambda _: [following], serving=later)

    assert due == ([(following, "latest")] if moved else [])
    [(recorded,)] = _sql(
        "SELECT head_activation FROM datasets.v2_dataset WHERE dataset_id = %s", following
    )
    assert recorded == (built_under if moved else later.activation)
    assert _stale(rig, following) is False


def test_a_release_flip_during_a_derived_build_publishes_it_stale_and_the_next_request_rebuilds(
    rig, monkeypatch: pytest.MonkeyPatch
):
    from dfo_apis.datasets.analysis.builds import build as derived_build

    _known_by_release(monkeypatch)
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    later = _later_release()
    publish = derived_build.publish_version

    def flipped(store, **kwargs):
        # The release flips after the build read its input and before it publishes: the
        # publishing process now serves the later release.
        serving = ServingRelease.of(later)
        return publish(store, **{**kwargs, "serving": serving})

    monkeypatch.setattr(derived_build, "publish_version", flipped)

    built = _build(rig, following)

    assert built.status_code == 201, built.text
    assert built.json()["inputs"] == {"aid": first}
    monkeypatch.setattr(derived_build, "publish_version", publish)
    _with_years(rig, (2015, 2016, 2017))
    with bound_release(later):
        assert _stale(rig, following) is True
        rebuilt = _build(rig, following)
        second = _latest(rig, base)

    assert rebuilt.status_code == 201, rebuilt.text
    assert second != first
    assert rebuilt.json()["inputs"] == {"aid": second}
    assert rebuilt.json()["id"] != built.json()["id"]


# Admission by the whole tree's cost


_SIGNED_IN = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": "user:" + "a" * 32}


def _with_budget(rig, rows: int) -> None:
    """Serve route 8 with a synchronous budget of `rows` rows."""
    settings = rig.runtime.settings.model_copy(update={"sync_budget_rows": rows})
    rig.runtime = dataclasses.replace(rig.runtime, settings=settings)
    app = build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=rig.runtime)
    rig.client = TestClient(app, follow_redirects=False)


def _stored_rows(version_id: str, rows: object) -> None:
    """Record `rows` as the version's stored row count, or none."""
    if rows is None:
        _sql(
            "UPDATE datasets.v2_version SET facts = facts #- '{coverage,rows}' WHERE id = %s",
            version_id,
        )
    else:
        _sql(
            "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{coverage,rows}', %s::jsonb) "
            "WHERE id = %s",
            json.dumps(rows),
            version_id,
        )


def _fixed_derive(rig, *versions: tuple[str, str], follow: str | None = None) -> str:
    """A derived dataset over the fixed inputs `versions`, each a (dataset, version), and the
    followed dataset `follow`, compared by their difference."""
    inputs: dict = {f"f{n}": {"dataset": d, "version": v} for n, (d, v) in enumerate(versions)}
    if follow is not None:
        inputs["g"] = follow
    names = sorted(inputs)
    steps = [_rank(names[0])] if len(names) == 1 else _compared(*names)
    return _derived(rig, {"inputs": inputs, "steps": steps})


def test_saved_frame_timing_uses_fixed_input_after_its_file_expires(rig):
    from tests.apis.v2.test_saved_frame_reference import reference_client

    base = _base(rig)
    original = _build(rig, base).json()["id"]
    derived = _fixed_derive(rig, (base, original))
    held = _build(rig, derived).json()
    window = rig.client.get(f"/v2/datasets/{base}").json()["definition"]["window"]
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        original,
    )
    client = reference_client(rig.store)
    route = f"/internal/presentation/datasets/{derived}/versions/{held['id']}/reference"
    headers = service_headers("refresh")
    response = client.get(route, params={"expand": "timing"}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "dataset": derived,
        "version": held["id"],
        "timing": {"window": window, "periods": [held["resolved_periods"]["period"]]},
    }
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'test', 'test')",
        original,
    )
    gone = client.get(route, params={"expand": "timing"}, headers=headers)
    assert (gone.status_code, gone.json()["code"]) == (410, "version_withdrawn")


def _operations() -> list[tuple]:
    return sorted(_sql("SELECT dataset, state FROM datasets.operation WHERE kind = 'build'"))


@pytest.mark.parametrize(
    ("limit", "rows", "headers", "status", "code"),
    [
        pytest.param("CEILING_ROWS", 200, _SIGNED_IN, 201, None, id="ceiling-last-allowed"),
        pytest.param("CEILING_ROWS", 201, _SIGNED_IN, 422, "too_many_rows", id="ceiling-refused"),
        pytest.param("ANONYMOUS_ROWS", 200, {}, 201, None, id="anonymous-last-allowed"),
        pytest.param("ANONYMOUS_ROWS", 201, {}, 401, "unauthenticated", id="anonymous-refused"),
    ],
)
def test_a_fixed_only_derive_is_admitted_by_its_stored_rows_at_each_tier(
    rig, monkeypatch: pytest.MonkeyPatch, limit, rows, headers, status, code
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, rows)
    fixed = _fixed_derive(rig, (base, first))
    monkeypatch.setattr(v2_jobs, limit, 200)

    response = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_JSON, **headers}
    )

    assert response.status_code == status, response.text
    if code is not None:
        assert response.json()["code"] == code
        assert (fixed, "done") not in _operations()


def test_a_rebuild_is_admitted_by_the_input_versions_its_version_recorded(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """The recorded input sits over the anonymous cap while the followed dataset's current
    estimate sits under it: route 8 counts what the worker's recheck counts."""
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    built = _build(rig, following)
    assert built.status_code == 201, built.text
    assert built.json()["inputs"] == {"aid": first}
    _stored_rows(first, 201)
    monkeypatch.setattr(v2_jobs, "ANONYMOUS_ROWS", 200)
    monkeypatch.setattr(v2_jobs, "sync_estimate", lambda *a, **k: Estimate(rows=50, requests=1))
    before = _operations()

    refused = _build(rig, following, built.json()["id"])

    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated"), refused.text
    assert _operations() == before


def test_a_fixed_derive_to_build_again_is_priced_over_its_recorded_inputs(rig, monkeypatch):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    built = _build(rig, following)
    assert built.status_code == 201, built.text
    recorded = built.json()["id"]
    fixed = _fixed_derive(rig, (following, recorded))
    _stored_rows(built.json()["inputs"]["aid"], 30)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        recorded,
    )
    # A fresh build of the follower would exceed the cap. Its recorded input is still fresh.
    monkeypatch.setattr(v2_jobs, "ANONYMOUS_ROWS", 200)
    monkeypatch.setattr(v2_jobs, "sync_estimate", lambda *a, **k: Estimate(rows=201, requests=1))
    assert tree_estimate(following, deps=rig.deps, store=rig.store).estimate.rows == 201
    assert tree_estimate(fixed, deps=rig.deps, store=rig.store).estimate == Estimate(
        rows=30, requests=0
    )

    created = _build(rig, fixed)

    assert created.status_code == 201, created.text
    assert created.json()["inputs"] == {"f0": recorded}
    assert _sql(
        "SELECT estimate_requests FROM datasets.operation "
        "WHERE kind = 'build' AND dataset = %s AND request_identity->>'mode' = %s",
        following,
        f"rebuild:{recorded}",
    ) == [(0,)]


class _Held(list):
    """Route 8's inline runs, each waiting on its seat's thread until the test sets `go`."""

    def __init__(self) -> None:
        super().__init__()
        self.go = threading.Event()


def _held_inline(rig, monkeypatch: pytest.MonkeyPatch) -> _Held:
    """Hold each inline build route 8 starts before it does any work (`_inline_build`)."""
    held, build = _Held(), builds._inline_build

    def held_build(runtime, run) -> None:
        held.append(run)
        assert held.go.wait(60)
        build(runtime, run)

    monkeypatch.setattr(builds, "_inline_build", held_build)
    return held


def _waiting_post(rig, dataset_id: str, headers: dict[str, str]) -> Callable[[], Response]:
    """Post a version request with the default wait on a thread of its own, under the test's
    bound release, once its inline run is held (`_held_inline`), and return a call that joins
    the thread and gives the response."""
    answers: list[Response] = []

    def post() -> None:
        answers.append(
            rig.client.post(f"/v2/datasets/{dataset_id}/versions", content="{}", headers=headers)
        )

    thread = threading.Thread(target=contextvars.copy_context().run, args=(post,))
    thread.start()

    def answer() -> Response:
        thread.join(60)
        [response] = answers
        return response

    return answer


def _first_held(held: _Held):
    deadline = time.monotonic() + 30
    while not held:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return held[0]


def _run_held(rig, held: _Held) -> None:
    """Let the held inline runs go on, and wait for the first one's job to end."""
    run = held[0]
    held.go.set()
    deadline = time.monotonic() + 30
    while rig.runtime.job_store.get(run.job.id).status not in ("succeeded", "failed"):
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_signed_in_caller_joining_an_anonymous_callers_job_gets_its_result(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """The job holds no tier: its recheck applies the ceiling alone, while an anonymous caller
    over the cap is refused at route 8."""
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, 150)
    fixed = _fixed_derive(rig, (base, first))
    monkeypatch.setattr(v2_jobs, "ANONYMOUS_ROWS", 200)
    held = _held_inline(rig, monkeypatch)
    started = _waiting_post(rig, fixed, _JSON)
    run = _first_held(held)
    # The input grows past the anonymous cap before the attempt runs.
    _stored_rows(first, 250)

    refused = rig.client.post(f"/v2/datasets/{fixed}/versions", content="{}", headers=_JSON)
    joined = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_NO_WAIT, **_SIGNED_IN}
    )
    _run_held(rig, held)
    built = started()

    assert built.status_code == 201, built.text
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
    assert joined.json()["id"] == run.job.id
    assert rig.runtime.job_store.get(run.job.id).status == "succeeded"


@pytest.mark.parametrize(
    ("headers", "rows", "ended"),
    [
        pytest.param({}, 200, None, id="guest-at-the-cap"),
        pytest.param({}, 201, "service_unavailable", id="guest-past-the-cap"),
        pytest.param(_SIGNED_IN, 201, None, id="signed-in"),
    ],
)
def test_a_worker_build_started_for_a_guest_keeps_to_the_guests_cap(
    rig, monkeypatch: pytest.MonkeyPatch, headers, rows, ended
):
    """The input grows after route 8 priced it. The guest's next request reads the new price
    and is refused by it."""
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, 150)
    fixed = _fixed_derive(rig, (base, first))
    monkeypatch.setattr(v2_jobs, "ANONYMOUS_ROWS", 200)
    _with_budget(rig, 100)

    def ask() -> Response:
        return rig.client.post(
            f"/v2/datasets/{fixed}/versions",
            content="{}",
            headers={**_JSON, **headers, "Prefer": "wait=1"},
        )

    queued = ask()
    assert queued.status_code == 202, queued.text
    _stored_rows(first, rows)
    _deliver(rig, queued.json()["id"])

    job = rig.runtime.job_store.get(queued.json()["id"])
    assert (job.problem or {}).get("code") == ended
    assert job.status == ("failed" if ended else "succeeded")
    if ended:
        refused = ask()
        assert (refused.status_code, refused.json()["params"]) == (
            401,
            {"rows_estimated": 201, "cap": 200},
        )


def test_a_signed_in_caller_whose_joined_guest_build_outgrew_the_guests_cap_builds_it_by_asking_again(
    rig, monkeypatch: pytest.MonkeyPatch
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, 150)
    fixed = _fixed_derive(rig, (base, first))
    monkeypatch.setattr(v2_jobs, "ANONYMOUS_ROWS", 200)
    _with_budget(rig, 100)

    def ask(headers: dict[str, str]) -> str:
        answer = rig.client.post(
            f"/v2/datasets/{fixed}/versions", content="{}", headers={**_JSON, **headers}
        )
        assert answer.status_code == 202, answer.text
        return answer.json()["id"]

    shared = ask({"Prefer": "wait=1"})
    assert ask({**_NO_WAIT, **_SIGNED_IN}) == shared
    _stored_rows(first, 201)
    failed = _deliver(rig, shared)
    again = ask({**_NO_WAIT, **_SIGNED_IN})

    assert (failed.status, failed.problem["action"]) == ("failed", "retry")
    assert again != shared
    assert _deliver(rig, again).status == "succeeded"


def test_an_inline_attempt_grown_past_the_sync_budget_fails_for_a_retry(
    rig, monkeypatch: pytest.MonkeyPatch
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, 150)
    fixed = _fixed_derive(rig, (base, first))
    _with_budget(rig, 200)
    held = _held_inline(rig, monkeypatch)
    started = _waiting_post(rig, fixed, {**_JSON, **_SIGNED_IN})
    run = _first_held(held)
    _stored_rows(first, 250)

    _run_held(rig, held)
    answered = started()
    job = run.job
    again = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_NO_WAIT, **_SIGNED_IN}
    )

    # The waiting request answers the failure its attempt stored.
    assert (answered.status_code, answered.json()["code"]) == (503, "service_unavailable")
    problem = rig.runtime.job_store.get(job.id).problem
    assert (problem["status"], problem["code"], problem["action"]) == (
        503,
        "service_unavailable",
        "retry",
    )
    # The caller's retry is admitted again and goes to the worker.
    assert again.status_code == 202, again.text
    assert again.json()["id"] != job.id
    assert again.json()["status"] == "queued"


def test_a_derived_build_whose_input_outlives_the_wait_hands_both_jobs_off(
    rig, monkeypatch: pytest.MonkeyPatch
):
    """The input build runs inline in the derived job's slot and keeps adding rows past the
    request's wait: it hands its own job off, and the derived job, finding that job live, hands
    itself off to wait on it, with the caller one job short of the queue cap. Neither job fails or spends an attempt."""
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    started = threading.Event()
    others = [f"spec_{n:032d}" for n in range(CALLER_QUEUED_MAX - 1)]
    for other in others:
        _queued(rig, other, _SIGNED_IN["x-dfo-caller"])

    def build(**kwargs):
        started.set()
        give_up = time.monotonic() + 10
        while time.monotonic() < give_up:
            kwargs["progress"].add(0)
            time.sleep(0.02)
        raise AssertionError("the input build was never stopped")

    monkeypatch.setattr(v2_jobs, "build_and_publish", build)

    accepted = rig.client.post(
        f"/v2/datasets/{following}/versions",
        content="{}",
        headers={**_JSON, **_SIGNED_IN, "Prefer": "wait=1"},
    )
    _wait_until(lambda: rig.builds_running == 0)

    assert accepted.status_code == 202, accepted.text
    assert accepted.json()["status"] == "queued"
    assert started.is_set()
    rows = _sql(
        "SELECT dataset, id = %s, state, attempt_count - deferrals, dispatched_at IS NOT NULL, "
        "problem FROM datasets.operation WHERE kind = 'build' AND dataset <> ALL(%s) "
        "ORDER BY dataset",
        accepted.json()["id"],
        others,
    )
    assert rows == sorted(
        [(base, False, "pending", 0, True, None), (following, True, "pending", 0, False, None)]
    )
    waiting = rig.runtime.job_store.get(accepted.json()["id"])
    assert rig.runtime.job_store.get(waiting.waiting_on).dataset == base


@pytest.mark.parametrize("cause", ["full-ledger", "release-swap", "built-elsewhere"])
def test_an_anonymous_derived_build_deferred_for_its_input_waits_on_the_background_queue(
    rig, monkeypatch: pytest.MonkeyPatch, cause
):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    ledger = ByteLedger.single(rig.deps.settings.materialise_build_charge_bytes)
    monkeypatch.setattr(rig.deps, "materialise_ledger", ledger)
    holding, done = threading.Event(), threading.Event()

    def hold() -> None:
        if cause == "release-swap":
            held = ledger.exclusive()
        else:
            held = ledger.try_reserve(ledger.budget, caller=CallerClass.outside)
            assert held is not None
        with held:
            holding.set()
            done.wait(60)

    if cause == "built-elsewhere":
        _queued(rig, base, "user:" + "c" * 32)
    builds = "SELECT coalesce(sum(count), 0)::int FROM datasets.daily_count WHERE class = 'build'"
    [(counted,)] = _sql(builds)
    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert holding.wait(30)
        accepted = rig.client.post(
            f"/v2/datasets/{following}/versions",
            content="{}",
            headers={**_JSON, "Prefer": "wait=4"},
        )
    finally:
        done.set()
        holder.join()

    assert accepted.status_code == 202, accepted.text
    derived_job = rig.runtime.job_store.get(accepted.json()["id"])
    input_job = rig.runtime.job_store.get(derived_job.waiting_on)
    assert (derived_job.status, derived_job.priority, derived_job.deferrals) == (
        "queued",
        "background",
        1,
    )
    assert derived_job.dispatched_at is None
    assert (input_job.dataset, input_job.status) == (base, "queued")
    if cause != "built-elsewhere":
        assert input_job.priority == "background"
        assert (rig.tasks.enqueued, rig.tasks.queues) == ([(input_job.id, 1)], ["background"])
    assert _deliver(rig, input_job.id).status == "succeeded"
    assert _deliver(rig, derived_job.id).status == "succeeded"
    # The caller asked for one build: its hand-off and its input's build are not counted.
    assert _sql(builds) == [(counted + 1,)]


def test_a_derived_build_deferred_for_its_input_meets_its_callers_queue_cap(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    _queued(rig, base, "user:" + "c" * 32)
    for n in range(CALLER_QUEUED_MAX):
        _queued(rig, f"spec_{n:032d}", _SIGNED_IN["x-dfo-caller"])

    refused = rig.client.post(
        f"/v2/datasets/{following}/versions", content="{}", headers={**_JSON, **_SIGNED_IN}
    )

    assert (refused.status_code, refused.json()["code"]) == (429, "rate_limited")
    assert _sql("SELECT state FROM datasets.operation WHERE dataset = %s", following) == [
        ("failed",)
    ]


def _asked_of_the_worker(rig, dataset_id: str):
    return rig.client.post(
        f"/v2/datasets/{dataset_id}/versions",
        content="{}",
        headers={**_JSON, **_SIGNED_IN, "Prefer": "wait=0"},
    )


@pytest.mark.parametrize(
    ("tree", "others", "status"),
    [
        ("followed", CALLER_QUEUED_MAX - 1, 202),
        ("followed", CALLER_QUEUED_MAX, 429),
        ("nested", CALLER_QUEUED_MAX - 1, 202),
        ("nested", CALLER_QUEUED_MAX, 429),
        ("expired", CALLER_QUEUED_MAX - 1, 202),
        ("expired", CALLER_QUEUED_MAX, 429),
        # The build reads its fresh input as it stands, so the queued job counts too.
        ("fresh", CALLER_QUEUED_MAX - 1, 429),
    ],
)
def test_a_build_sent_to_the_worker_leaves_its_queued_input_out_of_its_callers_cap(
    rig, tree, others, status
):
    """`others` queued jobs are of datasets the build does not read, and still count."""
    base, caller = _base(rig), _SIGNED_IN["x-dfo-caller"]
    mode = "latest"
    if tree == "expired":
        assert _build(rig, base).status_code == 201
        first = _latest(rig, base)
        derived = _fixed_derive(rig, (base, first))
        _sql(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            first,
        )
        mode = rebuild_mode(first)
    else:
        derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
        if tree == "fresh":
            assert _build(rig, derived).status_code == 201
        if tree != "followed":
            derived = _derived(rig, {"inputs": {"in": derived}, "steps": [_rank("in")]})
    needed = _queued(rig, base, "user:" + "d" * 32, mode=mode)
    for n in range(others):
        _queued(rig, f"spec_{n:032d}", caller)
    _sql("UPDATE datasets.operation SET caller = %s WHERE id = %s", caller, needed.id)

    answer = _asked_of_the_worker(rig, derived)

    assert answer.status_code == status, answer.text
    assert rig.runtime.job_store.get(needed.id).status == "queued"


def test_derived_builds_that_share_one_queued_input_still_count_against_each_other(rig):
    base = _base(rig)
    _queued(rig, base, _SIGNED_IN["x-dfo-caller"])
    derived = [
        _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid", f"top{n}")]})
        for n in range(CALLER_QUEUED_MAX + 1)
    ]

    answers = [_asked_of_the_worker(rig, dataset).status_code for dataset in derived]

    assert answers == [202] * CALLER_QUEUED_MAX + [429]


def _queued_past_the_limits(rig, dataset_id: str) -> None:
    """A queued worker build of the signed-in caller's, however many the caller has."""
    job = _queued(rig, dataset_id, "user:" + "d" * 32)
    caller = _SIGNED_IN["x-dfo-caller"]
    _sql("UPDATE datasets.operation SET caller = %s WHERE id = %s", caller, job.id)


def _derive_with_queued_inputs(rig, inputs: int) -> str:
    """A derived dataset that follows `inputs` derived datasets, each with a queued build of
    the signed-in caller's."""
    base = _base(rig)
    follows = {
        f"in{n}": _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid", f"top{n}")]})
        for n in range(inputs)
    }
    for dataset in follows.values():
        _queued_past_the_limits(rig, dataset)
    return _derived(rig, {"inputs": follows, "steps": [_rank("in0")]})


def test_a_callers_queued_builds_are_limited_in_all_with_those_a_build_waits_on(rig):
    """Four builds, four that follow them, and one that follows all eight. The next build
    follows the same eight, so `CALLER_QUEUED_MAX` alone would accept it."""
    base = _base(rig)

    def follow(names: list[str], step: str) -> str:
        inputs = {f"in{n}": name for n, name in enumerate(names)}
        return _derived(rig, {"inputs": inputs, "steps": [_rank("in0", step)]})

    lower = [follow([base], f"low{n}") for n in range(CALLER_QUEUED_MAX)]
    upper = [follow(lower, f"up{n}") for n in range(CALLER_QUEUED_MAX)]
    last, refused = (follow([*lower, *upper], step) for step in ("last", "refused"))

    accepted = [_asked_of_the_worker(rig, name).status_code for name in [*lower, *upper, last]]
    answer = _asked_of_the_worker(rig, refused)

    assert accepted == [202] * CALLER_QUEUED_TOTAL_MAX
    assert (answer.status_code, answer.json()["code"]) == (429, "rate_limited")


def test_a_hand_off_leaves_out_every_queued_input_of_the_build(rig):
    """The build waits on its first input alone, and the second is queued as well."""
    derived = _derive_with_queued_inputs(rig, 2)
    for n in range(CALLER_QUEUED_MAX - 1):
        _queued_past_the_limits(rig, f"spec_{n:032d}")

    accepted = rig.client.post(
        f"/v2/datasets/{derived}/versions",
        content="{}",
        headers={**_JSON, **_SIGNED_IN, "Prefer": "wait=4"},
    )

    assert accepted.status_code == 202, accepted.text
    job = rig.runtime.job_store.get(accepted.json()["id"])
    assert (job.status, job.deferrals) == ("queued", 1)
    assert job.waiting_on is not None


@pytest.mark.parametrize(("live", "status"), [(False, 503), (True, 202)])
def test_only_a_worker_insert_reads_the_inputs_and_a_failed_read_asks_for_a_retry(
    rig, monkeypatch, live, status
):
    base = _base(rig)
    if live:
        _queued(rig, base, "user:" + "c" * 32)

    def no_connection(*_args, **_kwargs):
        raise SpecRegistryUnavailable("no free connection")

    monkeypatch.setattr(builds, "input_builds", no_connection)

    answer = _asked_of_the_worker(rig, base)

    assert answer.status_code == status, answer.text
    if not live:
        problem = answer.json()
        assert (problem["code"], problem["action"]) == ("service_unavailable", "retry")


@pytest.mark.parametrize(
    ("rows", "prefer", "status"),
    [(200, {}, 201), (201, {"Prefer": "wait=0"}, 202)],
    ids=["inline", "queued"],
)
def test_a_fixed_only_derive_past_the_sync_budget_is_queued_not_inline(rig, rows, prefer, status):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, rows)
    fixed = _fixed_derive(rig, (base, first))
    _with_budget(rig, 200)

    response = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_JSON, **_SIGNED_IN, **prefer}
    )

    assert response.status_code == status, response.text
    # An inline build has run; a queued one waits for the worker, unclaimed.
    [(state,)] = _sql(
        "SELECT state FROM datasets.operation WHERE kind = 'build' AND dataset = %s", fixed
    )
    assert state == ("done" if status == 201 else "pending")


def test_wide_and_mixed_inputs_sum_and_an_expired_input_counts_its_rebuild(
    rig, monkeypatch: pytest.MonkeyPatch
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, 70)
    monkeypatch.setattr(v2_jobs, "sync_estimate", lambda *a, **k: Estimate(rows=50, requests=3))

    def cost(dataset_id: str):
        return tree_estimate(dataset_id, deps=rig.deps, store=rig.store)

    wide = _fixed_derive(rig, (base, first), (base, first))
    mixed = _fixed_derive(rig, (base, first), follow=base)
    assert cost(wide).estimate == Estimate(rows=140, requests=0)
    assert cost(mixed).estimate == Estimate(rows=120, requests=3)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", first
    )
    # Expired, the input counts the larger of its stored rows and its rebuild's estimate.
    assert cost(mixed).estimate == Estimate(rows=120, requests=6)
    _stored_rows(first, 10)
    assert cost(mixed).estimate == Estimate(rows=100, requests=6)


def test_a_fixed_input_without_a_row_count_is_never_built_inline(rig):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    _stored_rows(first, None)
    fixed = _fixed_derive(rig, (base, first))
    assert tree_estimate(fixed, deps=rig.deps, store=rig.store).uncounted

    queued = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_NO_WAIT, **_SIGNED_IN}
    )
    anonymous = _build(rig, fixed)

    assert queued.status_code == 202, queued.text
    assert queued.json()["status"] == "queued"
    assert anonymous.status_code == 202, anonymous.text
    assert anonymous.json()["id"] == queued.json()["id"]


def test_an_input_expiring_past_the_limit_after_admission_fails_the_job_and_builds_no_input(
    rig, monkeypatch: pytest.MonkeyPatch
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    fixed = _fixed_derive(rig, (base, first))
    _with_budget(rig, 1)
    accepted = rig.client.post(
        f"/v2/datasets/{fixed}/versions", content="{}", headers={**_NO_WAIT, **_SIGNED_IN}
    )
    assert accepted.status_code == 202, accepted.text
    # The input expires, and its rebuild would read past the ceiling.
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", first
    )
    monkeypatch.setattr(
        v2_jobs,
        "sync_estimate",
        lambda *a, **k: Estimate(rows=v2_jobs.CEILING_ROWS + 1, requests=1),
    )

    final = rig.run_worker(accepted.json()["id"])

    assert final.status == "failed"
    assert final.problem["code"] == "too_many_rows"
    assert _operations() == sorted([(base, "done"), (fixed, "failed")])


@pytest.mark.parametrize("order", ["fails-after-defer", "fails-before-defer"])
def test_a_derived_job_woken_by_a_failed_input_fails_with_its_problem_and_builds_no_second(
    rig, monkeypatch: pytest.MonkeyPatch, order
):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    input_job = _queued(rig, base, "user:" + "b" * 32)
    derived_job = _queued(rig, following, "user:" + "c" * 32)
    problem = {"status": 422, "code": "too_many_rows", "action": "fix", "detail": "Input big."}

    def fail_input() -> None:
        queued = rig.runtime.job_store.get(input_job.id)
        claimed = rig.runtime.job_store.claim(
            input_job.id, submission_count=queued.submission_count
        )
        rig.runtime.job_store.fail(input_job.id, attempt=claimed.attempt_count, problem=problem)

    if order == "fails-before-defer":
        defer = rig.runtime.job_store.defer

        def failing_first(*args, **kwargs):
            fail_input()
            return defer(*args, **kwargs)

        monkeypatch.setattr(rig.runtime.job_store, "defer", failing_first)
        deferred = _deliver(rig, derived_job.id)
        monkeypatch.setattr(rig.runtime.job_store, "defer", defer)
    else:
        deferred = _deliver(rig, derived_job.id)
        fail_input()
    assert (deferred.state, deferred.waiting_on) == ("pending", input_job.id)

    final = _deliver(rig, derived_job.id)

    assert final.status == "failed"
    assert (final.problem["code"], final.problem["detail"]) == ("too_many_rows", "Input big.")
    assert _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", base) == [(1,)]


@pytest.mark.parametrize("restored", [False, True], ids=["native", "mapped"])
def test_a_withdrawn_fixed_input_answers_its_410(rig, restored):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    if restored:
        old, cv = _old_pair(rig, base, first)
        fixed = _restore_rank(rig, {"dataset": old, "version": cv})
    else:
        fixed = _fixed_derive(rig, (base, first))
    _take_down(rig, first)

    built = _build(rig, fixed)

    assert built.status_code == 410, built.text
    assert built.json()["code"] == "version_withdrawn"


@pytest.mark.parametrize("form", ["derive", "restore"])
def test_a_derive_over_a_derive_whose_fixed_input_is_withdrawn_answers_its_410(rig, form):
    """The build of a live derive over a derive whose fixed input is withdrawn answers the
    withdrawal's `410`, and route 5 refuses a derive of that tree, and a restore of the
    stored one, with the same `410` at the input whose tree holds it."""
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    inner = _fixed_derive(rig, (base, first))
    derive = {"inputs": {"aid": inner}, "steps": [_rank("aid")]}
    outer = _derived(rig, derive)
    stored = rig.client.get(f"/v2/datasets/{outer}").json()["definition"]
    _take_down(rig, first)

    built = _build(rig, outer)
    body = {"derive": derive} if form == "derive" else {"id": outer, "definition": stored}
    posted = rig.client.post("/v2/datasets", json=body)

    assert (built.status_code, built.json()["code"]) == (410, "version_withdrawn"), built.text
    problem = posted.json()
    assert (posted.status_code, problem["code"]) == (410, "version_withdrawn"), posted.text
    pointer = "/derive/inputs/aid" if form == "derive" else "/definition/inputs/aid"
    assert problem["pointer"] == pointer


def test_a_fixed_input_withdrawn_while_the_build_reads_it_answers_its_410(
    rig, monkeypatch: pytest.MonkeyPatch
):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    fixed = _fixed_derive(rig, (base, first))
    build_derived = v2_jobs.build_derived

    def taken_down_first(**kwargs):
        _take_down(rig, first)
        return build_derived(**kwargs)

    monkeypatch.setattr(v2_jobs, "build_derived", taken_down_first)

    built = _build(rig, fixed)

    assert built.status_code == 410, built.text
    assert built.json()["code"] == "version_withdrawn"


def _mark_stale(rig, before, *, apply: int | None = None, **selection) -> int:
    return run_mark_stale(
        rig.store,
        selection=Selection(**selection),
        before=before,
        apply=apply,
        backlog_max=20,
    )


def _clock():
    [(now,)] = _sql("SELECT clock_timestamp()")
    return now


def _stale_at(dataset_id: str):
    [(stale_at,)] = _sql(
        "SELECT stale_at FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id
    )
    return stale_at


def _faulty_growth(rig, monkeypatch: pytest.MonkeyPatch, base: str) -> tuple[str, str]:
    """A growth dataset whose head was stored with no rows, as a faulty image stores it, and
    that version's id. Builds after this return compute the rows."""
    grown = {"as": "grown", "op": "growth", "input": "aid", "period": {"to": 2016}}
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [grown]})
    compute = derived_build.compute_plan

    def without_rows(*args, then, **kwargs):
        def emptied(computed):
            frame = computed.evaluation.frame
            table = frame.table.slice(0, 0).drop_columns(["status"])
            empty = build_frame_from_arrow(
                table, role_keys=frame_entity_columns(table.column_names)
            )
            evaluation = dataclasses.replace(computed.evaluation, frame=empty)
            return then(dataclasses.replace(computed, evaluation=evaluation))

        return compute(*args, then=emptied, **kwargs)

    with monkeypatch.context() as faulty:
        faulty.setattr(derived_build, "compute_plan", without_rows)
        created = _build(rig, derived)
    assert created.status_code == 201, created.text
    assert created.json()["coverage"]["rows"] == 0
    return derived, created.json()["id"]


@pytest.mark.parametrize(
    ("selection", "marks_base"),
    [
        pytest.param({"operations": ["growth"]}, False, id="operation"),
        pytest.param({"variables": ["MalariaGrantDisbursements"]}, True, id="base"),
    ],
)
def test_a_growth_stored_empty_is_built_again_after_the_mark_and_its_old_version_still_opens(
    rig, monkeypatch: pytest.MonkeyPatch, selection, marks_base
):
    base = _base(rig)
    derived, empty = _faulty_growth(rig, monkeypatch, base)
    input_version = _latest(rig, base)
    unmarked = _build(rig, derived)
    before = _clock()

    planned = _mark_stale(rig, before, **selection)
    untouched = _stale_at(derived)
    marked = _mark_stale(rig, before, apply=2, **selection)

    assert (unmarked.status_code, unmarked.json()["id"]) == (200, empty)
    assert (planned, untouched) == (0, None)
    assert marked == (2 if marks_base else 1)
    assert (_stale_at(base) is not None) is marks_base
    if marks_base:
        # Another request builds the base first, to the rows it had.
        assert _build(rig, base).json()["id"] == input_version
        assert _stale_at(base) is None
    rebuilt = _build(rig, derived)
    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == _latest(rig, derived) != empty
    assert rebuilt.json()["inputs"] == {"aid": input_version}
    assert [row["value"] for row in rebuilt.json()["preview"]] == [1000.0]
    assert _stale(rig, derived) is False
    old = rig.client.get(f"/v2/datasets/{derived}/versions/{empty}/data?format=json")
    assert (old.status_code, old.json()["items"]) == (200, [])
    # What was built after the instant is left alone.
    assert _mark_stale(rig, before, apply=0, **selection) == 0


def test_a_new_mark_replaces_an_older_one_and_a_build_begun_before_it_does_not_clear_it(rig):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    _sql(_STALE_MARK, base)
    older = _stale_at(base)
    job = _queued(rig, base, "signed-in")
    claimed = rig.runtime.job_store.claim(job.id, submission_count=job.submission_count)
    before = _clock()

    assert _mark_stale(rig, before, apply=1, sources=["OECD_DAC2A"]) == 1
    newer = _stale_at(base)
    run_build_job(
        job=claimed,
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )

    assert older < claimed.claimed_at < before <= newer
    assert rig.runtime.job_store.get(job.id).state == "done"
    assert _stale_at(base) == newer
    assert _build(rig, base).status_code != 200
    assert _stale_at(base) is None


def test_a_mark_reaches_followers_and_live_readers_and_a_cut_run_goes_on(
    rig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    base = _base(rig)
    follower = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    outer = _derived(rig, {"inputs": {"inner": follower}, "steps": [_rank("inner")]})
    assert _build(rig, outer).status_code == 201
    fixed = _derived(
        rig,
        {
            "inputs": {"aid": {"dataset": base, "version": _latest(rig, base)}},
            "steps": [_rank("aid")],
        },
    )
    assert _build(rig, fixed).status_code == 201
    for slot in (0, 1):
        _sql(
            "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
            "VALUES (%s, 'share', %s)",
            _latest(rig, outer),
            f"share-a:{slot}",
        )
    before = _clock()
    shape = {"variables": ["MalariaGrantDisbursements"]}
    capsys.readouterr()

    _mark_stale(rig, before, **shape)
    line, _ = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    with pytest.raises(mark_stale.MarkRefused):
        _mark_stale(rig, before, apply=2, **shape)
    refused = [_stale_at(dataset) for dataset in (base, follower, outer)]
    monkeypatch.setattr(mark_stale, "BATCH", 1)
    write, written = v2_versions.mark_heads_stale, []

    def cut(tx, batch, **kwargs):
        if written:
            raise RuntimeError("cut short")
        written.extend(batch)
        return write(tx, batch, **kwargs)

    with monkeypatch.context() as cut_short:
        cut_short.setattr(v2_versions, "mark_heads_stale", cut)
        with pytest.raises(RuntimeError):
            _mark_stale(rig, before, apply=3, **shape)
    kept = _stale_at(written[0])

    counts = ("heads", "selected", "derived", "live_shares", "live_rebuilds")
    assert [line[name] for name in counts] == [3, 1, 2, 1, 1]
    assert refused == [None, None, None]
    assert _mark_stale(rig, before, apply=2, **shape) == 2
    assert None not in [_stale_at(dataset) for dataset in (base, follower, outer)]
    assert _stale_at(written[0]) == kept is not None
    assert _stale_at(fixed) is None


def test_a_mark_before_a_later_instant_than_now_is_refused(rig):
    with pytest.raises(mark_stale.MarkRefused):
        _mark_stale(rig, _clock() + timedelta(hours=1), apply=0)


def test_a_dry_run_counts_empty_heads_without_writing_or_locking_and_empty_marks_only_those(
    rig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    base = _base(rig)
    growth, _ = _faulty_growth(rig, monkeypatch, base)
    ranked = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    uncounted = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid", "other")]})
    for dataset in (ranked, uncounted):
        assert _build(rig, dataset).status_code in (200, 201)
    _stored_rows(_latest(rig, ranked), 0)
    _stored_rows(_latest(rig, uncounted), None)
    assert _build(rig, base).status_code in (200, 201)
    _stored_rows(_latest(rig, base), 0)
    _sql(
        "UPDATE datasets.v2_version SET manifest = jsonb_set(manifest, "
        "'{trace,resolved_stat_vars,0,stat_type}', '\"growthRate\"') WHERE id = %s",
        _latest(rig, base),
    )
    before = _clock()
    settings: list[tuple] = []
    read = v2_versions.built_heads

    def watched(tx, **kwargs):
        row = tx.fetch_one(
            "SELECT current_setting('transaction_read_only') AS read_only, "
            "current_setting('statement_timeout') AS statement, "
            "current_setting('lock_timeout') AS lock"
        )
        settings.append((row["read_only"], row["statement"], row["lock"]))
        return read(tx, **kwargs)

    monkeypatch.setattr(v2_versions, "built_heads", watched)
    capsys.readouterr()

    _mark_stale(rig, before, sources=["another-source"])
    out = capsys.readouterr().out
    planned, counted = [json.loads(text) for text in out.splitlines()]
    unknown = []
    for odd in ("'\"0\"'", "'null'"):
        _sql(
            "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{coverage,rows}', "
            f"{odd}) WHERE id = %s",
            _latest(rig, uncounted),
        )
        planned_odd = mark_stale.plan(rig.store, selection=Selection(), before=before)
        unknown.append(planned_odd.empty.unknown)
    unjudged = []
    for manifest in (
        "manifest #- '{trace,resolved_stat_vars,0,stat_type}'",
        "NULL",
    ):
        _sql(
            f"UPDATE datasets.v2_version SET manifest = {manifest} WHERE id = %s",
            _latest(rig, base),
        )
        counts_now = mark_stale.plan(rig.store, selection=Selection(), before=before).empty
        unjudged.append((counts_now.growth_rate_base, counts_now.growth_rate_unknown))
    marked = _mark_stale(rig, before, apply=1, operations=["growth"], empty=True)
    rest = _mark_stale(rig, before, apply=2, empty=True)

    assert planned["heads"] == 0
    assert counted["event"] == "datasets_empty_heads_counted"
    counts = ("total", "growth_operation", "growth_rate_base", "unknown", "withdrawn")
    assert [counted[name] for name in counts] == [3, 1, 1, 1, 0]
    assert unknown == [1, 1]
    assert counted["growth_rate_unknown"] == 0
    assert unjudged == [(0, 1), (0, 1)]
    assert "spec_" not in out
    assert set(settings) == {("on", "10s", "1s")}
    assert (marked, rest) == (1, 2)
    assert None not in (_stale_at(growth), _stale_at(ranked), _stale_at(base))
    assert _stale_at(uncounted) is None


@pytest.mark.parametrize("block", ["stands", "lifted"])
def test_a_mark_leaves_a_taken_down_head_withdrawn_and_counts_it(
    rig, monkeypatch: pytest.MonkeyPatch, block
):
    base = _base(rig)
    growth, empty = _faulty_growth(rig, monkeypatch, base)
    _take_down(rig, empty)
    if block == "lifted":
        with rig.store.transaction() as tx:
            dataset_blocks.lift(tx, growth, lifted_by="test", reason="corrected")
    # The mark of the takedown, cleared as a rebuild to the withdrawn rows clears it.
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL WHERE dataset_id = %s", growth)
    before = _clock()

    own = mark_stale.plan(rig.store, selection=Selection(operations=("growth",)), before=before)
    wide = mark_stale.plan(rig.store, selection=Selection(), before=before)
    marked = _mark_stale(rig, before, apply=0, operations=["growth"], empty=True)
    answered = _build(rig, growth)

    lifted = block == "lifted"
    assert (own.dataset_ids, own.blocked, own.withdrawn) == ([], not lifted, lifted)
    assert (own.blocked_stale, own.withdrawn_stale) == (0, 0)
    # The mark on the base makes the withdrawn head that follows it stale. A block refuses its build
    # and it answers nothing now, so it counts only without one.
    assert (wide.dataset_ids, wide.blocked, wide.withdrawn) == ([base], not lifted, lifted)
    assert (wide.blocked_stale, wide.withdrawn_stale) == (0, lifted)
    assert (wide.empty.total, wide.empty.growth_operation, wide.empty.withdrawn) == (0, 0, 1)
    assert (marked, _stale_at(growth)) == (0, None)
    assert (answered.status_code, answered.json()["code"]) == (410, "version_withdrawn")


def test_a_mark_leaves_a_blocked_dataset_that_serves_a_clean_version(
    rig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Its takedown was of an older version, so it answers with the latest until it is stale, and
    then with the block's `410`. A dataset derived from it is refused with it. After the lift the
    same command marks both."""
    base = _base(rig)
    growth, empty = _faulty_growth(rig, monkeypatch, base)
    _sql(_STALE_MARK, growth)
    assert _build(rig, growth).status_code == 201
    outer = _derived(rig, {"inputs": {"inner": growth}, "steps": [_rank("inner")]})
    assert _build(rig, outer).status_code == 201
    _sql(
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
        "VALUES (%s, 'share', 'share-a:0')",
        _latest(rig, outer),
    )
    before = _clock()
    planned = mark_stale.plan(rig.store, selection=Selection(operations=("growth",)), before=before)
    _take_down(rig, empty)

    own = mark_stale.plan(rig.store, selection=Selection(operations=("growth",)), before=before)
    wide = mark_stale.plan(rig.store, selection=Selection(), before=before)
    _sql(_STALE_MARK, growth)
    one_stale = mark_stale.plan(rig.store, selection=Selection(), before=before)
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL WHERE dataset_id = %s", growth)
    capsys.readouterr()
    # A block set after the plan is read again before the marks.
    with monkeypatch.context() as late:
        late.setattr(mark_stale, "plan", lambda *args, **kwargs: planned)
        marked = _mark_stale(rig, before, apply=2, operations=["growth"])
    late_line = json.loads(capsys.readouterr().out)
    served = [_build(rig, dataset).status_code for dataset in (growth, outer)]
    marked_base = _mark_stale(rig, before, apply=1)
    refused = _build(rig, growth)
    with rig.store.transaction() as tx:
        dataset_blocks.lift(tx, growth, lifted_by="test", reason="corrected")
    after_lift = _mark_stale(rig, before, apply=2, operations=["growth"])

    assert planned.dataset_ids == sorted([growth, outer])
    assert (own.dataset_ids, own.blocked, own.blocked_stale, own.withdrawn) == ([], 2, 0, 0)
    assert (wide.dataset_ids, wide.blocked, wide.blocked_stale) == ([base], 2, 2)
    assert one_stale.blocked_stale == 1
    assert (late_line["marked"], late_line["blocked_since_plan"]) == (0, 2)
    # The daily passes queue no build a block refuses.
    assert (wide.live_shares, wide.live_rebuilds) == (1, 0)
    assert (marked, served) == (0, [200, 200])
    assert marked_base == 1
    assert (refused.status_code, refused.json()["code"]) == (410, "version_withdrawn")
    assert after_lift == 2
    assert _build(rig, growth).status_code in (200, 201)


def test_a_head_withdrawn_or_locked_after_the_plan_is_not_marked(
    rig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    base = _base(rig)
    ranked, withdrawn = (
        _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid", name)]})
        for name in ("top", "other")
    )
    for dataset in (ranked, withdrawn):
        assert _build(rig, dataset).status_code in (200, 201)
    before = _clock()
    planned = mark_stale.plan(rig.store, selection=Selection(), before=before)
    monkeypatch.setattr(mark_stale, "plan", lambda *args, **kwargs: planned)
    _take_down(rig, _latest(rig, withdrawn))
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL WHERE dataset_id = %s", withdrawn)
    capsys.readouterr()

    held = connect_live()
    try:
        held.cursor().execute(
            "SELECT 1 FROM datasets.v2_dataset WHERE dataset_id = %s FOR UPDATE", (ranked,)
        )
        with pytest.raises(mark_stale.HeadsLocked):
            _mark_stale(rig, before, apply=3)
        while_held = (_stale_at(base) is not None, _stale_at(ranked))
    finally:
        # A close alone doesn't wait for the server to release the lock.
        held.rollback()
        held.close()
    line = json.loads(capsys.readouterr().out)
    again = _mark_stale(rig, before, apply=3)

    assert len(planned.dataset_ids) == 3
    assert (line["marked"], line["locked"]) == (1, 1)
    assert while_held == (True, None)
    assert again == 1
    assert _stale_at(ranked) is not None
    assert _stale_at(withdrawn) is None


def test_the_plan_counts_heads_without_a_source_and_those_over_the_anonymous_rows(rig):
    base = _base(rig)
    ranked = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    assert _build(rig, ranked).status_code == 201
    _stored_rows(_latest(rig, base), 300_001)
    _sql("DELETE FROM datasets.head_source WHERE dataset_id = %s", base)

    planned = mark_stale.plan(rig.store, selection=Selection(), before=_clock())

    assert len(planned.dataset_ids) == 2
    assert (planned.without_source, planned.over_anonymous_rows) == (1, 2)


def _csv_names(rig, facts: dict, *, column: str = "stat_var_label") -> dict[str, str]:
    """The `column` of each variable in the CSV of the version of `facts`, its name, by its id."""
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, facts["id"])
    with rig.runtime.files.open(*file_location(version, "csv")) as source:
        rows = csv.DictReader(io.StringIO(source.read().decode("utf-8-sig")))
        return {row["stat_var"]: row[column] for row in rows}


@pytest.mark.parametrize(
    ("member", "kept"),
    [("variables", False), ("variables", True), ("amounts", False), ("amounts", True)],
)
def test_a_build_that_gives_a_version_again_states_what_its_variables_are_amounts_in(
    rig, member, kept
):
    """What is declared for a series can change while the rows do not, also of one that is kept."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000})
    ratio = {"as": "ratio", "op": "share", "input": "aid", "of": "total", "by": "recipient"}
    both = {"as": "both", "op": "join", "input": "part", "of": "ratio", "by": "recipient"}
    steps = [_SUM, _EACH_SHARE, {**ratio, "operation": "quotient"}, both]
    joined = _derived(rig, {"inputs": {"aid": base}, "steps": steps})
    assert _build(rig, joined).status_code == 201
    version_id = _latest(rig, joined)
    whole = _facts_of(version_id)
    variables = whole["build"]["variables"]
    assert [each["amount"]["prices"] for each in variables.values()] == ["current"] * 2
    before = {
        "variables": {
            ref: {**each, "amount": {"currency": "local", "prices": "not_known"}}
            for ref, each in variables.items()
        },
        "amounts": {**whole["build"]["amounts"], "prices": ["constant"]},
    }
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, %s, %s::jsonb) WHERE id = %s",
        ["build", member],
        json.dumps(before[member]),
        version_id,
    )
    if kept:
        _sql(
            "UPDATE datasets.v2_version SET kept_at = now(), expires_at = NULL WHERE id = %s",
            version_id,
        )
    _sql(_STALE_MARK, joined)
    assert _build(rig, joined).is_success

    assert _latest(rig, joined) == version_id
    assert _facts_of(version_id) == whole


def test_a_component_names_each_variable_that_a_calculation_wrote(rig, monkeypatch):
    """The rows, the axis, the legend and the picker of a drawing give the name of the step, also
    where a `join` has the rows of two and where a stored calculation wrote them."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000})
    first = _build(rig, base)
    assert first.status_code in (200, 201), first.text
    _sql(
        "UPDATE datasets.v2_version SET facts = facts || %s::jsonb WHERE id = %s",
        json.dumps({"title": "Gross disbursements"}),
        first.json()["id"],
    )
    ratio = {"as": "ratio", "op": "share", "input": "aid", "of": "total", "by": "recipient"}
    both = {"as": "both", "op": "join", "input": "part", "of": "ratio", "by": "recipient"}
    steps = [_SUM, _EACH_SHARE, {**ratio, "operation": "quotient"}, both]
    joined = _derived(rig, {"inputs": {"aid": base}, "steps": steps})
    kept = {"as": "kept", "op": "filter", "input": "stored"}
    kept |= {"where": {"column": "recipient", "in": ["country/GHA", "country/KEN"]}}
    over = _derived(rig, {"inputs": {"stored": joined}, "steps": [kept]})
    expected = {"Share of gross disbursements", "Gross disbursements per gross disbursements"}

    quotients = []
    for dataset in (joined, over):
        created = _build(rig, dataset)
        assert created.status_code == 201, created.text
        assert "build" not in created.json()
        first = min(expected)
        labels = {each["label"].partition(",")[0] for each in created.json()["series"]}
        assert labels == expected
        # A percentage and a quotient.
        assert created.json()["unit"] is None
        [(facts,)] = _sql(
            "SELECT facts FROM datasets.v2_version WHERE id = %s", created.json()["id"]
        )
        assert not stored_facts_errors(facts), stored_facts_errors(facts)
        quotients.append(facts["build"]["amounts"]["prices"])
        ids = {name: ref for ref, name in _csv_names(rig, created.json()).items()}
        assert ids.keys() == expected
        # The version over the stored one says what its variables are amounts in as well.
        stated = build_facts(facts).written_amounts
        assert stated.keys() == {bare_dcid(ref) for ref in ids.values()}
        assert facts["build"]["names"] == {bare_dcid(ref): name for name, ref in ids.items()}
        with rig.store.transaction() as tx:
            version = v2_versions.get_version(tx, created.json()["id"])
        assert version is not None
        with rig.runtime.request_scope():
            payload = version_payload(rig.runtime, version, kind="table", state={"select": {}})
            tier, name = file_location(version, "parquet")
            with rig.runtime.files.open(tier, name) as stream:
                view = frame_view(
                    stream,
                    version=version,
                    dimension="stat_var",
                    datasets=rig.store,
                    enrichment=rig.runtime.definition_deps().enrichment,
                )
        assert {row["stat_var_label"] for row in payload["rows"]} == expected
        assert set(view["labels"].values()) == expected
        by_unit = {(row["unit"], row["stat_var_label"]) for row in payload["rows"]}
        assert ("Percent", "Share of gross disbursements") in by_unit
        # The graph has no name for `Percent` here, so its word is not settled.
        assert {each["label"] for each in facts["build"]["units"]} == {"Ratio"}
        # The two sides of the quotient are in one unit, whose prices only its data state.
        assert {row["unit_label"] for row in payload["rows"]} == {"Percent", "Ratio"}
        assert {each["unit"] for each in created.json()["series"]} == {"Percent", "Ratio"}
        in_file = _csv_names(rig, created.json(), column="unit_label")
        assert set(in_file.values()) == {"Percent", "Ratio"}
        assert len(by_unit) == 2

    assert quotients == [["current"], ["current"]]
    # The drawing has the names that the version records, and reads no definition under it.
    monkeypatch.setattr(variable_names, "_read_lineage", None)
    state = {"select": {"intent": {"select": {"stat_var": f"dcid:{ids[first]}"}}}}
    revision = SimpleNamespace(id="comp_" + "0" * 26, revision=1, editing_state=state)
    with rig.runtime.request_scope():
        enrichment = rig.runtime.definition_deps().enrichment
        runtime = replace(rig.runtime, enrichment=enrichment)
        drawn = version_payload(runtime, version, kind="bar", state=state, revision=revision)
    assert {row["stat_var_label"] for row in drawn["rows"]} == {first}
    assert "names" not in drawn


def test_a_selection_of_a_calculated_variable_draws_it_on_a_later_version(rig):
    """Each version writes a step's rows under another id. A `join` has the rows of two steps, and a
    calculation over a stored one has the ids that the stored one wrote."""
    given = {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000}
    base, _ = _recipients(rig, given)
    ratio = {"as": "ratio", "op": "share", "input": "aid", "of": "total", "by": "recipient"}
    both = {"as": "both", "op": "join", "input": "part", "of": "ratio", "by": "recipient"}
    steps = [_SUM, _EACH_SHARE, {**ratio, "operation": "quotient"}, both]
    joined = _derived(rig, {"inputs": {"aid": base}, "steps": steps})
    kept = {"as": "kept", "op": "filter", "input": "stored"}
    kept |= {"where": {"column": "recipient", "in": ["country/GHA", "country/KEN"]}}
    over = _derived(rig, {"inputs": {"stored": joined}, "steps": [kept]})

    def drawn(version_id, variable):
        state = {"select": {"intent": {"select": {"stat_var": f"dcid:{variable}"}}}}
        with rig.store.transaction() as tx:
            version = v2_versions.get_version(tx, version_id)
        revision = SimpleNamespace(id="comp_" + "0" * 26, revision=1, editing_state=state)
        with rig.runtime.request_scope():
            payload = version_payload(
                rig.runtime, version, kind="bar", state=state, revision=revision
            )
        return {(row["stat_var"], row["value"]) for row in payload["rows"]}

    first = {dataset: _build(rig, dataset).json() for dataset in (joined, over)}
    _recipients(rig, {**given, "country/GHA": 5000})
    _sql("UPDATE datasets.v2_dataset SET stale_at = now(), head_kept_at = NULL")
    for dataset, before in first.items():
        after = _build(rig, dataset).json()
        ids = {name: ref for ref, name in _csv_names(rig, after).items()}
        old = _csv_names(rig, before)
        assert len(old) == 2 and not old.keys() & set(ids.values())
        for ref, name in old.items():
            own = drawn(after["id"], ids[name])
            assert drawn(after["id"], ref) == own and max(value for _, value in own) in (50, 0.5)
    with pytest.raises(ProblemError, match="binding_invalid"):
        drawn(after["id"], "ops_" + "0" * 32)


def test_a_card_of_ranks_says_so(rig):
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    every = {"period": "all", "per_period": True, "limit": "all", "output": "position"}
    placed = _derived(rig, {"inputs": {"aid": base}, "steps": [{**_rank("aid"), **every}]})
    where = {"column": "recipient", "in": ["country/GHA", "country/KEN"]}
    kept = {"as": "kept", "op": "filter", "input": "places", "where": where}
    over = _derived(rig, {"inputs": {"places": placed}, "steps": [kept]})
    created = _build(rig, over)
    assert created.status_code == 201, created.text
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, created.json()["id"])
    assert version is not None
    state = {"select": {"intent": {}}}
    revision = SimpleNamespace(id="comp_" + "0" * 26, revision=1, editing_state=state)

    def drawn():
        with rig.runtime.request_scope():
            return version_payload(rig.runtime, version, kind="bar", state=state, revision=revision)

    def values(payload):
        series = payload["chart"]["resolved_payload"]["component"]["series"]
        return [each["points"][0]["value"] for each in series]

    payload = drawn()
    assert payload["ordinal"] is payload["chart"]["resolved_payload"]["ordinal"] is True
    assert values(payload) == [1, 2]
    components = contract()["components"]["schemas"]
    drawing = components["ChartDrawing"]["properties"]["resolved_payload"]
    for each in (components["Component"]["properties"]["payload"], drawing):
        assert each["properties"]["ordinal"]["const"] is True


def test_a_card_on_a_calculation_and_its_files_state_the_prices_of_the_data_under_it(rig):
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    kept = {"as": "kept", "op": "filter", "input": "aid"}
    kept |= {"where": {"column": "recipient", "in": ["country/GHA"]}}
    created = _build(rig, _derived(rig, {"inputs": {"aid": base}, "steps": [kept]}))
    assert created.status_code == 201, created.text
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, created.json()["id"])
    assert version is not None

    state = {"select": {"intent": {}}}
    revision = SimpleNamespace(id="comp_" + "0" * 26, revision=1, editing_state=state)
    with rig.runtime.request_scope():
        runtime = replace(rig.runtime, enrichment=rig.runtime.definition_deps().enrichment)
        drawn = version_payload(runtime, version, kind="key_number", state=state, revision=revision)

    stated = {"currency": "USD", "prices": "current"}
    assert drawn["chart"]["resolved_payload"]["component"]["unit"] == stated
    assert drawn["chart"]["fact_summary"]["unit"] == stated
    assert {row["unit_label"] for row in drawn["rows"]} == {"Current US dollars"}
    assert set(_csv_names(rig, created.json(), column="unit_label").values()) == {
        "Current US dollars"
    }
    assert {each["unit"] for each in created.json()["series"]} == {"Current US dollars"}


def test_a_card_states_the_prices_that_its_own_version_stores(rig, monkeypatch):
    """The third calculation over a dataset names its unit when its inputs have expired, by the
    code table of its build."""
    base, _ = _recipients(rig, {"country/GHA": 1000})
    kept = {"as": "kept", "op": "filter", "input": "aid"}
    kept |= {"where": {"column": "recipient", "in": ["country/GHA"]}}
    ids, under = [], base
    for level in range(4):
        if level:
            under = _derived(rig, {"inputs": {"aid": under}, "steps": [kept]})
        built = _build(rig, under)
        assert built.status_code in (200, 201), built.text
        ids.append(built.json()["id"])
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", ids[0]
    )
    monkeypatch.setattr(price_basis, "declared_amount", lambda _names: None)
    state = {"select": {"intent": {}}}
    revision = SimpleNamespace(id="comp_" + "0" * 26, revision=1, editing_state=state)

    for version_id in (ids[0], ids[-1]):
        with rig.store.transaction() as tx:
            version = v2_versions.get_version(tx, version_id)
        assert version is not None
        with rig.runtime.request_scope():
            runtime = replace(rig.runtime, enrichment=rig.runtime.definition_deps().enrichment)
            card = version_payload(
                runtime, version, kind="key_number", state=state, revision=revision
            )
        assert card["chart"]["fact_summary"]["unit"] == {"currency": "USD", "prices": "current"}
        assert {row["unit_label"] for row in card["rows"]} == {"Current US dollars"}


def _built_ago(version_id: str, days: int) -> datetime:
    """Have `version_id` as built `days` ago. Return when."""
    [(at,)] = _sql(
        "UPDATE datasets.v2_version SET built_at = date_trunc('second', now()) "
        "- make_interval(days => %s) WHERE id = %s RETURNING built_at",
        days,
        version_id,
    )
    return at


def _data_dates(rig, version: dict) -> list[str | None]:
    """The `data_built_at` that each route which states `version` gives it."""
    dataset = f"/v2/datasets/{version['dataset']['id']}"
    read = rig.client.get(f"{dataset}/versions/{version['id']}")
    assert read.status_code == 200, read.text
    assert not schema_errors("VersionFacts", read.json())
    latest = rig.client.get(dataset).json()["latest_version"]
    listed = rig.client.get(f"{dataset}/versions").json()["items"][0]
    assert not schema_errors("VersionRef", listed)
    return [body.get("data_built_at") for body in (read.json(), latest, listed)]


def _drawn(rig, version_id: str) -> Mapping[str, object]:
    """The provenance of a chart of `version_id`."""
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, version_id)
    assert version is not None
    tier, name = file_location(version, "parquet")
    with rig.runtime.request_scope(), rig.runtime.files.open(tier, name) as stream:
        drawing = draw_chart(
            stream, version=version, kind="line", intent={"title": "Aid"}, datasets=rig.store
        )
    chart = drawing.at_revision(component_id="comp_" + "3" * 26, revision=1).public()
    return chart["resolved_payload"]["provenance"]


def _two_deep(rig) -> tuple[dict, dict, dict]:
    """The versions of a dataset read three weeks ago, of a calculation over it, and of one over
    that calculation."""
    _, base = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    created = _build(rig, base).json()
    _built_ago(created["id"], 21)
    first = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    second = _derived(
        rig, {"inputs": {"ranked": first}, "steps": [_keeps("ranked", "country/GHA")]}
    )
    built = _build(rig, second)
    assert built.status_code == 201, built.text
    ranked = rig.client.get(f"/v2/datasets/{first}/versions/{_latest(rig, first)}")
    return created, ranked.json(), built.json()


@pytest.mark.parametrize("stated", [True, False], ids=["stated", "stored-before"])
def test_a_calculation_is_as_old_as_the_oldest_data_under_it(rig, stated):
    """The version, the lists, the drawing, the bundle and the landing page say so, also of a
    version whose facts do not state it."""
    base, first, second = _two_deep(rig)
    [(at,)] = _sql("SELECT built_at FROM datasets.v2_version WHERE id = %s", base["id"])
    if not stated:
        _sql("UPDATE datasets.v2_version SET facts = facts - 'data_built_at'")

    for version in (base, first, second):
        assert _data_dates(rig, version) == [wire_time(at)] * 3
    assert second["built_at"] > wire_time(at)
    with rig.store.transaction() as tx:
        stored = v2_versions.get_version(tx, second["id"])
    assert ("data_built_at" in stored.facts) == stated
    assert second["id"] == derived_version_id(
        dataset_id=second["dataset"]["id"],
        rows_sha256=second["rows_sha256"],
        inputs=second["inputs"],
        resolved_periods=second.get("resolved_periods"),
    )
    drawn = _drawn(rig, second["id"])
    sources = drawn["sources"]
    assert sources and {source["retrieved"] for source in sources} == {at.date().isoformat()}
    read = rig.client.get(f"/v2/datasets/{second['dataset']['id']}/versions/{second['id']}")
    assert read.json()["cite_text"] == drawn["citation"]
    cited = _described(rig, second["id"])["cite"]
    assert (cited["text"], cited["retrieved"]) == (drawn["citation"], at.date().isoformat())
    assert f"from data of {wire_time(at)}" in landing_page(
        CitedVersion(version=stored, data_built_at=at, expired=False), site="https://s"
    )
    [(job, submitted)] = _sql(
        "SELECT id, submission_count FROM datasets.operation WHERE kind = 'bundle' AND dataset = %s",
        second["dataset"]["id"],
    )
    # What the base version two levels down recorded of its source.
    _sql(
        "UPDATE datasets.v2_version SET manifest = jsonb_set(manifest, "
        "'{citation,sources,0,documentation}', %s::jsonb) WHERE id = %s",
        json.dumps({"attribution": "Cite it so.", "update_cadence": "Quarterly"}),
        base["id"],
    )
    run_file_job(
        job=rig.runtime.job_store.claim(job, submission_count=submitted),
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )
    with rig.store.transaction() as tx:
        stored = v2_versions.get_version(tx, second["id"])
    tier, name = file_location(stored, "bundle")
    with rig.runtime.files.open(tier, name) as stream, zipfile.ZipFile(stream) as bundle:
        package = json.loads(bundle.read("datapackage.json"))
        sources = bundle.read("SOURCES.md").decode()
    assert package["dfo"]["data_built_at"] == wire_time(at)
    assert "> Cite it so." in sources and "Updates: Quarterly" in sources


@pytest.mark.parametrize("lost", ["gone", "built-again"])
def test_a_calculation_gives_no_date_where_that_of_its_data_is_lost(rig, lost):
    """Its record is gone, or another build took its place. A date the facts state stands."""
    base, first, second = _two_deep(rig)
    [(at,)] = _sql("SELECT built_at FROM datasets.v2_version WHERE id = %s", base["id"])
    _sql(
        "UPDATE datasets.v2_version SET facts = facts - 'data_built_at' WHERE id = %s", second["id"]
    )
    if lost == "gone":
        _sql(
            "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
            json.dumps({"aid": "cv_" + "0" * 32}),
            first["id"],
        )
    else:
        _built_ago(base["id"], -1)

    assert _data_dates(rig, second) == [wire_time(at)] * 3
    _sql(
        "UPDATE datasets.v2_version SET facts = facts - 'data_built_at' WHERE id = %s", first["id"]
    )

    assert _data_dates(rig, second) == [None] * 3
    provenance = _drawn(rig, second["id"])
    assert all("retrieved" not in source for source in provenance["sources"])
    assert "(20" not in provenance["citation"]


def test_no_date_is_stated_where_an_input_was_built_again_during_the_build(rig, monkeypatch):
    base = _base(rig)
    created = _build(rig, base).json()
    _built_ago(created["id"], 21)
    read = stored_versions.read_version_frame

    def built_again(version, *, reads):
        frame = read(version, reads=reads)
        _built_ago(version.version_id, 1)
        return frame

    monkeypatch.setattr(stored_versions, "read_version_frame", built_again)
    ranked = _build(rig, _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]}))

    assert ranked.status_code == 201, ranked.text
    assert "data_built_at" not in _facts_of(ranked.json()["id"])


def test_the_migration_dates_the_calculations_whose_data_have_a_known_date(rig):
    base, first, second = _two_deep(rig)
    dataset = base["dataset"]["id"]
    gone, stated = (
        _build(
            rig, _derived(rig, {"inputs": {"aid": dataset}, "steps": [_rank("aid", name)]})
        ).json()["id"]
        for name in ("gone", "stated")
    )
    [(at,)] = _sql("SELECT built_at FROM datasets.v2_version WHERE id = %s", base["id"])
    _sql("UPDATE datasets.v2_version SET facts = facts - 'data_built_at'")
    _sql(
        "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
        json.dumps({"aid": "cv_" + "0" * 32}),
        gone,
    )
    own = "2020-01-02T00:00:00+00:00"
    _sql(
        "UPDATE datasets.v2_version SET facts = facts || %s::jsonb WHERE id = %s",
        json.dumps({"data_built_at": own}),
        stated,
    )
    rows = "SELECT id, files, inputs, built_at, facts - 'data_built_at' FROM datasets.v2_version"
    before = sorted(_sql(rows), key=lambda row: row[0])

    for _ in range(2):
        _migrate("1034_v2_version_data_built_at.sql")

        dates = dict(_sql("SELECT id, facts ->> 'data_built_at' FROM datasets.v2_version"))
        assert dates == {
            base["id"]: None,
            first["id"]: at.isoformat(),
            second["id"]: at.isoformat(),
            gone: None,
            stated: own,
        }
        assert sorted(_sql(rows), key=lambda row: row[0]) == before


def test_the_check_of_the_stored_form_stops_on_facts_in_another_one(rig):
    check = "1039_v2_version_facts_form.sql"
    _migrate(check)
    stored = _build(rig, _base(rig)).json()["id"]
    _migrate(check)

    for form in ("'{\"facts_format\": 1}'::jsonb", "'{}'::jsonb"):
        _sql(
            f"UPDATE datasets.v2_version SET facts = facts - 'facts_format' || {form} WHERE id = %s",
            stored,
        )
        with pytest.raises(DatabaseError) as stopped:
            _migrate(check)
        assert failure_fields(stopped.value)["constraint"] == "every_version_has_facts_in_form_2"


def _migrate(name: str) -> None:
    """Run the migration file `name` in one transaction, as a deploy does."""
    connection = connect_live()
    try:
        connection.cursor().execute((MIGRATIONS_DIR / name).read_text())
        connection.commit()
    finally:
        connection.close()


_MANUFACTURING = "worldBank/NV_IND_MANF_KD"


def _countries(rig, values: dict[str, float], stat_var: str) -> str:
    """The figures of `stat_var` in 2016 of the countries of `values`."""
    country = {"typeOf": ("Country", "Place")}
    return _population(rig, values, dict.fromkeys(values, country), stat_var=stat_var)


def test_a_figure_known_to_be_wrong_is_left_out_of_a_dataset_and_a_ranking_and_named(rig):
    """Of 2016, Uzbekistan's figure is listed in every year and Vanuatu's in that one."""
    wrong = {"country/UZB": 30.0, "country/VUT": 20.0}
    right = {"country/KEN": 9.0, "country/GHA": 5.0}
    base = _countries(rig, {**wrong, **right}, _MANUFACTURING)
    first = _build(rig, base)
    assert first.status_code == 201, first.text
    derived = _derived(rig, {"inputs": {"made": base}, "steps": [_rank("made")]})

    built = _build(rig, derived)

    assert built.status_code == 201, built.text
    assert first.json()["coverage"]["rows"] == 2
    for facts in (first.json(), built.json()):
        assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
        [caution] = [
            each
            for each in facts["warnings"]
            if each.get("params", {}).get("reasons") == ["figures_known_wrong"]
        ]
        assert [place["id"] for place in caution["params"]["places"]] == [*wrong]
        assert caution["params"]["count"] == 2 and "(2016)" in caution["detail"]
        rows = _rows_of(rig, facts["id"])
        assert {row["observationAbout"]: row["value"] for row in rows} == right


def test_a_dataset_of_nothing_but_wrong_figures_is_refused(rig):
    base = _countries(rig, {"country/UZB": 30.0}, _MANUFACTURING)

    refused = _build(rig, base)

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "excluded_by_registry"
    for named in (_MANUFACTURING, "country/UZB", "2016", "the source's own"):
        assert named in refused.json()["detail"]
    assert _sql("SELECT 1 FROM datasets.v2_version") == []


def _three_rankings(rig) -> tuple[str, list[tuple[str, str]]]:
    """A dataset of figures of 2016, and three rankings with the version of each, the first over the
    dataset and each other over the one before."""
    values = {"country/KEN": 9.0, "country/GHA": 5.0}
    base = below = _countries(rig, values, _MANUFACTURING)
    rankings = []
    for name in ("top", "again", "once_more"):
        below = _derived(rig, {"inputs": {"made": below}, "steps": [_rank("made", name)]})
        built = _build(rig, below)
        assert built.status_code == 201, built.text
        assert "figures_differ_from_source" not in str(built.json().get("warnings"))
        rankings.append((below, built.json()["id"]))
    return base, rankings


def _restate(rig, monkeypatch: pytest.MonkeyPatch, base: str) -> None:
    """Build `base` again, to the same version, once a figure of it is listed as differing."""
    before = _latest(rig, base)
    listed = {"caution": {_MANUFACTURING: {"country/GHA": frozenset({2015, 2016})}}}
    monkeypatch.setattr(wrong_figures, "known_wrong", lambda treatment: listed.get(treatment, {}))
    _sql(_STALE_MARK, base)
    again = _build(rig, base)
    assert (again.status_code, again.json()["id"]) == (201, before), again.text


def _states_the_difference(rig, dataset: str, version: str) -> bool:
    shown = rig.client.get(f"/v2/datasets/{dataset}/versions/{version}").json()
    assert "build" not in shown
    assert not schema_errors("VersionFacts", shown)
    stated = [
        each for each in shown.get("warnings", []) if each["code"] == "figures_differ_from_source"
    ]
    for caution in stated:
        [place] = caution["params"]["places"]
        assert (place["id"], place["years"]) == ("country/GHA", [2016])
        assert "(2016)" in caution["detail"]
    return len(stated) == 1


def test_one_request_for_the_top_of_three_calculations_states_them_all_again(rig, monkeypatch):
    base, rankings = _three_rankings(rig)
    _restate(rig, monkeypatch, base)
    assert all(_stale(rig, dataset) for dataset, _ in rankings)
    top, version = rankings[-1]

    _build_due(rig, top, served=version)

    assert _states_the_difference(rig, base, _latest(rig, base))
    for dataset, before in rankings:
        assert _states_the_difference(rig, dataset, before)
        assert not _stale(rig, dataset)
        served = _build(rig, dataset)
        assert (served.status_code, served.json()["id"]) == (200, before)
        assert _pending(dataset) == []
    assert _sql(
        "SELECT dataset, request_identity->>'mode' FROM datasets.operation WHERE kind = 'build' "
        "AND starts_with(request_identity->>'mode', 'rebuild:') ORDER BY created_at DESC"
    ) == [(dataset, f"rebuild:{before}") for dataset, before in rankings]


@pytest.mark.parametrize("refused", [False, True], ids=["given-again", "refused-until-lifted"])
def test_a_cited_calculation_that_no_one_asks_for_is_stated_again_with_those_under_it(
    rig, monkeypatch, refused
):
    """The top of three. An operator's block can refuse the rebuild until it is lifted."""
    base, rankings = _three_rankings(rig)
    top, version = rankings[-1]
    _sql(
        "UPDATE datasets.v2_version SET cited_at = now(), expires_at = NULL WHERE id = %s", version
    )
    assert upkeep.pinned_checks_due(rig.store) == []
    _restate(rig, monkeypatch, base)
    tasks = FakeTaskClient()

    def rebuild() -> str:
        assert upkeep.pinned_checks_due(rig.store) == [(top, f"rebuild:{version}")]
        assert upkeep.enqueue_pinned_checks(
            rig.store, jobs=rig.runtime.job_store, task_client=tasks
        ) == (1, 0)
        [job_id] = _pending(top)
        if refused:
            _sql(
                "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
                "VALUES (%s, %s, 'version_withdrawn', 'test')",
                top,
                "cv_" + "e" * 32,
            )
        return _deliver(rig, job_id).status

    if refused:
        assert rebuild() == "failed"
        _sql("DELETE FROM datasets.dataset_block WHERE dataset_id = %s", top)
        assert not _states_the_difference(rig, top, version)
        assert upkeep.pinned_checks_due(rig.store) == []
        _age(top, "20 minutes")
        refused = False
    assert rebuild() == "succeeded"

    assert all(_states_the_difference(rig, *each) for each in rankings)
    assert upkeep.pinned_checks_due(rig.store) == []
    assert not any(_stale(rig, dataset) for dataset, _ in rankings)


def _computing(monkeypatch: pytest.MonkeyPatch, *, failing: str | None = None) -> list[str]:
    """The datasets that a derived build computes from now on. That of `failing` cannot read the
    graph."""
    computed: list[str] = []
    build = v2_jobs.build_derived

    def recorded(**kwargs):
        computed.append(kwargs["job"].dataset)
        if kwargs["job"].dataset == failing:
            raise GraphReadError("the graph answered 503")
        return build(**kwargs)

    monkeypatch.setattr(v2_jobs, "build_derived", recorded)
    return computed


def test_the_calculations_over_one_that_cannot_be_stated_again_compute_nothing_and_wait(
    rig, monkeypatch
):
    base, rankings = _three_rankings(rig)
    _restate(rig, monkeypatch, base)
    lowest = rankings[0][0]
    top, version = rankings[-1]

    with monkeypatch.context() as stuck:
        computed = _computing(stuck, failing=lowest)
        for tries in (1, 2):
            _build_due(rig, top, served=version)

            assert computed == [lowest] * tries
            for dataset, before in rankings:
                assert _facts_of(before)["build"]["cautions_tried"]["tries"] == tries
                assert not _stale(rig, dataset)
                _age(dataset, "20 minutes")
                assert _stale(rig, dataset)

    _build_due(rig, top, served=version)

    for dataset, before in rankings:
        assert _states_the_difference(rig, dataset, before)
        assert "cautions_tried" not in _facts_of(before)["build"]
        assert not _stale(rig, dataset)


@pytest.mark.parametrize(
    "cause", [None, "expired", "lost-file", "earlier-rules", "earlier-check", "named-row", "sound"]
)
def test_a_rebuild_computes_unless_one_under_it_is_stuck_and_it_has_nothing_to_state(
    rig, monkeypatch, cause
):
    base, [(lowest, _), (derived, stored), _] = _three_rankings(rig)
    if cause != "sound":
        _restate(rig, monkeypatch, base)
    before = _files_of(stored)
    match cause:
        case "expired":
            _expire(stored)
        case "lost-file":
            (rig.files.objects.root / before["csv"]["object"]).unlink()
        case "earlier-rules":
            _sql(_EARLIER_RULES, stored)
        case "earlier-check":
            _sql(
                "UPDATE datasets.v2_version SET facts = facts #- '{build,check}' WHERE id = %s",
                stored,
            )
        case "named-row":
            monkeypatch.setattr(v2_jobs, "named_row", lambda *_, **__: (object(), None))
    computed = _computing(monkeypatch, failing=lowest)

    job = _deliver(rig, _queued(rig, derived, "ops", mode=f"rebuild:{stored}").id)

    assert (derived in computed) is (cause is not None)
    assert (job.status, job.result_version) == ("succeeded", stored), job.problem
    assert (_files_of(stored)["csv"] != before["csv"]) is (cause in ("expired", "lost-file"))


def _change_base_year(listed: dict) -> None:
    [amounts] = [each for each in listed["amounts"] if _MANUFACTURING in each["series"]]
    amounts["base_year"] += 1


def _change_shared_currencies(listed: dict) -> None:
    listed["shared_currencies"]["World Development Indicators"]["CurrencyAUD"]["country/KIR"] = 1970


@pytest.mark.parametrize(
    ("series", "edit", "fixed"),
    [
        (_MANUFACTURING, _change_base_year, False),
        ("worldBank/GC_TAX_TOTL_CN", _change_shared_currencies, True),
    ],
    ids=["amount-of-an-input-it-follows", "currencies-of-an-input-fixed-to-a-version"],
)
def test_an_edit_of_a_declared_table_makes_due_the_versions_over_its_series_alone(
    rig, monkeypatch, series, edit, fixed
):
    """Each is built once, and its files are written again, since they name its unit."""
    values = {"country/KEN": 9.0, "country/GHA": 5.0}
    other = _countries(rig, values, "Count_Person")
    assert _build(rig, other).status_code == 201
    base = _countries(rig, values, series)
    version = {base: _build(rig, base).json()["id"]}
    target = {"dataset": base, "version": version[base]} if fixed else base
    derived = _derived(rig, {"inputs": {"made": target}, "steps": [_rank("made")]})
    version[derived] = _build(rig, derived).json()["id"]
    listed = copy.deepcopy(series_prices._listed())
    edit(listed)
    before = {each: _files_of(version[each]) for each in version}
    assert not any(_stale(rig, each) for each in version)

    monkeypatch.setattr(series_prices, "_listed", lambda: listed)
    for name in ("_series_amounts", "_entries"):
        cached = getattr(series_prices, name)
        monkeypatch.setattr(series_prices, name, functools.cache(cached.__wrapped__))

    assert all(_stale(rig, each) for each in version)
    assert not _stale(rig, other)
    for dataset, stored in version.items():
        built = [_build(rig, dataset) for _ in range(2)]
        assert [(each.status_code, each.json()["id"]) for each in built] == [
            (201, stored),
            (200, stored),
        ]
        assert _files_of(stored) != before[dataset]
        assert not _stale(rig, dataset)


def _files_of(version_id: str) -> dict:
    [(files,)] = _sql("SELECT files FROM datasets.v2_version WHERE id = %s", version_id)
    return files


def _described(rig, version_id: str, *, kind: str = "bar", intent: dict | None = None) -> dict:
    """The description of a card of `version_id`."""
    with rig.store.transaction() as tx:
        version = v2_versions.get_version(tx, version_id)
    assert version is not None
    source = {"dataset": version.dataset_id, "version": version_id}
    state = {"select": {"intent": intent or {}}, "source": source}
    revision = SimpleNamespace(
        id="comp_" + "0" * 26,
        revision=2,
        kind=kind,
        current=True,
        drawn_on=version_id,
        editing_state=state,
    )
    with rig.runtime.request_scope():
        runtime = replace(rig.runtime, enrichment=rig.runtime.definition_deps().enrichment)
        drawn = {
            described: version_payload(
                runtime,
                version,
                kind=kind,
                state=state,
                revision=revision,
                reads=read_drawings([Card(revision)], runtime=runtime, describe=described)[1],
            )
            for described in (True, False)
        }
    description = drawn[True].pop("description")
    # The card itself is the same with a description and without.
    assert drawn[True] == drawn[False]
    assert schema_errors("Description", description) == []
    # What tells a reader that DFO computed the figures.
    assert ("inputs" in description["cite"]) == bool(version.inputs)
    unit = description["about"]["unit"]
    assert version.facts["unit"] == unit
    if "ref" in unit:
        assert {row["unit_label"] for row in drawn[True]["rows"]} == {unit["label"]}
    return description


def _said(description: Mapping) -> list[str]:
    """The sentences and titles of `description`."""
    return [
        description["title"],
        description["cite"]["text"],
        *(step["text"] for step in description["steps"]),
    ]


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "built-before"])
def test_a_card_of_a_calculation_states_its_steps_down_to_the_data(rig, stored):
    """A calculation over a calculation has the steps of both, with what each kept, and names the
    dataset and the source under them. A version built before descriptions were stored has the same
    steps without the counts."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000, "country/NGA": 2000})
    shares = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM, _EACH_SHARE]})
    top = _derived(rig, {"inputs": {"shares": shares}, "steps": [_rank("shares")]})
    created = _build(rig, top)
    assert created.status_code == 201, created.text
    if not stored:
        _sql("UPDATE datasets.v2_version SET description = NULL")

    description = _described(rig, created.json()["id"])

    steps = description["steps"]
    assert [step["op"] for step in steps] == ["retrieve", "aggregate", "share", "rank", "select"]
    kept = {step["op"]: step["kept"] for step in steps[1:-1] if "kept" in step}
    if stored:
        assert kept["aggregate"]["periods"] == 1
        assert kept["share"]["entities"] == kept["rank"]["entities"] == 3
        [year] = steps[1]["period_coverage"]
        assert year == {"period": "2016", "entities": 3}
        # Germany alone gives to the three.
        assert steps[1]["text"].endswith("each year's total covers 3 recipients.")
        assert not any(gap.endswith(".kept") for gap in description["gaps"])
    else:
        assert not kept
        assert {f"steps.{step['id']}.kept" for step in steps[1:-1]} <= set(description["gaps"])
        assert f"steps.{steps[0]['id']}.summed" in description["gaps"]
    [read] = description["cite"]["inputs"]
    assert read["id"] == steps[0]["input"]["id"] == base
    assert not any("spec_" in text for text in _said(description))
    # The rows say that the periods are years, and the names are the ones the build gave.
    assert "for each year" in steps[2]["text"]
    assert "at_mint" not in json.dumps(description)
    version = f"/v2/datasets/{base}/versions/{read['content_version']}"
    assert version in [source.get("description") for source in description["sources"]]


def test_an_older_calculation_whose_steps_are_unknown_still_names_its_datasets(rig):
    """Only a build knows the first year of this growth. The name of a dataset is the stored one, as
    the contract says of an input, and needs no mark."""
    base = _base(rig)
    grown = {"as": "grown", "op": "growth", "input": "aid"}
    top = _derived(rig, {"inputs": {"aid": base}, "steps": [grown]})
    created = _build(rig, top)
    assert created.status_code == 201, created.text
    _sql("UPDATE datasets.v2_version SET description = NULL")
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{title}', '\"Aid (2)\"') "
        "WHERE dataset_id = %s",
        base,
    )

    description = _described(rig, created.json()["id"], kind="key_number")

    assert {"steps.version", "caveats"} <= set(description["gaps"]) and description["caveats"] == []
    [read] = description["cite"]["inputs"]
    assert (read["id"], read["label"]) == (base, "Aid (2)") and "at_mint" not in read
    assert not any("spec_" in text for text in _said(description | {"steps": []}))


def test_a_withdrawn_dataset_leaves_nothing_in_a_description_made_from_the_rows(rig):
    """A version with no stored description is given none that names a withdrawn dataset under it."""
    base, _ = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    top = _derived(rig, {"inputs": {"aid": base}, "steps": [_SUM]})
    created = _build(rig, top).json()
    _sql("UPDATE datasets.v2_version SET description = NULL")
    deps = rig.runtime.definition_deps()
    reads = DescriptionReads(
        datasets=rig.store, code_index=deps.code_index, enrichment=deps.enrichment, deadline=None
    )
    of_base = created["inputs"]["aid"]

    with rig.runtime.request_scope():
        assert reads.read([created["id"], of_base]).keys() == {created["id"], of_base}
        with rig.store.transaction() as tx:
            v2_versions.insert_withdrawal(
                tx, version_id=of_base, withdrawn_by="t", reason="Taken down"
            )
        assert reads.read([created["id"], of_base]) == {}


@pytest.mark.parametrize(
    ("explicit_end", "rank", "expected"),
    [(True, False, ["2015"]), (False, False, ["2015", "2016"]), (False, True, ["2015", "2016"])],
)
def test_saved_frame_uses_recorded_growth_periods(rig, explicit_end, rank, expected):
    from tests.apis.v2.test_saved_frame_reference import reference_client

    step = {"as": "grown", "op": "growth", "input": "aid"}
    if explicit_end:
        step["period"] = {"to": 2016}
    dataset = _derived(rig, {"inputs": {"aid": _base(rig)}, "steps": [step]})
    if rank:
        dataset = _derived(rig, {"inputs": {"change": dataset}, "steps": [_rank("change")]})
    built = _build(rig, dataset)
    assert built.status_code == 201, built.text
    version = built.json()["id"]
    response = reference_client(rig.store).get(
        f"/internal/presentation/datasets/{dataset}/versions/{version}/reference",
        params={"expand": "timing"},
        headers=service_headers("refresh"),
    )
    assert response.status_code == 200, response.text
    assert response.json()["timing"]["periods"] == expected
