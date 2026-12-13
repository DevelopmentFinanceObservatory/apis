"""Pytest plugin for E2 (rebuild determinism). Edits no source or test file.

Load with `-p e2_plugin` and this directory on PYTHONPATH, over
`tests/observations/test_mint_live_parity.py`. It replaces the test module's
`_mint_and_read_frozen` with a copy that builds each case's definition `E2_REPEATS` times
(default 2) in one process, each time over new in-memory stores and a new graph double, and
writes one JSON line per build to `E2_OUT`:

- case: the pytest node id
- build: 0, 1, ...
- definition: the definition posted
- content_version: from `POST /api/datasets`
- objects: every stored object (sha256, size, kind) and, for Parquet, the footer's
  `created_by`, key-value metadata keys and the sha256 of the footer-free row data
- mint: the response body less volatile keys, for comparing facts

Variations, one environment variable each (unset means off):

- E2_ROW_ORDER=reverse: the fake SDMX `/data` double returns its CSV rows in reverse order
- E2_FACET_ORDER=reverse: the materialise graph double lists each place's facets in reverse
- E2_LABELS=edit: every label the materialise graph double serves is changed
- E2_CLOCK=2031-03-01: `utc_now` everywhere in the app and `materialise.window.current_year`
  read this date
- E2_RELEASE=alt: the session graph release is published with another DC serving revision
  and import execution id, so it has another release id; the graph double's generation
  token is changed too
- E2_WINDOW=open: the posted definition's window becomes an open-ended range from 2000
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import os
import sys
from typing import Any

_OUT = os.environ.get("E2_OUT")
_REPEATS = int(os.environ.get("E2_REPEATS", "2"))


def _install_release_variation() -> None:
    if os.environ.get("E2_RELEASE") != "alt":
        return
    import functools

    import tests.graph_release.support as support

    original = support.build_test_release
    support.build_test_release = functools.partial(
        original, dc_serving_revision="e2-alt-revision", import_execution_id="e2-alt-execution"
    )


_install_release_variation()


def _kind(data: bytes) -> str:
    if data[:4] == b"PAR1":
        return "parquet"
    if data[:2] == b"PK":
        return "zip"
    if data[:1] in (b"{", b"["):
        return "json"
    return "text"


def _parquet_facts(data: bytes) -> dict[str, Any]:
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(io.BytesIO(data)).metadata
    footer_len = int.from_bytes(data[-8:-4], "little")
    body = data[: len(data) - 8 - footer_len]
    schema_meta = meta.metadata or {}
    return {
        "created_by": meta.created_by,
        "format_version": meta.format_version,
        "row_groups": meta.num_rows and meta.num_row_groups,
        "rows": meta.num_rows,
        "kv_keys": sorted(k.decode() for k in schema_meta),
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "footer_len": footer_len,
    }


_VOLATILE = {"built_at", "materialised_at", "prepared_at", "confirmed_at", "expires_at"}


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in _VOLATILE}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


# The experiment ran against apis commit 5ec3231f. Later commits moved these modules.
RAN_AGAINST = "5ec3231f"
CLOCK_PREFIXES = ("datasets_api", "dataset_store", "artifact_store", "materialise", "spec_registry")
_LAYOUT_MISMATCH = (
    "E2_CLOCK found no {what}. This plugin ran against apis commit "
    + RAN_AGAINST
    + " and names that commit's modules. Check that commit out to run it again."
)


def _patch_clock() -> None:
    raw = os.environ.get("E2_CLOCK")
    if not raw:
        return
    day = _dt.date.fromisoformat(raw)
    fixed = _dt.datetime(day.year, day.month, day.day, 12, tzinfo=_dt.UTC)
    try:
        import materialise.window as window
    except ImportError as error:
        raise RuntimeError(_LAYOUT_MISMATCH.format(what="materialise.window")) from error

    window.current_year = lambda: day.year
    patched = 0
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith(CLOCK_PREFIXES):
            continue
        if callable(getattr(module, "utc_now", None)):
            module.utc_now = lambda: fixed
            patched += 1
    if not patched:
        # A clock patch that reaches nothing would report a determinism result that is not one.
        raise RuntimeError(_LAYOUT_MISMATCH.format(what=f"a utc_now under {CLOCK_PREFIXES}"))


def _patch_upstream(module: Any) -> None:
    upstream_cls = module._Upstream
    if os.environ.get("E2_ROW_ORDER") == "reverse" and not getattr(upstream_cls, "_e2_rows", False):
        original_data = upstream_cls._data

        def _data(self, request):
            response = original_data(self, request)
            text = response.text
            if not text.startswith("STRUCTURE"):
                return response
            header, *rows = [line for line in text.split("\r\n") if line]
            body = header + "\r\n" + "".join(f"{row}\r\n" for row in reversed(rows))
            import httpx

            return httpx.Response(200, text=body, headers=dict(response.headers))

        upstream_cls._data = _data
        upstream_cls._e2_rows = True

    facet_order = os.environ.get("E2_FACET_ORDER") == "reverse"
    labels = os.environ.get("E2_LABELS") == "edit"
    release = os.environ.get("E2_RELEASE") == "alt"
    if (facet_order or labels or release) and not getattr(upstream_cls, "_e2_graph", False):
        original_graph = upstream_cls.materialise_graph

        def materialise_graph(self):
            graph = original_graph(self)
            if facet_order:
                graph._facets = {key: list(reversed(v)) for key, v in graph._facets.items()}
            if labels:
                graph._labels = {k: f"{v} (relabelled)" for k, v in graph._labels.items()}
                graph._arcs = {
                    node: {
                        prop: (
                            tuple(f"{v} (relabelled)" for v in values) if prop == "name" else values
                        )
                        for prop, values in arcs.items()
                    }
                    for node, arcs in graph._arcs.items()
                }
            if release:
                from tests.datasets_api._graph_doubles import FakeGeneration

                graph._generation = FakeGeneration(token="e2-alt-graph-generation")
            return graph

        upstream_cls.materialise_graph = materialise_graph
        upstream_cls._e2_graph = True


def _build_once(module: Any, upstream: Any, spec: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    from artifact_store import LiveArtifactInventory
    from dataset_store.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
    from datasets_api.version_store import LiveVersionRecordWriter
    from materialise.rate_tables import RateTableCache
    from spec_registry import LiveSpecRegistry
    from spec_registry.reader import LiveSpecReader

    _patch_clock()
    version_store = module.FakeVersionRecordDatasetStore()
    spec_store = module.FakeDatasetStore()
    artifacts = module._InventoryRecordingArtifactStore(
        inventory=LiveArtifactInventory(store=version_store)
    )
    client = module.make_client(
        registry=LiveSpecRegistry(store=spec_store),
        spec_reader=LiveSpecReader(store=spec_store),
        snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
        version_writer=LiveVersionRecordWriter(store=version_store),
        artifact_store=artifacts,
        graph=upstream.materialise_graph(),
        sdmx=upstream.sdmx(),
        reference_writer=module.FakeArtifactReferenceWriter(),
        coverage=upstream.coverage(),
        rate_cache=RateTableCache(),
        catalogue=module.fake_catalogue_service(module._catalogue(upstream)),
    )
    definition = spec.definition.model_dump(mode="json", exclude_none=True)
    if os.environ.get("E2_WINDOW") == "open":
        definition = _open_window(definition)
    minted = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec.spec_id, "definition": definition},
            "options": {"bundle": False},
        },
    )
    if minted.status_code == 422 and "spec_id_mismatch" in minted.text:
        # The edited window has its own id: post it under the id the server recomputes.
        import re

        new_id = re.findall(r"recomputed id '(spec_[0-9a-f]+)'", minted.text)[0]
        definition = {**definition, "spec_id": new_id}
        spec = spec.model_copy(update={"spec_id": new_id})
        minted = client.post(
            "/api/datasets",
            json={
                "schema_version": 1,
                "input": {"kind": "spec_id", "spec_id": new_id, "definition": definition},
                "options": {"bundle": False},
            },
        )
    record: dict[str, Any] = {"definition": definition, "status": minted.status_code}
    from graph_release.context import bound_release_or_none

    release = bound_release_or_none()
    record["release_id"] = release.release_id if release is not None else None
    frozen: dict[str, Any] = {}
    if minted.status_code != 200:
        record["error"] = minted.text[:2000]
        return record, frozen
    body = minted.json()
    content_version = body["content_version"]
    record["content_version"] = content_version
    record["spec_id"] = body.get("spec_id", spec.spec_id)
    record["mint"] = _strip(body)
    objects = []
    for (digest, tier), data in sorted(artifacts._objects.items()):
        entry: dict[str, Any] = {
            "digest": digest,
            "tier": tier,
            "size": len(data),
            "kind": _kind(data),
        }
        if entry["kind"] == "parquet":
            entry["parquet"] = _parquet_facts(data)
        if save := os.environ.get("E2_SAVE"):
            os.makedirs(save, exist_ok=True)
            with open(os.path.join(save, digest.split(":")[1]), "wb") as handle:
                handle.write(data)
        objects.append(entry)
    record["objects"] = objects
    response = client.get(f"/api/datasets/{spec.spec_id}/{content_version}/observations")
    record["observations_status"] = response.status_code
    if response.status_code == 200:
        frozen = response.json()
        record["observations_sha256"] = hashlib.sha256(
            json.dumps(frozen, sort_keys=True).encode()
        ).hexdigest()
    return record, frozen


def _open_window(definition: dict[str, Any]) -> dict[str, Any]:
    """The definition with every `requested_window` an open-ended range from 2000."""

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                if key == "requested_window":
                    out[key] = {"kind": "range", "start_year": 2000}
                else:
                    out[key] = walk(item)
            return out
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    return walk(definition)


def _install(module: Any) -> None:
    if getattr(module, "_e2_installed", False):
        return
    module._e2_installed = True
    _patch_upstream(module)

    def _mint_and_read_frozen(upstream, spec):
        import pytest

        case = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
        first: dict[str, Any] | None = None
        for build in range(_REPEATS):
            record, frozen = _build_once(module, upstream, spec)
            record = {"case": case, "build": build, "pid": os.getpid(), **record}
            if _OUT:
                with open(_OUT, "a") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
            if first is None:
                first = frozen
        if not first:
            pytest.skip("e2: mint did not return 200")
        return first

    module._mint_and_read_frozen = _mint_and_read_frozen


def pytest_collection_modifyitems(session, config, items):
    for item in items:
        module = getattr(item, "module", None)
        if module is not None and module.__name__.endswith("test_mint_live_parity"):
            _install(module)
