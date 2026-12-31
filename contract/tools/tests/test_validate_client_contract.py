"""Tests for tools/validate_client_contract.py.

The real contract must validate, and each fault the schemas cannot catch
must be reported: a strict pointer the served document does not hold or holds
as optional or nullable, an action row out of step with the code registry, a
recorded body the served document rejects, a scenario whose steps or body
files do not fit, an outcome its exchanges and actions.json do not give, an
unredacted URL, and a ref example with the wrong verdict.

Each case validates a whole copy of the contract, the served document's
bodies included, which takes about a third of a second. The copy hard-links
the package's files, so it writes no data where the file system allows.

Run with: uv run --with jsonschema --with pyarrow --with pytest pytest contract/tools/tests -q
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import os
import shutil
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "validate_client_contract.py"
_spec = importlib.util.spec_from_file_location("validate_client_contract", _MODULE_PATH)
validator = importlib.util.module_from_spec(_spec)
sys.modules["validate_client_contract"] = validator
_spec.loader.exec_module(validator)

_SEARCH = "scenarios/search-place-ambiguous.json"
_FETCH = "scenarios/fetch-spec-known-sentence.json"
_MIXED = "scenarios/answer-mixed-fetch-raises.json"
_FOLDED = "scenarios/answer-several-readings-folded.json"
_TOP5 = "scenarios/search-warning-top5.json"
_NO_CHOICE = "scenarios/choose-refused-no-choice.json"
_DECLINED = "scenarios/answer-declined.json"
_REQUEST_INVALID = "scenarios/fetch-spec-request-invalid.json"
_UNKNOWN_VERSION = "scenarios/fetch-ref-unknown-version.json"
_NEWER = "scenarios/fetch-ref-expired-newer-version.json"
_NOT_REPRODUCIBLE = "scenarios/fetch-ref-expired-not-reproducible.json"
_ECHOES = "scenarios/choose-candidate-echoes-assumptions.json"
_OPTION_BESIDE = "scenarios/choose-option-beside-definite.json"
_PICK = "scenarios/answer-candidates-choose-fetch.json"
_CANDIDATES_SIBLING = "scenarios/resubmit-candidates-sibling.json"


def _sibling_reading_asks_all(doc: Any) -> None:
    """The choice's answer serves part 1's first ready entry asking for every
    year."""
    entries = doc["exchanges"][1]["response"]["json"]["parts"][1]["reading_entries"]
    first = next(iter(entries.values()))
    first["asked"] = {**first["asked"], "window": "all"}


_REBOUND = "scenarios/fetch-spec-entity-rebound.json"
_DROPPED = "scenarios/fetch-spec-entity-dropped.json"
_GROUP_NARROWED = "scenarios/fetch-spec-group-narrowed.json"
_GROUP_REBOUND = "scenarios/fetch-spec-group-origin-rebound.json"
_ORIGIN_GROUP = {"label": "G7", "group_id": "groups/G7"}
_RANK = "scenarios/analysis-rank-partitioned.json"
_SPARSE = "scenarios/analysis-aggregate-sparse-breakdowns.json"
_SUMMED = "scenarios/analysis-summed-root.json"
_HEADS_MIXED = "scenarios/stored-versions-mixed.json"
_HEADS_REFUSED = "scenarios/stored-versions-refused-before-request.json"
_STORED = "scenarios/analysis-stored-roots.json"
_STORED_MANIFEST = "scenarios/analysis-stored-manifest.json"
_SOURCES = "scenarios/search-sources-offered.json"
_PENDING_TRACE_ID = "6" * 32


def _posted(index: int, change: Callable[[Any], None]) -> Callable[[Any], None]:
    """Changes the input the record's second exchange posts."""
    return lambda doc: change(doc["exchanges"][1]["request"]["json"]["input"]["entries"][index])


def _followed(
    change: Callable[[Any], None] = lambda doc: None,
) -> Callable[[Any], None]:
    """Applies `change` to the sources record, whose step 1 follows the first
    offered other row of the one-part question's answer."""
    return change


def _followed_input(change: Callable[[Any], None]) -> Callable[[Any], None]:
    """A click whose Search request posts the row's request changed."""
    return _followed(lambda doc: change(doc["exchanges"][1]["request"]["json"]["input"]))


def _click_retried_after_a_number(doc: Any) -> None:
    """The click first posts `1` for the row's `true`, is refused 503
    retryable, and posts the row's request again: a different body, so no
    retry of the first."""
    first = copy.deepcopy(doc["exchanges"][1])
    groups = first["request"]["json"]["input"]["entries"][0]["origin"]
    groups["entity_groups"]["origin"].update(holds_multilaterals=1)
    first["response"] = {
        "status": 503,
        "headers": {
            "content-type": "application/problem+json",
            "retry-after": "1",
            "x-dfo-trace-id": "0" * 32,
        },
        "json": {
            "type": "/codes/service_unavailable",
            "title": "Service Unavailable",
            "status": 503,
            "detail": "The service is busy.",
            "code": "service_unavailable",
            "trace_id": "0" * 32,
            "capability_version": "synthetic",
            "retryable": True,
        },
    }
    doc["exchanges"].insert(1, first)


def _link_or_copy(source: str, target: str) -> None:
    """Hard-links `source` at `target`, or copies it where the two paths are
    on different file systems."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


@pytest.fixture
def package_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the real contract and registry the test may break. The
    package's files are hard links, so the copy writes no data; a test
    changes a file only through `_edit`, which replaces it, or adds, renames
    or removes files, none of which reaches the real package."""
    copy = tmp_path / "dfo_client_contract"
    shutil.copytree(validator.PACKAGE_DIR, copy, copy_function=_link_or_copy)
    registry = tmp_path / "codes.json"
    shutil.copyfile(validator.REGISTRY_PATH, registry)
    monkeypatch.setattr(validator, "PACKAGE_DIR", copy)
    monkeypatch.setattr(validator, "REGISTRY_PATH", registry)
    return copy


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    # A hard link written in place would change the real package's file.
    path.unlink()
    path.write_text(json.dumps(document), encoding="utf-8")


def _comparison_member(document: Any, name: str, side: str, index: int) -> Any:
    """A member of the output-comparison vector `name` on `side`."""
    vector = next(vector for vector in document["vectors"] if vector["name"] == name)
    return vector[side]["members"][index]


def _digest_vector(document: Any, name: str) -> Any:
    """The output-digest vector `name`."""
    return next(vector for vector in document["vectors"] if vector["name"] == name)


def test_the_real_contract_is_valid(package_dir: Path) -> None:
    assert validator.validate() == []
    assert validator.main() == 0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("path", "/api/graph/node/{missing+}", "malformed route pattern"),
        ("path", "/api/graph/node/{ref}/{ref}", "malformed route pattern"),
        ("next", [{"method": "GET", "href": "https://example.test/"}], "does not match"),
        ("next", [{"method": "GET", "href": "/v2/../admin"}], "local /v2 request"),
        (
            "next",
            [{"method": "GET", "href": "/v2/absent/endpoint"}],
            "matches no v2 operation",
        ),
        (
            "next",
            [{"method": "PATCH", "href": "/v2/graph/node/detail"}],
            "matches no v2 operation",
        ),
        (
            "next",
            [{"method": "GET", "href": "/v2/graph/node/detail?id={missing}"}],
            "parameter absent",
        ),
    ],
)
def test_route_tombstones_refuse_invalid_patterns_and_recovery_requests(
    package_dir: Path, field: str, value: Any, message: str
) -> None:
    def change(document: Any) -> None:
        row = next(row for row in document["routes"] if row["path"] == "/api/graph/node/{ref+}")
        row[field] = value

    _edit(package_dir / "route-tombstones.json", change)
    assert any(
        "route-tombstones.json" in problem and message in problem
        for problem in validator.validate()
    )


def test_route_tombstones_refuse_overlapping_graph_uses(package_dir: Path) -> None:
    def change(document: Any) -> None:
        row = next(row for row in document["routes"] if row["path"] == "/api/graph/node/{ref+}")
        del row["except_last"]

    _edit(package_dir / "route-tombstones.json", change)
    assert any(
        "overlaps" in problem and "/graph/node/" in problem and "/members" in problem
        for problem in validator.validate()
    )


def test_route_tombstones_refuse_a_table_that_lacks_a_mirrored_operation(
    package_dir: Path,
) -> None:
    def change(document: Any) -> None:
        document["routes"] = [
            row for row in document["routes"] if row["path"] != "/api/graph/schema/node/{ref+}"
        ]

    _edit(package_dir / "route-tombstones.json", change)
    assert [
        problem for problem in validator.validate() if problem.startswith("route-tombstones.json")
    ] == ["route-tombstones.json: GET /api/graph/schema/node/{dcid} has no row"]


def test_a_second_validation_checks_only_what_changed(
    package_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document and schema checked once are not checked again, and a
    changed record is: the cases of `test_a_broken_contract_is_reported`
    each validate the whole contract with one file edited."""
    assert validator.validate() == []
    checked: list[str] = []
    for name in ("_schema_findings", "_route_findings"):
        real = getattr(validator, name)

        def counted(*args: Any, real: Callable[..., Any] = real, name: str = name):
            checked.append(name)
            return real(*args)

        monkeypatch.setattr(validator, name, counted)

    assert validator.validate() == []
    assert checked == []

    _edit(package_dir / _SEARCH, lambda doc: doc.update(description="Edited."))
    validator.validate()
    assert checked == ["_schema_findings"]


def _strict(pointer: str) -> Callable[[Any], None]:
    return lambda doc: doc["required"].append({"pointer": pointer})


def _drop_action(code: str) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        doc["codes"] = [row for row in doc["codes"] if row["code"] != code]

    return change


def _add_action(row: dict[str, Any]) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        doc["codes"] = sorted([*doc["codes"], row], key=lambda r: r["code"])

    return change


def _set_action(code: str, **fields: Any) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        row = next(r for r in doc["codes"] if r["code"] == code)
        row.update(fields)
        for name, value in fields.items():
            if value is None:
                del row[name]

    return change


def _retire(code: str) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        next(e for e in doc["entries"] if e["code"] == code)["lifecycle"] = "retired"

    return change


def _set_body(index: int, change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(doc["exchanges"][index]["response"]["json"])


def _set_property(schema: str, name: str, value: Any) -> Callable[[Any], None]:
    return lambda doc: doc["components"]["schemas"][schema]["properties"].update({name: value})


def _set_outcome(index: int, change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(doc["expect"][index])


def _party_totals(index: int, change: Callable[[Any], None]) -> Callable[[Any], None]:
    """Changes the `party_totals_left_out` of the record's outcome `index`."""
    return _set_outcome(index, lambda o: change(o["dataset"]))


_LEFT_OUT_ENTRY = {
    "spec_id": "spec_e14699f9dcd167f0211081a726ae1031",
    "role": "financingProvider",
    "entities": ["DACCountriesTotal"],
}
_SAVED = "saved-files/saved-answer-party-totals-left-out.json"


def _saved_key(key: str, change: Callable[[Any], Any]) -> Callable[[Any], None]:
    """Replaces a saved-file example's JSON text at `key` with the JSON of
    what `change` makes of its decoded value."""

    def edit(doc: Any) -> None:
        value = json.loads(doc["metadata"][key])
        doc["metadata"][key] = json.dumps(change(value))

    return edit


def _tree_arguments(index: int, change: Callable[[Any], None]) -> Callable[[Any], None]:
    """Changes the top step's arguments of analysis step `index` and of the
    request it posts alike, so the posted body still matches the step."""

    def edit(doc: Any) -> None:
        change(doc["call"][index]["tree"]["arguments"])
        change(doc["exchanges"][index]["request"]["json"]["tree"]["arguments"])

    return edit


def _pending_first(headers: dict[str, str] | None = None) -> Callable[[Any], None]:
    """Answers the record's one analysis post 202 pending first, with
    `retry_after_s` 0.25 and `headers`, before the 200 it recorded."""

    def edit(doc: Any) -> None:
        exchange = doc["exchanges"][0]
        pending = {
            "request": copy.deepcopy(exchange["request"]),
            "response": {
                "status": 202,
                "headers": {
                    "content-type": "application/json",
                    "x-dfo-trace-id": _PENDING_TRACE_ID,
                    **(headers or {}),
                },
                "json": {
                    "status": "pending",
                    "retry_after_s": 0.25,
                    "operations": ["op_" + "a" * 64],
                },
            },
        }
        doc["exchanges"].insert(0, pending)

    return edit


def _first_gap(**fields: Any) -> Callable[[Any], None]:
    return _set_outcome(0, lambda o: o["answer"]["gaps"][0].update(fields))


def _part_rows(change: Callable[[Any], None]) -> Callable[[Any], None]:
    return _set_outcome(1, lambda o: change(o["dataset"]))


def _swap_columns(first: str, second: str) -> Callable[[Any], None]:
    def change(outcome: Any) -> None:
        columns = outcome["dataset"]["columns"]
        i, j = columns.index(first), columns.index(second)
        columns[i], columns[j] = columns[j], columns[i]

    return change


def _set_cut(doc: Any, cut: dict[str, Any]) -> None:
    """Replaces the party totals cut the record's first build posts, in either
    spelling, with `cut`."""
    options = doc["exchanges"][0]["request"]["json"]["options"]
    for key in ("party_totals", "without_party_totals"):
        options.pop(key, None)
    options.update(cut)


def _selector_query_with_cut(doc: Any) -> None:
    """The file selector request asks for the ref member's whole rendering,
    `without_party_totals` included, which the server refuses."""
    exchange = next(e for e in doc["exchanges"] if "/file?" in e["request"].get("path", ""))
    exchange["request"]["path"] += "&without_party_totals=true"


def _time_period_written_as_text(vector: Any) -> None:
    """The second member serves its years as text, a valid Arrow column of
    its own that mixes types with the first member's in the stacked table."""
    member = vector["members"][1]
    at = member["columns"].index("time_period")
    for row in member["rows"]:
        row[at] = str(row[at])


def _vector(name: str, change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(next(v for v in doc["vectors"] if v["name"] == name))


def _allowance_exhausted(doc: Any) -> None:
    """The first search's refusal becomes a 429 `allowance_exhausted`, which
    a client raises unretried whatever its document's `retryable` says."""
    response = doc["exchanges"][0]["response"]
    response["status"] = 429
    response["json"].update(
        code="allowance_exhausted", status=429, type="/codes/allowance_exhausted"
    )


def _rename_series_left_out(doc: Any) -> None:
    vectors = doc["$defs"]["series_left_out"]["properties"]["vectors"]
    vectors["items"]["properties"]["warnings"]["items"]["enum"] = ["series_omitted"]


def _served_order_after_reading_columns(holder: Any) -> None:
    """Moves the varying co-operation modality pair back to its served place,
    just before `crsPurpose`, an order that ignores whether a column
    varies."""
    columns = holder["dataset"]["columns"] if "dataset" in holder else holder["columns"]
    varying = ["crsCooperationModality", "crsCooperationModality_label"]
    for name in varying:
        columns.remove(name)
    at = columns.index("crsPurpose")
    columns[at:at] = varying


def _set_step(index: int, **fields: Any) -> Callable[[Any], None]:
    return lambda doc: doc["call"][index].update(fields)


def _error_code(index: int, code: str | None) -> Callable[[Any], None]:
    return _set_outcome(index, lambda o: o["error"].update(code=code))


def _one_hint(body: Any) -> None:
    """Leaves the answer's one definite part a single warn warning."""
    part = body["parts"][0]
    part["operations"], part["departures"] = [], []
    del part["warnings"][1:]


def _refused_without_code(status: int) -> Callable[[Any], None]:
    """The snapshot refuses at `status` with a body that carries no code,
    and the record expects the 4xx fallback, InvalidRequestError."""

    def change(doc: Any) -> None:
        response = doc["exchanges"][0]["response"]
        response["status"] = response["json"]["status"] = status
        del response["json"]["code"]
        doc["expect"][0] = {
            "error": {
                "class": "InvalidRequestError",
                "code": "refusal_without_code",
                "trace_id": response["json"]["trace_id"],
            }
        }

    return change


def _resubmit_answers_built(doc: Any) -> None:
    """Search answers the identity resubmit with the built spec_id."""
    built = doc["exchanges"][0]["response"]["json"]["definition"]["spec_id"]
    spec = doc["exchanges"][1]["response"]["json"]["parts"][0]["spec"]
    spec["spec_id"] = spec["definition"]["spec_id"] = built


def _posted_entities(change: Callable[[Any], None]) -> Callable[[Any], None]:
    """Changes the entities the record's build posts."""
    return lambda doc: change(doc["exchanges"][0]["request"]["json"]["input"]["scope"]["entities"])


def _rebound_group_kept(doc: Any) -> None:
    """The held spec groups origin as well, and the resubmit keeps that group
    though the fetch rebinds origin."""
    doc["call"][0]["spec"]["entity_groups"]["origin"] = _ORIGIN_GROUP
    entry = doc["exchanges"][1]["request"]["json"]["input"]["entries"][0]
    entry["entity_groups"]["origin"] = _ORIGIN_GROUP


def _last_response(change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(doc["exchanges"][-1]["response"])


_RETRY_503 = "scenarios/search-retry-after-503.json"


def _repeat(index: int, times: int) -> Callable[[Any], None]:
    """Exchange `index` answers `times` more times before the next one."""

    def change(doc: Any) -> None:
        exchange = doc["exchanges"][index]
        for _ in range(times):
            doc["exchanges"].insert(index, copy.deepcopy(exchange))

    return change


def _refused_400(doc: Any) -> None:
    """The first search is refused 400 request_invalid, then answered."""
    doc["exchanges"][0]["response"]["json"].update(
        type="/codes/request_invalid",
        title="Bad Request",
        status=400,
        code="request_invalid",
        retryable=False,
    )
    doc["exchanges"][0]["response"]["status"] = 400


def _swap_builds(doc: Any) -> None:
    """The two builds post each other's input."""
    first, second = doc["exchanges"][1]["request"], doc["exchanges"][4]["request"]
    first["json"]["input"], second["json"]["input"] = (
        second["json"]["input"],
        first["json"]["input"],
    )


def _poll_other_operation(doc: Any) -> None:
    for exchange in doc["exchanges"]:
        if exchange["request"].get("path", "").startswith("/datasets/operations/"):
            exchange["request"]["path"] = "/datasets/operations/op_" + "f" * 64


def _made_up_code(doc: Any) -> None:
    doc["exchanges"][0]["response"]["json"]["code"] = "made_up_code"
    doc["expect"][0]["error"]["code"] = "made_up_code"


def _drop_paths(prefix: str) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        for path in [p for p in doc["paths"] if p.startswith(prefix)]:
            del doc["paths"][path]

    return change


def _versions_forbidden(response: Any) -> None:
    """The versions route refuses 403 publish_not_permitted."""
    response.update(
        status=403,
        json={
            "type": "/codes/publish_not_permitted",
            "title": "Forbidden",
            "status": 403,
            "detail": "This caller may not list versions.",
            "code": "publish_not_permitted",
            "trace_id": "0" * 32,
            "capability_version": "synthetic",
            "retryable": False,
        },
    )


def _keep_exchanges(count: int) -> Callable[[Any], None]:
    return lambda doc: doc.update(exchanges=doc["exchanges"][:count])


def _never_retried(doc: Any) -> None:
    """The 503 ends the record, and the search raises it unretried."""
    doc["exchanges"] = doc["exchanges"][:1]
    trace = doc["exchanges"][0]["response"]["json"]["trace_id"]
    doc["expect"] = [
        {
            "error": {
                "class": "ServerError",
                "code": "service_unavailable",
                "trace_id": trace,
            }
        }
    ]


def _proxy_code(code: str) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        for exchange in doc["exchanges"]:
            exchange["response"]["json"]["code"] = code
        doc["expect"][0]["error"]["code"] = code

    return change


def _proxy_responses(change: Callable[[Any], None]) -> Callable[[Any], None]:
    """`change` edits every response of a proxy scenario."""

    def edit(doc: Any) -> None:
        for exchange in doc["exchanges"]:
            change(exchange["response"])

    return edit


_PROXY_401 = "scenarios/search-proxy-invalid-api-key.json"


def _retried_401(doc: Any) -> None:
    """The record a client that retries the proxy's 401 makes: the 401
    answers the search and both retries, and the error carries the backoff
    waits."""
    _repeat(0, 2)(doc)
    doc["expect"][0]["error"]["retry_waits"] = [0.5, 1.0]


def _proxy_old_body(doc: Any) -> None:
    """The proxy's 502s carry the `{error, retry, detail}` JSON body it sent
    before its refusals became problem documents, with no trace id, and the
    step expects `error` read as the code. A client reads that body as one
    without a code."""
    for exchange in doc["exchanges"]:
        exchange["response"]["headers"] = {"content-type": "application/json"}
        exchange["response"]["json"] = {
            "error": "transient_unavailable",
            "retry": "retry_after_delay",
            "detail": "The Search API is unreachable.",
        }
    doc["expect"][0]["error"]["trace_id"] = None


def _search_posts(change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(doc["exchanges"][0]["request"]["json"])


def _redirect_to(url: str) -> Callable[[Any], None]:
    """fetch-spec-known-sentence's files route names `url`, and the client
    fetches it."""

    def change(doc: Any) -> None:
        doc["exchanges"][1]["response"]["headers"]["location"] = url
        doc["exchanges"][2]["request"]["url"] = url

    return change


def _posted_scope(scope: Any) -> Callable[[Any], None]:
    return lambda doc: doc["exchanges"][0]["request"]["json"]["input"].update(scope=scope)


def _without_data_query(doc: Any) -> None:
    del doc["exchanges"][0]["response"]["json"]["parts"][0]["no_data"]["options"][0]["data_query"]


def _second_fetch_served(doc: Any) -> None:
    """The second signed fetch serves the stored file."""
    doc["exchanges"][-1]["response"] = {
        "status": 200,
        "headers": {"content-type": "application/vnd.apache.parquet"},
        "body_file": "fetch-ref.parquet",
    }


_SUNSET = "scenarios/search-sunset-warning.json"
_FOREIGN = "https://downloads.example.com/b/o?X-Goog-Signature=redacted"
_SERVER_WARNING = "scenarios/search-server-warning.json"
_FOREIGN_ARTIFACT = "scenarios/fetch-spec-foreign-artifact-url.json"
_SAME_ORIGIN_ARTIFACT = "scenarios/fetch-spec-same-origin-artifact-url.json"
_POLL_REFUSED = "scenarios/fetch-spec-poll-refused.json"
_POLL_NOT_FOUND = "scenarios/fetch-spec-poll-not-found.json"
_CUT_OFF_THEN_BUSY = "scenarios/fetch-spec-504-then-503.json"
_BUSY_THEN_CUT_OFF = "scenarios/fetch-spec-503-then-504.json"


def _recorded_origin(name: str) -> str:
    """The origin of the API the recorded scenario `name` was recorded against."""
    path = validator.PACKAGE_DIR / "scenarios" / f"{name}.json"
    base_url = json.loads(path.read_text(encoding="utf-8"))["origin"]["base_url"]
    parts = urlsplit(base_url)
    return f"{parts.scheme}://{parts.netloc}"


def _artifact_urls(origin: str) -> Callable[[Any], None]:
    """The build's artifact urls become absolute on `origin`."""

    def change(doc: Any) -> None:
        for artifact in doc["exchanges"][0]["response"]["json"]["artifacts"]:
            artifact["url"] = origin + urlsplit(artifact["url"]).path

    return change


def _warned(index: int, codes: list[str]) -> Callable[[Any], None]:
    def change(doc: Any) -> None:
        answer = doc["expect"][index]["answer"]
        if codes:
            answer["warnings"] = codes
        else:
            answer.pop("warnings")

    return change


_ECHOES_SEPARATE = "scenarios/choose-echoes-separate-and-operations.json"
_PLACEHOLDER = "scenarios/choose-posts-unsupported-placeholder.json"
_CODELESS = "scenarios/search-refused-without-code.json"
_ECHO_DROPS = "scenarios/choose-echo-drops-malformed-items.json"


def _first_part(change: Callable[[Any], None]) -> Callable[[Any], None]:
    return _set_body(0, lambda body: change(body["parts"][0]))


def _first_entry(change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(doc["exchanges"][1]["request"]["json"]["input"]["entries"][0])


def _second_option(**fields: Any) -> Callable[[Any], None]:
    return _first_part(lambda part: part["no_data"]["options"][1].update(fields))


def _one_part_query(part: Any) -> None:
    query = part["no_data"]["options"][0]["data_query"]
    query["parts"] = query["parts"][:1]


def _trace(trace_id: str | None, index: int = 0) -> Callable[[Any], None]:
    return _set_outcome(index, lambda o: o["error"].update(trace_id=trace_id))


def _header_trace(index: int, trace: str | None) -> Callable[[Any], None]:
    """Exchange `index` carries an x-dfo-trace-id header, and step 1 expects
    `trace` as its error's trace id."""

    def change(doc: Any) -> None:
        response = doc["exchanges"][index]["response"]
        response.setdefault("headers", {})["x-dfo-trace-id"] = "4" * 32
        doc["expect"][1]["error"]["trace_id"] = trace

    return change


def _diagnostics_trace(doc: Any) -> None:
    """Step 1's error carries the answer's diagnostics.trace_id, which no
    client reads, in place of its response's header."""
    diagnostics = doc["exchanges"][0]["response"]["json"]["diagnostics"]
    doc["expect"][1]["error"]["trace_id"] = diagnostics["trace_id"]


def _no_data_options(change: Callable[[Any], Any]) -> Callable[[Any], None]:
    """Part 0's no_data options become what `change` makes of them."""

    def edit(doc: Any) -> None:
        no_data = doc["exchanges"][0]["response"]["json"]["parts"][0]["no_data"]
        no_data["options"] = change(no_data["options"])

    return edit


def _built_destination_as_objects(doc: Any) -> None:
    """The built manifest binds destination to objects, not refs, so the
    build keeps no destination group and the sentence lookup posts none."""
    entities = doc["exchanges"][0]["response"]["json"]["definition"]["identity"]["entities"]
    entities["destination"] = [{"dcid": ref} for ref in entities["destination"]]


def _mentions_a_string(doc: Any) -> None:
    """Each no_data option of the first answer mentions one string, its
    words joined, in place of a list of words."""
    for part in doc["exchanges"][0]["response"]["json"]["parts"]:
        for option in part.get("no_data", {}).get("options", []):
            option["mentions"] = " and ".join(option.get("mentions", []))


def _poll_waits(change: Callable[[list[float]], None]) -> Callable[[Any], None]:
    return _set_outcome(0, lambda o: change(o["dataset"]["long_builds"][0]["poll_waits"]))


def _ends_in(error: dict[str, Any], keep: int) -> Callable[[Any], None]:
    """The record keeps its first `keep` exchanges and expects `error`."""

    def change(doc: Any) -> None:
        doc["exchanges"] = doc["exchanges"][:keep]
        doc["expect"] = [{"error": error}]

    return change


@pytest.mark.parametrize(
    ("target", "change", "expected"),
    [
        (
            "strict-fields.json",
            _strict("/components/schemas/Manifest/properties/sentence"),
            "does not resolve",
        ),
        (
            "strict-fields.json",
            _strict("/components/schemas/OperationEnvelope/properties/poll"),
            "is not required in OperationEnvelope",
        ),
        (
            "strict-fields.json",
            _strict("/components/schemas/ColumnOptionModel/properties/distinct"),
            "admits null",
        ),
        (
            "strict-fields.json",
            lambda doc: doc["enums"][0]["values"].append("verdict"),
            "no longer admits ['verdict']",
        ),
        (
            "strict-fields.json",
            _strict("/components/schemas/Manifest/properties/content_version"),
            "is listed twice",
        ),
        ("actions.json", _drop_action("spec_not_found"), "'spec_not_found' has no row"),
        ("actions.json", _drop_action("timed_out"), "'timed_out' has no row"),
        (
            "actions.json",
            _add_action({"code": "alternates_unevaluated", "action": "report"}),
            "outside the active refusals",
        ),
        (
            "actions.json",
            _add_action({"code": "no_such_code", "action": "report"}),
            "is not in the registry",
        ),
        (
            "actions.json",
            lambda doc: doc["codes"].reverse(),
            "codes are not sorted",
        ),
        (
            "actions.json",
            _set_action("variable_not_resolved", gap_kind=None),
            "must carry gap_kind",
        ),
        (
            "actions.json",
            _set_action("entity_ambiguous", action="ask_data_question"),
            "choose goes with choice only",
        ),
        (
            "actions.json",
            _set_action("spec_not_found", action="ask_data_question"),
            "cannot carry action 'ask_data_question'",
        ),
        (
            _FETCH,
            _set_body(0, lambda body: body.pop("content_version")),
            "'content_version' is a required property",
        ),
        (
            _SEARCH,
            _set_body(0, lambda body: body["parts"][0].update(status="maybe")),
            "response body",
        ),
        (
            _SEARCH,
            lambda doc: doc["exchanges"][0]["request"]["json"].update(extra=True),
            "request body",
        ),
        (
            _SEARCH,
            lambda doc: doc["exchanges"][0]["request"].update(path="/search/nowhere"),
            "matches no route",
        ),
        (
            _FETCH,
            lambda doc: doc["exchanges"][1]["request"].update(method="POST", json={}),
            "serves no POST",
        ),
        (
            _SEARCH,
            lambda doc: doc["exchanges"][0].update(
                response={
                    "status": 404,
                    "json": {
                        "type": "/codes/request_invalid",
                        "title": "Not found",
                        "status": 404,
                        "detail": "No route.",
                        "code": "request_invalid",
                        "trace_id": "t",
                        "capability_version": "c",
                        "retryable": False,
                    },
                }
            ),
            "not an active code registered with status 404",
        ),
        (
            "served/openapi.json",
            _set_property("Manifest", "content_version", {"title": "Content Version"}),
            "content_version admits null",
        ),
        (
            "served/openapi.json",
            _set_property("ArtifactEntryModel", "url", {"anyOf": [{"type": "string"}, {}]}),
            "url admits null",
        ),
        (
            "scenarios/fetch-ref-unknown-version.json",
            _set_outcome(0, lambda o: o["error"].update({"class": "ServerError"})),
            "step 0 expects",
        ),
        (
            _MIXED,
            _first_gap(kind="no_data"),
            "step 0 expects",
        ),
        (
            "scenarios/choose-place-one-part.json",
            _first_gap(options=7),
            "step 0 expects",
        ),
        (
            _MIXED,
            _set_outcome(0, lambda o: o["answer"].update(complete=True)),
            "step 0 expects",
        ),
        (
            "actions.json",
            _set_action("snapshot_not_found", action="report"),
            "scenarios/fetch-ref-unknown-version.json: step 0 expects",
        ),
        (
            "actions.json",
            _set_action("capability_unavailable", action="report"),
            "scenarios/fetch-spec-capability-unavailable.json: step 0 expects",
        ),
        (
            "actions.json",
            _set_action("variable_not_resolved", gap_kind="no_data"),
            "scenarios/answer-mixed-fetch-raises.json: step 0 expects",
        ),
        (
            _SEARCH,
            _set_body(0, lambda body: body.pop("kind")),
            "step 0 expects",
        ),
        (
            "scenarios/fetch-ref.json",
            _set_outcome(
                0,
                lambda o: o["dataset"]["members"][0].update(content_version="cv_" + "0" * 32),
            ),
            "step 0 expects",
        ),
        (
            "scenarios/answer-several-readings-folded.json",
            _set_outcome(1, lambda o: o["dataset"]["columns"].pop(0)),
            "the part column comes first",
        ),
        (
            _FOLDED,
            _part_rows(lambda d: d["part_rows"][0].update(part="health")),
            "part_rows names",
        ),
        (
            _FOLDED,
            _part_rows(lambda d: d.pop("part_rows")),
            "part_rows is given exactly when",
        ),
        (
            _FOLDED,
            _part_rows(lambda d: d["part_rows"][1].update(rows=1)),
            "rows do not sum",
        ),
        (
            _TOP5,
            _set_outcome(2, lambda o: o["dataset"].update(search_warning=False)),
            "step 2 expects",
        ),
        (
            _TOP5,
            _set_step(1, strict=False),
            "the steps make a POST /datasets the record lacks",
        ),
        (
            "scenarios/fetch-strict-info-notice.json",
            _set_body(0, lambda body: body["parts"][0]["warnings"][0].update(severity="warn")),
            "the steps never make exchanges 1 to 3",
        ),
        (
            "scenarios/answer-timed-out.json",
            _first_gap(kind="not_understood"),
            "step 0 expects",
        ),
        (
            "scenarios/answer-timed-out-keeps-reasons.json",
            _first_gap(kind="timed_out"),
            "step 0 expects",
        ),
        (
            "scenarios/answer-unsupported-part.json",
            _first_gap(kind="unknown"),
            "step 0 expects",
        ),
        (
            "scenarios/answer-unknown-kind.json",
            _set_body(0, lambda body: body.update(kind="resolution")),
            "step 0 expects",
        ),
        (
            "scenarios/fetch-partial-nothing-answered.json",
            _set_outcome(1, lambda o: o["error"].update({"class": "DeclinedError"})),
            "step 1 expects",
        ),
        (
            "scenarios/choose-refused-option-out-of-range.json",
            _set_step(1, option=1),
            "the steps make a POST /search/resolve the record lacks",
        ),
        (
            "scenarios/choose-refused-mention-names-two-parts.json",
            _set_step(1, part=1),
            "the steps make a POST /search/resolve the record lacks",
        ),
        (
            "scenarios/choose-part-by-mention.json",
            _set_step(1, part="Germany"),
            "the steps never make exchanges 1 to 1",
        ),
        (
            "scenarios/choose-candidate-two-parts.json",
            _posted(1, lambda entry: entry.pop("entity_groups")),
            "where the rules post",
        ),
        (
            "scenarios/resubmit-candidates-sibling.json",
            _posted(1, lambda entry: entry["candidates"].reverse()),
            "where the rules post",
        ),
        (
            "scenarios/resubmit-candidates-sibling.json",
            _posted(1, lambda entry: entry.update(ordering="broadest_first")),
            "where the rules post",
        ),
        (
            "scenarios/resubmit-placeholder-without-restatement.json",
            _posted(1, lambda entry: entry.update(reason="entity_ambiguous")),
            "where the rules post",
        ),
        (
            "scenarios/choose-option-beside-definite.json",
            _posted(0, lambda entry: entry.update(entry_kind="parsed")),
            "where the rules post",
        ),
        (
            "scenarios/choose-place-two-parts.json",
            _posted(0, lambda entry: entry.update(entry_kind="parsed")),
            "where the rules post",
        ),
        (
            "scenarios/choose-option-beside-definite.json",
            _posted(0, lambda entry: entry.pop("asked")),
            "where the rules post",
        ),
        (
            "scenarios/fetch-spec-narrowed.json",
            lambda doc: doc["exchanges"][1]["request"]["json"]["input"]["entries"][0].update(
                variable_text="ODA"
            ),
            "where the rules post",
        ),
        (
            _GROUP_NARROWED,
            _posted(0, lambda entry: entry.pop("entity_groups")),
            "where the rules post",
        ),
        (_GROUP_REBOUND, _rebound_group_kept, "where the rules post"),
        (
            _REBOUND,
            _posted_entities(lambda entities: entities.pop("destination")),
            "where the rules post",
        ),
        (
            _DROPPED,
            _posted_entities(lambda entities: entities.update(origin=["country/DEU"])),
            "where the rules post",
        ),
        (
            _REBOUND,
            _posted_entities(
                lambda entities: entities.update(origin=["country/DEU", "country/FRA"])
            ),
            "where the rules post",
        ),
        (_REBOUND, _set_step(0, entities={}), "where the rules post"),
        (
            _FETCH,
            lambda doc: doc["call"].append({"op": "fetch"}),
            "does not follow a step in ['choose', 'fetch_answer', 'follow_source', 'search']",
        ),
        (
            _SEARCH,
            lambda doc: doc["exchanges"].append(doc["exchanges"][0]),
            "never make exchanges 1 to 1",
        ),
        (
            _FETCH,
            lambda doc: doc["exchanges"].pop(0),
            "do not fit the steps",
        ),
        (
            "scenarios/fetch-ref.json",
            lambda doc: doc["exchanges"][1]["response"]["headers"].update(
                location="https://storage.googleapis.com/b/o?GoogleAccessId=sa&Signature=s"
            ),
            "keeps a query other than",
        ),
        (
            "scenarios/fetch-ref.json",
            lambda doc: doc["exchanges"][2]["request"].update(
                url="https://storage.googleapis.com/b/o"
            ),
            "keeps a query other than",
        ),
        (
            "scenarios/fetch-null-member.json",
            lambda doc: doc["exchanges"][3]["response"].update(body_file="fetch-ref.parquet"),
            "neither the scenario's own nor one its parent names",
        ),
        (_SEARCH, lambda doc: doc.update(name="search-other"), "differs"),
        (
            _SEARCH,
            lambda doc: doc["call"].insert(0, {"op": "result"}),
            "does not follow a step in ['mint', 'operation']",
        ),
        (
            _SEARCH,
            lambda doc: doc["expect"].append(doc["expect"][0]),
            "1 steps but 2 outcomes",
        ),
        (
            _SEARCH,
            lambda doc: doc.update(
                origin={"kind": "synthetic", "derived_from": "absent", "edit": "None."}
            ),
            "is not a recorded scenario",
        ),
        (
            _FETCH,
            lambda doc: doc["exchanges"][2]["response"].update(body_file="other.bin"),
            "neither the scenario's own",
        ),
        (
            "refs/ref-one-member.json",
            lambda doc: doc.update(error={"by": "schema"}),
            "carries neither or both",
        ),
        (
            "refs/ref-repeated-spec-id-rejected.json",
            lambda doc: doc["ref"]["members"].pop(),
            "breaks rule None, expected 'repeated_spec_id'",
        ),
        (
            "refs/ref-one-member.json",
            lambda doc: doc["ref"]["members"][0]["artifact"].update(digest="sha256:" + "0" * 64),
            f"member 0 digest sha256:{'0' * 64} is no file",
        ),
        (
            "refs/ref-one-member.json",
            lambda doc: doc["ref"]["members"][0].update(content_version="cv_" + "0" * 32),
            "member 0 content_version is not fetch-spec-party-totals-kept's",
        ),
        (
            "refs/ref-one-member.json",
            lambda doc: doc.update(scenario="fetch-spec-frame-layout"),
            "member 0 is no member fetch-spec-frame-layout serves",
        ),
        (
            "refs/ref-one-member.json",
            lambda doc: doc.pop("scenario"),
            "names no scenario that serves its members",
        ),
        (
            "refs/ref-answer-member.json",
            lambda doc: doc["ref"]["members"][0].update(parts=[]),
            "refs/ref-answer-member.json: member 0 parts is not answer-definite-fetch's",
        ),
        (
            "refs/ref-without-party-totals.json",
            lambda doc: doc["ref"]["members"][0]["artifact"]["rendering"].pop(
                "without_party_totals"
            ),
            "refs/ref-without-party-totals.json: member 0 records rendering",
        ),
        (
            "refs/ref-derived-member.json",
            lambda doc: doc["ref"]["members"][0]["roots"][0].update(
                content_version="cv_" + "0" * 32
            ),
            "member 0 root 0 is no member fetch-spec-known-sentence serves",
        ),
        (
            "refs/ref-derived-member.json",
            lambda doc: doc["ref"]["members"][0]["roots"][0]["rendering"].pop(
                "without_party_totals"
            ),
            "refs/ref-derived-member.json: member 0 root 0 records rendering",
        ),
        (
            "refs/ref-derived-member.json",
            lambda doc: doc["ref"]["members"][0]["roots"][0]["rendering"].pop("layout"),
            "refs/ref-derived-member.json: member 0 root 0 records rendering",
        ),
        (
            "refs/ref-derived-member.json",
            lambda doc: doc["ref"]["members"][0]["resolved_periods"][0].update(period="2019"),
            "share replay_key but differ in resolved_periods",
        ),
        (
            "rules/output-comparison.json",
            lambda doc: _comparison_member(doc, "member-count-differs", "right", 1).update(
                content_version=_comparison_member(doc, "member-count-differs", "right", 0)[
                    "content_version"
                ]
            ),
            "share content_version but differ in spec_id",
        ),
        (
            "rules/output-comparison.json",
            lambda doc: _comparison_member(doc, "derived-file-format-differs", "right", 0)[
                "artifact"
            ].update(
                digest=_comparison_member(doc, "derived-file-format-differs", "left", 0)[
                    "artifact"
                ]["digest"]
            ),
            "share artifact_digest but differ in artifact_format",
        ),
        (
            "rules/output-comparison.json",
            lambda doc: _comparison_member(doc, "same-derived-ref", "right", 0)["roots"][0][
                "rendering"
            ].update(groupby={"by": ["time_period"], "op": "sum", "levels": {}}),
            "share content_version but differ in roots",
        ),
        (
            "rules/output-digest.json",
            lambda doc: doc["vectors"][0]["frame"]["rows"][0].__setitem__(0, "dcid:Count_Person"),
            "vector 'two-rows' document is not its frame's",
        ),
        (
            "rules/output-digest.json",
            lambda doc: doc["vectors"][0].update(digest=doc["vectors"][1]["digest"]),
            "vector 'two-rows' digest is not its document's",
        ),
        (
            "rules/output-digest.json",
            lambda doc: next(
                vector for vector in doc["vectors"] if vector["name"] == "quotient-of-sides-swapped"
            ).update(
                variables=next(
                    vector
                    for vector in doc["vectors"]
                    if vector["name"] == "quotient-of-variable-named"
                )["variables"]
            ),
            "vector 'quotient-of-sides-swapped' document is not its frame's",
        ),
        (
            "rules/output-digest.json",
            lambda doc: _digest_vector(doc, "quotient-of-a-sum-of")["name_documents"].pop(
                "mv_ae90cefe711d4addb439f873f2010dba"
            ),
            "mv_ae90cefe711d4addb439f873f2010dba has no name document",
        ),
        (
            "rules/output-digest.json",
            lambda doc: _digest_vector(doc, "quotient-of-variable-named")["name_documents"].update(
                mv_d355e59c50ff8cf07e86a4da12b64297='{"frame_ref":["dcid:Amount_ODA"],'
                '"verb":"quotient_of"}'
            ),
            "mv_d355e59c50ff8cf07e86a4da12b64297 is not its document's",
        ),
        (
            "rules/key-format.json",
            lambda doc: doc["vectors"].append(doc["vectors"][0]),
            "vector 'secret-key-passes' repeats",
        ),
        (
            "client-codes.json",
            _set_action("offline", condition=None),
            "'condition' is a required property",
        ),
        (
            "client-codes.json",
            lambda doc: doc["codes"].reverse(),
            "codes are not sorted",
        ),
        (
            "client-codes.json",
            lambda doc: doc["codes"].insert(1, doc["codes"][0]),
            "'answer_declined' is listed twice",
        ),
        (
            "client-codes.json",
            _add_action(
                {
                    "code": "spec_not_found",
                    "class": "InvalidRequestError",
                    "retryable": False,
                    "condition": "x",
                }
            ),
            "'spec_not_found' is also a code in registries/codes.json and actions.json with "
            "another meaning",
        ),
        (
            "client-codes.json",
            _set_action("deadline_exceeded", retryable=False),
            "'deadline_exceeded' is also a code in registries/codes.json and actions.json with "
            "another meaning",
        ),
        (
            "client-codes.json",
            _add_action(
                {
                    "code": "alternates_unevaluated",
                    "class": "ServerError",
                    "retryable": False,
                    "condition": "x",
                }
            ),
            "'alternates_unevaluated' is also a code in registries/codes.json",
        ),
        (
            "client-codes.json",
            _set_action("answer_declined", **{"class": "SearchWarning"}),
            "raises 'SearchWarning', a class no scenario names",
        ),
        (
            "client-codes.json",
            _set_action("offline", **{"class": "by_status"}),
            "where 'refusal_without_code' alone does",
        ),
        (
            "client-codes.json",
            _drop_action("answer_declined"),
            "'answer_declined' is not a client code of one class",
        ),
        (
            "client-codes.json",
            _set_action("choice_invalid", **{"class": "ContractError"}),
            "client code 'choice_invalid' raises ContractError, not InvalidRequestError",
        ),
        (
            _NO_CHOICE,
            _error_code(1, None),
            "InvalidRequestError code None is neither a refusal's code",
        ),
        (
            _DECLINED,
            _error_code(1, "choice_invalid"),
            "raises InvalidRequestError, not DeclinedError",
        ),
        (
            _NO_CHOICE,
            _error_code(1, "invalid_argument"),
            '"code": "choice_invalid"',
        ),
        (
            _REQUEST_INVALID,
            _set_body(0, lambda body: body.pop("code")),
            '"code": "refusal_without_code"',
        ),
        (
            _TOP5,
            _set_body(0, _one_hint),
            '"code": "slot_defaulted"',
        ),
        (
            "served/SOURCE.json",
            lambda doc: doc.update(commit="8408f1f"),
            "commit is not a 40-character sha",
        ),
        (
            _UNKNOWN_VERSION,
            _refused_without_code(408),
            '"class": "DfoTimeoutError"',
        ),
        (
            _UNKNOWN_VERSION,
            _refused_without_code(410),
            '"class": "NotFoundError"',
        ),
        (
            _NEWER,
            _set_outcome(0, lambda o: o["error"].update(newest_version="cv_" + "2" * 32)),
            "step 0 expects",
        ),
        (
            _NEWER,
            _set_outcome(0, lambda o: o["error"].pop("newest_version")),
            (
                "expect/0: {'error': {'class': 'VersionUnavailableError', 'code': "
                "'artifact_expired', 'trace_id': '00000000000000000000000000000000'}} "
                "is not valid"
            ),
        ),
        (
            "scenarios/fetch-ref-expired-not-reproducible.json",
            _last_response(
                lambda r: r.update(
                    status=200,
                    json={"versions": [{"content_version": "cv_" + "3" * 32}]},
                )
            ),
            "step 0 expects",
        ),
        (
            "scenarios/fetch-ref-expired-rebuild-same-version.json",
            _set_body(0, lambda body: body.update(code="snapshot_not_found")),
            "the steps never make exchanges 1 to 3",
        ),
        (
            "scenarios/fetch-spec-strict-warning.json",
            _set_body(0, lambda body: body["warnings"][0].update(severity="info")),
            "the steps make a POST /search/resolve",
        ),
        (
            "scenarios/fetch-spec-digest-mismatch.json",
            _last_response(lambda r: r.update(body_file="fetch-spec-known-sentence.parquet")),
            "step 0 expects",
        ),
        (
            "scenarios/fetch-spec-frame-layout.json",
            lambda doc: doc["exchanges"][0]["request"]["json"]["options"].pop("layout"),
            "where the rules post",
        ),
        (
            "scenarios/fetch-spec-resubmit-other-spec.json",
            _resubmit_answers_built,
            "the steps make a GET /api/datasets/",
        ),
        (
            "scenarios/fetch-frame-several-readings.json",
            lambda doc: doc["call"][1].pop("layout"),
            "the steps make a POST /datasets the record lacks",
        ),
        (
            _ECHOES,
            _posted(1, lambda entry: entry.pop("assumptions")),
            "where the rules post",
        ),
        (
            _ECHOES,
            _posted(0, lambda entry: entry.pop("assumptions")),
            "where the rules post",
        ),
        (
            "scenarios/resubmit-candidates-sibling.json",
            _posted(1, lambda entry: entry["candidates"][0].pop("assumptions")),
            "where the rules post",
        ),
        (
            "scenarios/answer-candidates-choose-fetch.json",
            _posted(0, lambda entry: entry.pop("assumptions")),
            "where the rules post",
        ),
        (
            "scenarios/choose-candidate-assumed-reading.json",
            _posted(0, lambda entry: entry["assumptions"][0].update(text="ODA")),
            "where the rules post",
        ),
        (
            "scenarios/choose-candidate-assumed-reading.json",
            _set_body(1, lambda body: body.update(rendered_sentence="Other.")),
            "step 1 expects",
        ),
        (
            _NOT_REPRODUCIBLE,
            lambda doc: doc["exchanges"][-1]["request"].update(
                path=doc["exchanges"][-1]["request"]["path"].partition("?")[0]
            ),
            "where the steps make a GET",
        ),
        (_NOT_REPRODUCIBLE, _last_response(_versions_forbidden), "step 0 expects"),
        (_RETRY_503, _repeat(0, 2), "the steps never make exchanges"),
        (
            _RETRY_503,
            _set_body(0, lambda body: body.update(retryable=False)),
            "the steps never make exchanges",
        ),
        (_RETRY_503, _refused_400, "the steps never make exchanges"),
        (
            "scenarios/fetch-retry-after-504.json",
            _repeat(1, 1),
            "the steps never make exchanges",
        ),
        (
            "scenarios/answer-candidates-choose-fetch.json",
            lambda doc: doc["exchanges"][1]["request"].pop("json"),
            "scenarios/answer-candidates-choose-fetch.json: schema",
        ),
        (
            _REBOUND,
            lambda doc: doc["exchanges"][0]["request"].pop("json"),
            "scenarios/fetch-spec-entity-rebound.json: schema",
        ),
        (
            "scenarios/answer-several-readings-folded.json",
            _swap_builds,
            "where the rules post",
        ),
        (
            "scenarios/mint-async-build.json",
            _poll_other_operation,
            "where the steps make a GET /datasets/operations/op_",
        ),
        (
            "scenarios/fetch-spec-known-sentence.json",
            lambda doc: doc["exchanges"][2]["request"].update(
                url="https://storage.googleapis.com/other-bucket/other-object"
                "?X-Goog-Signature=redacted"
            ),
            "where the steps make a GET https://storage.googleapis.com/",
        ),
        (
            "scenarios/fetch-spec-known-sentence.json",
            lambda doc: doc["exchanges"][1]["response"]["headers"].pop("location"),
            "names no location",
        ),
        (
            "scenarios/fetch-spec-member-not-resolvable.json",
            _made_up_code,
            "problem code 'made_up_code' is not in the registry",
        ),
        (
            "scenarios/mint-async-build.json",
            lambda doc: doc["exchanges"][0]["response"].update(status=200),
            "a mint step's build answers 200; a mint expects an operation",
        ),
        (
            "served/openapi.json",
            _drop_paths("/api/graph/"),
            "no route under /api/graph",
        ),
        (
            "served/openapi.json",
            lambda doc: doc["paths"].update({"/api/unknown": {}}),
            "/api/unknown is under no deployed surface",
        ),
        (
            "scenarios/fetch-ref-newest-version.json",
            _set_outcome(0, lambda o: o["newest_version"].update(content_version=None)),
            "step 0 expects",
        ),
        (
            "scenarios/mint-async-build.json",
            _set_step(0, window=[2020, 2023]),
            "scenarios/mint-async-build.json: schema: call/0",
        ),
        (
            "scenarios/search-proxy-unavailable.json",
            _keep_exchanges(2),
            "is a retryable refusal with retries left",
        ),
        (_RETRY_503, _never_retried, "is a retryable refusal with retries left"),
        (
            _SEARCH,
            _search_posts(lambda body: body.update(response_options=None)),
            "where the rules post",
        ),
        (
            _SEARCH,
            _search_posts(lambda body: body.pop("schema_version")),
            "where the rules post",
        ),
        (
            "scenarios/mint-async-build.json",
            _set_step(1, timeout=0.001),
            "scenarios/mint-async-build.json: schema: call/1",
        ),
        (
            "scenarios/search-proxy-unavailable.json",
            _proxy_code("made_up_code"),
            "problem code 'made_up_code' is not in the registry",
        ),
        (
            "scenarios/search-proxy-unavailable.json",
            _proxy_old_body,
            "step 0 expects",
        ),
        (
            "scenarios/search-proxy-unavailable.json",
            _proxy_code("rate_limited"),
            "lists with status 502",
        ),
        (
            "scenarios/search-proxy-unavailable.json",
            _proxy_responses(lambda response: response["json"].pop("retryable")),
            "a proxy problem document is not retryable: true",
        ),
        (
            "scenarios/search-proxy-rate-limited.json",
            _proxy_responses(
                lambda response: response["headers"].update({"content-type": "application/json"})
            ),
            "a proxy problem document is not application/problem+json",
        ),
        (_PROXY_401, _retried_401, "the steps never make exchanges 1 to 2"),
        (
            _PROXY_401,
            _proxy_responses(lambda response: response["json"].update(retryable=True)),
            "a proxy problem document is not retryable: false",
        ),
        (
            "scenarios/search-proxy-origin-not-allowed.json",
            _proxy_responses(lambda response: response["json"].update(retryable=True)),
            "a proxy problem document is not retryable: false",
        ),
        (
            "scenarios/fetch-spec-accepted-running.json",
            _set_body(0, lambda body: body["operation"].update(status="done")),
            "exchange 0: a 202's operation reads done",
        ),
        (
            "proxy-codes.json",
            _add_action({"code": "spec_not_found", "status": 404, "condition": "x"}),
            "'spec_not_found' is also a code in registries/codes.json",
        ),
        (
            "proxy-codes.json",
            _set_action("invalid_api_key", status=403),
            "'invalid_api_key' is also a code in registries/codes.json",
        ),
        (
            "proxy-codes.json",
            _set_action("invalid_api_key", **{"class": "ContractError"}),
            "'invalid_api_key' is also a code in registries/codes.json and actions.json with "
            "another meaning",
        ),
        (
            "proxy-codes.json",
            _set_action("route_removed", **{"class": "GoneError"}),
            "'route_removed' names the class 'GoneError', which no action raises",
        ),
        (
            "proxy-codes.json",
            _add_action({"code": "binding_mismatch", "status": 404, "condition": "x"}),
            "'binding_mismatch' is also a code in registries/codes.json",
        ),
        (
            "proxy-codes.json",
            _add_action({"code": "alternates_unevaluated", "status": 404, "condition": "x"}),
            "'alternates_unevaluated' is also a code in registries/codes.json",
        ),
        (
            "warning-codes.json",
            _drop_action("ref_digest_changed"),
            "no row for 'ref_digest_changed'",
        ),
        (
            "warning-codes.json",
            _drop_action("route_deprecated"),
            "no row for 'route_deprecated'",
        ),
        (
            "warning-codes.json",
            _drop_action("series_left_out"),
            "no row for 'series_left_out'",
        ),
        (
            "warning-codes.json",
            _add_action({"code": "key_too_long", "class": "DfoWarning", "condition": "x"}),
            "'key_too_long' is a warning no rule issues",
        ),
        (
            "warning-codes.json",
            _add_action({"code": "offline", "class": "DfoWarning", "condition": "x"}),
            "'offline' is also a code in client-codes.json",
        ),
        (
            "scenarios/fetch-ref.json",
            lambda doc: doc["exchanges"][1]["response"]["headers"].update(
                location="http://localhost:19493/b/o?X-Goog-Signature=redacted"
            ),
            "names localhost:19493, where a record's absolute URL names",
        ),
        (
            "scenarios/fetch-ref.json",
            lambda doc: doc["exchanges"][2]["request"].update(
                url="http://127.0.0.1:4443/b/o?X-Goog-Signature=redacted"
            ),
            "names 127.0.0.1:4443, where a record's absolute URL names",
        ),
        (_FETCH, _redirect_to(_FOREIGN), "names downloads.example.com"),
        (_FETCH, _redirect_to(_FOREIGN), "the steps never make exchanges 2 to 2"),
        (
            "scenarios/fetch-spec-relative-location.json",
            lambda doc: doc["exchanges"][2]["request"].update(origin_path="/bytes"),
            "where the steps make a GET /api/datasets/",
        ),
        (
            "scenarios/fetch-spec-empty-narrowing.json",
            _posted_scope({"facets": {}}),
            "where the rules post",
        ),
        (
            "scenarios/fetch-spec-empty-narrowing.json",
            _posted_scope({"entities": {}}),
            "where the rules post",
        ),
        (
            _SEARCH,
            lambda doc: doc["exchanges"][0]["response"].pop("json"),
            "step 0 expects",
        ),
        (
            _SEARCH,
            lambda doc: doc["origin"].update(dfo_commit="f" * 40),
            "is not scenario-source.json's commit",
        ),
        (
            "scenarios/fetch-ref-signed-url-refused-twice.json",
            _second_fetch_served,
            "step 0 expects",
        ),
        (
            "scenarios/operation-failed-without-error.json",
            _error_code(1, "refusal_without_code"),
            "step 1 expects",
        ),
        (
            "client-codes.json",
            _set_action("offline", retryable=None),
            "'retryable' is a required property",
        ),
        (
            "client-codes.json",
            _set_action("offline", retryable="by_status"),
            "'offline' takes its retryable flag by_status",
        ),
        (
            "scenarios/newest-version-unreadable-page.json",
            lambda doc: doc["expect"].__setitem__(0, {"newest_version": {"content_version": None}}),
            "step 0 expects",
        ),
        (
            _RETRY_503,
            _set_outcome(0, lambda o: o["answer"].update(retry_waits=[0.5])),
            "step 0 expects",
        ),
        (
            "scenarios/fetch-spec-504-retry-after.json",
            _set_outcome(0, lambda o: o["dataset"].update(retry_waits=[0.5])),
            "step 0 expects",
        ),
        (
            _SUNSET,
            _set_outcome(0, lambda o: o["answer"].pop("warnings")),
            "step 0 expects",
        ),
        (
            _SUNSET,
            _set_outcome(1, lambda o: o["answer"].update(warnings=["route_deprecated"])),
            "step 1 expects",
        ),
        (
            "scenarios/answer-unknown-part-status.json",
            _set_body(0, lambda body: body["parts"][1].update(status=7)),
            "the step follows no answer",
        ),
        (
            "scenarios/answer-definite-fetch.json",
            _set_body(
                0,
                lambda body: body["parts"][0]["spec"]["definition"].update(
                    spec_id="spec_" + "0" * 32
                ),
            ),
            "the step follows no answer",
        ),
        (
            "scenarios/choose-place-one-part.json",
            _without_data_query,
            "the steps never make exchanges 1 to 1",
        ),
        (
            "scenarios/fetch-spec-member-not-resolvable.json",
            lambda doc: doc["exchanges"][0]["response"]["headers"].update(
                {"content-type": "text/html"}
            ),
            "step 0 expects",
        ),
        (
            _SAME_ORIGIN_ARTIFACT,
            _artifact_urls("https://downloads.example.com"),
            "the steps never make exchanges 1 to 2",
        ),
        (
            _FOREIGN_ARTIFACT,
            _artifact_urls(_recorded_origin("fetch-spec-known-sentence")),
            "the steps make a GET /api/datasets/",
        ),
        (
            _SAME_ORIGIN_ARTIFACT,
            _artifact_urls("http://127.0.0.1:8083"),
            "the steps never make exchanges 1 to 2",
        ),
        (_SERVER_WARNING, _warned(0, []), "step 0 expects"),
        (_SERVER_WARNING, _warned(1, []), "step 1 expects"),
        (
            _SERVER_WARNING,
            _warned(1, ["route_deprecated", "server_warning"]),
            "step 1 expects",
        ),
        (_SERVER_WARNING, _warned(2, ["route_deprecated"]), "step 2 expects"),
        (_SERVER_WARNING, _warned(2, ["server_warning"]), "step 2 expects"),
        (_POLL_REFUSED, _repeat(4, 1), "the steps never make exchanges 7 to"),
        (
            _POLL_REFUSED,
            _set_outcome(0, lambda o: o["dataset"]["long_builds"][0]["poll_waits"].pop(0)),
            "step 0 expects",
        ),
        (_POLL_NOT_FOUND, _repeat(1, 1), "the steps never make exchanges 2 to 2"),
        (
            _POLL_NOT_FOUND,
            _set_body(1, lambda body: body.update(retryable=True)),
            "the record lacks",
        ),
        (_CUT_OFF_THEN_BUSY, _repeat(1, 1), "the steps never make exchanges 2 to 2"),
        (
            _BUSY_THEN_CUT_OFF,
            _ends_in({"class": "ServerError", "code": "timeout", "trace_id": "0" * 32}, 2),
            "is a retryable refusal with retries left",
        ),
        (
            _BUSY_THEN_CUT_OFF,
            _set_outcome(0, lambda o: o["dataset"].update(retry_waits=[0.5])),
            "step 0 expects",
        ),
        (
            "client-codes.json",
            _drop_action("key_empty"),
            "no row for 'key_empty', an error the key-lookup rule raises",
        ),
        (
            "client-codes.json",
            _drop_action("profile_not_found"),
            "no row for 'profile_not_found', an error the key-lookup rule raises",
        ),
        (
            "client-codes.json",
            _drop_action("profile_without_key"),
            "no row for 'profile_without_key', an error the key-lookup rule raises",
        ),
        (
            "client-codes.json",
            _drop_action("credentials_file_invalid"),
            ("no row for 'credentials_file_invalid', an error the key-lookup rule raises"),
        ),
        (
            "client-codes.json",
            _set_action("key_empty", **{"class": "ContractError"}),
            "takes 'ContractError', not 'AuthenticationError'",
        ),
        ("scenarios/search-no-json-body.json", _trace(None), "step 0 expects"),
        ("scenarios/fetch-spec-strict-warning.json", _trace(None), "step 0 expects"),
        (_TOP5, _header_trace(0, None), "step 1 expects"),
        (_NO_CHOICE, _trace("f" * 32, 1), "step 1 expects"),
        (_NO_CHOICE, _header_trace(0, "4" * 32), "step 1 expects"),
        (
            "scenarios/fetch-spec-digest-mismatch.json",
            _trace("f" * 32),
            "step 0 expects",
        ),
        ("scenarios/answer-timed-out.json", _trace(None, 1), "step 1 expects"),
        (
            "scenarios/choose-refused-shared-label.json",
            _trace("5" * 32, 1),
            "step 1 expects",
        ),
        (_DECLINED, _header_trace(0, None), "step 1 expects"),
        (_CODELESS, _trace("2" * 32), "step 0 expects"),
        (
            _CODELESS,
            _set_body(0, lambda body: body.pop("trace_id")),
            "step 0 expects",
        ),
        ("scenarios/search-unauthorized.json", _trace(None), "step 0 expects"),
        ("scenarios/search-proxy-unavailable.json", _trace("f" * 32), "step 0 expects"),
        ("scenarios/answer-empty-parts.json", _trace("f" * 32), "step 0 expects"),
        (_NEWER, _trace(None), "step 0 expects"),
        (
            _CODELESS,
            _set_outcome(0, lambda o: o["error"].pop("trace_id")),
            "'code': 'refusal_without_code'}} is not valid",
        ),
        (
            "scenarios/search-proxy-unavailable.json",
            lambda doc: doc["exchanges"][0]["response"]["json"].update(
                code=["transient_unavailable"]
            ),
            "problem code ['transient_unavailable'] is not in the registry",
        ),
        (
            _FETCH,
            _artifact_urls("https://storage.googleapis.com"),
            "the steps never make exchanges 1 to 2",
        ),
        (
            _FETCH,
            _set_body(0, lambda body: body["definition"].pop("identity")),
            "the steps never make exchanges 1 to 2",
        ),
        (
            "scenarios/answer-definite-fetch.json",
            _first_part(lambda part: part["spec"]["definition"].pop("identity")),
            "the step follows no answer",
        ),
        (
            "scenarios/answer-definite-fetch.json",
            _first_part(lambda part: part["spec"].pop("resolved")),
            "the step follows no answer",
        ),
        (
            "scenarios/answer-nested-specs-unchecked.json",
            lambda doc: doc["exchanges"][1]["response"]["json"]["parts"][0]["spec"].pop("resolved"),
            "step 1 expects",
        ),
        (_SEARCH, _set_body(0, lambda body: body.update(parts=[])), "step 0 expects"),
        (
            _SEARCH,
            lambda doc: doc["exchanges"][0]["response"].update(json=[]),
            "step 0 expects",
        ),
        (
            _CODELESS,
            _set_body(0, lambda body: body.update(retryable=True)),
            "is a retryable refusal with retries left",
        ),
        (_CODELESS, _repeat(0, 1), "the steps never make exchanges 1 to 1"),
        (
            "scenarios/search-unauthorized.json",
            _repeat(0, 1),
            "the steps never make exchanges 1 to 1",
        ),
        (
            _ECHOES_SEPARATE,
            _first_entry(lambda entry: entry.pop("separate")),
            "where the rules post",
        ),
        (
            _ECHOES_SEPARATE,
            _first_entry(lambda entry: entry.update(separate=False)),
            "where the rules post",
        ),
        (
            _ECHOES_SEPARATE,
            _first_entry(lambda entry: entry.pop("operations")),
            "where the rules post",
        ),
        (
            _ECHO_DROPS,
            _posted(1, lambda entry: entry["operations"][0].update(over=3)),
            "where the rules post",
        ),
        (
            _ECHO_DROPS,
            _posted(1, lambda entry: entry["assumptions"][1].update(note="unread")),
            "where the rules post",
        ),
        (
            _ECHO_DROPS,
            _posted(1, lambda entry: entry["assumptions"][1]["refs"].append(110)),
            "where the rules post",
        ),
        (
            _ECHO_DROPS,
            _posted(0, lambda entry: entry["assumptions"].append(7)),
            "where the rules post",
        ),
        (
            _PLACEHOLDER,
            _first_entry(lambda entry: entry.update(code="scope_unsupported")),
            "where the rules post",
        ),
        (
            "scenarios/choose-refused-unknown-status.json",
            _first_part(
                lambda part: part.update(
                    status="unsupported", unsupported={"code": "scope_too_broad"}
                )
            ),
            "the record lacks",
        ),
        (
            "scenarios/choose-refused-part-without-variable-text.json",
            _first_part(lambda part: part.update(variable_text="GDP")),
            "the record lacks",
        ),
        (
            "scenarios/choose-refused-shared-label.json",
            _second_option(label="Congo [Republic]"),
            "the record lacks",
        ),
        (
            "scenarios/choose-option-two-part-query.json",
            _first_part(_one_part_query),
            "the record lacks",
        ),
        ("scenarios/answer-timed-out.json", _diagnostics_trace, "step 1 expects"),
        ("scenarios/answer-empty-parts.json", _trace(None), "step 0 expects"),
        (
            "scenarios/operation-failed-without-error.json",
            _trace(None, 1),
            "step 1 expects",
        ),
        (
            "scenarios/choose-option-two-part-query.json",
            _trace(None, 1),
            "step 1 expects",
        ),
        (
            "scenarios/fetch-spec-poll-refused-backoff.json",
            _poll_waits(lambda waits: waits.__setitem__(2, waits[1])),
            "step 0 expects",
        ),
        (
            "scenarios/fetch-spec-poll-refused-retry-after.json",
            _poll_waits(lambda waits: waits.__setitem__(1, waits[0])),
            "step 0 expects",
        ),
        (
            _FETCH,
            lambda doc: doc["exchanges"][2]["response"].update(status=206),
            "the record lacks",
        ),
        (
            _FETCH,
            lambda doc: doc["exchanges"][1]["response"].update(status=204),
            "the steps never make exchanges 2 to 2",
        ),
        (
            _FETCH,
            lambda doc: doc["exchanges"][1]["response"].update(status=201, json={}),
            "the steps never make exchanges 2 to 2",
        ),
        (
            _SEARCH,
            _no_data_options(lambda options: dict(enumerate(options))),
            "expects",
        ),
        (_SEARCH, _no_data_options(lambda options: None), "step 0 expects"),
        (_GROUP_NARROWED, _built_destination_as_objects, "where the rules post"),
        (
            "scenarios/choose-part-by-mention.json",
            _mentions_a_string,
            "the steps never make exchanges 1 to 1",
        ),
        (
            "scenarios/answer-candidates-choose-fetch.json",
            _set_body(
                0,
                lambda body: body["parts"][0]["candidates"]["specs"].__setitem__(0, "x"),
            ),
            "the step follows no answer",
        ),
        (
            _FETCH,
            lambda doc: _set_cut(doc, {}),
            f"{_FETCH}: the exchanges do not fit the steps: _UnfitError('exchange 0 posts",
        ),
        (
            _FETCH,
            lambda doc: _set_cut(doc, {"party_totals": True, "without_party_totals": True}),
            f"{_FETCH}: the exchanges do not fit the steps: _UnfitError('exchange 0 posts",
        ),
        (
            "scenarios/fetch-spec-party-totals-kept.json",
            lambda doc: doc["call"][0].pop("party_totals"),
            (
                "scenarios/fetch-spec-party-totals-kept.json: the exchanges do not fit "
                "the steps: _UnfitError('exchange 0 posts"
            ),
        ),
        (
            "scenarios/mint-async-build.json",
            lambda doc: doc["call"][0].pop("party_totals"),
            (
                "scenarios/mint-async-build.json: the exchanges do not fit the "
                "steps: _UnfitError('exchange 0 posts"
            ),
        ),
        (
            _FETCH,
            _set_outcome(0, lambda o: o["dataset"]["columns"].reverse()),
            f"{_FETCH}: step 0: columns",
        ),
        (
            _FOLDED,
            _part_rows(lambda d: d["columns"].append(d["columns"].pop(1))),
            f"{_FOLDED}: step 1: columns",
        ),
        (
            "scenarios/fetch-ref.json",
            _set_outcome(0, _swap_columns("currency", "base_year")),
            "scenarios/fetch-ref.json: step 0: columns",
        ),
        (
            "scenarios/fetch-ref.json",
            _set_outcome(0, lambda o: o["dataset"]["columns"].remove("price_basis")),
            "scenarios/fetch-ref.json: step 0: columns",
        ),
        (
            "scenarios/answer-definite-fetch.json",
            _set_outcome(1, _served_order_after_reading_columns),
            "scenarios/answer-definite-fetch.json: step 1: columns",
        ),
        (
            "rules/reading-order.json",
            _vector(
                "varying-column-follows-reading-columns",
                _served_order_after_reading_columns,
            ),
            (
                "vector 'varying-column-follows-reading-columns' orders its "
                "columns or rows otherwise"
            ),
        ),
        (
            "rules/reading-order.json",
            _vector("stack-crs-and-dac2a", lambda v: v["columns"].remove("part")),
            "vector 'stack-crs-and-dac2a' orders its columns or rows otherwise",
        ),
        (
            "rules/reading-order.json",
            _vector(
                "ties-keep-served-order",
                lambda v: v["rows"].insert(1, v["rows"].pop(2)),
            ),
            "vector 'ties-keep-served-order' orders its columns or rows otherwise",
        ),
        (
            "rules/reading-order.json",
            _vector(
                "varying-column-follows-reading-columns",
                lambda v: v["rows"].insert(1, v["rows"].pop(2)),
            ),
            (
                "vector 'varying-column-follows-reading-columns' orders its "
                "columns or rows otherwise"
            ),
        ),
        (
            "rules/reading-order.json",
            _vector("null-sorts-last", lambda v: v["rows"].insert(0, v["rows"].pop())),
            "vector 'null-sorts-last' orders its columns or rows otherwise",
        ),
        (
            "rules/reading-order.json",
            lambda doc: doc.pop("reading_columns"),
            ("rules/reading-order.json: missing or unreadable, or holds no reading_columns"),
        ),
        (
            "rules/operation-outputs.json",
            _vector(
                "growth-as-a-fraction",
                lambda v: v["arguments"].update(window=["2018", "2018"]),
            ),
            "vector 'growth-as-a-fraction' has a window that does not start before",
        ),
        (
            "rules/rules.schema.json",
            _rename_series_left_out,
            "warning-codes.json: no row for 'series_omitted'",
        ),
        (
            "refs/ref-derived-member.json",
            lambda doc: doc["ref"]["members"][0].update(parts=["ODA to Kenya"]),
            "refs/ref-derived-member.json: ref fails the schema at members/0/parts",
        ),
        (
            "scenarios/fetch-ref.json",
            lambda doc: doc["call"][0]["ref"].update(format_version=2),
            "scenarios/fetch-ref.json: schema: call/0/ref/format_version: 1 was",
        ),
        (
            "scenarios/search-retry-after-past-cap.json",
            lambda doc: doc["exchanges"][0]["response"]["headers"].update({"retry-after": "60"}),
            "the record holds no retry of POST /search/resolve",
        ),
        (
            "scenarios/search-retry-after-503.json",
            _allowance_exhausted,
            "scenarios/search-retry-after-503.json: the steps never make exchanges",
        ),
        (
            "rules/reading-order.json",
            _vector("ties-keep-served-order", lambda v: v["members"][0]["rows"][0].pop()),
            "vector 'ties-keep-served-order' member 0 has a row of",
        ),
        (
            "rules/reading-order.json",
            _vector(
                "nested-cells-compare-by-value",
                lambda v: v["members"][0]["rows"][1].__setitem__(4, [1]),
            ),
            "vector 'nested-cells-compare-by-value' member 0 column 'flags' is no Arrow column",
        ),
        (
            "rules/reading-order.json",
            _vector(
                "nested-cells-compare-by-value",
                lambda v: v["members"][0]["rows"][1].__setitem__(2, {"a": "x", "b": 2}),
            ),
            "vector 'nested-cells-compare-by-value' member 0 column 'meta' is no Arrow column",
        ),
        (
            "rules/reading-order.json",
            _vector("stack-crs-and-dac2a", _time_period_written_as_text),
            "vector 'stack-crs-and-dac2a' mixes JSON types in column",
        ),
        (
            "scenarios/fetch-ref-expired-file-selector.json",
            _selector_query_with_cut,
            ("scenarios/fetch-ref-expired-file-selector.json: the exchanges do not fit the steps"),
        ),
        (
            "scenarios/fetch-ref-artifact-unlisted.json",
            _selector_query_with_cut,
            ("scenarios/fetch-ref-artifact-unlisted.json: the exchanges do not fit the steps"),
        ),
        (
            "rules/file-selector.json",
            _vector(
                "long-cut",
                lambda v: v.update(query="format=parquet&bundle=false&without_party_totals=true"),
            ),
            "vector 'long-cut' gives a query other than selector_query's",
        ),
        (
            "rules/file-selector.json",
            _vector(
                "keys-in-listed-order",
                lambda v: v.update(query="layout=frame&bundle=true&format=csv"),
            ),
            "vector 'keys-in-listed-order' gives a query other than selector_query's",
        ),
        (
            "rules/file-selector.json",
            lambda doc: doc.pop("query_keys"),
            "rules/file-selector.json: missing or unreadable, or holds no query_keys",
        ),
        (
            "scenarios/fetch-spec-party-totals-left-out.json",
            _party_totals(0, lambda d: d.pop("party_totals_left_out")),
            "fetch-spec-party-totals-left-out.json: step 0 expects",
        ),
        (
            "scenarios/fetch-spec-party-totals-kept.json",
            _party_totals(0, lambda d: d.update(party_totals_left_out=[_LEFT_OUT_ENTRY])),
            "fetch-spec-party-totals-kept.json: step 0 expects",
        ),
        (
            "scenarios/search-warning-top5.json",
            _party_totals(2, lambda d: d["party_totals_left_out"][0].pop("provenance")),
            "search-warning-top5.json: step 2 expects",
        ),
        (
            "scenario.schema.json",
            lambda doc: doc["$defs"]["error"]["properties"]["class"]["enum"].remove("BundleError"),
            "'hash_mismatch' raises 'BundleError', a class no scenario names",
        ),
        (
            _SAVED,
            _saved_key("dfo.dataset", lambda d: {**d, "later": True}),
            "dfo.dataset: <root>: Additional properties are not allowed",
        ),
        (
            _SAVED,
            lambda doc: doc["metadata"].update({"dfo.question": "NaN"}),
            "dfo.question: not JSON",
        ),
        (
            "saved-files/saved-fetched-at-not-json-rejected.json",
            lambda doc: doc["metadata"].update({"dfo.fetched_at": '"2026-10-28T22:26:01Z"'}),
            "the schema accepts a saved file it should reject",
        ),
        (
            "saved-files/saved-member-rows-count-rejected.json",
            _saved_key("dfo.dataset", lambda d: {**d, "member_rows": [96]}),
            "breaks rule None, expected 'format_invalid'",
        ),
        (
            "provenance/provenance-answer.json",
            lambda doc: doc["provenance"]["members"][0].update({"pinned": "no"}),
            "provenance-answer.json: schema: members/0/pinned",
        ),
        (
            "provenance/provenance-member-disagrees-rejected.json",
            lambda doc: doc["provenance"]["members"][0].update(
                {"content_version": "cv_219fc5386675dcca1fc91197c39ac885"}
            ),
            "breaks rule None, expected 'format_invalid'",
        ),
        (
            _RANK,
            _tree_arguments(1, lambda a: a.update(partition_by=["origin"])),
            "partition_by and rank_by both name ['origin']",
        ),
        (
            _RANK,
            _tree_arguments(1, lambda a: a.update(partition_by=[])),
            "partition_by is a non-empty list of distinct column words",
        ),
        (
            _SUMMED,
            _tree_arguments(0, lambda a: a.update(partition_by=["destination"])),
            "aggregate takes no partition_by",
        ),
        (
            _SPARSE,
            _tree_arguments(1, lambda a: a.update(allow_sparse_breakdowns=False)),
            "allow_sparse_breakdowns is given only as true, not false",
        ),
        (
            _RANK,
            lambda doc: doc["call"][1]["tree"]["arguments"].pop("partition_by"),
            "where the rules post",
        ),
        (
            _RANK,
            lambda doc: doc["call"][0].update(latest=True),
            "where the rules post",
        ),
        (
            _SUMMED,
            _set_outcome(0, lambda o: o["analysis"]["stat_vars_summed"][0].update(count=47)),
            "step 0 expects",
        ),
        (
            _SUMMED,
            _set_outcome(0, lambda o: o["analysis"].update(derived_roots=[])),
            "step 0 expects",
        ),
        (_SUMMED, _pending_first(), "step 0 expects"),
        (
            _STORED_MANIFEST,
            lambda doc: doc["call"][0].pop("include"),
            "where the rules post",
        ),
        (
            _STORED,
            lambda doc: doc["exchanges"][1]["response"]["json"]["resolved_roots"][0].update(
                freshness="stale"
            ),
            "step 1 expects",
        ),
        (
            _STORED_MANIFEST,
            lambda doc: doc["exchanges"][0]["response"]["json"]["manifest"].update(
                content_version="ocv_" + "0" * 32
            ),
            "step 0 expects",
        ),
        (
            _HEADS_MIXED,
            _set_outcome(0, lambda o: o["stored_versions"].update(changed=[])),
            "step 0 expects",
        ),
        (
            _HEADS_MIXED,
            lambda doc: doc["exchanges"][0]["request"].update(
                path="/datasets/heads?"
                + "&".join(
                    reversed(doc["exchanges"][0]["request"]["path"].split("?")[1].split("&"))
                )
            ),
            "where the steps make a GET /datasets/heads?",
        ),
        (
            _HEADS_MIXED,
            lambda doc: doc["call"][0]["built"]["heads"].reverse(),
            "built lists its heads sorted by spec_id, each once",
        ),
        (
            _HEADS_MIXED,
            _set_body(0, lambda b: b["heads"].append(b["heads"][0])),
            "step 0 expects",
        ),
        (
            _HEADS_REFUSED,
            lambda doc: doc["call"][1].update(targets=doc["call"][1]["targets"][:64]),
            "the steps make a GET /datasets/heads?",
        ),
        (
            _SOURCES,
            _followed_input(lambda posts: posts["entries"][0].update(variable_text="aid")),
            "where the rules post",
        ),
        (
            _SOURCES,
            _followed_input(
                lambda posts: posts["entries"][0]["origin"]["entity_groups"]["origin"].update(
                    holds_multilaterals=1
                )
            ),
            "where the rules post",
        ),
        (
            _SOURCES,
            lambda doc: doc["exchanges"][0]["request"]["json"].update(schema_version=True),
            "where the rules post",
        ),
        (
            _SOURCES,
            _followed(_click_retried_after_a_number),
            "is a retryable refusal with retries left",
        ),
        (
            _SOURCES,
            _followed(
                lambda doc: doc["exchanges"][1]["response"]["json"]["parts"][0]["sources"][
                    2
                ].update(current=True)
            ),
            "step 1 expects",
        ),
        (
            _SOURCES,
            _followed(
                lambda doc: doc["call"][1].update(
                    source=next(
                        row["key"]
                        for row in doc["exchanges"][0]["response"]["json"]["parts"][0]["sources"]
                        if row["current"]
                    )
                )
            ),
            "the exchanges do not fit the steps",
        ),
        (
            _OPTION_BESIDE,
            lambda doc: doc["exchanges"][1]["response"]["json"]["parts"][0]["asked"].update(
                window="latest"
            ),
            "step 1 changes untouched part(s) [0]",
        ),
        (
            _OPTION_BESIDE,
            lambda doc: doc["exchanges"][1]["response"]["json"]["parts"][0].update(
                restatement={"variable_text": "GDP", "source_code": "NY.GDP.MKTP.CD"}
            ),
            "step 1 changes untouched part(s) [0]",
        ),
        (
            _PICK,
            _posted(0, lambda entry: entry.pop("asked", None)),
            "the exchanges do not fit the steps",
        ),
        (
            _OPTION_BESIDE,
            lambda doc: doc["exchanges"][0]["response"]["json"].update(status="definite"),
            "the answer's status 'definite' is not 'mixed'",
        ),
        (
            _PICK,
            lambda doc: doc["exchanges"][1]["response"]["json"]["parts"][0].update(
                asked={
                    **doc["exchanges"][1]["response"]["json"]["parts"][0]["asked"],
                    "window": "all",
                }
            ),
            "does not keep the asked its posted ready entry supplied",
        ),
        (
            _CANDIDATES_SIBLING,
            _sibling_reading_asks_all,
            "step 1 changes untouched part(s) [1]",
        ),
    ],
    ids=[
        "strict-pointer-unresolved",
        "strict-pointer-optional",
        "strict-pointer-nullable",
        "strict-enum-value-gone",
        "strict-pointer-repeated",
        "action-row-missing",
        "action-row-no-data-reason-missing",
        "action-row-for-a-warning",
        "action-row-for-an-unknown-code",
        "actions-unsorted",
        "gap-kind-missing",
        "choose-without-choice",
        "answer-action-on-a-problem-code",
        "recorded-body-missing-a-strict-member",
        "recorded-body-unknown-part-status",
        "recorded-request-extra-member",
        "unrouted-path",
        "unserved-method",
        "problem-code-wrong-status",
        "strict-member-untyped",
        "strict-member-open-union",
        "expect-wrong-error-class",
        "expect-wrong-gap-kind",
        "expect-wrong-option-count",
        "expect-wrong-complete",
        "expect-stale-after-action-change",
        "capability-unavailable-reported",
        "expect-stale-after-gap-kind-change",
        "answer-without-kind",
        "expect-wrong-content-version",
        "stacked-without-part-column",
        "part-rows-wrong-part-value",
        "part-rows-missing",
        "part-rows-wrong-sum",
        "expect-wrong-search-warning",
        "strict-fetch-made-lenient",
        "warn-notice-raises-on-strict",
        "expect-wrong-timed-out-gap",
        "expect-timed-out-gap-over-the-reason",
        "expect-wrong-unsupported-gap",
        "known-kind-raises-nothing",
        "partial-fetch-nothing-answered",
        "refusal-option-in-range",
        "refusal-part-named",
        "mention-names-no-part",
        "definite-entry-without-groups",
        "candidates-entry-reordered",
        "candidates-entry-ordering-recomputed",
        "placeholder-entry-wrong-reason",
        "definite-part-posted-parsed",
        "refused-part-entry-posted-parsed",
        "definite-entry-without-asked",
        "identity-resubmit-wrong-variable-text",
        "kept-group-dropped",
        "rebound-role-group-kept",
        "unnamed-role-dropped",
        "null-role-kept",
        "named-role-merged",
        "no-role-named-posts-entities",
        "answer-fetch-after-spec-fetch",
        "exchange-never-made",
        "exchanges-unfit",
        "location-v2-signed",
        "signed-url-without-redacted-query",
        "body-file-of-another-scenario",
        "scenario-name-mismatch",
        "step-out-of-order",
        "outcome-count-mismatch",
        "synthetic-without-a-parent",
        "body-file-misnamed",
        "ref-example-both-verdicts",
        "ref-example-wrong-verdict",
        "ref-digest-stale",
        "ref-content-version-stale",
        "ref-member-not-served",
        "ref-without-scenario",
        "ref-parts-not-served",
        "ref-rendering-not-posted",
        "ref-derived-root-not-served",
        "ref-derived-root-rendering-not-posted",
        "ref-derived-root-not-in-frame-layout",
        "ref-derived-replay-with-other-periods",
        "derived-version-with-other-op-spec",
        "derived-file-in-two-formats",
        "derived-version-with-other-root-rendering",
        "output-digest-document-not-frames",
        "output-digest-not-documents",
        "output-digest-variable-not-named",
        "output-digest-inner-name-without-document",
        "output-digest-name-not-its-documents",
        "rule-vector-repeated",
        "client-code-without-condition",
        "client-codes-unsorted",
        "client-code-repeated",
        "client-code-is-an-action-code",
        "client-code-shares-a-registry-code-at-another-retryable-value",
        "client-code-is-a-registry-code",
        "client-code-raises-a-warning",
        "client-code-by-status-beside-refusal-without-code",
        "client-code-the-rules-raise-missing",
        "client-code-class-changed",
        "client-error-without-code",
        "client-error-code-of-another-class",
        "client-error-code-the-rules-do-not-raise",
        "refusal-without-code",
        "search-warning-one-hint-code",
        "source-commit-short",
        "status-408-without-code",
        "status-410-without-code",
        "expect-wrong-newest-version",
        "version-unavailable-without-newest-version",
        "newest-version-from-the-versions-route",
        "unknown-version-ends-the-lookup",
        "info-warning-raises-on-strict",
        "digest-match-raises",
        "frame-build-posts-long-options",
        "resubmit-answering-another-spec",
        "several-readings-fetched-long",
        "definite-entry-without-its-assumptions",
        "chosen-entry-without-its-reading-assumptions",
        "candidate-without-its-reading-assumptions",
        "one-part-pick-without-its-reading-assumptions",
        "one-part-pick-rewords-its-reading-assumptions",
        "picked-sentence-not-taken-from-the-response",
        "versions-without-limit",
        "versions-forbidden-raises",
        "retry-past-the-budget",
        "retry-of-a-refusal-not-retryable",
        "retry-of-a-400",
        "build-504-retried-twice",
        "pick-posted-without-a-body",
        "build-posted-without-a-body",
        "builds-in-another-order",
        "poll-of-another-operation",
        "signed-url-not-the-redirect",
        "redirect-without-location",
        "synthetic-problem-code-unregistered",
        "mint-answering-200",
        "served-document-without-graph",
        "served-document-with-unknown-surface",
        "newest-version-not-the-listed-one",
        "mint-step-narrowed",
        "retry-short-of-the-budget",
        "retryable-refusal-never-retried",
        "search-posts-an-extra-member",
        "search-without-schema-version",
        "step-timeout",
        "proxy-code-unlisted",
        "proxy-old-body-reads-without-code",
        "proxy-code-wrong-status",
        "proxy-problem-without-retryable",
        "proxy-problem-in-plain-json",
        "proxy-invalid-api-key-retried",
        "proxy-invalid-api-key-retryable",
        "proxy-origin-not-allowed-retryable",
        "accepted-operation-reads-done",
        "proxy-code-is-a-problem-registry-code",
        "proxy-code-shares-a-v2-code-at-another-status",
        "proxy-code-names-a-class-its-action-does-not-raise",
        "proxy-code-names-a-class-no-action-raises",
        "proxy-code-is-a-no-data-registry-code",
        "proxy-code-is-a-warning-registry-code",
        "warning-code-ref-digest-changed-missing",
        "warning-code-missing",
        "warning-code-series-left-out-missing",
        "warning-code-no-rule-issues",
        "warning-code-is-a-client-code",
        "location-localhost-alias",
        "signed-url-other-port",
        "location-foreign-origin-recorded",
        "location-foreign-origin-raises",
        "relative-location-against-the-origin",
        "empty-facets-posts-scope",
        "empty-entities-posts-scope",
        "search-200-without-body",
        "dfo-commit-not-the-served-commit",
        "second-signed-fetch-served",
        "failed-operation-without-error-uncoded",
        "client-code-without-retryable",
        "client-code-retryable-by-status",
        "unreadable-versions-page-reads-as-none",
        "retry-waits-backoff-over-retry-after",
        "build-retry-waits-backoff-over-retry-after",
        "sunset-warning-missing",
        "sunset-warning-repeated",
        "part-status-not-a-string",
        "definition-spec-id-mismatch",
        "one-part-option-without-data-query",
        "refusal-in-another-content-type",
        "artifact-url-foreign-fetched",
        "artifact-url-same-origin-refused",
        "artifact-url-other-port-fetched",
        "server-warning-missing",
        "deprecation-pair-keyed-per-process",
        "server-warning-repeated",
        "server-warning-new-message-missing",
        "deprecation-new-pair-missing",
        "poll-retried-past-the-budget",
        "poll-wait-after-refusal-missing",
        "non-retryable-poll-polled-again",
        "poll-refusal-made-retryable",
        "build-posted-twice-after-cut-off",
        "cut-off-after-a-503-not-posted-again",
        "cut-off-retry-waits-short",
        "key-lookup-reason-key-empty-missing",
        "key-lookup-reason-profile-not-found-missing",
        "key-lookup-reason-profile-without-key-missing",
        "key-lookup-reason-credentials-file-invalid-missing",
        "key-lookup-reason-of-another-class",
        "unexpected-response-without-its-response-trace-id",
        "data-warning-without-its-response-trace-id",
        "search-warning-without-its-answer-trace-id",
        "choice-invalid-with-a-trace-id",
        "choice-invalid-takes-the-answer-trace-id",
        "storage-failure-with-a-trace-id",
        "answer-incomplete-without-its-answer-trace-id",
        "choice-invalid-takes-the-answer-response-trace-id",
        "answer-declined-without-its-answer-trace-id",
        "trace-id-of-the-header-over-the-body",
        "trace-id-header-fallback-ignored",
        "trace-id-header-fallback-dropped",
        "trace-id-on-a-refusal-with-neither",
        "trace-id-on-a-client-error",
        "version-unavailable-without-its-refusal-trace-id",
        "error-outcome-without-trace-id",
        "proxy-code-not-a-string",
        "artifact-url-on-storage-fetched",
        "manifest-without-identity-read",
        "search-spec-without-identity-read",
        "search-spec-without-resolved-read",
        "read-spec-without-resolved-beside-unread-ones",
        "empty-parts-read-as-an-answer",
        "search-body-not-an-object-read",
        "codeless-refusal-retryable-by-body-unretried",
        "codeless-refusal-not-retryable-retried",
        "unchanged-key-sent-again-after-401",
        "separate-not-echoed",
        "separate-false-echoed",
        "operations-not-echoed",
        "unread-operation-member-echoed",
        "unknown-assumption-member-echoed",
        "unread-ref-echoed",
        "unread-assumption-echoed",
        "placeholder-of-another-code",
        "unknown-status-refusal-on-a-postable-part",
        "variable-text-refusal-on-a-named-part",
        "shared-label-refusal-on-distinct-labels",
        "two-part-query-refusal-on-a-one-part-query",
        "trace-id-read-from-diagnostics",
        "body-contract-violation-without-its-trace-id",
        "failed-operation-without-its-header-trace-id",
        "option-contract-violation-without-its-answer-trace-id",
        "refused-poll-repeats-its-backoff-wait",
        "refused-poll-retry-after-ignored",
        "signed-fetch-206-read-as-the-file",
        "files-route-204-read-as-a-redirect",
        "files-route-201-read-as-a-redirect",
        "no-data-options-as-an-object-counted",
        "no-data-options-null-counted",
        "bound-entities-as-objects-compared",
        "mentions-as-a-string-matched",
        "candidate-spec-not-an-object-read",
        "party-totals-left-in-by-default",
        "party-totals-cut-disagreeing",
        "party-totals-kept-without-the-option",
        "mint-party-totals-left-in-by-default",
        "columns-out-of-reading-order",
        "stacked-columns-out-of-reading-order",
        "served-order-of-other-columns-swapped",
        "served-column-dropped",
        "constant-columns-before-varying-ones",
        "reading-order-vector-in-served-order",
        "reading-order-stacked-vector-without-part",
        "reading-order-ties-reordered",
        "reading-order-series-interleaved-by-year",
        "reading-order-null-sorted-first",
        "reading-order-without-reading-columns",
        "growth-window-that-does-not-advance",
        "series-left-out-warning-renamed-in-its-rule",
        "derived-member-with-parts",
        "fetch-of-a-format-2-ref",
        "retry-after-at-the-cap-waited",
        "allowance-exhausted-not-retried",
        "reading-order-vector-row-ragged",
        "reading-order-vector-list-items-mix-types",
        "reading-order-vector-struct-field-mixes-types",
        "reading-order-vector-column-mixes-types",
        "selector-query-carries-the-cut",
        "unlisted-artifact-selector-query-carries-the-cut",
        "file-selector-vector-carries-the-cut",
        "file-selector-vector-out-of-key-order",
        "file-selector-without-query-keys",
        "party-totals-left-out-not-expected",
        "party-totals-expected-where-none-were-left-out",
        "party-totals-provenance-dropped",
        "client-code-class-outside-the-scenario-schema",
        "saved-dataset-with-a-key-it-does-not-name",
        "saved-key-holding-nan",
        "saved-reject-example-the-schema-accepts",
        "saved-rule-example-that-breaks-no-rule",
        "provenance-with-a-key-it-does-not-name",
        "provenance-rule-example-that-breaks-no-rule",
        "partition-by-names-a-ranked-column",
        "partition-by-empty",
        "partition-by-outside-rank",
        "sparse-breakdowns-false",
        "analysis-post-other-than-its-step",
        "analysis-post-without-the-steps-latest",
        "stat-vars-summed-count-not-served",
        "derived-roots-not-served",
        "pending-wait-not-expected",
        "analysis-post-without-the-steps-include",
        "stored-freshness-not-expected",
        "embedded-manifest-of-another-pair",
        "stored-versions-changed-not-expected",
        "stored-versions-ids-not-sorted",
        "stored-versions-built-not-sorted",
        "stored-versions-head-listed-twice",
        "stored-versions-64-specs-refused",
        "follow-source-posts-another-request",
        "follow-source-posts-a-number-for-a-boolean",
        "search-posts-a-boolean-for-a-number",
        "follow-source-retried-after-a-number-for-a-boolean",
        "follow-source-current-row-not-expected",
        "follow-source-row-without-request",
        "choose-sibling-asked-changes",
        "choose-sibling-series-code-changes",
        "pick-posts-the-built-identity-beside-its-ready-entry",
        "answer-status-not-its-parts",
        "pick-drops-its-ready-entrys-asked",
        "candidates-sibling-reading-asked-changes",
    ],
)
def test_a_broken_contract_is_reported(
    package_dir: Path,
    target: str,
    change: Callable[[Any], None],
    expected: str,
) -> None:
    _edit(package_dir / target, change)
    problems = validator.validate()
    assert any(expected in problem for problem in problems), problems


@pytest.mark.parametrize(
    ("left", "right", "same"),
    # The same cases as packages/client-contract/tests/test_rules.py.
    [
        (1, 1.0, True),
        (True, 1, False),
        (float("nan"), float("nan"), True),
        (None, None, True),
        ("1", 1, False),
        ([True], [1], False),
        ([float("nan")], [float("nan")], True),
        ([1], [1.0], True),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1.0}, True),
        ({"a": True}, {"a": 1}, False),
    ],
)
def test_cells_are_the_same_value_as_json_values(left: Any, right: Any, same: bool) -> None:
    assert validator.same_value(left, right) is same
    table = validator.table_from_rows(["c"], [[left], [right]])
    assert ("c" in table.same) is same


def _parquet(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def _nan(payload: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000 | payload))[0]


@pytest.mark.parametrize(
    "cells",
    [[0.0, -0.0], [_nan(0), _nan(1)]],
    ids=["signed-zeros", "nan-payloads"],
)
def test_a_vector_and_its_parquet_file_group_columns_alike(cells: list[float]) -> None:
    """Cells `same_value` holds the same, which Arrow's `unique` tells apart,
    are one value on both paths."""
    rows = [[2021 - i, "x", cell] for i, cell in enumerate(cells)]
    columns = ["time_period", "label", "amount"]
    vector = validator.table_from_rows(columns, rows)
    served = validator.served_table(
        _parquet(pa.table({name: [row[i] for row in rows] for i, name in enumerate(columns)}))
    )
    assert "amount" in served.same
    assert validator.column_groups([served], []) == validator.column_groups([vector], [])


def test_a_served_table_reads_list_struct_and_nan_columns() -> None:
    """Columns `unique` cannot hash are judged cell by cell, and a NaN column
    holds one value, in one table and over stacked ones."""
    data = _parquet(
        pa.table(
            {
                "listed": [[1, 2], [1, 2]],
                "struct": [{"a": 1}, {"a": 2}],
                "nan": [float("nan"), float("nan")],
            }
        )
    )
    table = validator.served_table(data)
    assert set(table.same) == {"listed", "nan"}
    assert table.nested == {"listed", "struct"}
    groups = validator.column_groups([table], [])
    assert groups.varying == ("struct",) and groups.sort_keys == []
    assert not validator._varies("nan", [table, table])
    assert validator._varies("struct", [table])


def test_a_spec_built_in_two_renderings_keys_each_by_its_file() -> None:
    """A ref member's rendering is checked against the build that answered
    its file, so each of a spec's two builds keeps its own rendering."""
    cut = {"format": "parquet", "bundle": False, "without_party_totals": True}
    plain = {"format": "parquet", "bundle": False}

    def build(options: dict[str, Any], digest: str) -> dict[str, Any]:
        artifact = {"artifact_digest": digest, "rendering": options}
        return {
            "request": {
                "method": "POST",
                "path": "/datasets",
                "json": {"options": options},
            },
            "response": {
                "status": 200,
                "json": {"definition": {"spec_id": "spec_a"}, "artifacts": [artifact]},
            },
        }

    scenario = {"exchanges": [build(cut, "sha256:a"), build(plain, "sha256:b")]}
    posted = validator.posted_renderings(scenario)
    assert posted == {"sha256:a": [cut], "sha256:b": [plain]}
    requested = {"format": "parquet", "bundle": False, "party_totals": False}
    scenario = {"exchanges": [build(requested, "sha256:a")]}
    assert validator.posted_renderings(scenario) == {"sha256:a": [cut]}


@pytest.mark.parametrize(
    "cut",
    [
        {"party_totals": False},
        {"without_party_totals": True},
        {"party_totals": False, "without_party_totals": True},
    ],
    ids=["request-spelling", "served-spelling", "both"],
)
def test_a_build_may_post_the_cut_in_either_spelling(
    package_dir: Path, cut: dict[str, Any]
) -> None:
    _edit(package_dir / _FETCH, lambda doc: _set_cut(doc, cut))
    assert validator.validate() == []


_KEEP_KEYS = [
    {"party_totals": True},
    {"without_party_totals": False},
    {"party_totals": True, "without_party_totals": False},
]
_KEEP_IDS = ["request-spelling", "served-spelling", "both"]


@pytest.mark.parametrize("kept", _KEEP_KEYS, ids=_KEEP_IDS)
def test_a_build_that_keeps_party_totals_posts_no_cut_key(
    package_dir: Path, kept: dict[str, Any]
) -> None:
    path = "scenarios/fetch-spec-party-totals-kept.json"
    _edit(package_dir / path, lambda doc: _set_cut(doc, kept))
    problems = validator.validate()
    assert any("_UnfitError('exchange 0 posts" in problem for problem in problems)


@pytest.mark.parametrize(
    ("rendering", "cut"),
    [
        ({}, False),
        ({"party_totals": False}, True),
        ({"without_party_totals": True}, True),
        ({"party_totals": False, "without_party_totals": True}, True),
        *((kept, None) for kept in _KEEP_KEYS),
        ({"party_totals": False, "without_party_totals": False}, None),
        ({"party_totals": True, "without_party_totals": True}, None),
        ({"party_totals": "false"}, None),
    ],
)
def test_the_cut_reads_only_cut_values(rendering: dict[str, Any], cut: bool | None) -> None:
    assert validator.party_totals_cut(rendering) is cut


def test_a_fetch_posts_the_cut_as_party_totals_false() -> None:
    rendering = validator.fetch_rendering(None)
    assert rendering == {
        "format": "parquet",
        "bundle": False,
        "without_party_totals": True,
    }
    body = validator.build_body({"spec_id": "s", "definition": {}}, None, rendering)
    assert body["options"] == {
        "format": "parquet",
        "bundle": False,
        "party_totals": False,
    }
    kept = validator.fetch_rendering(None, party_totals=True)
    body = validator.build_body({"spec_id": "s", "definition": {}}, None, kept)
    assert body["options"] == {"format": "parquet", "bundle": False}


def test_a_selector_query_writes_only_booleans_in_lower_case() -> None:
    query = validator.selector_query({"format": "CSV", "bundle": True}, ["format", "bundle"])
    assert query == "format=CSV&bundle=true"


def test_a_resumed_result_takes_the_rendering_its_build_posted() -> None:
    cut = {"format": "parquet", "bundle": False, "without_party_totals": True}
    manifest = {"artifacts": [{"artifact_digest": "sha256:a", "rendering": cut}]}
    assert validator.resumed_rendering(None, manifest) == cut
    manifest["artifacts"][0]["rendering"] = {
        "format": "parquet",
        "bundle": False,
        "party_totals": False,
    }
    assert validator.resumed_rendering(None, manifest) == cut
    manifest["artifacts"][0]["rendering"] = {"format": "parquet", "bundle": False}
    assert validator.resumed_rendering(None, manifest) == validator.rendering_for(None)


@pytest.mark.parametrize("rule", ["reading-order", "file-selector"])
def test_a_missing_rule_table_is_reported(package_dir: Path, rule: str) -> None:
    (package_dir / "rules" / f"{rule}.json").unlink()
    assert any(
        problem.startswith(f"rules/{rule}.json: missing") for problem in validator.validate()
    )


def test_a_record_that_holds_only_under_its_recorded_host_is_reported(
    package_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second replay moves the recorded origin a response names to the
    replay's own; without the move, the manifest of
    fetch-spec-same-origin-artifact-url names a host the replay is not on."""
    monkeypatch.setattr(validator, "relocated", lambda exchanges, *_: [dict(e) for e in exchanges])
    problems = validator.validate()
    name = "scenarios/fetch-spec-same-origin-artifact-url.json: replayed under"
    assert [p for p in problems if "replayed under" in p] == [
        p for p in problems if p.startswith(name)
    ]
    assert any(p.startswith(name) for p in problems), problems


@pytest.mark.parametrize("body_trace", ["", 7], ids=["empty", "a-number"])
def test_a_body_trace_id_that_is_not_a_non_empty_string_reads_as_absent(
    package_dir: Path, body_trace: Any
) -> None:
    """A problem document's trace_id that is empty or not a string reads as
    absent, so the refusal carries its x-dfo-trace-id header."""

    def change(doc: Any) -> None:
        response = doc["exchanges"][0]["response"]
        response["json"]["trace_id"] = body_trace
        doc["expect"][0]["error"]["trace_id"] = response["headers"]["x-dfo-trace-id"]

    _edit(package_dir / _CODELESS, change)
    problems = validator.validate()
    assert not [p for p in problems if _CODELESS in p], problems


_DEGRADED = {"code": "engine_degraded", "severity": "degraded", "message": "slow"}


@pytest.mark.parametrize(
    ("diagnostics", "warns"),
    [
        ("timed out", False),
        ([_DEGRADED], False),
        ({"warnings": [_DEGRADED]}, True),
    ],
    ids=["a-string", "a-list-of-warnings", "an-object-as-control"],
)
def test_diagnostics_that_is_not_an_object_holds_no_warnings(
    package_dir: Path, diagnostics: Any, warns: bool
) -> None:
    """The served schema rejects the body, which is a separate problem. The
    replay reads the answer, and a fetch that expects no SearchWarning holds
    when diagnostics is a string or a list, even a list of warnings, and
    differs from the expectation when it is an object whose warnings read."""
    target = "scenarios/answer-definite-fetch.json"
    _edit(
        package_dir / target,
        _set_body(0, lambda body: body.update(diagnostics=diagnostics)),
    )
    replayed = [p for p in validator.validate() if target in p and "response body:" not in p]
    assert bool(replayed) is warns, replayed


def test_one_record_that_crashes_its_derivation_is_its_own_problem(
    package_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception while deriving one record's outcomes is that record's
    problem, and every other record is still checked."""
    step = validator._Replay.step

    def crashing(self: Any, chosen: dict[str, Any]) -> dict[str, Any]:
        if chosen.get("question") == "should donors give more aid to Kenya?":
            raise TypeError("a malformed member the rules missed")
        return step(self, chosen)

    monkeypatch.setattr(validator._Replay, "step", crashing)
    _edit(package_dir / _FETCH, _set_outcome(0, lambda o: o.update(dataset={})))
    problems = validator.validate()
    assert any(p.startswith(_DECLINED) and "TypeError" in p for p in problems), problems
    assert any(p.startswith(_FETCH) for p in problems), problems


@pytest.mark.parametrize(
    ("headers", "reported"),
    [
        ({}, True),
        ({"cache-control": "no-store"}, True),
        ({"cache-control": "public, max-age=60"}, False),
    ],
    ids=["untraced", "untraced-private", "shared-cacheable"],
)
def test_a_recorded_response_without_a_trace_id_is_reported(
    package_dir: Path, headers: dict[str, str], reported: bool
) -> None:
    """The server sends x-dfo-trace-id on every API response but one marked
    Cache-Control: public, so a recorded response without it is one the
    server did not send."""

    def change(doc: Any) -> None:
        kept = doc["exchanges"][0]["response"]["headers"]
        del kept["x-dfo-trace-id"]
        kept.update(headers)

    _edit(package_dir / _FETCH, change)
    problems = validator.validate()
    found = [p for p in problems if "carries no x-dfo-trace-id" in p]
    assert bool(found) is reported, problems


def test_a_retired_code_with_a_row_is_reported(package_dir: Path) -> None:
    _edit(validator.REGISTRY_PATH, _retire("spec_not_found"))
    problems = validator.validate()
    assert any("'spec_not_found' is retired refusal" in p for p in problems), problems


def test_a_missing_body_file_is_reported(package_dir: Path) -> None:
    (package_dir / "scenarios" / "fetch-spec-known-sentence.parquet").unlink()
    problems = validator.validate()
    assert any("is missing" in p for p in problems), problems
    assert validator.main() == 1


def test_a_symlinked_body_file_is_reported(package_dir: Path, tmp_path: Path) -> None:
    body = package_dir / "scenarios" / "fetch-spec-known-sentence.parquet"
    outside = tmp_path / "outside.parquet"
    body.rename(outside)
    body.symlink_to(outside)
    problems = validator.validate()
    assert any(
        "'fetch-spec-known-sentence.parquet'" in p and "is a symlink" in p for p in problems
    ), problems
    assert validator.main() == 1


def test_an_orphan_body_file_is_reported(package_dir: Path) -> None:
    (package_dir / "scenarios" / "stray.parquet").write_bytes(b"")
    problems = validator.validate()
    assert any("no scenario names this body file" in p for p in problems), problems


_ASSUMED = {"kind": "place_scope", "binding_ref": "where:", "text": "every place"}


@pytest.mark.parametrize(
    ("item", "read"),
    [
        (_ASSUMED, _ASSUMED),
        ({**_ASSUMED, "refs": ["a", 1, None]}, {**_ASSUMED, "refs": ["a"]}),
        ({**_ASSUMED, "refs": "a"}, _ASSUMED),
        ({**_ASSUMED, "refs": None}, _ASSUMED),
        ({**_ASSUMED, "note": "x"}, _ASSUMED),
        ({**_ASSUMED, "text": None}, None),
        ({"kind": "place_scope", "text": "every place"}, None),
        ("assumed", None),
    ],
    ids=[
        "whole",
        "refs-string-items",
        "refs-not-a-list",
        "refs-null",
        "unknown-member",
        "text-null",
        "binding-ref-missing",
        "not-an-object",
    ],
)
def test_an_assumption_reads_as_its_schema_members(item: Any, read: Any) -> None:
    assert validator.read_assumption(item) == read


_RANK = {"verb": "rank", "phrase": "top 5 donors"}


@pytest.mark.parametrize(
    ("item", "read"),
    [
        (
            {**_RANK, "over": "place", "target_year": 2020},
            {**_RANK, "over": "place", "target_year": 2020},
        ),
        (
            {**_RANK, "over": None, "target_year": None},
            {**_RANK, "over": None, "target_year": None},
        ),
        ({**_RANK, "over": 3, "target_year": True}, _RANK),
        ({**_RANK, "target_year": 2020.0}, {**_RANK, "target_year": 2020}),
        ({**_RANK, "target_year": 2020.5}, _RANK),
        ({**_RANK, "note": "x"}, _RANK),
        ({"verb": 7, "phrase": "top 5 donors"}, None),
        ({"verb": "rank"}, None),
        (42, None),
    ],
    ids=[
        "whole",
        "optional-null",
        "optional-of-another-type",
        "target-year-a-whole-float",
        "target-year-fractional",
        "unknown-member",
        "verb-a-number",
        "phrase-missing",
        "not-an-object",
    ],
)
def test_an_operation_reads_as_its_schema_members(item: Any, read: Any) -> None:
    # JSON text tells 2020 from 2020.0, which compare equal in Python.
    assert json.dumps(validator.read_operation(item)) == json.dumps(read)


def test_an_assumptions_list_with_no_item_read_echoes_empty() -> None:
    """A list none of whose items reads still states that the reading assumed
    nothing, where a part with no list posts no assumptions."""
    spec = {"spec_id": "spec_a"}
    part = {"status": "definite", "assumptions": [7, {**_ASSUMED, "kind": 1}]}
    assert validator.reading_echo(part, spec) == []
    assert validator.reading_echo({"status": "definite"}, spec) is None


_IDENTITY = {"identity_version": "spec1", "shape": {"kind": "statvar_schema"}}
_SERVED_ENTRY = {
    "entry_kind": "identity",
    "variable_text": "aid flows",
    "identity": _IDENTITY,
    "asked": {"excluded_datasets": ["dataset/OECDDAC1"]},
}
_DEFINITE = {
    "status": "definite",
    "variable_text": "aid flows",
    "spec": {"spec_id": "spec_a", "definition": {"identity": _IDENTITY}},
}
_BUILT = {"entry_kind": "identity", "identity": _IDENTITY, "variable_text": "aid flows"}


@pytest.mark.parametrize(
    ("part", "posted"),
    [
        ({**_DEFINITE, "entry": _SERVED_ENTRY}, _SERVED_ENTRY),
        (
            {
                **_DEFINITE,
                "entry": {**_SERVED_ENTRY, "origin": {"identity": _IDENTITY}},
            },
            {**_SERVED_ENTRY, "origin": {"identity": _IDENTITY}},
        ),
        (_DEFINITE, _BUILT),
        ({**_DEFINITE, "entry": None}, _BUILT),
    ],
    ids=["entry-verbatim", "entry-with-origin", "no-entry-builds", "null-entry-builds"],
)
def test_a_part_not_chosen_posts_its_entry(part: Any, posted: Any) -> None:
    """A part the choice leaves alone posts the entry the server built for
    it, origin and asked included, and a part without one posts the entry a
    client builds."""
    assert validator.resubmit_entry(copy.deepcopy(part), None) == posted


def _answer(*parts: dict[str, Any]) -> Any:
    return validator.answer_from_body({"kind": "resolution", "parts": list(parts)})


_READY_ENTRY = {
    "entry_kind": "identity",
    "variable_text": "mortality",
    "identity": _IDENTITY,
    "assumptions": [],
    "asked": {"measure": [], "window": "named"},
}
_PICKED = {"spec_id": "spec_a", "definition": {"identity": _IDENTITY}}
_CANDIDATES = {
    "status": "candidates",
    "variable_text": "mortality",
    "candidates": {"specs": [_PICKED]},
    "reading_assumptions": {"spec_a": []},
}


@pytest.mark.parametrize(
    ("part", "posted"),
    [
        ({**_CANDIDATES, "reading_entries": {"spec_a": _READY_ENTRY}}, _READY_ENTRY),
        (
            _CANDIDATES,
            {
                "entry_kind": "identity",
                "identity": _IDENTITY,
                "assumptions": [],
                "variable_text": "mortality",
            },
        ),
        (
            {**_CANDIDATES, "reading_entries": {"spec_b": _READY_ENTRY}},
            {
                "entry_kind": "identity",
                "identity": _IDENTITY,
                "assumptions": [],
                "variable_text": "mortality",
            },
        ),
    ],
    ids=["ready-entry-verbatim", "no-ready-entries-builds", "other-reading-builds"],
)
def test_a_pick_posts_its_ready_entry(part: Any, posted: Any) -> None:
    """The picked candidate posts its part's `reading_entries` item under its
    spec_id unchanged, `asked` included, and builds its identity entry when
    the part serves none for it."""
    choice = validator.Choice(0, candidate=_PICKED)
    assert validator.resubmit_entry(copy.deepcopy(part), choice) == posted


_PLACES = {"Congo [DRC]": "country/COD", "Congo [Republic]": "country/COG"}


def _ambiguous(
    *labels: str,
    source_code: str | None = None,
    targets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """A no_data part offering one place option per label, each posting the
    place `targets`, else `_PLACES`, names for its label."""
    places = {**_PLACES, **(targets or {})}
    options = [
        {
            "label": label,
            "mentions": ["Congo"],
            "entity_choice": 0,
            "data_query": {
                "kind": "parsed",
                "parts": [
                    {
                        "variable_text": "GDP",
                        "entities": [{"text": "Congo", "dcid": places[label]}],
                    }
                ],
            },
        }
        for label in labels
    ]
    part: dict[str, Any] = {
        "status": "no_data",
        "no_data": {"reason": "entity_ambiguous", "options": options},
    }
    if source_code is not None:
        part["restatement"] = {"variable_text": "GDP", "source_code": source_code}
    return part


@pytest.mark.parametrize(
    ("sibling", "changed_parts"),
    [
        (_ambiguous("Congo [DRC]", "Congo [Republic]"), []),
        (_ambiguous(), [1]),
        (_ambiguous("Congo [DRC]"), [1]),
        (_ambiguous("Congo [Republic]", "Congo [DRC]"), [1]),
        (_ambiguous("Congo [DRC]", "Congo [Republic]", source_code="X.Y"), [1]),
        (
            _ambiguous(
                "Congo [DRC]",
                "Congo [Republic]",
                targets={"Congo [DRC]": "country/COG"},
            ),
            [1],
        ),
    ],
    ids=[
        "kept",
        "options-lost",
        "option-lost",
        "options-reordered",
        "series-code-gained",
        "same-label-other-target",
    ],
)
def test_a_choice_reports_a_sibling_that_lost_its_choices(
    sibling: dict[str, Any], changed_parts: list[int]
) -> None:
    """A choice on part 0 leaves an ambiguous sibling changed when its option
    keys, what each option submits, or its series code differ, so an option
    that keeps its label and posts another place is a change."""
    before = _answer(_offered("spec_s"), _ambiguous("Congo [DRC]", "Congo [Republic]"))
    after = _answer(_read("definite", "spec_s"), sibling)
    outcome = validator.chosen_outcome(before, after, 0, {})
    assert outcome["answer"]["chosen"] == {"changed_parts": changed_parts}


@pytest.mark.parametrize(
    ("operations", "hints"),
    [
        ([_RANK], {'Not done: rank ("top 5 donors")': "rank"}),
        (
            [{**_RANK, "phrase": "aide au Sénégal"}],
            {'Not done: rank ("aide au Sénégal")': "rank"},
        ),
        ([{**_RANK, "phrase": 5}, "rank"], {}),
    ],
    ids=["ascii-phrase", "non-ascii-phrase", "operation-not-read"],
)
def test_an_operation_not_done_is_one_hint(operations: list[Any], hints: dict[str, str]) -> None:
    """The phrase is quoted as JSON with its characters kept, as both clients
    quote it, and an operation that does not read gives no hint."""
    spec = {"spec_id": "spec_a", "definition": {"spec_id": "spec_a"}}
    answer = _answer({"status": "definite", "spec": spec, "operations": operations})
    assert validator.reading_hints(answer) == hints


def test_a_click_on_an_offered_source_row_validates(package_dir: Path) -> None:
    _edit(package_dir / _SOURCES, _followed())
    assert validator.validate() == []


_ROW_REQUEST = {"kind": "dataset_resubmit", "entries": []}
_SOURCE_ROWS = [
    {"key": "provenance/A", "current": True},
    {"key": "provenance/B", "request": _ROW_REQUEST},
    {"key": "provenance/C", "request": "greyed"},
    {"key": "provenance/D", "request": _ROW_REQUEST},
    {"key": "provenance/D", "request": _ROW_REQUEST},
    {"key": "provenance/F", "current": True, "request": _ROW_REQUEST},
    {"key": "provenance/G", "status": "greyed", "request": _ROW_REQUEST},
]


@pytest.mark.parametrize(
    ("part", "source"),
    [
        (True, 1),
        (0, True),
        (1, 1),
        (0, 9),
        (0, "provenance/E"),
        (0, "provenance/D"),
        (0, "provenance/A"),
        (0, 2),
        (0, "provenance/F"),
        (0, 6),
    ],
    ids=[
        "part-boolean",
        "source-boolean",
        "part-without-sources",
        "index-out-of-range",
        "unknown-key",
        "key-on-two-rows",
        "current-row",
        "request-not-an-object",
        "current-row-with-a-request",
        "greyed-row-with-a-request",
    ],
)
def test_a_click_on_a_row_without_one_request_is_refused(part: int, source: int | str) -> None:
    spec = {"spec_id": "spec_a", "definition": {"spec_id": "spec_a"}}
    answer = _answer(
        {"status": "definite", "spec": spec, "sources": _SOURCE_ROWS},
        {"status": "definite", "spec": spec},
    )
    with pytest.raises(validator.ClientError) as raised:
        validator.source_request(answer, part, source)
    assert raised.value.code == "choice_invalid"


@pytest.mark.parametrize("source", [1, "provenance/B"], ids=["index", "key"])
def test_a_click_posts_the_rows_request_unchanged(source: int | str) -> None:
    answer = _answer({"status": "no_data", "sources": _SOURCE_ROWS})
    assert validator.source_request(answer, 0, source) == _ROW_REQUEST


def _read(
    status: str,
    spec_id: str | None = None,
    current: str | None = None,
    **members: Any,
) -> Any:
    part: dict[str, Any] = {"status": status, **members}
    if status == "no_data":
        part["no_data"] = {"reason": "no_observations"}
    if spec_id is not None:
        part["spec"] = {"spec_id": spec_id, "definition": {"spec_id": spec_id}}
    if current is not None:
        part["sources"] = [{"key": current, "current": True}, {"key": "other"}]
    return part


@pytest.mark.parametrize(
    ("after", "followed"),
    [
        (
            [_read("definite", "spec_b", "provenance/B"), _read("definite", "spec_s")],
            {"current_source": "provenance/B", "changed_parts": []},
        ),
        (
            [_read("definite", "spec_b"), _read("definite", "spec_t")],
            {"current_source": None, "changed_parts": [1]},
        ),
        (
            [_read("definite", "spec_b", "provenance/B"), _read("no_data")],
            {"current_source": "provenance/B", "changed_parts": [1]},
        ),
        (
            [_read("definite", "spec_b", "provenance/B")],
            {"current_source": "provenance/B", "changed_parts": [1]},
        ),
        (
            [
                _read("definite", "spec_b", "provenance/B"),
                _read("definite", "spec_s"),
                _read("no_data"),
            ],
            {"current_source": "provenance/B", "changed_parts": [2]},
        ),
        (
            [
                _read("definite", "spec_b", "provenance/B"),
                _read("definite", "spec_s", asked={"measure": "net"}),
            ],
            {"current_source": "provenance/B", "changed_parts": [1]},
        ),
        (
            [
                _read("definite", "spec_b", "provenance/B"),
                _read("definite", "spec_s", origin={"kind": "other"}),
            ],
            {"current_source": "provenance/B", "changed_parts": [1]},
        ),
    ],
    ids=[
        "kept",
        "sibling-other-spec",
        "sibling-other-status",
        "sibling-lost",
        "added",
        "sibling-other-asked",
        "sibling-other-origin",
    ],
)
def test_a_click_reports_the_current_row_and_the_parts_it_changed(
    after: list[dict[str, Any]], followed: dict[str, Any]
) -> None:
    before = _answer(_read("definite", "spec_a", "provenance/A"), _read("definite", "spec_s"))
    outcome = validator.followed_outcome(before, _answer(*after), 0, {})
    assert outcome["answer"]["followed"] == followed


def _row(**members: Any) -> dict[str, Any]:
    return {"key": "provenance/A", "label": "A", "request": {"n": 1}, **members}


@pytest.mark.parametrize(
    ("sibling_row", "changed_parts"),
    [
        (_row(request={"n": 2, "entries": [{"origin": None}]}), []),
        (_row(label="B"), [1]),
        (_row(status="greyed"), [1]),
        (_row(label=float("nan")), [1]),
    ],
    ids=[
        "only-request-changes",
        "label-changes",
        "status-changes",
        "non-finite-member",
    ],
)
def test_a_click_reads_a_siblings_source_rows_without_their_request(
    sibling_row: dict[str, Any], changed_parts: list[int]
) -> None:
    """A row's `request` embeds the whole resubmitted answer, so it changes on
    every part after a click; any other member of the row is a change."""
    before = _answer(
        _read("definite", "spec_a", "provenance/A"),
        _read("definite", "spec_s", sources=[_row()]),
    )
    after = _answer(
        _read("definite", "spec_b", "provenance/B"),
        _read("definite", "spec_s", sources=[sibling_row]),
    )
    outcome = validator.followed_outcome(before, after, 0, {})
    assert outcome["answer"]["followed"]["changed_parts"] == changed_parts


def _offered(*spec_ids: str, ordering: str = "intent_rank", truncated: bool | int = False) -> Any:
    specs = [{"spec_id": i, "definition": {"spec_id": i}} for i in spec_ids]
    candidates = {"specs": specs, "ordering": ordering, "truncated": truncated}
    return {"status": "candidates", "candidates": candidates}


def _malformed_item() -> Any:
    """The offered set with a candidate item that is no object between its two
    candidates, which reading the objects alone would leave out."""
    part = _offered("spec_s", "spec_t")
    part["candidates"]["specs"].insert(1, "spec_x")
    return part


@pytest.mark.parametrize(
    ("sibling", "changed_parts"),
    [
        (_offered("spec_s", "spec_t"), []),
        (_offered("spec_t", "spec_s"), [1]),
        (_offered("spec_s", "spec_u"), [1]),
        (_offered("spec_s", "spec_t", ordering="broadest_first"), [1]),
        (_offered("spec_s", "spec_t", truncated=True), [1]),
        (_offered("spec_s", "spec_t", truncated=0), [1]),
        (_malformed_item(), [1]),
    ],
    ids=[
        "kept",
        "reordered",
        "replaced",
        "other-ordering",
        "truncated",
        "truncated-number",
        "item-no-object",
    ],
)
def test_a_click_reports_a_candidates_sibling_whose_set_changed(
    sibling: dict[str, Any], changed_parts: list[int]
) -> None:
    """A mixed answer: the candidates sibling counts as changed when its
    candidates, their order, `ordering` or `truncated` differ, even with the
    same number of candidates."""
    before = _answer(_read("definite", "spec_a", "provenance/A"), _offered("spec_s", "spec_t"))
    after = _answer(_read("definite", "spec_b", "provenance/B"), sibling)
    outcome = validator.followed_outcome(before, after, 0, {})
    assert outcome["answer"]["followed"]["changed_parts"] == changed_parts


@pytest.mark.parametrize(
    "candidates",
    [
        {"specs": "spec_s", "ordering": "intent_rank", "truncated": False},
        {"specs": [{"spec_id": 1}], "ordering": "intent_rank", "truncated": False},
    ],
    ids=["specs-no-list", "spec-id-no-string"],
)
def test_a_click_reports_a_sibling_whose_candidates_are_malformed(
    candidates: dict[str, Any],
) -> None:
    """A sibling that reads the same malformed way before and after has no
    reading, so it counts as changed instead of equal."""

    def malformed() -> Any:
        return {"status": "candidates", "candidates": dict(candidates)}

    before = _answer(_read("definite", "spec_a", "provenance/A"), malformed())
    after = _answer(_read("definite", "spec_b", "provenance/B"), malformed())
    outcome = validator.followed_outcome(before, after, 0, {})
    assert outcome["answer"]["followed"]["changed_parts"] == [1]


def _candidate(**resolved: Any) -> dict[str, Any]:
    return {
        "spec_id": "spec_a",
        "definition": {"spec_id": "spec_a"},
        "resolved": resolved,
    }


@pytest.mark.parametrize(
    "part",
    [
        {"status": "candidates", "candidates": {"specs": [_candidate()] * 2}},
        {
            "status": "no_data",
            "no_data": {"reason": "r", "options": [{"label": "a"}, {"label": "b"}]},
        },
    ],
    ids=["candidate", "no-data-option"],
)
@pytest.mark.parametrize(
    ("key", "option"),
    [(0, True), (0, False), (True, 0), (False, 0)],
    ids=["option-true", "option-false", "part-true", "part-false"],
)
def test_a_boolean_part_or_option_is_neither_an_index_nor_a_label(
    part: dict[str, Any], key: int | bool, option: int | bool
) -> None:
    """Each boolean would name a gap or option as 0 or 1 if read as an index."""
    with pytest.raises(validator.ClientError) as raised:
        validator.choice_for(_answer(part, part), {}, key, option)
    assert raised.value.code == "choice_invalid"


@pytest.mark.parametrize(
    ("value", "kind"),
    [(1, "integer"), (1.0, "integer"), (1.5, "number"), (True, "boolean")],
    ids=["integer", "whole-float", "fractional", "boolean"],
)
def test_a_number_with_no_fractional_part_is_an_integer(value: Any, kind: str) -> None:
    assert validator.json_type(value) == kind


@pytest.mark.parametrize(
    ("schema_version", "gaps"),
    [
        (1, []),
        (1.0, []),
        (1.5, ["/definition/schema_version"]),
        (True, ["/definition/schema_version"]),
    ],
    ids=["integer", "whole-float", "fractional", "boolean"],
)
def test_a_manifest_schema_version_is_an_integer(schema_version: Any, gaps: list[str]) -> None:
    """The oracle's strict check and the ref schema agree on what an integer
    `schema_version` is."""
    package = validator.PACKAGE_DIR
    openapi = json.loads((package / "served" / "openapi.json").read_text("utf-8"))
    strict = json.loads((package / "strict-fields.json").read_text("utf-8"))
    record = json.loads((package / _FETCH).read_text("utf-8"))
    manifest = copy.deepcopy(record["exchanges"][0]["response"]["json"])
    manifest["definition"]["schema_version"] = schema_version
    members = validator._strict_members(strict)
    schema = {"$ref": "#/components/schemas/Manifest"}
    assert validator.strict_gaps(openapi, members, schema, manifest) == gaps

    ref = json.loads((package / "refs" / "ref-one-member.json").read_text("utf-8"))
    ref["ref"]["members"][0]["spec"]["definition"]["schema_version"] = schema_version
    ref_schema = json.loads((package / "dataset-ref.schema.json").read_text("utf-8"))
    accepted = validator.jsonschema.Draft202012Validator(ref_schema).is_valid(ref["ref"])
    assert accepted == (not gaps)


@pytest.mark.parametrize(
    ("resolved", "label"),
    [
        (
            {
                "sentence_plan": [
                    {"segment": "heading", "text": " Aid "},
                    {"text": "to Kenya "},
                    {"segment": "assumptions", "text": "every donor"},
                ],
                "rendered_sentence": "Aid to Kenya, every donor.",
            },
            "Aid to Kenya",
        ),
        (
            {
                "sentence_plan": [{"segment": "assumptions", "text": "every donor"}],
                "rendered_sentence": "Aid to Kenya, every donor.",
            },
            "Aid to Kenya, every donor.",
        ),
        ({}, None),
    ],
    ids=["segment-less-token-in-heading", "rendered-sentence-fallback", "neither"],
)
def test_a_candidate_label_is_its_heading_or_its_sentence(
    resolved: dict[str, Any], label: str | None
) -> None:
    assert validator.candidate_label(_candidate(**resolved)) == label


_PLAIN = {"content_version": "cv_plain", "base_content_version": None}
_DERIVED = {"content_version": "cv_derived", "base_content_version": "cv_plain"}


@pytest.mark.parametrize(
    ("pages", "newest"),
    [
        ([{"versions": [_PLAIN], "next_cursor": None}], "cv_plain"),
        ([{"versions": [_DERIVED, _PLAIN], "next_cursor": None}], "cv_plain"),
        (
            [
                {"versions": [_DERIVED], "next_cursor": "c1"},
                {"versions": [_PLAIN], "next_cursor": None},
            ],
            "cv_plain",
        ),
        ([{"versions": [_DERIVED], "next_cursor": None}], None),
        ([{"versions": [], "next_cursor": None}], None),
    ],
)
def test_the_newest_version_is_the_first_plain_one_listed(
    pages: list[dict[str, Any]], newest: str | None
) -> None:
    cursors: list[str | None] = []

    def page(cursor: str | None) -> dict[str, Any]:
        cursors.append(cursor)
        return pages[len(cursors) - 1]

    assert validator.newest_plain(page) == newest
    assert cursors == [None, *(p["next_cursor"] for p in pages[:-1])]


@pytest.mark.parametrize(
    "body",
    [
        {"items": [_PLAIN], "next_cursor": None},
        {"versions": [{"content_version": "cv_plain"}], "next_cursor": None},
        {"versions": [{**_PLAIN, "base_content_version": 1}], "next_cursor": None},
        {"versions": [_DERIVED], "next_cursor": 1},
        {"versions": [_PLAIN], "next_cursor": 1},
    ],
)
def test_an_unreadable_versions_page_raises(body: dict[str, Any]) -> None:
    with pytest.raises(validator.ClientError) as raised:
        validator.newest_plain(lambda _: body)
    assert raised.value.code == "contract_violation"


_SPEC_A = "spec_" + "a" * 32
_SPEC_B = "spec_" + "b" * 32
_CV_A = "cv_" + "a" * 32


@pytest.mark.parametrize(
    ("targets", "ids"),
    [
        (
            [
                {"spec": {"spec_id": _SPEC_B}},
                {"tree": {"verb": "growth", "inputs": {"data": {"spec_id": _SPEC_A}}}},
                {"spec": {"spec_id": _SPEC_A}},
            ],
            [_SPEC_A, _SPEC_B],
        ),
        ([{"spec": {"spec_id": f"spec_{i:032x}"}} for i in range(64)], None),
        ([{"spec": {"spec_id": f"spec_{i:032x}"}} for i in range(65)], "refused"),
        ([], "refused"),
        (
            [
                {
                    "tree": {
                        "verb": "growth",
                        "inputs": {"data": {"spec_id": "ops_" + "a" * 32}},
                    }
                }
            ],
            "refused",
        ),
    ],
    ids=["distinct-and-sorted", "64-specs", "65-specs", "no-target", "computed-root"],
)
def test_a_stored_versions_check_names_each_spec_once_sorted(
    targets: list[dict[str, Any]], ids: list[str] | str | None
) -> None:
    if ids == "refused":
        with pytest.raises(validator.ClientError) as raised:
            validator.stored_spec_ids(targets)
        assert raised.value.code == "invalid_argument"
        return
    found = validator.stored_spec_ids(targets)
    assert found == (ids or sorted(t["spec"]["spec_id"] for t in targets))


@pytest.mark.parametrize(
    "body",
    [
        {"items": []},
        {"heads": [{"spec_id": _SPEC_A, "content_version": _CV_A}]},
        {"heads": [{"spec_id": _SPEC_A, "content_version": _CV_A}] * 2},
        {
            "heads": [
                {"spec_id": _SPEC_A},
                {"spec_id": _SPEC_B, "content_version": None},
            ]
        },
        {
            "heads": [
                {"spec_id": _SPEC_A, "content_version": "ocv_" + "a" * 32},
                {"spec_id": _SPEC_B, "content_version": None},
            ]
        },
        {
            "heads": [
                {"spec_id": _SPEC_A, "content_version": _CV_A},
                {"spec_id": _SPEC_B, "content_version": None},
                {"spec_id": "spec_" + "c" * 32, "content_version": None},
            ]
        },
    ],
    ids=[
        "no-heads",
        "spec-missing",
        "spec-twice",
        "no-version",
        "derived-version",
        "spec-not-asked",
    ],
)
def test_an_unreadable_stored_versions_answer_raises(body: dict[str, Any]) -> None:
    with pytest.raises(validator.ClientError) as raised:
        validator.read_heads(body, [_SPEC_A, _SPEC_B])
    assert raised.value.code == "contract_violation"


def test_a_required_member_that_admits_null_stays_required() -> None:
    """A recorded body must carry a required member, null or not."""
    served = validator.PACKAGE_DIR / "served" / "openapi.json"
    routes = validator._Routes(json.loads(served.read_text(encoding="utf-8")))
    page = "/components/schemas/DatasetVersionsPage"
    body = {
        "spec_id": "spec_" + "0" * 32,
        "enrichment_stamp": "0" * 64,
        "versions": [],
        "complete": True,
    }
    assert routes.validate(page, {**body, "next_cursor": None}) == []
    problems = routes.validate(page, body)
    assert any("'next_cursor' is a required property" in p for p in problems)


def test_the_stored_head_check_reads_through_its_literal_route() -> None:
    """`/datasets/heads` also fits `/datasets/{id}`; the literal segment wins,
    so a heads body is read as `DatasetHeads` and not as a manifest."""
    served = validator.PACKAGE_DIR / "served" / "openapi.json"
    routes = validator._Routes(json.loads(served.read_text(encoding="utf-8")))
    request = {"method": "GET", "path": validator.heads_path([_SPEC_A])}
    template, _, _ = routes.operation("/api", request)
    assert template == "/api/datasets/heads"
    assert routes.response_schema("/api", request, 200) == {
        "$ref": "#/components/schemas/DatasetHeads"
    }


_TOTALS = {"role": "financingProvider", "entities": ["DACCountriesTotal"]}


def _kept(*periods: str, **series: Any) -> dict[str, Any]:
    """A `kept_in` item of the series `series` kept in `periods`."""
    return {"series": series, "time_periods": list(periods)}


_UNIT = {"base_year": 2021, "currency": "USD", "prices": "constant"}
# In order: by the series cells in column-name order, null before a string
# before an object, and objects by their JCS text.
_KEPT_IN = [
    _kept("1968", "1970", stat_var="sv", unit=None),
    _kept("1968", stat_var="sv", unit="CurrencyUSD"),
    _kept("1968", stat_var="sv", unit=_UNIT),
    _kept("1968", stat_var="sv", unit={**_UNIT, "base_year": 2022}),
    _kept("1970", stat_var="sw", unit=None),
]

# Each breaks `kept_in`'s shape or order.
_BAD_KEPT_IN = {
    "kept-in-not-a-list": _kept("1968"),
    "kept-in-empty": [],
    "kept-in-item-not-an-object": ["1968"],
    "kept-in-item-extra-key": [{**_kept("1968"), "x": 1}],
    "kept-in-item-without-series": [{"time_periods": ["1968"]}],
    "kept-in-item-without-periods": [{"series": {}}],
    "kept-in-periods-not-a-list": [{"series": {}, "time_periods": "1968"}],
    "kept-in-periods-empty": [_kept()],
    "kept-in-period-not-text": [{"series": {}, "time_periods": [1968]}],
    "kept-in-period-empty": [_kept("")],
    "kept-in-periods-out-of-order": [_kept("1970", "1968")],
    "kept-in-period-repeated": [_kept("1968", "1968")],
    "kept-in-series-not-an-object": [{"series": [], "time_periods": ["1968"]}],
    "kept-in-series-cell-a-number": [_kept("1968", unit=1)],
    "kept-in-string-before-null": [_kept("1968", u="a"), _kept("1968", u=None)],
    "kept-in-object-before-string": [_kept("1968", u={}), _kept("1968", u="a")],
    "kept-in-objects-out-of-jcs-order": [
        _kept("1968", u={"b": 1}),
        _kept("1968", u={"a": 2}),
    ],
    "kept-in-columns-out-of-order": [_kept("1968", v="a"), _kept("1968", u="a")],
    "kept-in-series-repeated": [_kept("1968", u="a"), _kept("1970", u="a")],
}


@pytest.mark.parametrize(
    ("trace", "entries"),
    [
        (None, []),
        ({}, []),
        ({"party_totals_left_out": None}, []),
        ({"party_totals_left_out": [_TOTALS]}, [{"spec_id": "spec_a", **_TOTALS}]),
        (
            {"party_totals_left_out": [{**_TOTALS, "provenance": None, "x": 1}]},
            [{"spec_id": "spec_a", **_TOTALS, "provenance": None}],
        ),
        (
            {
                "party_totals_left_out": [
                    {**_TOTALS, "provenance": "p"},
                    {**_TOTALS, "provenance": "p", "kept_in": _KEPT_IN},
                ]
            },
            [
                {"spec_id": "spec_a", **_TOTALS, "provenance": "p"},
                {
                    "spec_id": "spec_a",
                    **_TOTALS,
                    "provenance": "p",
                    "kept_in": _KEPT_IN,
                },
            ],
        ),
    ],
    ids=[
        "no-trace",
        "no-key",
        "null",
        "every-provenance",
        "null-provenance",
        "kept-in-beside-same-role-and-provenance",
    ],
)
def test_party_totals_read_as_served_with_their_member(
    trace: Any, entries: list[dict[str, Any]]
) -> None:
    assert validator.party_totals_left_out({"trace": trace}, "spec_a") == entries


@pytest.mark.parametrize(
    ("trace", "entries"),
    [
        ([_TOTALS], []),
        ({"party_totals_left_out": {}}, []),
        ({"party_totals_left_out": "x"}, []),
        ({"party_totals_left_out": [7, _TOTALS]}, [_TOTALS]),
        ({"party_totals_left_out": [{"role": "r"}, _TOTALS]}, [_TOTALS]),
        ({"party_totals_left_out": [{**_TOTALS, "role": 1}, _TOTALS]}, [_TOTALS]),
        (
            {"party_totals_left_out": [{**_TOTALS, "entities": [1]}, _TOTALS]},
            [_TOTALS],
        ),
        (
            {"party_totals_left_out": [{**_TOTALS, "provenance": 2}, _TOTALS]},
            [_TOTALS],
        ),
        (
            {"party_totals_left_out": [{**_TOTALS, "role": ""}, _TOTALS]},
            [_TOTALS],
        ),
        (
            {"party_totals_left_out": [{**_TOTALS, "entities": [""]}, _TOTALS]},
            [_TOTALS],
        ),
        *(
            (
                {"party_totals_left_out": [{**_TOTALS, "kept_in": kept}, _TOTALS]},
                [_TOTALS],
            )
            for kept in _BAD_KEPT_IN.values()
        ),
    ],
    ids=[
        "trace-not-an-object",
        "key-an-object",
        "key-a-string",
        "entry-not-an-object",
        "no-entities",
        "role-not-text",
        "entity-not-text",
        "provenance-not-text",
        "role-empty",
        "entity-empty",
        *_BAD_KEPT_IN,
    ],
)
def test_party_totals_of_another_shape_read_as_absent(
    trace: Any, entries: list[dict[str, Any]]
) -> None:
    """Only the malformed entry drops, and the well-formed one beside it reads."""
    read = validator.party_totals_left_out({"trace": trace}, "spec_a")
    assert read == [{"spec_id": "spec_a", **entry} for entry in entries]


def test_scenarios_past_their_budget_are_reported(
    package_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = validator.scenarios_size(package_dir / "scenarios")
    assert f"scenarios: {size:,} bytes pass" not in " ".join(validator.validate())
    monkeypatch.setattr(validator, "SCENARIOS_BUDGET", size - 1)
    assert f"scenarios: {size:,} bytes pass the {size - 1:,}-byte budget" in (validator.validate())


def test_no_scenarios_is_a_hard_failure(package_dir: Path) -> None:
    for path in (package_dir / "scenarios").iterdir():
        path.unlink()
    assert "scenarios: no scenario records found" in validator.validate()


_OPERATION_ID = "op_" + "a" * 64


def _write_long_build(package_dir: Path, kind: str) -> Path:
    """A synthetic record in which fetch-spec-known-sentence's build answers
    202 and two polls finish it, the first after the 202's 1.5 s pacing and
    the second after a 1 s backoff. `rate_limited` adds a 429 with
    Retry-After 3 before the first poll; `resubmitted` has the first poll
    answer a retryable failed operation and the build posted again, and
    `refused_resubmitted` has it refused 500 with that operation's error and
    Retry-After 3."""
    scenarios = package_dir / "scenarios"
    parent = json.loads((scenarios / "fetch-spec-known-sentence.json").read_text(encoding="utf-8"))
    build, files, signed = parent["exchanges"]
    operation = {
        "operation_id": _OPERATION_ID,
        "status": "pending",
        "poll": f"/api/datasets/operations/{_OPERATION_ID}",
        "retry_after_ms": 1500,
    }
    poll = {"method": "GET", "path": f"/datasets/operations/{_OPERATION_ID}"}

    def polled(status: str, **members: Any) -> dict[str, Any]:
        resource = {"operation": {**operation, "status": status, "retry_after_ms": None}}
        return {
            "request": poll,
            "response": {"status": 200, "json": resource | members},
        }

    started = {
        "request": build["request"],
        "response": {"status": 202, "json": {"operation": operation}},
    }
    polls = [polled("running"), polled("done", manifest=build["response"]["json"])]
    waits = [1.5, 1.0]
    resubmissions = 0
    if kind == "rate_limited":
        polls.insert(
            0,
            {
                "request": poll,
                "response": {"status": 429, "headers": {"retry-after": "3"}},
            },
        )
        waits = [1.5, 3.0, 1.0]
    elif kind in ("resubmitted", "refused_resubmitted"):
        error = {
            "type": "/codes/operation_failed",
            "title": "Internal Server Error",
            "status": 500,
            "detail": "The build's worker stopped.",
            "code": "operation_failed",
            "trace_id": "0" * 32,
            "capability_version": "synthetic",
            "retryable": True,
        }
        failed = polled("failed", error=error)
        if kind == "refused_resubmitted":
            headers = {"content-type": "application/problem+json", "retry-after": "3"}
            failed["response"] = {"status": 500, "headers": headers, "json": error}
        polls[:0] = [failed, started]
        waits = [1.5, 1.5, 1.0]
        resubmissions = 1
    outcome = copy.deepcopy(parent["expect"][0])
    outcome["dataset"]["long_builds"] = [
        {
            "operation_id": _OPERATION_ID,
            "poll_waits": waits,
            "resubmissions": resubmissions,
        }
    ]
    record = {
        "format_version": 1,
        "name": "fetch-spec-long-build",
        "description": "The parent's build runs on as an operation.",
        "origin": {
            "kind": "synthetic",
            "derived_from": "fetch-spec-known-sentence",
            "edit": "The build answers 202, and polls finish it.",
        },
        "call": parent["call"],
        "exchanges": [started, *polls, files, signed],
        "expect": [outcome],
    }
    path = scenarios / "fetch-spec-long-build.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _long_builds(change: Callable[[Any], None]) -> Callable[[Any], None]:
    return _set_outcome(0, lambda o: change(o["dataset"]["long_builds"][0]))


@pytest.mark.parametrize("kind", ["plain", "rate_limited", "resubmitted", "refused_resubmitted"])
def test_a_long_build_record_is_valid(package_dir: Path, kind: str) -> None:
    _write_long_build(package_dir, kind)
    assert validator.validate() == []


@pytest.mark.parametrize(
    ("kind", "change", "expected"),
    [
        (
            "plain",
            _long_builds(lambda b: b.update(poll_waits=[1.5, 2.0])),
            "step 0 expects",
        ),
        (
            "plain",
            _long_builds(lambda b: b.update(operation_id="op_" + "b" * 64)),
            "step 0 expects",
        ),
        (
            "plain",
            _set_outcome(0, lambda o: o["dataset"].pop("long_builds")),
            "step 0 expects",
        ),
        (
            "rate_limited",
            _long_builds(lambda b: b.update(poll_waits=[1.5, 1.5, 1.0])),
            "step 0 expects",
        ),
        (
            "resubmitted",
            _long_builds(lambda b: b.update(resubmissions=0)),
            "step 0 expects",
        ),
        (
            "resubmitted",
            _set_body(1, lambda body: body["error"].update(retryable=False)),
            "the steps never make exchanges 2 to 6",
        ),
        (
            "refused_resubmitted",
            lambda doc: doc["exchanges"][1]["response"]["headers"].update({"retry-after": "300"}),
            "the steps never make exchanges 2 to 6",
        ),
    ],
    ids=[
        "poll-waits-without-backoff",
        "long-build-other-operation",
        "long-build-unnamed",
        "rate-limited-poll-without-its-wait",
        "resubmission-uncounted",
        "failed-operation-not-retryable",
        "refused-failed-operation-past-retry-after-cap",
    ],
)
def test_a_broken_long_build_is_reported(
    package_dir: Path, kind: str, change: Callable[[Any], None], expected: str
) -> None:
    _edit(_write_long_build(package_dir, kind), change)
    problems = validator.validate()
    assert any(expected in problem for problem in problems), problems


def _derived_member_with_root_rendering(rendering: dict[str, Any]) -> dict[str, Any]:
    path = validator.PACKAGE_DIR / "refs" / "ref-derived-member.json"
    member = copy.deepcopy(json.loads(path.read_text(encoding="utf-8"))["ref"]["members"][0])
    member["roots"][0]["rendering"] = rendering
    return member


_CUT_ROOT = {"format": "parquet", "bundle": False, "layout": "frame"}


@pytest.mark.parametrize(
    ("other", "conflicts"),
    [
        ({**_CUT_ROOT, "party_totals": False}, False),
        ({**_CUT_ROOT, "party_totals": False, "without_party_totals": True}, False),
        (_CUT_ROOT, True),
        ({**_CUT_ROOT, "party_totals": True}, True),
    ],
    ids=["request-spelling", "both-spellings", "plain", "kept"],
)
def test_derived_roots_compare_by_the_cut_not_its_spelling(
    other: dict[str, Any], conflicts: bool
) -> None:
    cut = _derived_member_with_root_rendering({**_CUT_ROOT, "without_party_totals": True})
    twin = _derived_member_with_root_rendering(other)
    problems = validator.derived_identity_problems([("a", cut), ("b", twin)])
    assert bool(problems) is conflicts


def _saved_derived_member() -> dict[str, Any]:
    path = validator.PACKAGE_DIR / "saved-files" / "saved-derived-member.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    return {
        key: json.loads(text)
        for key, text in metadata.items()
        if key not in ("dfo.format_version", "dfo.sentence", "dfo.licence")
    }


_ROOT_TOTALS = {"role": "financingProvider", "entities": ["DACCountriesTotal"]}


@pytest.mark.parametrize(
    ("named", "change", "broken"),
    [
        (["root", "root"], {"kept_in": _KEPT_IN}, None),
        (["member"], {}, "format_invalid"),
        (["member", "root"], {}, "format_invalid"),
        (["other"], {}, "format_invalid"),
        (["root"], {"kept_in": _KEPT_IN[::-1]}, "format_invalid"),
        (["root"], {"kept_in": [_kept("")]}, "format_invalid"),
        (["root"], {"role": ""}, "format_invalid"),
        (["root"], {"entities": [""]}, "format_invalid"),
    ],
    ids=[
        "root-twice-by-kept-in",
        "derived-member-own-id",
        "derived-member-own-id-then-root",
        "neither-member-nor-root",
        "kept-in-out-of-order",
        "kept-in-period-empty",
        "role-empty",
        "entity-empty",
    ],
)
def test_saved_party_totals_of_a_derived_member_name_its_roots(
    named: list[str], change: dict[str, Any], broken: str | None
) -> None:
    """The second of two entries takes `change`, so the first stays well formed."""
    decoded = _saved_derived_member()
    member = decoded["dfo.ref"]["members"][0]
    spec_ids = {
        "member": member["spec"]["spec_id"],
        "root": member["roots"][0]["spec_id"],
        "other": "spec_00000000000000000000000000000000",
    }
    entries = [{"spec_id": spec_ids[name], **_ROOT_TOTALS} for name in named]
    entries[-1] |= change
    decoded["dfo.party_totals_left_out"] = entries
    assert validator._saved_file_rule("2", decoded) == broken


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ({"\ufb01": 1, "\U0001f600": 2}, '{"\U0001f600":2,"\ufb01":1}'),
        ({"b": [True, None], "a": "x\ny"}, '{"a":"x\\ny","b":[true,null]}'),
        (123.0, "123"),
        (-0.0, "0"),
        (1.5, "1.5"),
        (1e20, "100000000000000000000"),
        (1e21, "1e+21"),
        (0.000001, "0.000001"),
        (1e-7, "1e-7"),
        (-2.5e-8, "-2.5e-8"),
    ],
    ids=[
        "names-by-utf-16",
        "nested",
        "integral-float",
        "negative-zero",
        "fraction",
        "below-1e21",
        "1e21",
        "1e-6",
        "below-1e-6",
        "negative-exponent",
    ],
)
def test_kept_in_objects_order_by_their_jcs_text(value: Any, text: str) -> None:
    """RFC 8785 orders names by UTF-16 code units, so U+1F600 precedes U+FB01,
    and writes numbers as ECMAScript does."""
    assert validator.jcs_text(value) == text


@pytest.mark.parametrize("value", [(1, 2), {"a": {1}}, [object()]], ids=["tuple", "set", "object"])
def test_a_value_that_is_no_json_value_has_no_jcs_text(value: Any) -> None:
    with pytest.raises(ValueError, match="not a JSON value"):
        validator.jcs_text(value)


def test_saved_party_totals_follow_member_order() -> None:
    """The example's entries break the rule out of member order and break
    none in it."""
    path = validator.PACKAGE_DIR / "saved-files"
    metadata = json.loads((path / "saved-party-totals-member-order-rejected.json").read_text())[
        "metadata"
    ]
    decoded = {
        key: json.loads(text)
        for key, text in metadata.items()
        if key not in ("dfo.format_version", "dfo.sentence", "dfo.licence")
    }
    assert validator._saved_file_rule("1", decoded) == "format_invalid"
    decoded["dfo.party_totals_left_out"].reverse()
    assert validator._saved_file_rule("1", decoded) is None


def _saved_decoded(name: str) -> dict[str, Any]:
    path = validator.PACKAGE_DIR / "saved-files" / f"{name}.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    return {
        key: json.loads(text)
        for key, text in metadata.items()
        if key not in ("dfo.format_version", "dfo.sentence", "dfo.licence")
    }


@pytest.mark.parametrize(
    ("name", "version", "broken"),
    [
        ("saved-derived-member-partitioned-rank", "3", None),
        ("saved-derived-member-partitioned-rank", "2", "format_invalid"),
        ("saved-per-in-format-2-rejected", "2", "format_invalid"),
        ("saved-per-in-format-2-rejected", "3", None),
        ("saved-derived-member-format-3-without-per", "3", None),
        ("saved-derived-member-format-3-without-per", "2", None),
        ("saved-derived-member-format-3-without-per", "1", "format_invalid"),
        ("saved-per-names-by-role-rejected", "3", "format_invalid"),
    ],
)
def test_saved_format_rule_by_version_and_per(name: str, version: str, broken: str | None) -> None:
    decoded = _saved_decoded(name)
    assert validator._saved_file_rule(version, decoded) == broken


@pytest.mark.parametrize(
    ("tree", "expected"),
    [
        ({"verb": 7}, "/tree: verb is a string, not 7"),
        ({"verb": ["rank"], "arguments": {"partition_by": ["a"]}}, "verb is a string"),
        (
            {"verb": "rank", "arguments": {"rank_by": [["a"]], "partition_by": ["a"]}},
            "rank_by is a list of strings",
        ),
        (
            {"verb": "rank", "arguments": {"rank_by": "a"}},
            "rank_by is a list of strings",
        ),
        (
            {"verb": "rank", "arguments": {"partition_by": [["a"]], "rank_by": [{}]}},
            "partition_by is a non-empty list of distinct column words",
        ),
        (
            {"verb": "aggregate", "inputs": {"data": {"verb": None}}},
            "/tree/inputs/data: verb is a string, not null",
        ),
    ],
)
def test_a_malformed_tree_is_a_problem_and_no_crash(tree: dict[str, Any], expected: str) -> None:
    problems = validator.tree_argument_problems(tree)
    assert any(expected in problem for problem in problems)


def test_per_names_no_role_of_the_steps_by() -> None:
    decoded = _saved_decoded("saved-derived-member-partitioned-rank")
    assert validator._saved_file_rule("3", decoded) is None
    decoded["dfo.steps"][1]["per"] = ["financingProvider", "financingRecipient"]
    assert validator._saved_file_rule("3", decoded) == "format_invalid"


def test_per_in_a_file_without_a_derived_member_breaks_format_invalid() -> None:
    decoded = _saved_decoded("saved-minimal")
    decoded["dfo.steps"] = [{"verb": "rank", "by": [], "per": ["a"], "limit": None}]
    assert validator._saved_file_rule("3", decoded) == "format_invalid"
    del decoded["dfo.steps"]
    assert validator._saved_file_rule("1", decoded) is None


@pytest.mark.parametrize(
    "name",
    [
        "saved-fetched-at-impossible-date-rejected",
        "saved-held-until-impossible-date-rejected",
    ],
)
def test_a_saved_file_with_an_impossible_date_breaks_format_invalid(name: str) -> None:
    path = validator.PACKAGE_DIR / "saved-files" / f"{name}.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    decoded = {
        key: json.loads(text)
        for key, text in metadata.items()
        if key.startswith("dfo.")
        and key != "dfo.format_version"
        and key not in ("dfo.sentence", "dfo.licence")
    }
    assert validator._saved_file_rule("1", decoded) == "format_invalid"
    # the same file with a real date breaks no rule
    fixed = json.loads(json.dumps(decoded).replace("2026-02-30", "2026-02-28"))
    assert validator._saved_file_rule("1", fixed) is None


@pytest.mark.parametrize(
    ("headers", "waits"),
    [({}, [1.0]), ({"retry-after": "3"}, [3.0]), ({"retry-after": "90"}, [60.0])],
    ids=["retry-after-s-held-at-one", "retry-after-header", "header-held-at-sixty"],
)
def test_a_pending_analysis_is_posted_again_after_its_wait(
    package_dir: Path, headers: dict[str, str], waits: list[float]
) -> None:
    def change(doc: Any) -> None:
        _pending_first(headers)(doc)
        doc["expect"][0]["analysis"]["pending_waits"] = waits

    _edit(package_dir / _SUMMED, change)
    assert validator.validate() == []


_READY = {
    "ref": {
        "format_version": 2,
        "members": [
            {
                "roots": [],
                "spec": {"spec_id": "ops_" + "1" * 32},
                "content_version": "ocv_" + "2" * 32,
            }
        ],
    },
    "rows": 4,
}


def _ready(**members: Any) -> dict[str, Any]:
    body = copy.deepcopy(_READY)
    body.update(members)
    return body


def test_an_answer_without_its_lists_reads_them_as_empty() -> None:
    assert validator.analysis_outcome(_ready(stat_vars_summed=None)) == {
        "analysis": {
            "spec_id": "ops_" + "1" * 32,
            "content_version": "ocv_" + "2" * 32,
            "rows": 4,
            "stat_vars_summed": [],
            "derived_roots": [],
        }
    }


def _resolved(*freshness: Any) -> list[Any]:
    return [
        {
            "spec_id": "spec_" + "1" * 32,
            "content_version": "cv_" + "1" * 32,
            "freshness": f,
        }
        for f in freshness
    ]


@pytest.mark.parametrize(
    ("resolved", "freshness"),
    [
        (_resolved("current", "stale", "pending"), "stale"),
        (_resolved("current", "pending"), "pending"),
        (_resolved("current", "fresh"), None),
        ([*_resolved("current"), "spec"], None),
        ({}, None),
        ([], None),
        (None, None),
    ],
    ids=["worst", "pending", "unknown", "item-not-object", "object", "empty", "absent"],
)
def test_a_stored_answer_gives_the_worst_freshness_its_roots_state(
    resolved: Any, freshness: str | None
) -> None:
    body = _ready() if resolved is None else _ready(resolved_roots=resolved)
    outcome = validator.analysis_outcome(body, stored=True)["analysis"]
    assert outcome["freshness"] == freshness
    assert "freshness" not in validator.analysis_outcome(body)["analysis"]


def _manifest(**members: Any) -> dict[str, Any]:
    return {
        "spec_id": "ops_" + "1" * 32,
        "content_version": "ocv_" + "2" * 32,
        "left_out": [],
        **members,
    }


@pytest.mark.parametrize(
    ("manifest", "series"),
    [
        (_manifest(), 0),
        (_manifest(left_out=[{}, {}]), 2),
        (_manifest(left_out=None), None),
    ],
    ids=["none-left-out", "two-left-out", "left-out-null"],
)
def test_an_embedded_manifest_gives_the_series_it_left_out(
    manifest: Any, series: int | None
) -> None:
    outcome = validator.analysis_outcome(_ready(manifest=manifest), manifest=True)
    assert outcome["analysis"]["left_out_series"] == series


@pytest.mark.parametrize(
    "manifest",
    [
        None,
        [],
        _manifest(spec_id="ops_" + "3" * 32),
        _manifest(content_version="ocv_" + "3" * 32),
        _manifest(left_out={}),
    ],
    ids=["absent", "a-list", "other-spec", "other-version", "left-out-an-object"],
)
def test_an_asked_for_manifest_that_does_not_read_is_a_contract_violation(
    manifest: Any,
) -> None:
    body = _ready() if manifest is None else _ready(manifest=manifest)
    with pytest.raises(validator.ClientError) as raised:
        validator.analysis_outcome(body, manifest=True)
    assert raised.value.code == "contract_violation"


@pytest.mark.parametrize(
    "body",
    [
        _ready(ref={**_READY["ref"], "format_version": 1}),
        _ready(ref={**_READY["ref"], "members": _READY["ref"]["members"] * 2}),
        _ready(
            ref={
                **_READY["ref"],
                "members": [
                    {
                        **_READY["ref"]["members"][0],
                        "spec": {"spec_id": "spec_" + "1" * 32},
                    }
                ],
            }
        ),
        _ready(rows=True),
        _ready(stat_vars_summed={}),
        _ready(stat_vars_summed=[{"spec_id": "spec_a", "content_version": "cv_a", "count": 1}]),
        _ready(stat_vars_summed=[{"spec_id": "spec_a", "content_version": "cv_a", "count": True}]),
        _ready(derived_roots=[{"spec_id": "spec_a"}]),
        _ready(
            derived_roots=[
                {
                    "spec_id": "spec_a",
                    "content_version": "cv_a",
                    "base_content_version": 7,
                }
            ]
        ),
    ],
    ids=[
        "format-1-ref",
        "two-members",
        "dataset-member",
        "rows-a-boolean",
        "summed-not-a-list",
        "summed-count-one",
        "summed-count-a-boolean",
        "derived-root-without-version",
        "derived-root-base-a-number",
    ],
)
def test_an_unreadable_analysis_answer_is_a_contract_violation(body: Any) -> None:
    with pytest.raises(validator.ClientError) as raised:
        validator.analysis_outcome(body)
    assert raised.value.code == "contract_violation"


def _coded(code: str | None, **members: Any) -> dict[str, Any]:
    """A definite part on spec_s whose restatement names `code`, or which
    carries no restatement when `code` is None."""
    part = _read("definite", "spec_s", **members)
    if code is not None:
        part["restatement"] = {"variable_text": "debt", "source_code": code}
    return part


@pytest.mark.parametrize(
    ("first", "rebuilt", "changed_parts"),
    [
        (_coded("DT.TDS.DEGG.CD"), _coded(None), []),
        (_coded("DT.TDS.DEGG.CD"), _coded("DT.TDS.DEGG.CD"), []),
        (_coded("DT.TDS.DEGG.CD"), _coded("DT.DOD.DECT.CD"), [1]),
        (_coded(None), _coded("DT.DOD.DECT.CD"), [1]),
    ],
    ids=[
        "identity-replay-drops-restatement",
        "restated-same-code",
        "restated-other-code",
        "restated-code-where-none-was",
    ],
)
def test_a_sibling_keeps_its_series_code_across_an_identity_resubmit(
    first: dict[str, Any], rebuilt: dict[str, Any], changed_parts: list[int]
) -> None:
    """Search answers an identity entry with no restatement, so a definite
    sibling rebuilt from its entry keeps the code the client carried; one
    whose answer restates another code is a change."""
    before = _answer(_offered("spec_a"), first)
    after = _answer(_read("definite", "spec_a"), rebuilt)
    outcome = validator.chosen_outcome(before, after, 0, {})
    assert outcome["answer"]["chosen"] == {"changed_parts": changed_parts}


def test_a_carried_code_survives_a_second_step() -> None:
    """A code carried into an answer by a choice is the one the next step
    compares, though the part still carries no restatement."""
    first = _answer(_offered("spec_a"), _coded("DT.TDS.DEGG.CD"))
    second = _answer(_read("definite", "spec_a"), _coded(None))
    carried = validator.carried_codes(first, second, 0, followed=False)
    held = dataclasses.replace(second, codes=carried)
    third = _answer(_read("definite", "spec_b"), _coded("DT.DOD.DECT.CD"))
    assert validator.chosen_outcome(held, third, 0, {})["answer"]["chosen"] == {
        "changed_parts": [1]
    }


def _ready_asks(window: str | None) -> dict[str, Any]:
    """A candidates part a pick can post from, its ready entries asking
    `window`, or asking nothing when `window` is None."""
    part = _offered("spec_s", "spec_t")
    part["variable_text"] = "debt"
    for item in part["candidates"]["specs"]:
        item["definition"]["identity"] = _IDENTITY
    asked = {} if window is None else {"asked": {"window": window}}
    part["reading_entries"] = {
        "spec_s": {"entry_kind": "identity", **asked},
        "spec_t": {"entry_kind": "identity", "asked": {"window": "named"}},
    }
    return part


@pytest.mark.parametrize(
    ("first", "sibling", "changed_parts"),
    [
        (_ready_asks("named"), _ready_asks("named"), []),
        (_ready_asks("named"), _ready_asks("latest"), [1]),
        (_ready_asks("named"), {**_ready_asks("named"), "reading_entries": {}}, [1]),
        (
            _ready_asks(None),
            {
                **_ready_asks(None),
                "reading_entries": {
                    "spec_t": {"entry_kind": "identity", "asked": {"window": "named"}}
                },
            },
            [],
        ),
    ],
    ids=["asked-kept", "asked-changed", "entry-lost", "entry-lost-asking-nothing"],
)
def test_a_candidates_sibling_keeps_each_readings_asked(
    first: dict[str, Any], sibling: dict[str, Any], changed_parts: list[int]
) -> None:
    """A candidates sibling whose ready entry under a spec_id both answers
    serve asks otherwise is a changed part, and so is one that loses a ready
    entry whose `asked` the entry a pick posts without it does not carry."""
    before = _answer(_offered("spec_a"), first)
    after = _answer(_read("definite", "spec_a"), sibling)
    outcome = validator.chosen_outcome(before, after, 0, {})
    assert outcome["answer"]["chosen"] == {"changed_parts": changed_parts}


@pytest.mark.parametrize(
    ("answered", "dropped"),
    [
        ({"window": "named"}, False),
        ({"window": "all"}, True),
        (None, True),
    ],
    ids=["kept", "other-asked", "asked-dropped"],
)
def test_a_pick_keeps_the_asked_its_ready_entry_posted(answered: Any, dropped: bool) -> None:
    posts = {"entries": [{"entry_kind": "identity", "asked": {"window": "named"}}]}
    part = _read("definite", "spec_a")
    if answered is not None:
        part["asked"] = answered
    problem = validator.picked_asked_dropped(posts, _answer(part), 0)
    assert bool(problem) == dropped


@pytest.mark.parametrize(
    ("statuses", "top", "problems"),
    [
        (["definite", "no_data"], "mixed", 0),
        (["definite", "no_data"], "definite", 1),
        ([7], "definite", 0),
        (["deferred"], "definite", 0),
    ],
    ids=["agrees", "disagrees", "numeric-status", "unknown-status"],
)
def test_a_status_check_reads_only_known_part_statuses(
    statuses: list[Any], top: str, problems: int
) -> None:
    body = {
        "kind": "resolution",
        "status": top,
        "parts": [{"status": status} for status in statuses],
    }
    record = {"exchanges": [{"request": {}, "response": {"status": 200, "json": body}}]}
    assert len(validator._status_problems("x.json", record)) == problems
