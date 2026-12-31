"""Tests for tools/validate_client_contract.py.

The real contract must validate, and each fault the schemas cannot catch
must be reported: an action row out of step with the code registry, a client,
proxy or warning code out of step with another table, a retired route whose
recovery request matches no v2 operation, a rule vector its rule does not
give, and a ref, saved-file or provenance example with the wrong verdict.

Each case validates a whole copy of the contract. The copy hard-links the
package's files, so it writes no data where the file system allows.

Run with: uv run --with jsonschema --with pyarrow --with pytest pytest contract/tools/tests -q
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_MODULE_PATH = Path(__file__).resolve().parent.parent / "validate_client_contract.py"
_spec = importlib.util.spec_from_file_location("validate_client_contract", _MODULE_PATH)
validator = importlib.util.module_from_spec(_spec)
sys.modules["validate_client_contract"] = validator
_spec.loader.exec_module(validator)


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


def test_route_tombstones_are_checked_against_the_v2_document(
    package_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """In an apis checkout every recovery request is matched with a v2 operation."""
    assert validator.IN_APIS
    validator._v2_recovery_routes.cache_clear()
    assert validator.validate() == []
    assert validator._v2_recovery_routes.cache_info().misses == 1
    assert "is not in this checkout" not in capsys.readouterr().err


def test_route_tombstones_refuse_overlapping_graph_uses(package_dir: Path) -> None:
    def change(document: Any) -> None:
        row = next(row for row in document["routes"] if row["path"] == "/api/graph/node/{ref+}")
        del row["except_last"]

    _edit(package_dir / "route-tombstones.json", change)
    assert any(
        "overlaps" in problem and "/graph/node/" in problem and "/members" in problem
        for problem in validator.validate()
    )


def test_a_second_validation_checks_only_what_changed(
    package_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document and schema checked once are not checked again, and a
    changed record is: the cases of `test_a_broken_contract_is_reported`
    each validate the whole contract with one file edited."""
    assert validator.validate() == []
    checked: list[str] = []
    real = validator._schema_findings

    def counted(schema: Any, document: Any) -> tuple[str, ...]:
        checked.append(schema.schema["title"])
        return real(schema, document)

    monkeypatch.setattr(validator, "_schema_findings", counted)

    assert validator.validate() == []
    assert checked == []

    _edit(
        package_dir / "warning-codes.json", lambda doc: doc["codes"][0].update(condition="Edited.")
    )
    validator.validate()
    assert checked == ["Warning codes"]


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


_SAVED = "saved-files/saved-answer-party-totals-left-out.json"


def _saved_key(key: str, change: Callable[[Any], Any]) -> Callable[[Any], None]:
    """Replaces a saved-file example's JSON text at `key` with the JSON of
    what `change` makes of its decoded value."""

    def edit(doc: Any) -> None:
        value = json.loads(doc["metadata"][key])
        doc["metadata"][key] = json.dumps(change(value))

    return edit


def _time_period_written_as_text(vector: Any) -> None:
    """The second member serves its years as text, a valid Arrow column of
    its own that mixes types with the first member's in the stacked table."""
    member = vector["members"][1]
    at = member["columns"].index("time_period")
    for row in member["rows"]:
        row[at] = str(row[at])


def _vector(name: str, change: Callable[[Any], None]) -> Callable[[Any], None]:
    return lambda doc: change(next(v for v in doc["vectors"] if v["name"] == name))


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


@pytest.mark.parametrize(
    ("target", "change", "expected"),
    [
        ("actions.json", _drop_action("dataset_unknown"), "'dataset_unknown' has no row"),
        (
            "actions.json",
            _add_action({"code": "spec_not_found", "action": "check_id"}),
            "outside the active refusals",
        ),
        ("actions.json", _drop_action("timed_out"), "'timed_out' has no row"),
        ("actions.json", _drop_action("out_of_scope"), "'out_of_scope' has no row"),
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
            _set_action("dataset_unknown", action="ask_data_question"),
            "cannot carry action 'ask_data_question'",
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
                    "code": "dataset_unknown",
                    "class": "InvalidRequestError",
                    "retryable": False,
                    "condition": "x",
                }
            ),
            "'dataset_unknown' is also a code in registries/codes.json and actions.json with "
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
            "raises 'SearchWarning', a class no client code raises",
        ),
        (
            "client-codes.json",
            _set_action("offline", **{"class": "by_status"}),
            "where 'refusal_without_code' alone does",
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
            "client-codes.schema.json",
            lambda doc: doc["$defs"]["error_class"]["enum"].remove("BundleError"),
            "'hash_mismatch' raises 'BundleError', a class no client code raises",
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
    ],
    ids=[
        "action-row-missing",
        "action-row-for-a-code-no-v2-reply-carries",
        "action-row-no-data-reason-missing",
        "action-row-answer-refusal-missing",
        "action-row-for-a-warning",
        "action-row-for-an-unknown-code",
        "actions-unsorted",
        "gap-kind-missing",
        "choose-without-choice",
        "answer-action-on-a-problem-code",
        "ref-example-both-verdicts",
        "ref-example-wrong-verdict",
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
        "client-code-without-retryable",
        "client-code-retryable-by-status",
        "key-lookup-reason-key-empty-missing",
        "key-lookup-reason-profile-not-found-missing",
        "key-lookup-reason-profile-without-key-missing",
        "key-lookup-reason-credentials-file-invalid-missing",
        "key-lookup-reason-of-another-class",
        "reading-order-vector-in-served-order",
        "reading-order-stacked-vector-without-part",
        "reading-order-ties-reordered",
        "reading-order-series-interleaved-by-year",
        "reading-order-null-sorted-first",
        "reading-order-without-reading-columns",
        "growth-window-that-does-not-advance",
        "series-left-out-warning-renamed-in-its-rule",
        "derived-member-with-parts",
        "reading-order-vector-row-ragged",
        "reading-order-vector-list-items-mix-types",
        "reading-order-vector-struct-field-mixes-types",
        "reading-order-vector-column-mixes-types",
        "file-selector-vector-carries-the-cut",
        "file-selector-vector-out-of-key-order",
        "file-selector-without-query-keys",
        "client-code-class-outside-the-class-list",
        "saved-dataset-with-a-key-it-does-not-name",
        "saved-key-holding-nan",
        "saved-reject-example-the-schema-accepts",
        "saved-rule-example-that-breaks-no-rule",
        "provenance-with-a-key-it-does-not-name",
        "provenance-rule-example-that-breaks-no-rule",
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


_KEEP_KEYS = [
    {"party_totals": True},
    {"without_party_totals": False},
    {"party_totals": True, "without_party_totals": False},
]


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


def test_a_selector_query_writes_only_booleans_in_lower_case() -> None:
    query = validator.selector_query({"format": "CSV", "bundle": True}, ["format", "bundle"])
    assert query == "format=CSV&bundle=true"


@pytest.mark.parametrize("rule", ["reading-order", "file-selector"])
def test_a_missing_rule_table_is_reported(package_dir: Path, rule: str) -> None:
    (package_dir / "rules" / f"{rule}.json").unlink()
    assert any(
        problem.startswith(f"rules/{rule}.json: missing") for problem in validator.validate()
    )


def test_a_retired_code_with_a_row_is_reported(package_dir: Path) -> None:
    _edit(validator.REGISTRY_PATH, _retire("dataset_unknown"))
    problems = validator.validate()
    assert any("'dataset_unknown' is retired refusal" in p for p in problems), problems


def test_a_route_with_a_literal_segment_wins_over_a_parameter() -> None:
    document = {
        "paths": {
            "/v2/graph/{id}": {"get": {"operationId": "read"}},
            "/v2/graph/node": {"get": {"operationId": "node"}},
        }
    }
    routes = validator._Routes(document)
    assert routes.template("/v2/graph/node") == "/v2/graph/node"
    assert routes.operation("GET", "/v2/graph/node") == {"operationId": "node"}
    assert routes.operation("GET", "/v2/graph/other") == {"operationId": "read"}
    assert routes.operation("POST", "/v2/graph/node") is None
    assert routes.operation("GET", "/v2/graph") is None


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
    "entry",
    [
        _TOTALS,
        {**_TOTALS, "provenance": None, "x": 1},
        {**_TOTALS, "provenance": "p"},
        {**_TOTALS, "provenance": "p", "kept_in": _KEPT_IN},
    ],
    ids=["every-provenance", "null-provenance", "provenance", "kept-in"],
)
def test_a_party_totals_entry_reads(entry: dict[str, Any]) -> None:
    assert validator._party_totals_entry_reads(entry)


@pytest.mark.parametrize(
    "entry",
    [
        7,
        {"role": "r"},
        {**_TOTALS, "role": 1},
        {**_TOTALS, "entities": [1]},
        {**_TOTALS, "provenance": 2},
        {**_TOTALS, "role": ""},
        {**_TOTALS, "entities": [""]},
        *({**_TOTALS, "kept_in": kept} for kept in _BAD_KEPT_IN.values()),
    ],
    ids=[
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
def test_a_party_totals_entry_of_another_shape_does_not_read(entry: Any) -> None:
    assert not validator._party_totals_entry_reads(entry)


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
