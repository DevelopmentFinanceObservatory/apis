"""The v2 contract leaves response schemas open, keeps request schemas closed, and publishes
the closed form of its responses as `contract/v2/openapi.strict.json`."""

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

_V2 = Path(__file__).resolve().parents[2] / "contract" / "v2"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _V2 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strict = _script("strict")

SOURCE = (_V2 / "openapi.yaml").read_text(encoding="utf-8")
DOCUMENT: dict[str, Any] = yaml.safe_load(SOURCE)
SCHEMAS: dict[str, Any] = DOCUMENT["components"]["schemas"]
_CLOSING = ("additionalProperties", "unevaluatedProperties")


def _closures(value: object, pointer: str) -> Iterator[str]:
    """The pointer of each `additionalProperties: false` or `unevaluatedProperties: false`
    under `value`."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _CLOSING and item is False:
                yield f"{pointer}/{key}"
            else:
                yield from _closures(item, f"{pointer}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _closures(item, f"{pointer}/{index}")


def test_a_schema_only_responses_reach_is_open() -> None:
    closed = [
        found
        for name in sorted(strict.response_only(DOCUMENT))
        for found in _closures(SCHEMAS[name], name)
    ]
    assert closed == []


def _is_closed(schema: dict[str, Any]) -> bool:
    branches = schema.get("oneOf")
    if branches:
        return all(
            _is_closed(SCHEMAS[b["$ref"].split("/")[-1]] if "$ref" in b else b) for b in branches
        )
    return any(schema.get(key) is False for key in _CLOSING)


@pytest.mark.parametrize(
    "name",
    [
        "AnswerRequest",
        "AnswerPartRequest",
        "DatasetCreateRequest",
        "Edit",
        "VersionRequest",
        "ComponentCreateRequest",
        "ComponentPatch",
        "ComponentSourceRequest",
        "ComponentLayoutCardRequest",
    ],
)
def test_a_request_schema_refuses_unknown_members(name: str) -> None:
    assert _is_closed(SCHEMAS[name])


def test_the_strict_document_is_the_closed_form_of_the_contract() -> None:
    """Run `python contract/v2/strict.py` after editing `contract/v2/openapi.yaml`."""
    assert (_V2 / "openapi.strict.json").read_text(encoding="utf-8") == strict.render(SOURCE)


def test_the_generated_schemas_are_those_the_service_checks_against() -> None:
    """Run `python contract/v2/gen_identity_schemas.py` after a change of an identity schema or of
    the chart intents."""
    assert _script("gen_identity_schemas").render(SOURCE) == SOURCE


def test_the_strict_document_closes_responses_and_their_open_strings() -> None:
    schemas = json.loads(strict.render(SOURCE))["components"]["schemas"]
    assert schemas["Answer"]["unevaluatedProperties"] is False
    assert schemas["PartDefinite"]["additionalProperties"] is False
    assert schemas["Answer"]["properties"]["status"]["enum"][0] == "definite"
    assert "anyOf" not in schemas["NodeKind"]
    assert schemas["VersionFactsBase"]["additionalProperties"] is False
    assert "additionalProperties" not in schemas["VersionFactsBaseExtensible"]


_EXTENDED = """
paths:
  /drawing:
    get:
      responses:
        "200":
          content:
            application/json:
              schema: {$ref: "#/components/schemas/Drawing"}
components:
  schemas:
    Component:
      type: object
      properties:
        payload:
          type: object
          properties:
            rows: {type: array}
        source:
          type: object
          properties:
            dataset: {type: string}
    Drawing:
      allOf: [{$ref: "#/components/schemas/Component"}]
      properties:
        payload:
          type: object
          properties:
            rows: {type: array}
            chart: {type: object}
        source: {required: [dataset]}
"""


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        ({"payload": {"rows": [], "chart": {}}}, True),
        ({"payload": {"rows": [], "other": {}}}, False),
        ({"source": {"dataset": "ds_a"}}, True),
        ({"source": {"dataset": "ds_a", "other": 1}}, False),
        ({"other": 1}, False),
    ],
    ids=["added-member", "unknown-member", "refined", "refined-unknown", "unknown-top"],
)
def test_an_extension_that_adds_to_a_base_member_closes_it_with_its_own(
    body: dict[str, Any], valid: bool
) -> None:
    """A member the extension declares again with members of its own, as a drawing's
    `payload` adds `chart`, is left open in the base and closed by the extension; one it
    only refines stays closed in the base."""
    document = json.loads(strict.render(_EXTENDED))
    registry = Registry().with_resource("urn:contract", Resource.opaque(document))
    validator = Draft202012Validator(
        {"$ref": "urn:contract#/components/schemas/Drawing"}, registry=registry
    )
    assert validator.is_valid(body) is valid


_STRICT: dict[str, Any] = json.loads((_V2 / "openapi.strict.json").read_text(encoding="utf-8"))


def _unknown_members(name: str, instance: dict[str, Any]) -> set[tuple[str, str]]:
    """The (path, message) of each closing keyword's error when `instance` is read as the
    strict document's schema `name`."""
    registry = Registry().with_resource("urn:contract", Resource.opaque(_STRICT))
    validator = Draft202012Validator(
        {"$ref": f"urn:contract#/components/schemas/{name}"}, registry=registry
    )
    return {
        (error.json_path, error.message)
        for error in validator.iter_errors(instance)
        if error.validator in _CLOSING
    }


@pytest.mark.parametrize(
    ("name", "instance", "path", "member"),
    [
        ("Component", {"cite": {}}, "$", "cite"),
        ("Component", {"payload": {"chart": {}}}, "$.payload", "chart"),
        ("Node", {"detail": {}}, "$", "detail"),
        ("ComponentStored", {"payload": {"rows": []}}, "$", "payload"),
        ("ComponentStored", {"drawn_on": {"stale": True}}, "$.drawn_on", "stale"),
        ("Component", {"withdrawn": True}, "$", "withdrawn"),
        ("SavedRecipe", {"unexpected": True}, "$", "unexpected"),
        ("SavedRecipeBody", {"roots": [{"unexpected": True}]}, "$.roots[0]", "unexpected"),
        ("SavedRecipeBody", {"tree": {"unexpected": True}}, "$.tree", "unexpected"),
        ("SavedRecipeAnchor", {"unexpected": True}, "$", "unexpected"),
        ("SavedRecipeOmissions", {"unexpected": True}, "$", "unexpected"),
        ("StoredShareCard", {"unexpected": True}, "$", "unexpected"),
        ("StoredShareRows", {"unexpected": True}, "$", "unexpected"),
        (
            "ProblemParams",
            {"share_issues": [{"unexpected": True}]},
            "$.share_issues[0]",
            "unexpected",
        ),
    ],
    ids=[
        "component-cite",
        "component-payload-chart",
        "node-detail",
        "stored-payload",
        "stored-stale",
        "component-withdrawn",
        "recipe-top",
        "recipe-root",
        "recipe-tree",
        "recipe-anchor",
        "recipe-left-out",
        "share-card",
        "share-rows",
        "share-issue",
    ],
)
def test_the_strict_document_refuses_a_member_of_another_form_or_of_none(
    name: str, instance: dict[str, Any], path: str, member: str
) -> None:
    found = _unknown_members(name, instance)
    assert any(at == path and repr(member) in message for at, message in found), found


def test_a_share_issue_requires_its_pointer() -> None:
    registry = Registry().with_resource("urn:contract", Resource.opaque(_STRICT))
    validator = Draft202012Validator(
        {"$ref": "urn:contract#/components/schemas/ProblemParams"}, registry=registry
    )
    assert validator.is_valid({"share_issues": [{"pointer": "/cards/0"}]})
    assert not validator.is_valid({"share_issues": [{"member": "card"}]})


def test_the_first_party_drawing_keeps_its_chart() -> None:
    card = {"payload": {"chart": {}}}
    assert _unknown_members("ComponentDrawing", {**card, "items": [card]}) == set()


_CONDITIONS = frozenset({"if", "then", "else", "not", "contains", "dependentSchemas"})
_DATA = frozenset({"examples", "example", "enum", "const", "default", "discriminator"})
# Object schemas a response body reaches that the strict document leaves open on purpose, by
# the reason, each by its pointer. A renamed member inside one passes unseen.
_OPEN_BY_DESIGN: dict[str, tuple[str, ...]] = {
    "an extension closes it with the members it adds or types": (
        "ComponentExtensible/payload",
        "ComponentExtensible/payload/change",
        "VersionFactsBaseExtensible/files",
    ),
    "each further column is one of the dataset's own dimensions": (
        "FrameRow",
        "StoredShareRows/rows/items",
    ),
    "the stored root's options and scope depend on its versioned mint request": (
        "SavedRecipeRoot/options",
        "SavedRecipeRoot/read_options",
        "SavedRecipeRoot/scope",
    ),
    "the stored operation's members and parameters depend on its versioned verb": (
        "SavedRecipeTree/op_spec",
    ),
    "the members depend on the warning's code, and Warning requires them by code": (
        "Warning/params",
    ),
    "the body is the request the next step sends, in that operation's own schema": (
        "NextRequest/body",
    ),
    "another specification defines the body": (
        "GET /v2/openapi.json 200 application/json",
        "POST /v2/mcp 200 application/json",
    ),
    "the build's own record of a facet or conversion, served as it was stored": (
        "VersionFactsBaseExtensible/trace/conversions/items",
        "VersionFactsBaseExtensible/trace/facets/items",
    ),
    "a unit as the version's rows carry it": ("OneYearMembers/unit",),
    "the members depend on the step's op": (
        "DescriptionStep/options",
        "DescriptionStep/params",
    ),
    "a chart intent, whose versioned schema spec-kit publishes": (
        "ChartDrawing/stored_intent",
        "ComponentSelect/intent",
        "ComponentSelect/intent/anyOf/4",
    ),
    "a chart payload, whose versioned schema spec-kit publishes": (
        "ChartDrawing/fact_summary",
        "ChartDrawing/resolved_payload/component",
        "ChartDrawing/resolved_payload/provenance",
        "StoredShareCard/fact_summary/change",
        "StoredShareCard/fact_summary/defaults/items",
        "StoredShareCard/fact_summary/order",
        "StoredShareCard/fact_summary/series/items",
        "StoredShareCard/fact_summary/unit",
        "StoredShareCard/fact_summary/window",
        "StoredShareCard/resolved_payload",
        "StoredShareCard/stored_intent",
        "LegacyCardRead/fact_summary/change",
        "LegacyCardRead/fact_summary/defaults/items",
        "LegacyCardRead/fact_summary/order",
        "LegacyCardRead/fact_summary/series/items",
        "LegacyCardRead/fact_summary/unit",
        "LegacyCardRead/fact_summary/window",
        "LegacyCardRead/resolved_payload/component",
        "LegacyCardRead/resolved_payload/description",
        "LegacyCardRead/resolved_payload/provenance/freshness",
        "LegacyCardRead/resolved_payload/provenance/sources/items",
        "LegacyCardRead/resolved_payload/provenance/warnings/items",
        "VersionDrawing/presentation",
    ),
    "a JSON schema, or an example or bound of one, that spec-kit publishes": (
        "PresentationCatalogue/component_schemas",
        "PresentationCatalogue/envelope_schema",
        "PresentationCatalogue/intent_schemas_tolerant",
        "PresentationCatalogue/limits",
        "PresentationCatalogue/minimal_intents",
    ),
    "the resolver's own record of a name, on a first-party route": (
        "NameResolution/candidates/items",
        "NameResolution/entity",
        "NameResolution/matched",
        "NameResolution/members/items",
        "NameResolution/near_matches/items",
    ),
    "the graph's typed node block of its kind, on a first-party route": (
        "TypedNode/aggregate",
        "TypedNode/code",
        "TypedNode/code_system",
        "TypedNode/continent",
        "TypedNode/continental_union",
        "TypedNode/country",
        "TypedNode/dataset",
        "TypedNode/group",
        "TypedNode/organisation",
        "TypedNode/place_other",
        "TypedNode/provenance",
        "TypedNode/source",
        "TypedNode/stat_var",
        "TypedNode/subregion",
        "TypedNode/unit",
    ),
    "the source catalogue's own entry, whose members differ by publisher": (
        "NodeDetail/coverage/oneOf/2/default",
        "NodeDetail/coverage/oneOf/2/sources/items",
        "NodeDetail/coverage/oneOf/2/summary",
        "NodeDetail/documentation/oneOf/0/data_commons",
        "NodeDetail/documentation/oneOf/0/exclusions/items",
        "NodeDetail/documentation/oneOf/0/source",
        "NodeDetail/documentation/oneOf/1/details",
        "NodeDetail/documentation/oneOf/1/document_errors/items",
        "NodeDetail/documentation/oneOf/1/licence",
        "NodeDetail/documentation/oneOf/1/methodology",
        "NodeDetail/documentation/oneOf/1/scope_and_units",
        "NodeDetail/documentation/oneOf/1/transformation_log/items",
        "NodeDetail/documentation/oneOf/1/usage",
        "NodeDetail/documentation/oneOf/1/version_history/items",
        "NodePage/items/items/catalogue/data_commons",
        "NodePage/items/items/catalogue/exclusions/items",
        "NodePage/items/items/catalogue/source",
    ),
    "a node of the neighbourhood, whose members differ by its type": (
        "NodeDetail/neighbours/capped/items",
        "NodeDetail/neighbours/centre",
        "NodeDetail/neighbours/nodes/items",
    ),
}
_ECHOED = "the caller's own definition or request members, served back as they were written"
# Object schemas a response body reaches with members and no `required`, each by its pointer,
# with the reason the service sends none of their members every time.
_UNREQUIRED_BY_DESIGN: dict[str, str] = {
    "Problem/params": "the members depend on the code and its cause",
    "ProblemParams": "the members depend on the code and its cause",
    "Refusal/params": "the members depend on the code",
    "AlternativeScope/params": "the members depend on the reason",
    "Coverage": "each member is left out where the answer cannot count it (projection._coverage)",
    "Component/links": "each link is present only where the component has its target",
    "Files": "a job result whose version row is gone states no files (jobs.job_result)",
    "DefinitionSet": _ECHOED,
    "DefinitionBase/facets": _ECHOED,
    "DescriptionUnitSide": "a side is a unit, a currency or a variable, each with its own member",
    "AnswerContext": _ECHOED,
    "StoredDerivedV2_Interval": _ECHOED,
    "ComponentSelect": _ECHOED,
    **dict.fromkeys(
        (
            "ChartIntentBar",
            "ChartIntentKeyNumber",
            "ChartIntentLine",
            "ChartIntentTable",
            "ChartIntentWindow",
        ),
        _ECHOED,
    ),
}


def _reached_objects(
    document: dict[str, Any], *, memberless: bool = False
) -> list[tuple[str, dict[str, Any]]]:
    """Each object schema with properties a response body reaches, or with `memberless` each
    `type: object` that states none, by pointer, apart from an
    `allOf` member, which its parent closes and requires for. An `allOf` member that names an
    `<name>Extensible` copy is the open form an extension adds to: the copy itself is left
    out, and the objects under it are included."""
    schemas = document["components"]["schemas"]
    seen: set[str] = set()
    found: list[tuple[str, dict[str, Any]]] = []

    def visit(node: object, where: str, *, member: bool = False) -> None:
        if isinstance(node, list):
            for index, item in enumerate(node):
                visit(item, f"{where}/{index}")
            return
        if not isinstance(node, dict):
            return
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(strict.PREFIX):
            name = ref.removeprefix(strict.PREFIX).split("/")[0]
            if name not in seen:
                seen.add(name)
                visit(schemas[name], name, member=name.endswith(strict.EXTENSIBLE))
            return
        properties = node.get("properties")
        stated = node.get("type")
        if memberless:
            is_object = stated == "object" or (isinstance(stated, list) and "object" in stated)
        else:
            is_object = stated == "object" or "allOf" in node
        if bool(properties) is not memberless and is_object and not member:
            found.append((where, node))
        for key, value in node.items():
            if key in _CONDITIONS or key in _DATA:
                continue
            if key == "allOf" and isinstance(value, list):
                for index, item in enumerate(value):
                    inline = isinstance(item, dict) and "properties" in item
                    visit(item, f"{where}/allOf/{index}", member=inline)
            elif key == "properties" and isinstance(value, dict):
                for name, item in value.items():
                    visit(item, f"{where}/{name}")
            else:
                visit(value, f"{where}/{key}")

    responses = document["components"]["responses"]
    for path, methods in document["paths"].items():
        for method, operation in methods.items():
            if not isinstance(operation, dict):
                continue
            for status, response in operation.get("responses", {}).items():
                if "$ref" in response:
                    response = responses[response["$ref"].split("/")[-1]]
                for media, content in (response.get("content") or {}).items():
                    visit(content.get("schema"), f"{method.upper()} {path} {status} {media}")
    return found


def _open_schemas(document: dict[str, Any]) -> list[str]:
    """The pointer of each object schema a response body reaches, with members or without,
    that neither `additionalProperties` nor `unevaluatedProperties` closes or types. One with
    `patternProperties` alone still takes any other member."""

    def closed(node: dict[str, Any]) -> bool:
        return any(node.get(key) is False or isinstance(node.get(key), dict) for key in _CLOSING)

    reached = _reached_objects(document) + _reached_objects(document, memberless=True)
    return [where for where, node in reached if not closed(node)]


def _unrequired_schemas(document: dict[str, Any]) -> list[str]:
    """The pointer of each object schema a response body reaches whose members are all
    optional: no `required` of its own, from an `allOf` member or in every branch of an
    `anyOf` or `oneOf`. An `<name>Extensible` copy has its base's pointer."""
    schemas = document["components"]["schemas"]

    def requires(node: object) -> bool:
        if not isinstance(node, dict):
            return False
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(strict.PREFIX):
            return requires(schemas[ref.removeprefix(strict.PREFIX).split("/")[0]])
        return (
            bool(node.get("required"))
            or any(requires(item) for item in node.get("allOf", ()))
            or any(
                key in node and all(requires(branch) for branch in node[key])
                for key in ("anyOf", "oneOf")
            )
        )

    found = _reached_objects(document)
    return [where.replace(strict.EXTENSIBLE, "") for where, node in found if not requires(node)]


def test_each_open_schema_a_response_body_reaches_is_listed_with_its_reason() -> None:
    """A base another schema extends is closed where a response names it; only its
    `<name>Extensible` copy, inside an extension's `allOf`, stays open."""
    found = set(_open_schemas(_STRICT))
    listed = {pointer for pointers in _OPEN_BY_DESIGN.values() for pointer in pointers}
    assert sorted(found - listed) == []
    assert sorted(listed - found) == []


# Members the service writes on every body of the schema.
_ALWAYS_SENT: dict[str, frozenset[str]] = {
    "ServiceDocument": frozenset({"formats"}),
    "Answer": frozenset({"as_of"}),
    "PartCandidates": frozenset({"candidates_total"}),
    "OpenAxis": frozenset({"summable"}),
    "AlternativeScope": frozenset({"active", "available"}),
    "DatasetRef": frozenset({"href"}),
    "VersionRef": frozenset({"built_at", "href"}),
    "VersionFacts": frozenset({"cite_as"}),
    "FileDigest": frozenset({"state"}),
    "FileLink": frozenset({"state"}),
    "JobQueued": frozenset({"kind", "dataset", "progress", "created_at"}),
    "JobRunning": frozenset({"kind", "dataset", "progress", "created_at"}),
    "JobSucceeded": frozenset({"kind", "dataset", "progress", "created_at"}),
    "JobFailed": frozenset({"kind", "dataset", "progress", "created_at"}),
    "JobOther": frozenset({"kind", "dataset", "progress", "created_at"}),
    **dict.fromkeys(
        ("OptionEntity", "OptionFacet", "OptionSlot", "OptionCurrency"), frozenset({"edits"})
    ),
    "OptionBaseYear": frozenset({"active", "edits"}),
    "ComponentBase": frozenset({"revisions", "published", "listed", "created_at"}),
}


@pytest.mark.parametrize("name", sorted(_ALWAYS_SENT))
def test_a_member_the_service_always_writes_is_required(name: str) -> None:
    """The served-answer check sees a dropped member only when its schema requires it."""
    assert _ALWAYS_SENT[name] <= set(_STRICT["components"]["schemas"][name]["required"])


def test_every_schema_with_members_a_response_body_reaches_requires_one() -> None:
    """A schema that accepts an empty object is as open as an unclosed one, so each one with
    members requires at least one, or is named here with its reason. Which members the service
    always sends is `_ALWAYS_SENT` and the served-answer check's to say."""
    found = set(_unrequired_schemas(_STRICT))
    assert sorted(found - _UNREQUIRED_BY_DESIGN.keys()) == []
    assert sorted(_UNREQUIRED_BY_DESIGN.keys() - found) == []


_RETRYING = frozenset({"ProblemRetry", "ComponentReadRetry"})


def test_every_operation_that_reads_a_credential_answers_a_misplaced_one() -> None:
    """An `X-API-Key` header and a repeated `Authorization` answer 400 request_invalid."""
    missing = [
        operation["operationId"]
        for methods in _STRICT["paths"].values()
        for operation in methods.values()
        if isinstance(operation, dict)
        and "Authorization" in operation.get("x-reads-headers", ())
        and not (
            "request_invalid" in operation["x-problem-codes"] and "400" in operation["responses"]
        )
    ]
    assert missing == []


def test_every_operation_answers_429_and_503_with_retry_after() -> None:
    """Every problem of 429 or 503 is retryable (`problems.problem_body`), so it carries
    Retry-After, and every operation can answer both: rate_limited and
    service_unavailable are common codes."""
    responses = _STRICT["components"]["responses"]
    missing = [
        f"{method.upper()} {path} {status}"
        for path, methods in _STRICT["paths"].items()
        for method, operation in methods.items()
        if isinstance(operation, dict) and "responses" in operation
        for status in ("429", "503")
        if operation["responses"].get(status, {}).get("$ref", "").split("/")[-1] not in _RETRYING
    ]
    assert missing == []
    for name in _RETRYING:
        assert responses[name]["headers"]["Retry-After"] == {
            "$ref": "#/components/headers/RetryAfter"
        }
    assert _STRICT["components"]["headers"]["RetryAfter"]["required"] is True


_FLOW_MAP = """
paths:
  /thing:
    get:
      x-cache-class:
        - { class: short, when: published and current, expanded, or carrying rows }
"""


def test_a_cache_rule_with_keys_beyond_class_and_when_is_refused() -> None:
    """An unquoted `when` holding a comma splits into keys with null values."""
    faults = strict.cache_rule_faults(yaml.safe_load(_FLOW_MAP))
    assert faults == [
        "GET /thing: cache rule keys ['class', 'expanded', 'or carrying rows', 'when']"
    ]
    assert strict.cache_rule_faults(DOCUMENT) == []


@pytest.mark.parametrize(
    ("vary", "valid"),
    [("Accept", True), ("Accept, Origin", True), ("Origin, Accept", True), ("Origin", False)],
)
def test_a_vary_header_names_accept_among_others(vary: str, valid: bool) -> None:
    """A deployment's CORS layer adds `Origin` to the `Vary` a citation link sends."""
    schema = DOCUMENT["components"]["headers"]["VaryAccept"]["schema"]
    assert Draft202012Validator(schema).is_valid(vary) is valid


_ANSWERS = sorted((_V2.parent / "client" / "scenarios-v2").glob("answer-*_response_json.json"))


@pytest.mark.parametrize("path", _ANSWERS, ids=lambda path: path.name.split(".")[0])
def test_a_recorded_answer_takes_how_the_question_was_read(path: Path) -> None:
    """An answer can say which words of the question each part read, the measure it chose and
    the ones it passed over, by added members and codes alone."""
    answer = json.loads(path.read_text(encoding="utf-8"))
    measure = {"id": "measure/population", "name": "Population"}
    read = [{"text": "people", "as": "measure"}]
    answer["reading"] = {"catalogue": "2027-01", "unread": ["roughly"]}
    for part in answer.get("parts") or []:
        part |= {"measure": measure, "read": read, "other_measures": [measure]}
        for departure in part.get("departures") or []:
            departure |= {"code": "another_measure", "read": read}
    registry = Registry().with_resource("urn:contract", Resource.opaque(DOCUMENT))
    validator = Draft202012Validator(
        {"$ref": "urn:contract#/components/schemas/Answer"}, registry=registry
    )
    assert [error.message for error in validator.iter_errors(answer)] == []
