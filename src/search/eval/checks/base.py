"""The scoring core: verdicts, the wire schema, path reads, and the check registry.

A check reads named JSON paths from the raw response dict a Search app returned. Whether a
path exists is decided by that app's response schema, the ``Answer`` of its
``/v2/openapi.json``, parsed into a ``WireSchema``: a path the schema lacks is UNVERIFIABLE (the field was renamed or removed on
that side), and a path the schema has but the body omits reads as None, because the resolve
endpoint serialises with ``exclude_none``. ``read_path`` raises ``Unverifiable`` for the
first case, and the scorer turns it into the check's verdict.

Two kinds of check register here. A case check (``register``) scores a whole response. A
part check (``register_part``) scores one response part against the status block that
applies to it. Registering one also registers a case check that runs it over every part
(``over_parts``), and the ``parts`` check runs every part check on each part in order.

``expected_parts`` pairs each expected part with the response in one pass, and every check
reads the pairing from it. A definite part of an expectation that accepts candidates and
no definite answer pairs with the candidate set (``status_block``). A native part that asks
which entity a name means pairs with a refusal for ``entity_ambiguous`` (``_block``). A part whose status
the expectation does not accept pairs with no block, and so does an expected part the response did not return: one past the last part
returned, or any part of an answer whose kind the case does not accept. No check scores an
unpaired part. A check reads UNREACHED for it when an applicable expectation block for that
part asserts the check (``cases.assertion_checks``), and n/a when none does. The declined
reason, which no status block accepts, reads UNREACHED when the answer leaves every expected
part unpaired (``refusal``). With ``expect.parts`` the result identifies the parts behind it
(``Result.parts``), so the gate can tell a failure on one part from an unreached part
elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, get_args

import httpx

from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.stores.specs.definition import ROLES
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.release.serving.coverage_loader import CoverageArtifactError
from search.eval.cases import (
    CHECK_NAMES,
    Case,
    CheckName,
    Expect,
    Gl,
    NoDataExpect,
    PartExpect,
    StatusExpect,
    StatusKey,
    assertion_checks,
)

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
    from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
    from search.eval.graph import GraphClient


STATUS_KEYS: tuple[StatusKey, ...] = get_args(StatusKey)


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNVERIFIABLE = "unverifiable"
    UNREACHED = "unreached"
    """The response's status or kind is not accepted, or a part is missing, so the check never ran.
    """
    NA = "n/a"


@dataclass(frozen=True)
class Result:
    verdict: Verdict
    detail: str = ""
    infra: bool = False
    """A graph or coverage read failed. The sample is reported as infrastructure."""
    parts: Mapping[int, Verdict] | None = field(default=None, hash=False)
    """With `expect.parts`, the verdicts of failed parts by position. Left out of the hash."""

    def __post_init__(self) -> None:
        if self.parts is None:
            return
        held = None if self.verdict in (Verdict.PASS, Verdict.NA) else dict(self.parts)
        object.__setattr__(self, "parts", None if held is None else MappingProxyType(held))

    def at(self, prefix: str) -> Result:
        if self.verdict in (Verdict.PASS, Verdict.NA):
            return self
        detail = f"{prefix}: {self.detail}" if self.detail else prefix
        return replace(self, detail=detail)


PASS = Result(Verdict.PASS)
NA = Result(Verdict.NA)


def fail(detail: str) -> Result:
    return Result(Verdict.FAIL, detail)


def unverifiable(detail: str) -> Result:
    return Result(Verdict.UNVERIFIABLE, detail)


def infra_error(detail: str) -> Result:
    return Result(Verdict.UNVERIFIABLE, detail, infra=True)


READ_ERRORS: tuple[type[Exception], ...] = (
    GraphInfraError,
    GraphReadError,
    httpx.HTTPError,
    CoverageArtifactError,
)
"""Checks score these as `infra_error` and let anything else propagate, so a bug stops the run."""


def all_of(results: Iterable[Result]) -> Result:
    collected = list(results)
    for verdict in (Verdict.FAIL, Verdict.UNVERIFIABLE, Verdict.UNREACHED):
        found = next((r for r in collected if r.verdict == verdict), None)
        if found is not None:
            return found
    return PASS if any(r.verdict == Verdict.PASS for r in collected) else NA


def any_of(results: Iterable[Result]) -> Result:
    collected = list(results)
    for verdict in (Verdict.PASS, Verdict.UNVERIFIABLE, Verdict.FAIL, Verdict.UNREACHED):
        found = next((r for r in collected if r.verdict == verdict), None)
        if found is not None:
            return found
    return NA


_ANY: Any = True


@dataclass
class WireSchema:
    """Paths are dotted names from the response root, with `[]` to step into array items."""

    response: Mapping[str, Any]
    _known: dict[str, bool] = field(default_factory=dict, repr=False)

    @classmethod
    def from_openapi(cls, document: Mapping[str, Any]) -> WireSchema:
        schemas = document["components"]["schemas"]
        return cls(response={**schemas["Answer"], "$defs": schemas})

    def has(self, path: str) -> bool:
        if path not in self._known:
            self._known[path] = self._walk(path)
        return self._known[path]

    def _walk(self, path: str) -> bool:
        nodes = self._branches(self.response)
        for segment in path.split("."):
            name, items = (segment[:-2], True) if segment.endswith("[]") else (segment, False)
            nodes = [child for node in nodes for child in self._property(node, name)]
            if items:
                nodes = [child for node in nodes for child in self._items(node)]
            if any(node is _ANY for node in nodes):
                return True
            if not nodes:
                return False
        return True

    def _branches(self, node: Any) -> list[Any]:
        if node is True or node == {}:
            return [_ANY]
        if not isinstance(node, Mapping):
            return []
        if "$ref" in node:
            name = node["$ref"].removeprefix("#/$defs/").removeprefix("#/components/schemas/")
            return self._branches(self.response["$defs"][name])
        arms = [arm for key in ("anyOf", "oneOf", "allOf") for arm in node.get(key, ())]
        if arms:
            local = [node] if node.get("properties") or node.get("additionalProperties") else []
            return local + [branch for arm in arms for branch in self._branches(arm)]
        return [node]

    def _property(self, node: Any, name: str) -> list[Any]:
        if node is _ANY:
            return [_ANY]
        properties = node.get("properties", {})
        if name in properties:
            return self._branches(properties[name])
        extra = node.get("additionalProperties")
        if extra is True or isinstance(extra, Mapping):
            return self._branches(extra)
        return []

    def _items(self, node: Any) -> list[Any]:
        if node is _ANY:
            return [_ANY]
        return self._branches(node["items"]) if "items" in node else []


class MembersReader(Protocol):
    def __call__(self, spec_id: str, definition: Mapping[str, Any]) -> list[str]: ...


class MembersRefused(Exception):
    def __init__(self, *, code: str, detail: str) -> None:
        super().__init__(f"the members door refuses the definition: {code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class ScoreContext:
    schema: WireSchema
    graph: GraphClient | None = None
    sdmx: EngineSdmxClient | None = None
    coverage: ServedCoverage | None = None
    catalogue: Any | None = None
    side: Literal["head", "base"] = "head"
    guide_index_complete: bool | None = None
    """None when the run has no proof by design, as against a deployed app."""
    datasets: Callable[[str], Mapping[str, Any]] | None = None
    parser_calls: int | None = None
    """None when unknown."""
    parser_observer: str | None = None
    """None against a deployed app, whose parser the eval cannot reach."""
    source_url: str | None = None
    records_headers: Mapping[str, str] | None = field(default=None, repr=False)
    first_party_headers: Mapping[str, str] | None = field(default=None, repr=False)
    """Proof of the `publish` grant for a test app. The `records` grant proves no first-party
    caller, so such an account asks as a guest, whom a daily model spend cap stops.
    """

    members: MembersReader | None = None
    """None leaves checks that need member names unverifiable."""
    run_agreement: tuple[int, int] | None = None
    """None when the sample is scored alone."""

    def for_case(self) -> ScoreContext:
        if self.source_url is None:
            return self
        from search.eval.v2_datasets import dataset_reader
        from search.eval.v2_members import members_reader

        return replace(
            self,
            datasets=dataset_reader(self.source_url),
            members=members_reader(self.source_url, headers=self.records_headers),
        )


class Unverifiable(Exception):
    def __init__(self, path: str, side: str):
        super().__init__(f"{path} is not in the {side} schema")
        self.path = path


def join(at: str, path: str) -> str:
    return f"{at}.{path}" if at else path


def read_path(node: Any, path: str, ctx: ScoreContext, *, at: str = "") -> Any:
    """Raises:
    Unverifiable: the schema declares no such path.
    """
    full = join(at, path)
    if not ctx.schema.has(full):
        raise Unverifiable(full, ctx.side)
    for key in path.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    return node


def guarded(assertion: Callable[[], Result]) -> Result:
    try:
        return assertion()
    except Unverifiable as exc:
        return unverifiable(str(exc))


def unconfirmed(*values: object) -> bool:
    return any(
        isinstance(v, Gl) or (isinstance(v, list) and any(isinstance(x, Gl) for x in v))
        for v in values
    )


def pairs_one_to_one(rows: int, cols: int, admits: Callable[[int, int], bool]) -> bool:
    owner: dict[int, int] = {}

    def claim(row: int, seen: set[int]) -> bool:
        for col in range(cols):
            if col in seen or not admits(row, col):
                continue
            seen.add(col)
            if col not in owner or claim(owner[col], seen):
                owner[col] = row
                return True
        return False

    return all(claim(row, set()) for row in range(rows))


@dataclass(frozen=True)
class PartView:
    index: int
    body: Mapping[str, Any]
    status: str

    path = "parts[]"


type CheckFn = Callable[[Case, Mapping[str, Any], ScoreContext], Result]
type PartCheckFn = Callable[[StatusExpect, PartView, Mapping[str, Any], ScoreContext], Result]
_CHECKS: dict[CheckName, CheckFn] = {}
_PART_CHECKS: dict[CheckName, PartCheckFn] = {}
_MODAL_ONLY: set[CheckName] = set()

CHECKS: Mapping[CheckName, CheckFn] = MappingProxyType(_CHECKS)
"""`scripts/eval_corpus.py` reads its keys."""
PART_CHECKS: Mapping[CheckName, PartCheckFn] = MappingProxyType(_PART_CHECKS)
MODAL_ONLY_CHECKS: AbstractSet[CheckName] = _MODAL_ONLY


def register(name: CheckName, *, modal_only: bool = False) -> Callable[[CheckFn], CheckFn]:
    """A `modal_only` check reads the graph or coverage, so it runs on the modal sample alone."""

    def decorate(fn: CheckFn) -> CheckFn:
        if name in _CHECKS:
            raise ValueError(f"check {name} is already registered")
        _CHECKS[name] = fn
        if modal_only:
            _MODAL_ONLY.add(name)
        return fn

    return decorate


def register_part(
    name: CheckName, *, case_check: bool = True
) -> Callable[[PartCheckFn], PartCheckFn]:
    """Pass `case_check=False` for a check that also reads the response root and registers its case
    check separately.
    """

    def decorate(fn: PartCheckFn) -> PartCheckFn:
        if name in _PART_CHECKS:
            raise ValueError(f"part check {name} is already registered")
        _PART_CHECKS[name] = fn
        if case_check:
            register(name)(over_parts(fn, name=name))
        return fn

    return decorate


def response_parts(response: Mapping[str, Any], ctx: ScoreContext) -> list[PartView]:
    if answer_kind(response, ctx) != "resolution":
        return []
    parts = read_path(response, "parts", ctx) or []
    return [
        PartView(index=i, body=part, status=read_path(part, "status", ctx, at=PartView.path))
        for i, part in enumerate(parts)
    ]


def problem_code(response: Mapping[str, Any]) -> str | None:
    code = response.get("code")
    if "kind" in response or not isinstance(code, str):
        return None
    return code if isinstance(response.get("status"), int) else None


def answer_kind(response: Mapping[str, Any], ctx: ScoreContext) -> object:
    if problem_code(response) is not None:
        return "problem"
    status = read_path(response, "status", ctx)
    if status == "declined":
        refusal = response.get("refusal")
        return (
            "catalogue"
            if isinstance(refusal, Mapping) and refusal.get("code") == "catalogue_question"
            else "declined"
        )
    return "resolution" if isinstance(status, str) else None


@dataclass(frozen=True)
class ExpectedPart:
    expectation: Expect | PartExpect
    index: int
    part: PartView | None
    block: StatusExpect | None
    missed: str = ""


def expected_parts(
    case: Case, response: Mapping[str, Any], ctx: ScoreContext
) -> list[ExpectedPart]:
    """Pair each expected part with the response. Without `expect.parts` every response part reads
    the case's expectation.
    """
    expect = case.expect
    kind = answer_kind(response, ctx)
    if kind != "resolution":
        expected = [] if kind in expect.kinds else (expect.parts or [expect])
        missed = f"kind: got {kind!r}"
        return [ExpectedPart(e, i, None, None, missed) for i, e in enumerate(expected)]
    parts = response_parts(response, ctx)
    if expect.parts is None:
        status = read_path(response, "status", ctx)
        blocks = [_block(expect, status, part, ctx) for part in parts]
        return [
            ExpectedPart(
                expect, part.index, part, block, "" if block else f"status: got {status!r}"
            )
            for part, block in zip(parts, blocks, strict=True)
        ]
    return [
        _at_position(e, i, parts[i] if i < len(parts) else None, ctx)
        for i, e in enumerate(expect.parts)
    ]


def _at_position(
    expectation: PartExpect, index: int, part: PartView | None, ctx: ScoreContext
) -> ExpectedPart:
    if part is None:
        return ExpectedPart(expectation, index, None, None, f"parts[{index}]: not returned")
    block = _block(expectation, part.status, part, ctx)
    missed = "" if block is not None else f"parts[{index}] status: got {part.status!r}"
    return ExpectedPart(expectation, index, part, block, missed)


def asks_which_entity(part: PartView, ctx: ScoreContext) -> bool:
    """Whether the part is candidates only because an asked name is ambiguous, which the corpus
    names `entity_ambiguous` no data.
    """
    if part.status != "candidates":
        return False
    candidates, names = part.body.get("candidates"), part.body.get("names")
    if not isinstance(candidates, list) or not candidates or not isinstance(names, list):
        return False
    total = part.body.get("candidates_total")
    return (
        type(total) is int
        and total > 1
        and all(isinstance(c, Mapping) and c.get("reason") == "name_ambiguous" for c in candidates)
        and any(
            isinstance(name, Mapping)
            and name.get("kind") in ROLES.values()
            and name.get("origin") == "asked"
            and name.get("node") is None
            for name in names
        )
    )


def _block(
    expectation: Expect | PartExpect, status: object, part: PartView, ctx: ScoreContext
) -> StatusExpect | None:
    block = status_block(expectation, status)
    if block is not None or status != part.status or not asks_which_entity(part, ctx):
        return block
    refusal = expectation.for_status("no_data")
    reason = refusal.reason if isinstance(refusal, NoDataExpect) else None
    accepted = reason if isinstance(reason, list) else [reason]
    return refusal if "entity_ambiguous" in accepted else None


def part_pairs(expected: Iterable[ExpectedPart]) -> list[tuple[StatusExpect, PartView]]:
    return [(e.block, e.part) for e in expected if e.block is not None and e.part is not None]


def asserted(expectation: Expect | PartExpect, check: CheckName) -> bool:
    blocks = (expectation.for_status(s) for s in expectation.accepted_statuses)
    return any(block is not None and check in assertion_checks(block) for block in blocks)


def unreached(case: Case, expected: Iterable[ExpectedPart], *, check: CheckName) -> Result:
    """UNREACHED when an unpaired part's expectation asserts `check`, else n/a."""
    missed = {
        e.index: e.missed for e in expected if e.block is None and asserted(e.expectation, check)
    }
    if not missed:
        return NA
    detail = next(iter(missed.values()))
    named = dict.fromkeys(missed, Verdict.UNREACHED) if case.expect.parts is not None else None
    return Result(Verdict.UNREACHED, detail, parts=named)


def by_part(case: Case, scored: Iterable[tuple[int, Result]], missed: Result) -> Result:
    scored = list(scored)
    combined = all_of([*(result for _index, result in scored), missed])
    if case.expect.parts is None:
        return combined
    parts = {i: r.verdict for i, r in scored if r.verdict not in (Verdict.PASS, Verdict.NA)}
    return replace(combined, parts={**parts, **(missed.parts or {})})


def status_block(expectation: Expect | PartExpect, status: object) -> StatusExpect | None:
    """A definite answer to a candidates expectation with no `definite` block meets the candidate
    set.
    """
    key = next((key for key in STATUS_KEYS if key == status), None)
    if key is None:
        return None
    if key == "definite" and expectation.definite is None:
        return expectation.definite_from_candidates()
    return expectation.for_status(key)


def over_parts(fn: PartCheckFn, *, name: CheckName) -> CheckFn:
    def check(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
        expected = expected_parts(case, response, ctx)
        scored = (
            (part.index, run_part(fn, block, part, response, ctx))
            for block, part in part_pairs(expected)
        )
        return by_part(case, scored, unreached(case, expected, check=name))

    check.__doc__ = fn.__doc__
    return check


def run_part(
    fn: PartCheckFn,
    block: StatusExpect,
    part: PartView,
    response: Mapping[str, Any],
    ctx: ScoreContext,
) -> Result:
    return guarded(lambda: fn(block, part, response, ctx)).at(f"parts[{part.index}]")


def score_results(
    case: Case,
    response: Mapping[str, Any],
    ctx: ScoreContext,
    *,
    skip: Collection[CheckName] = (),
) -> dict[str, Result]:
    return {
        name: _run(_CHECKS[name], case, response, ctx)
        for name in CHECK_NAMES
        if name in _CHECKS and name not in skip
    }


def score(
    case: Case,
    response: Mapping[str, Any],
    ctx: ScoreContext,
    *,
    skip: Collection[CheckName] = (),
) -> dict[str, Verdict]:
    results = score_results(case, response, ctx, skip=skip)
    return {name: result.verdict for name, result in results.items()}


def _run(fn: CheckFn, case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    return guarded(lambda: fn(case, response, ctx))


ANSWER = "answer"
"""Derived by `answer_result`, so no case may list it in `known_failure.checks`."""


def answer_result(results: Mapping[str, Result], *, known: Collection[str]) -> Result:
    """The derived `answer` check over the other results, leaving out `known`. n/a counts as a pass."""
    counted = {name: r for name, r in results.items() if name not in known}
    infra = any(r.infra for r in counted.values())
    for verdict in (Verdict.FAIL, Verdict.UNVERIFIABLE, Verdict.UNREACHED):
        first = next((name for name, r in counted.items() if r.verdict == verdict), None)
        if first is not None:
            return Result(verdict, first, infra=infra, parts=_merged_parts(counted.values()))
    return Result(Verdict.PASS, infra=infra)


def _merged_parts(results: Iterable[Result]) -> Mapping[int, Verdict] | None:
    merged: dict[int, Verdict] = {}
    for result in results:
        if result.verdict in (Verdict.PASS, Verdict.NA):
            continue
        if result.parts is None:
            return None
        for index, verdict in result.parts.items():
            merged[index] = all_of((Result(merged.get(index, Verdict.NA)), Result(verdict))).verdict
    return merged


def score_with_answer(
    case: Case,
    response: Mapping[str, Any],
    ctx: ScoreContext,
    *,
    skip: Collection[CheckName] = (),
) -> dict[str, Result]:
    results = score_results(case, response, ctx, skip=skip)
    known = case.known_failure.checks if case.known_failure else ()
    results[ANSWER] = answer_result(results, known=known)
    return results
