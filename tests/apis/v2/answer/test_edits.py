"""Route 4's ready edits (`dfo_apis.v2.answer.edits`): the scope option check reads each base's
stored scope once, separates a refusal from a fault, and `edit_to` says why route 5 refuses
an edit."""

from __future__ import annotations

import ast
import asyncio
import contextvars
import logging
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dfo_apis import contract
from dfo_apis.search.models.request import DatasetResubmitInput, ResolveRequest
from dfo_apis.search.scope import rules as scope_rules
from dfo_apis.search.scope import stored_scope
from dfo_apis.search.scope.edits import ScopeTableError
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer import base as base_route
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer import projection as answer_projection
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from tests.apis.search import test_dataset_resubmit as resubmit
from tests.apis.search.scope import test_whole_option as option_fixture
from tests.apis.search.support._harness import offline_resolve
from tests.apis.v2.answer import test_projection as projection
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures("unchecked_edits")

_BASE_ID = "spec_" + "a" * 32
_REPO = Path(__file__).resolve().parents[4]


@pytest.fixture
def dac1(monkeypatch: pytest.MonkeyPatch) -> dict:
    """US total ODA in 2019 on DAC1, as its engine identity document, over a coverage service
    serving the fixture's snapshot."""
    with admitting(2):
        total, _ = option_fixture._total_base(monkeypatch)
    coverage = option_fixture._facts().coverage
    monkeypatch.setattr(
        edits, "get_coverage_service", lambda: SimpleNamespace(snapshot=lambda: coverage)
    )
    return total.model_dump(mode="json", exclude_none=True)


def _counting_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reads: list[str] = []
    real = stored_scope.read_stored_scope

    def counted(identity, *, coverage, identity_version):
        reads.append(identity.model_dump_json())
        return real(identity, coverage=coverage, identity_version=identity_version)

    monkeypatch.setattr(edits, "read_stored_scope", counted)
    return reads


def test_the_options_of_one_base_compile_from_one_read_of_its_stored_scope(
    monkeypatch: pytest.MonkeyPatch, dac1: dict
):
    """Inside `option_checks` every option of a base compiles from one stored scope, and each
    gives what it gives without the memo."""
    reads = _counting_reads(monkeypatch)
    options = ["provider:bilateral", "provider:multilateral", "measure_basis:net"]

    alone = [edits.options_edit(_BASE_ID, dac1, option) for option in options]
    assert len(reads) == len(options)
    with edits.option_checks():
        checked = [edits.options_edit(_BASE_ID, dac1, option) for option in options]

    assert len(reads) == len(options) + 1
    assert checked == alone
    assert {"base": _BASE_ID, "options": ["flow_scope:bilateral"]} in checked


def test_a_refusal_is_a_reason_and_a_fault_raises_and_is_logged(
    monkeypatch: pytest.MonkeyPatch, dac1: dict, caplog: pytest.LogCaptureFixture
):
    def refused(*_args, **_kwargs):
        raise ProblemError("requested_option_unavailable", detail="no", cause="option_not_covered")

    monkeypatch.setattr(edits, "options_definition", refused)
    assert edits.options_edit(_BASE_ID, dac1, "provider:bilateral") == "option_not_covered"

    def fault(*_args, **_kwargs):
        raise KeyError("family")

    monkeypatch.setattr(edits, "options_definition", fault)
    with caplog.at_level(logging.ERROR, logger=edits.__name__), pytest.raises(KeyError):
        edits.options_edit(_BASE_ID, dac1, "provider:bilateral")

    assert any(
        "provider:bilateral" in record.getMessage() and _BASE_ID in record.getMessage()
        for record in caplog.records
    )


def test_a_stored_scope_the_base_identity_cannot_take_makes_its_options_unavailable(
    monkeypatch: pytest.MonkeyPatch, dac1: dict
):
    """A `ScopeTableError` raised while reading the base's stored scope makes each option
    unavailable with `option_not_applicable`, the cause route 5 answers the same base with."""

    def unread(*_args, **_kwargs):
        raise ScopeTableError("the identity's source binds a set")

    monkeypatch.setattr(edits, "read_stored_scope", unread)

    assert edits.options_edit(_BASE_ID, dac1, "provider:bilateral") == "option_not_applicable"


_PUBLIC = {
    "identity_version": 2,
    "shape": {"measure": "oda"},
    "family": "dac1",
    "roles": {"provider": ["country/USA"]},
    "unit": {"currency": "USD"},
}


@pytest.mark.parametrize(
    ("base", "target", "refusal"),
    [
        pytest.param(
            edits.EditRefused("no_family"), _PUBLIC, edits.EditRefused("no_family"), id="held-base"
        ),
        pytest.param(
            _PUBLIC, _PUBLIC, edits.EditRefused("request_invalid", "no_change"), id="equal"
        ),
        pytest.param(
            _PUBLIC,
            {**_PUBLIC, "family": "crs"},
            edits.EditRefused("edit_changes_shape", "family"),
            id="another-family",
        ),
        pytest.param(
            _PUBLIC,
            {k: v for k, v in _PUBLIC.items() if k != "unit"},
            edits.EditRefused("request_invalid", "unit_not_clearable"),
            id="drops-the-unit",
        ),
    ],
)
def test_edit_to_names_why_route_5_refuses_an_edit(
    monkeypatch: pytest.MonkeyPatch, base, target, refusal
):
    monkeypatch.setattr(edits, "public_base", lambda document, rules: dict(target))

    assert edits.edit_to(_BASE_ID, base, {}) == refusal


def test_edit_to_gives_the_importer_s_reason_for_a_target_it_holds(monkeypatch: pytest.MonkeyPatch):
    def held(document, rules):
        raise ProblemError("no_family", detail="held")

    monkeypatch.setattr(edits, "public_base", held)

    assert edits.edit_to(_BASE_ID, _PUBLIC, {}) == edits.EditRefused("no_family")


@pytest.mark.parametrize(
    ("synthetic_axis", "expected"),
    [
        pytest.param(True, "edit", id="axis-the-rule-builds"),
        pytest.param(False, "axis_absent", id="production-rules"),
    ],
)
def test_a_scope_switch_on_a_stored_base_carries_the_edit_route_5_stores(
    monkeypatch: pytest.MonkeyPatch, synthetic_axis: bool, expected: str
):
    """The `resubmit_scope_switch` scenario: GDP for India, whose sector axis over
    `activitySource` comes from a synthetic rule (`_activity_source_rule`). The stored base
    builds that axis as the answer's scope does, so the switch to `sector:2` carries the edit
    route 5 compiles and prepares. Under the production rules GDP binds no sector code, and
    the stored base has no sector axis."""
    if synthetic_axis:
        monkeypatch.setattr(scope_rules, "AXIS_RULES", {"sector": resubmit._activity_source_rule})
    with admitting("spec1"):
        posted = DatasetResubmitInput(entries=[resubmit.gdp_entry(resubmit._INDIA, "GDP")])
        served = offline_resolve(ResolveRequest(input=posted)).parts[0].spec
    document = served.definition.identity.model_dump(mode="json", exclude_none=True)

    with edits.option_checks():
        switched = edits.options_edit(served.spec_id, document, resubmit._SOURCE_B)

    assert switched == (
        {"base": served.spec_id, "options": [resubmit._SOURCE_B]}
        if expected == "edit"
        else expected
    )


_GBR, _DEU = "country/GBR", "country/DEU"
_CAPPED = [f"country/X{i:04d}" for i in range(1024)]
"""A role at its member cap (`_MAX_VALUES_PER_ROLE`)."""


@pytest.mark.parametrize(
    ("providers", "opened", "ref", "expected"),
    [
        pytest.param(
            [_DEU],
            None,
            _GBR,
            {"add": {"base": _BASE_ID, "set": {"roles": {"provider": [_DEU, _GBR]}}}},
            id="unbound-adds",
        ),
        pytest.param([_DEU], None, _DEU, {}, id="sole-member-offers-neither"),
        pytest.param(
            [_DEU, _GBR],
            None,
            _DEU,
            {"remove": {"base": _BASE_ID, "set": {"roles": {"provider": [_GBR]}}}},
            id="bound-removes",
        ),
        pytest.param(
            None,
            ["provider"],
            _GBR,
            {
                "add": {
                    "base": _BASE_ID,
                    "set": {"roles": {"provider": [_GBR]}},
                    "clear": ["open_roles.provider"],
                }
            },
            id="open-role-adds-and-reopens",
        ),
        pytest.param(_CAPPED, None, _GBR, {}, id="capped-role-offers-no-add"),
    ],
)
def test_member_toggle_edits_offer_what_route_5_stores(
    monkeypatch: pytest.MonkeyPatch,
    providers: list[str] | None,
    opened: list[str] | None,
    ref: str,
    expected: dict,
):
    projection._use_fixture_rules(monkeypatch)
    base = {k: v for k, v in projection._FLOW_BASE.items() if k != "roles"}
    base["roles"] = {"recipient": ["country/KEN"]} | ({"provider": providers} if providers else {})
    if opened:
        base["open_roles"] = opened
    assert edits.member_toggle_edits(_BASE_ID, base, "provider", ref) == expected


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        pytest.param(
            "provider", {"base": _BASE_ID, "clear": ["roles.provider"]}, id="bound-clears"
        ),
        pytest.param("place", None, id="unstated-offers-none"),
    ],
)
def test_role_clearing_edit_leaves_a_stated_role_unstated(
    monkeypatch: pytest.MonkeyPatch, role: str, expected: dict | None
):
    projection._use_fixture_rules(monkeypatch)
    assert edits.role_clearing_edit(_BASE_ID, projection._FLOW_BASE, role) == expected


_RESIDUAL = "DACAfricaUnallocated"


@pytest.mark.parametrize(
    ("narrow_adds", "wide_adds", "start", "widened"),
    [
        pytest.param(
            [],
            [_RESIDUAL],
            ["country/GHA", "country/KEN"],
            ["country/GHA", "country/KEN", _RESIDUAL],
            id="residuals-added-and-dropped",
        ),
        pytest.param(
            ["country/EGY"],
            ["country/SDN", _RESIDUAL],
            ["country/EGY", "country/KEN"],
            ["country/KEN", "country/SDN", _RESIDUAL],
            id="members-swapped",
        ),
    ],
)
def test_a_region_option_and_its_sibling_switch_back_and_forth(
    monkeypatch: pytest.MonkeyPatch,
    narrow_adds: list[str],
    wide_adds: list[str],
    start: list[str],
    widened: list[str],
):
    """Each option's edit drops what its sibling adds, as the engine's switch does, so
    switching to the wider option and back gives the recipients the part started with,
    and the same holds from the wider side."""
    projection._use_fixture_rules(monkeypatch)
    narrow, wide = (
        {"kind": "entities", "role": "destination", "add": adds}
        for adds in (narrow_adds, wide_adds)
    )

    def switched(recipients: list[str], binding: dict) -> list[str]:
        base = projection._FLOW_BASE | {"roles": {"recipient": recipients}}
        edit = edits.option_edit(_BASE_ID, base, binding, [narrow, wide])
        assert edit is not None
        return edit["set"]["roles"]["recipient"]

    assert switched(start, wide) == sorted(widened)
    assert switched(sorted(widened), narrow) == start
    assert switched(switched(sorted(widened), narrow), wide) == sorted(widened)


def test_a_named_place_a_sibling_option_adds_leaves_with_that_option(
    monkeypatch: pytest.MonkeyPatch,
):
    """A recipient the part names that only the sibling option adds is dropped, and a role
    that would hold no recipient gets no edit."""
    projection._use_fixture_rules(monkeypatch)
    narrow = {"kind": "entities", "role": "destination", "add": []}
    wide = {"kind": "entities", "role": "destination", "add": ["country/SDN"]}
    base = projection._FLOW_BASE | {"roles": {"recipient": ["country/KEN", "country/SDN"]}}

    edit = edits.option_edit(_BASE_ID, base, narrow, [narrow, wide])

    assert edit == {"base": _BASE_ID, "set": {"roles": {"recipient": ["country/KEN"]}}}
    only_added = base | {"roles": {"recipient": ["country/SDN"]}}
    assert edits.option_edit(_BASE_ID, only_added, narrow, [narrow, wide]) is None


_NOWHERE = "country/NOWHERE"
"""An entity no code index party or membership group names, so the check reads its node."""


@pytest.mark.parametrize(
    ("nodes", "offered"),
    [
        pytest.param({_NOWHERE: {"type": "Country"}}, True, id="node-offered"),
        pytest.param({}, False, id="no-node-refused"),
    ],
)
def test_an_edit_inside_the_checks_is_checked_as_route_5_checks_it(
    monkeypatch: pytest.MonkeyPatch, nodes: dict, offered: bool
):
    """Inside `edit_checks.checking`, an edit whose member the graph has no node for is not
    offered, since route 5 refuses it `invalid_role_ref`."""
    projection._use_fixture_rules(monkeypatch)
    base = {k: v for k, v in projection._FLOW_BASE.items() if k != "roles"}
    base["roles"] = {"recipient": ["country/KEN"], "provider": [_DEU]}
    checks = edit_checks.edit_checks(code_index=get_index(), graph=FakeGraph(nodes=nodes, obs={}))
    with edit_checks.checking(checks, subject="a test"):
        toggles = edits.member_toggle_edits(_BASE_ID, base, "provider", _NOWHERE)
    assert ("add" in toggles) is offered


def test_an_edit_offered_outside_any_checking_scope_raises(monkeypatch: pytest.MonkeyPatch):
    """An edit producer called with no `checking` or `unchecked` scope open raises: no path
    offers an edit route 5 has not checked."""
    projection._use_fixture_rules(monkeypatch)
    with pytest.raises(edit_checks.ChecksNotOpen):
        # A fresh context, outside the module's `unchecked_edits` scope.
        contextvars.Context().run(
            edits.role_clearing_edit, _BASE_ID, projection._FLOW_BASE, "provider"
        )


def test_a_failed_type_read_fails_the_rest_of_its_scope_without_asking_the_graph(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Route 4 offers no edit while the graph is down, and asks it, and logs the failure, once
    per `checking` scope, not once per edit; the scope records the failure, and the next scope
    asks again."""
    projection._use_fixture_rules(monkeypatch)
    base = {k: v for k, v in projection._FLOW_BASE.items() if k != "roles"}
    base["roles"] = {"recipient": ["country/KEN"], "provider": [_DEU]}
    calls: list[list[str]] = []
    unsafe = "https://graph.internal/v2/node"

    class _DownGraph:
        def node_arcs_many(self, dcids, *, properties):
            calls.append(list(dcids))
            raise GraphReadError(unsafe, upstream_status=503)

    checks = edit_checks.edit_checks(code_index=get_index(), graph=_DownGraph())
    for count in (1, 2):
        with (
            caplog.at_level(logging.WARNING, logger=edit_checks.__name__),
            edit_checks.checking(checks, subject="a test") as scope,
        ):
            offered = [
                edits.member_toggle_edits(_BASE_ID, base, "provider", ref)
                for ref in (_NOWHERE, "country/ELSEWHERE", "country/NOWHERE2")
            ]
        assert all("add" not in toggles for toggles in offered)
        assert len(calls) == count
        assert isinstance(scope.failure, GraphReadError)
        warned = [r for r in caplog.records if r.name == edit_checks.__name__]
        assert len(warned) == count
        # The error's text can name the graph's address, so the line gives its class and status.
        assert unsafe not in warned[-1].getMessage()
        assert warned[-1].args[1:] == ("GraphReadError", 503)


class _TimedGraph:
    """A graph that holds every node and records each `typeOf` read's nodes and deadline. It
    answers after `takes_s` seconds, or, when `slow`, not before the deadline it reads under.
    It omits the nodes `omits`, failing each read that names one as the graph client does."""

    def __init__(self, *, slow: bool, takes_s: float = 0, omits: tuple[str, ...] = ()) -> None:
        self.slow = slow
        self.omits = omits
        self.takes_s = takes_s
        self.reads: list[list[str]] = []
        self.deadlines: list[float | None] = []

    def node_arcs_many(self, dcids, *, properties):
        self.reads.append(list(dcids))
        self.deadlines.append(bounded_deadline(None))
        if self.slow:
            deadline = self.deadlines[-1]
            assert deadline is not None, "the read has no deadline to end at"
            time.sleep(max(0.0, deadline - time.monotonic()))
            raise GraphDeadlineExceededError("out of time")
        time.sleep(self.takes_s)
        if omitted := [dcid for dcid in dcids if dcid in self.omits]:
            raise GraphReadError("omitted") from GraphOmittedDcidsError("again", dcids=omitted)
        return {dcid: {"typeOf": ("Provenance",)} for dcid in dcids}


def _source(key: str) -> dict:
    """An offered source of `projection._FLOW_BASE`, read from the provenance `key`."""
    identity = projection._FLOW_BASE | {"facets": {"provenance": key}}
    return {"label": key, "key": key, "status": "offered", "identity": identity}


_SOURCES = [_source(f"dc/base/Source{n}") for n in range(4)]


def _source_rows_by_part(
    monkeypatch: pytest.MonkeyPatch,
    graph: _TimedGraph,
    *,
    parts: list[list[dict]],
    request_s: float = 30,
) -> list[list[dict]]:
    """The source alternatives of an answer whose parts offer the sources `parts`, projected as
    route 4 projects it (`project_checked`), over `graph`, `request_s` before the request's
    deadline."""
    projection._use_fixture_rules(monkeypatch)
    monkeypatch.setattr(
        edits, "public_base", lambda document, *, rules, dataset_id=None: dict(document)
    )
    spec = {"spec_id": _BASE_ID, "definition": {"identity": projection._FLOW_BASE}}
    wire = {"parts": [{"status": "definite", "spec": spec, "sources": s} for s in parts]}

    def project_named(*_: object, **__: object) -> list[list[dict]]:
        answer: dict = {}
        answer_projection._resolution(answer, wire, {})
        return [
            [row for row in part["alternatives"] if row.get("axis") == "source"]
            for part in answer["parts"]
        ]

    monkeypatch.setattr(base_route, "project_named", project_named)
    checks = edit_checks.edit_checks(code_index=get_index(), graph=graph)
    with request_deadline(time.monotonic() + request_s):
        return asyncio.run(
            base_route.project_checked(None, context=None, named=None, checks=checks)
        )


def _source_rows(
    monkeypatch: pytest.MonkeyPatch, graph: _TimedGraph, *, request_s: float
) -> list[dict]:
    """The source alternatives of a part offering `_SOURCES` (`_source_rows_by_part`)."""
    (rows,) = _source_rows_by_part(monkeypatch, graph, parts=[_SOURCES], request_s=request_s)
    return rows


@pytest.mark.parametrize(
    "takes_s", [pytest.param(0, id="quick"), pytest.param(0.1, id="answers-as-its-time-ends")]
)
def test_the_source_switches_of_a_part_are_checked_by_one_graph_read(
    monkeypatch: pytest.MonkeyPatch, takes_s: float
):
    """Every source a part can switch to names its own provenance node, and one `typeOf` read
    names them all; the rows are the switches, in the order the part lists its sources. The
    checks need no second read, so they stand once the time for reads is over."""
    if takes_s:
        monkeypatch.setattr(base_route, "_CHECKS_S", takes_s / 2)
    graph = _TimedGraph(slow=False, takes_s=takes_s)
    rows = _source_rows(monkeypatch, graph, request_s=30)
    keys = [source["key"] for source in _SOURCES]
    assert [sorted(read) for read in graph.reads] == [keys]
    assert [row["node"] for row in rows] == keys
    assert [row["edit"]["set"]["facets"]["provenance"] for row in rows] == keys


@pytest.mark.parametrize(
    ("budget_s", "request_s"),
    [
        pytest.param(0.2, 30, id="its-own-budget-ends-it"),
        pytest.param(30, base_route._REST_OF_ANSWER_S + 0.2, id="the-request-is-near-its-end"),
        pytest.param(30, base_route._REST_OF_ANSWER_S / 2, id="no-time-left"),
    ],
)
def test_a_slow_edit_check_leaves_the_answer_its_rows_and_time(
    monkeypatch: pytest.MonkeyPatch, budget_s: float, request_s: float
):
    """An edit check the graph is slow to answer ends before the request does, is sent no
    second time, and leaves every source row in place, each saying its switch could not be
    checked."""
    monkeypatch.setattr(base_route, "_CHECKS_S", budget_s)
    graph = _TimedGraph(slow=True)
    ends = time.monotonic() + request_s
    rows = _source_rows(monkeypatch, graph, request_s=request_s)
    (deadline,) = graph.deadlines
    assert deadline <= ends - base_route._REST_OF_ANSWER_S + 0.1
    assert [(row["available"], row["reason"]) for row in rows] == [
        (False, "service_unavailable")
    ] * len(_SOURCES)


def test_the_source_switches_of_every_part_are_checked_by_one_graph_read(
    monkeypatch: pytest.MonkeyPatch,
):
    """An answer of five parts asks the graph once, before its first part, so the switches of
    its last part stand though the time for reads ends with that one read."""
    monkeypatch.setattr(base_route, "_CHECKS_S", 0.05)
    parts = [[_source(f"dc/base/Part{p}Source{n}") for n in range(3)] for p in range(5)]
    graph = _TimedGraph(slow=False, takes_s=0.1)
    rows = _source_rows_by_part(monkeypatch, graph, parts=parts)
    assert len(graph.reads) == 1
    assert [[row["edit"]["set"]["facets"]["provenance"] for row in part] for part in rows] == [
        [source["key"] for source in part] for part in parts
    ]


def test_switches_to_declared_sources_ask_the_graph_nothing(monkeypatch: pytest.MonkeyPatch):
    """A provenance the code index declares needs no node, so an answer whose sources are all
    declared offers every switch with no graph read."""
    current = projection._FLOW_BASE["facets"]["provenance"]
    declared = [key for key in sorted(get_index().datasets) if key != current][:3]
    graph = _TimedGraph(slow=False)
    (rows,) = _source_rows_by_part(monkeypatch, graph, parts=[[_source(key) for key in declared]])
    assert len(declared) == 3
    assert [row["edit"]["set"]["facets"]["provenance"] for row in rows] == declared
    assert graph.reads == []


@pytest.mark.parametrize(
    ("omits", "offered"),
    [
        pytest.param((1,), [True, False, True, True], id="one-node"),
        pytest.param((0, 1, 2, 3), [False] * 4, id="every-node"),
    ],
)
def test_a_node_the_graph_omits_costs_the_other_sources_nothing(
    monkeypatch: pytest.MonkeyPatch, omits: tuple[int, ...], offered: list[bool]
):
    """A read that fails for the nodes the graph omits is made once more without them, so only
    the switches to them are missing, and no switch asks the graph alone."""
    keys = [source["key"] for source in _SOURCES]
    graph = _TimedGraph(slow=False, omits=tuple(keys[n] for n in omits))
    rows = _source_rows(monkeypatch, graph, request_s=30)
    assert [row["available"] for row in rows] == offered
    assert {row["reason"] for row in rows if not row["available"]} == {"service_unavailable"}
    readable = [key for key in keys if key not in graph.omits]
    assert [sorted(read) for read in graph.reads] == [keys, *([readable] if readable else [])]


_SWITCH_REFUSED = "On a unit or source switch that POST /v2/datasets refuses, the code it answers: "

_REFUSING = {
    "src/dfo_apis/v2/edits.py": "ProblemError",
    "src/dfo_apis/v2/edit_checks.py": "ProblemError",
    "src/dfo_apis/v2/answer/edits.py": "EditRefused",
    "src/dfo_apis/v2/answer/projection.py": "EditRefused",
    "src/dfo_apis/datasets/identities/import_v1.py": "Held",
}
"""The modules on the path from a unit or source switch to its `reason`, and the call whose
first argument is the code they refuse with: route 5's edit and its checks
(`edit_checks.checked_edit`), route 4's refusals of an edit (`answer.edits`, the projection's
`_edit_base`), and the importer's held reasons (`v2.edits.public_base` raises each as its
code)."""


def _literal_codes(path: str, call: str) -> set[str]:
    tree = ast.parse((_REPO / path).read_text())
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == call)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == call)
        )
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }


def test_every_code_a_unit_or_source_switch_can_refuse_with_is_in_the_contracts_list():
    """`projection._checked` sends a refused edit's code as a unit or source option's
    `reason`, so the contract's list of those reasons holds every code the code on that path
    refuses with, besides `dataset_unknown`, which the projection sends for a part with no
    dataset."""
    emitted = {"dataset_unknown"}
    for path, call in _REFUSING.items():
        emitted |= _literal_codes(path, call)
    reason = contract.document()["components"]["schemas"]["AlternativeScope"]["properties"][
        "reason"
    ]
    listed = reason["description"].split(_SWITCH_REFUSED, 1)[1].split(".", 1)[0]
    assert emitted == set(re.findall(r"[a-z]+(?:_[a-z]+)+", listed))
