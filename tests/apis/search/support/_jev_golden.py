"""Golden items of the Jev binder, under tests/fixtures/jev/golden: bind arguments, stored Jev
answers and `expected` engine output. JSON tags name each class by module and qualified name.

An engine change that moves the output is re-recorded without xdist with
`SEARCH_UPDATE_JEV_GOLDEN=1`. Stored answers and arguments are never rewritten.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
    split_stray_bindings,
)
from dfo_apis.search.binding.binders.base import BindRequest, BindResult
from dfo_apis.search.binding.binders.jev.assemble import (
    Confidence,
    JevAnswers,
    bind_result,
    frame_stated_form,
    span_round,
)
from dfo_apis.search.binding.binders.jev.menu import jev_menu
from dfo_apis.search.binding.binders.jev.request import bind_request
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from search.engine.region.phase_election import _install_reply, _settle_reply
from search.engine.region.phase_rank_bind import _elected_index, _HousePolicyStep
from search.engine.region.state import ResolveState
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot

GOLDEN = Path(__file__).parents[3] / "fixtures" / "jev" / "golden"
_BIND_FIELDS = (
    "variable",
    "shapes",
    "admitted_qualifiers",
    "admitted_ties",
    "withheld_measure_axes",
    "dropped_qualifier_phrases",
    "candidate_menus",
    "frame",
    "refused",
    "availability",
)
_UPDATE_ENV = "SEARCH_UPDATE_JEV_GOLDEN"
# Stored answers to questions the bind request does not ask.
_UNASKED_PREFIXES = ("topic", "within|")


def _resolve(name: str) -> Any:
    module, _, qualname = name.rpartition(".")
    while module:
        try:
            obj: Any = importlib.import_module(module)
        except ModuleNotFoundError:
            module, _, head = module.rpartition(".")
            qualname = f"{head}.{qualname}"
            continue
        for part in qualname.split("."):
            obj = getattr(obj, part)
        return obj
    raise ModuleNotFoundError(name)


def decode(data: Any) -> Any:
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    if "$pydantic" in data:
        return _resolve(data["$pydantic"]).model_validate(data["data"])
    if "$dataclass" in data:
        return _resolve(data["$dataclass"])(**{k: decode(v) for k, v in data["fields"].items()})
    if "$namedtuple" in data:
        return _resolve(data["$namedtuple"])(*(decode(v) for v in data["items"]))
    if "$tuple" in data:
        return tuple(decode(v) for v in data["$tuple"])
    if "$frozenset" in data:
        return frozenset(decode(v) for v in data["$frozenset"])
    if "$dict" in data:
        return {decode(k): decode(v) for k, v in data["$dict"]}
    return {k: decode(v) for k, v in data.items()}


def golden_paths(directory: Path = GOLDEN) -> list[Path]:
    return sorted(directory.glob("*.json"))


def answers_of(stored: dict[str, Any]) -> JevAnswers:
    return JevAnswers(
        nouls={k: float(v["noul"]) for k, v in stored.items() if v["type"] == "noul"},
        choices={
            k: {o: float(p) for o, p in v["probabilities"].items()}
            for k, v in stored.items()
            if v["type"] == "choice"
        },
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class GoldenItem:
    item: str
    request: BindRequest
    policies: _HousePolicyStep
    stored: dict[str, Any]
    expected: dict[str, Any]

    @property
    def answers(self) -> JevAnswers:
        return answers_of(self.stored)


def load_item(path: Path) -> GoldenItem:
    record = json.loads(path.read_text())
    args = {name: decode(record["args"][name]) for name in _BIND_FIELDS}
    args["nominated_words"] = decode(record["args"].get("nominated_words", []))
    step = _HousePolicyStep(
        shapes=args["shapes"],
        frame=args["frame"],
        admitted_qualifiers=args["admitted_qualifiers"],
        availability=args["availability"],
        code_index=get_index(),
    )
    request = BindRequest(
        **args,
        query_text="",
        apply_policies=step,
        policy_chooses_on=step.chooses_on,
    )
    return GoldenItem(
        item=record["item"],
        request=request,
        policies=step,
        stored=record["answers"],
        expected=record["expected"],
    )


def asked_ids(item: GoldenItem) -> tuple[list[str], list[str]]:
    menu = jev_menu(item.request)
    _state, bind = bind_request(menu)
    spans = span_round(menu, item.answers, stated_form=frame_stated_form(item.request.frame))
    return list(bind), list(spans.questions)


def stored_ids(item: GoldenItem) -> list[str]:
    return sorted(k for k in item.stored if not k.startswith(_UNASKED_PREFIXES))


def canonical(
    output: _UniversalBindOutput,
    strays: Sequence[SlotBindingDraft],
    elected: int | None,
    requested_all: frozenset[str],
) -> dict[str, Any]:
    return {
        "shape": elected if elected is not None else "ask",
        "bindings": sorted(
            [d.axis, d.property_dcid or "", d.kind, sorted(d.value_dcids), d.evidence]
            for d in output.bindings
            if d.axis != "source"
        ),
        "also_plausible": sorted(
            set(output.also_plausible or ()) - {output.chosen_shape_index, elected}
        ),
        "ask": bool(output.ask),
        "nearest_refused": output.nearest_refused_index if output.ask else None,
        "strays": sorted([d.property_dcid or "", sorted(d.value_dcids)] for d in strays),
        "requested_all": sorted(requested_all),
    }


def _state(result: BindResult, request: BindRequest) -> ResolveState:
    state = ResolveState(
        identity_version="spec1",
        variable=request.variable,
        entities=[],
        date_request=None,
        detect_query=request.variable,
        role_query=request.variable,
        dropped_qualifier_phrases=list(request.dropped_qualifier_phrases),
        operations=request.frame.operations.value,
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        include_option_coverage=False,
        include_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        rcl=Recall(candidates=[], resolutions={}),
        coverage=empty_coverage_snapshot(),
    )
    state.frame = request.frame
    state.capped_shapes = list(request.shapes)
    state.menu_availability = list(request.availability)
    state.bind_decision = result
    return state


def after_bind(result: BindResult, request: BindRequest) -> dict[str, Any]:
    shapes = request.shapes
    output, strays = split_stray_bindings(result.output.model_copy(deep=True), shapes)
    if output.ask or not 0 <= output.chosen_shape_index < len(shapes):
        return canonical(output, strays, None, frozenset())
    state = _state(result, request)
    state.bind_result = output
    elected = _elected_index(state)
    _install_reply(state, _settle_reply(state, shapes[elected], output.bindings))
    return canonical(state.bind_result, strays, elected, state.applied_dropped_qualifier_phrases)


def replay(
    item: GoldenItem, *, answers: JevAnswers | None = None
) -> tuple[dict[str, Any], Confidence]:
    answers = answers or item.answers
    result, conf = bind_result(
        jev_menu(item.request), answers, stated_form=frame_stated_form(item.request.frame)
    )
    out = {"bind": after_bind(result, item.request), "rules": conf.rules}
    return out, conf


def updating() -> bool:
    """Recording under xdist is refused, since workers would write the files concurrently."""
    if os.environ.get(_UPDATE_ENV) != "1":
        return False
    if os.environ.get("PYTEST_XDIST_WORKER"):
        raise RuntimeError(f"{_UPDATE_ENV}=1 records golden items only without xdist")
    return True


def store_expected(path: Path, expected: dict[str, Any]) -> None:
    """Keeps the files' compact, unescaped form, and leaves an unmoved item as it is."""
    text = path.read_text()
    record = json.loads(text)
    if record["expected"] == expected:
        return
    record["expected"] = expected
    path.write_text(json.dumps(record, separators=(",", ":"), ensure_ascii=text.isascii()) + "\n")
