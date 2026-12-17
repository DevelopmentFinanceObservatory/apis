"""Golden items of the Jev binder: stored Jev answers and the output they give.

Each file under tests/fixtures/jev/golden is one dev item of the evaluation set: the
arguments of its bind call and its quantity read, the answers Jev gave to the questions of
both requests, and the expected output (`expected`). Values the JSON cannot hold carry a
tag (`decode`): ``$tuple``, ``$frozenset``, ``$dataclass``, ``$namedtuple``, ``$pydantic``
and ``$dict``, each naming its class by module and qualified name.

An item's answers are both rounds' of its bind (`jev_assemble.span_round`) when its first
round calls for a second. An item whose shapes the readers leave words unread on stores
them as ``nominated_words`` (`BindRequest.nominated_words`) with Jev's ``unread|`` answers;
an item without them nominates none.

`replay` runs an item through the Jev request builders and `jev_assemble`, then through the
steps the engine applies after a binder returns (`bind.split_stray_bindings`, the menu-rank
election among the house policies' survivors `query_records._elected_index`, and the
settlement of the elected shape's bindings `vetted_reply._settle_reply`), and reads
the result in the form `expected` holds (`canonical`). The items store no query qualifier
matches, so the settlement forces no query code.

The expected output is engine output over the stored answers, so an engine change that
moves it is re-recorded from `replay`: run the golden tests without xdist with
``SEARCH_UPDATE_JEV_GOLDEN=1`` (`updating`), and each item's `expected` is rewritten
(`store_expected`). The stored answers and arguments are never rewritten.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
    split_stray_bindings,
)
from dfo_apis.search.binding.binders.base import BindRequest, BindResult
from dfo_apis.search.binding.binders.jev.assemble import (
    Confidence,
    JevAnswers,
    assemble_quantity,
    bind_result,
    span_round,
)
from dfo_apis.search.binding.binders.jev.menu import jev_menu
from dfo_apis.search.binding.binders.jev.request import bind_request, quantity_request
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.election.phase_election import _install_reply
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _HousePolicyStep,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _names_base,
)
from dfo_apis.search.resolve.election.rank_bind.query_records import (
    _elected_index,
)
from dfo_apis.search.resolve.election.vetted_reply import _settle_reply
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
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
    """The object a tagged JSON value encodes, built from the current engine classes."""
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
    """The item files of `directory`, in name order."""
    return sorted(directory.glob("*.json"))


def answers_of(stored: dict[str, Any]) -> JevAnswers:
    """Stored answers as the Jev client returns them: each noul's probability and each
    choice's probability per option."""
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
    """One golden item: the bind request, the quantity read's phrase and denominators, the
    stored answers, and the stored expected output."""

    item: str
    request: BindRequest
    policies: _HousePolicyStep
    quantity_variable: str
    denominators: list[Any]
    stored: dict[str, Any]
    expected: dict[str, Any]

    @property
    def answers(self) -> JevAnswers:
        return answers_of(self.stored)


def load_item(path: Path) -> GoldenItem:
    """The item `path` holds, its request asked with a query, as the stored answers were."""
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
    quantity = {k: decode(v) for k, v in record["quantity_args"].items()}
    return GoldenItem(
        item=record["item"],
        request=request,
        policies=step,
        quantity_variable=quantity["variable"],
        denominators=list(quantity["denominators"]),
        stored=record["answers"],
        expected=record["expected"],
    )


def ground(output: QuantityOutput, variable: str, shapes: Sequence[ShapeDraft]) -> QuantityOutput:
    """`output` as the engine keeps it (`_read_quantity_answer`): the index, and a rate or
    share on the quote, drop when the quote names no base in `variable` (`_names_base`)."""
    state = SimpleNamespace(variable=variable, entity_texts=(), entity_roles={})
    # The stub holds the three fields `_names_base` reads.
    if _names_base(state, output.base_words, shapes):  # ty: ignore[invalid-argument-type]
        return output
    stated_form = output.stated_form
    if output.base_words and stated_form in ("rate", "share"):
        stated_form = None
    return output.model_copy(update={"denominator_index": None, "stated_form": stated_form})


def asked_ids(item: GoldenItem) -> tuple[list[str], list[str], list[str]]:
    """The question ids of the bind request, of the span round its stored answers call for,
    and of the quantity request."""
    menu = jev_menu(item.request)
    _state, bind = bind_request(menu)
    _qstate, quantity = quantity_request(
        item.quantity_variable,
        item.denominators,
        bind_variable=item.request.variable,
        query=item.request.query_text,
    )
    stated_form = ground(
        assemble_quantity(item.answers, item.denominators),
        item.quantity_variable,
        item.request.shapes,
    ).stated_form
    spans = span_round(menu, item.answers, stated_form=stated_form)
    return list(bind), list(spans.questions), list(quantity)


def stored_ids(item: GoldenItem) -> list[str]:
    """The stored answer ids the requests ask: every one but ``topic`` and ``within|i``."""
    return sorted(k for k in item.stored if not k.startswith(_UNASKED_PREFIXES))


def canonical(
    output: _UniversalBindOutput,
    strays: Sequence[SlotBindingDraft],
    elected: int | None,
    requested_all: frozenset[str],
) -> dict[str, Any]:
    """The fields downstream reads, each in a form two outputs compare by equality, as the
    golden files hold them."""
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
    """The part state the election reads once `request`'s binder returned `result`; the
    services it never reads are unset."""
    state = ResolveState(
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
        emit=None,
        include_option_coverage=False,
        stream_slot_options=False,
        include_observations=False,
        stream_observations=False,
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
    """`canonical` of a binder's result after the steps the engine applies once the binder
    returns: the stray split, the menu-rank election among the house policies' survivors
    (`_elected_index`), and the settlement of the elected shape's bindings
    (`_settle_reply`)."""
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
    """The item's output from its stored answers, or from `answers` when given, in the form
    `expected` holds: the bind output, the quantity read and the election rules."""
    answers = answers or item.answers
    shapes = item.request.shapes
    quantity = ground(assemble_quantity(answers, item.denominators), item.quantity_variable, shapes)
    result, conf = bind_result(jev_menu(item.request), answers, stated_form=quantity.stated_form)
    out = {
        "bind": after_bind(result, item.request),
        "quantity": quantity.model_dump(mode="json"),
        "rules": conf.rules,
    }
    return out, conf


def updating() -> bool:
    """Whether this run re-records each item's `expected` (``SEARCH_UPDATE_JEV_GOLDEN=1``).
    Recording under xdist is refused, since workers would write the files concurrently."""
    if os.environ.get(_UPDATE_ENV) != "1":
        return False
    if os.environ.get("PYTEST_XDIST_WORKER"):
        raise RuntimeError(f"{_UPDATE_ENV}=1 records golden items only without xdist")
    return True


def store_expected(path: Path, expected: dict[str, Any]) -> None:
    """Rewrite the item file `path` with `expected` as its expected output, every other
    field as stored, in the files' compact form. A file holding non-ASCII text keeps it
    unescaped, as it was stored, and an item whose output has not moved is left as it is."""
    text = path.read_text()
    record = json.loads(text)
    if record["expected"] == expected:
        return
    record["expected"] = expected
    path.write_text(json.dumps(record, separators=(",", ":"), ensure_ascii=text.isascii()) + "\n")
