"""Project one engine answer onto the v2 answer (the contract's `Answer` schema).

`project` reads one `ResolveResponse`, buffered with its observations, or an `Expanded`
answer that also lists the readings of its ambiguous names (`expand.expand_candidates`), and
returns the v2 answer as its wire form. The `ProjectionContext` gives what the engine answer
does not state: the release id, the UTC day relative dates were read against, and the Studio
route thresholds.

A member with no value is omitted, as the contract rules. Every relation of alternatives is
capped as the contract caps it, and `alternatives_truncated` is true on a part where a cap
cut the list. Dataset ids come from `named_dataset`, a source row's from the id its identity
mints (`_source_dataset`), and edits from `edits`.

`project_named` returns the answer with the request's `naming.Named` map (`Projected`), into
which the projection puts every id it mints with the identity document it minted the id from.
Route 4 writes the row of every id an event names from that map before it sends the event.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from typing import Any
from urllib.parse import quote

from dfo_spec_kit.identity import IdentityError

from dfo_apis import contract
from dfo_apis.datasets.serving.builds.group_members import MEMBERS_LEFT_OUT, left_out_text
from dfo_apis.datasets.serving.builds.years_not_final import (
    run_entry,
    stated_missing,
    stated_run,
)
from dfo_apis.search.models.parts.warning_codes import (
    EXCHANGE_RATE_CURRENCY_UNSETTLED,
    EXCHANGE_RATE_DIRECTION,
    OBSERVATIONS_WITHDRAWN,
    ROLE_SCOPE_DEFAULTED,
    UN_SYSTEM_UNAVAILABLE,
    WITHDRAWAL_CHECK_FAILED,
)
from dfo_apis.search.models.request import ParsedEntity, ParsedInput, SourceMention
from dfo_apis.search.models.response import (
    RESOLVE_RESPONSE_ADAPTER,
    ResolveResponse,
)
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import SentenceToken
from dfo_apis.search.models.terms.vocab import SCOPE_AXES, WITHHELD_REASONS
from dfo_apis.search.render.parts.departures import with_edit_way_back
from dfo_apis.search.render.parts.envelope import part_sentence_plan
from dfo_apis.search.render.phrases.labels import humanize_ref, join_labels
from dfo_apis.search.render.phrases.what import breakdown_phrase
from dfo_apis.search.retrieval.units.conversion import nearest_base_years, settled_base_year
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import ENGINE_ROLES, ROLES
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.provider_scope import provider_scope_words
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer import edits, request_map, served_warnings
from dfo_apis.v2.answer.candidates import (
    Expanded,
    Mark,
    PartReadings,
    Reading,
    distinct_sentences,
)
from dfo_apis.v2.answer.named import dataset_ref, named_dataset
from dfo_apis.v2.codes import DEFINITION_POST
from dfo_apis.v2.naming import Named
from dfo_apis.v2.scope_names import public_axis, public_option, public_params
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.platform.vocabulary.whole_sets import whole_set

MAX_CANDIDATES = 6
"""Candidates of a part in an answer of several parts."""
MAX_CANDIDATES_ALONE = 10
"""Candidates of the part of a one-part answer."""
NAME_AMBIGUOUS = "name_ambiguous"
"""The `reason` of a candidate that is one reading of an ambiguous name."""
ALTERNATIVE_CAPS = {"measure": 3, "related": 5, "nearest": 3, "alternate": 1, "scope": 6}
"""The most alternatives of each relation a part or a refusal lists. `scope` counts per axis, on
the unit and source axes. A scope rule's axis (`SCOPE_AXES`) lists every option, so a caller
that decides or aligns on an axis reads all of them."""
UNIT_PER_SERIES_NAMED = 20
"""The most variables a `unit_per_series` warning names. Its `total` counts them all where
there are more."""
_SETTLED_BY = {"explicit": "asked", "carried": "carried", "default": "assumed"}
"""Each scope choice provenance as the `settled_by` of the axis's active option."""
OPEN_AXIS_VALUES = 10
_NAMED_BY_WORDS = frozenset({"text_recognized", "declared_grouping"})
"""The provenances (`BindingProvenance`) of a slot value the question's words name."""

_AXIS_KIND = {
    "where": "place",
    "what": "measure",
    "when": "period",
    "how": "slot",
    "source": "source",
    "unit": "unit",
    "method": "method",
}
_ROLE_KIND = {"origin": "provider", "destination": "recipient"}
_GROUP_WARNINGS = (MEMBERS_LEFT_OUT, "group_total_differs")
_FACET_AXES = {"source": "provenance", "unit": "unit", "method": "measurementMethod"}
"""Each facet token's kind and the engine's facet axis that holds its node."""


@dataclass(frozen=True, slots=True)
class ProjectionContext:
    """What the v2 answer states that the engine answer does not.

    `release` is the release id (64 hex), `as_of` the UTC day a relative date was read
    against, and `question` the question of the request (the engine's echo when `None`).
    `described` is true for the answer that describes a stored dataset, whose scope
    options are the ones the dataset has (`settled_by: held`).
    """

    release: str
    as_of: date
    question: str | None = None
    described: bool = False


def projection_context(
    *, release: str, as_of: date, question: str | None = None, described: bool = False
) -> ProjectionContext:
    """The context of an answer read on `release` at `as_of`."""
    return ProjectionContext(release=release, as_of=as_of, question=question, described=described)


def project(response: ResolveResponse | Expanded, *, context: ProjectionContext) -> dict[str, Any]:
    """The v2 answer for `response`, as the wire form of the contract's `Answer`. A part of
    an `Expanded` answer with a definite reading of its ambiguous names is `candidates`, one
    candidate per reading."""
    readings: Mapping[int, PartReadings] = {}
    if isinstance(response, Expanded):
        response, readings = response.response, response.readings
    token = _DESCRIBED.set(context.described)
    try:
        return _project(response, readings, context)
    finally:
        _DESCRIBED.reset(token)


def _project(
    response: ResolveResponse, readings: Mapping[int, PartReadings], context: ProjectionContext
) -> dict[str, Any]:
    wire = RESOLVE_RESPONSE_ADAPTER.dump_python(
        response, mode="json", exclude_none=True, context=ROW_IDENTITY_CONTEXT
    )
    echo = wire.get("query_echo") or {}
    parts_v1 = wire.get("parts") or []
    question = (
        context.question
        or echo.get("raw_query")
        or " ".join(p.get("variable_text") or "" for p in parts_v1).strip()
    )
    answer: dict[str, Any] = {"release": context.release, "question": question}
    answer["as_of"] = context.as_of.isoformat()
    _put(answer, "route", project_route(wire.get("route")))
    _put(answer, "warnings", _warnings((wire.get("diagnostics") or {}).get("warnings"), None))
    match wire.get("kind"):
        case "declined":
            answer.update(status="declined", parts=[], refusal=_declined(wire))
        case "catalogue":
            answer.update(status="declined", parts=[], refusal=_catalogue(wire))
        case _:
            _resolution(answer, wire, readings)
    return answer


_NAMED: ContextVar[Named | None] = ContextVar("v2_named", default=None)
_DESCRIBED: ContextVar[bool] = ContextVar("v2_described", default=False)


@dataclass(frozen=True, slots=True)
class Projected:
    """A projected answer and the request's map of the definitions it can name, every id
    the projection minted among them."""

    answer: dict[str, Any]
    named: Named


def project_named(
    response: ResolveResponse | Expanded,
    *,
    context: ProjectionContext,
    named: Named | None = None,
) -> Projected:
    """`project`, putting every id it mints into `named`, a new map when omitted."""
    named = Named() if named is None else named
    token = _NAMED.set(named)
    try:
        answer = project(response, context=context)
    finally:
        _NAMED.reset(token)
    return Projected(answer=answer, named=named)


def _named(spec: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """`named_dataset`, putting the id and its document into the projection's map, which
    route 4 stores as the id's definition row.

    Raises:
        NamedIdentityMismatch: a version 2 document hashes to another id. It raises before
            the put, so the map keeps no row for the id.
    """
    dataset_id, document = named_dataset(spec)
    if document.get("identity_version") == 2:
        edits.public_of(document, dataset_id=dataset_id)
    if (named := _NAMED.get()) is not None:
        named.put(dataset_id, document)
    return dataset_id, document


def _named_definition(definition: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """`_named` for a dumped `SpecDefinition`, `{spec_id, identity}`, such as an alternative
    measure's or a related measure's."""
    return _named({"spec_id": definition["spec_id"], "definition": definition})


# ---------------------------------------------------------------- answer level


def project_route(route: Mapping[str, Any] | None) -> dict | None:
    """The Studio offer in the engine's mode, with the probability when the route states one."""
    if route is None:
        return None
    projected = {"mode": route["mode"]}
    _put(projected, "probability", route.get("probability"))
    return projected


DECLINED_DETAIL = {
    "out_of_scope": (
        "The question asks for no published statistic about a place, a population or a "
        "financial flow."
    ),
    "requires_analysis": "The question asks for an argument and names no data to show.",
}
"""The `detail` of a declined answer by its code, where the engine states no sentence."""


def _action(code: str | None) -> str | None:
    """The recovery action the contract's code registry prescribes for the refusal `code`."""
    return contract.code_rules()[code].action if code is not None else None


def _declined(wire: Mapping[str, Any]) -> dict[str, Any]:
    reason = wire.get("reason")
    detail = wire.get("rendered_sentence") or DECLINED_DETAIL.get(reason or "")
    if reason == "requires_analysis":
        nxt = [dict(DEFINITION_POST)]
        return _compact({"code": reason, "action": _action(reason), "detail": detail}) | {
            "next": nxt
        }
    return _compact({"code": reason, "action": _action(reason), "detail": detail})


def _catalogue(wire: Mapping[str, Any]) -> dict[str, Any]:
    """A catalogue question, with the read that answers it: the variables of the place it
    named, else the sources the graph holds."""
    place = ((wire.get("scope") or {}).get("place") or {}).get("ref")
    if place:
        href = f"/v2/graph/node/members?id={quote(place, safe='')}&relation=variable"
    else:
        href = "/v2/graph/node?kind=source"
    return {
        "code": "catalogue_question",
        "action": _action("catalogue_question"),
        "next": [{"method": "GET", "href": href}],
    }


def _resolution(
    answer: dict[str, Any], wire: Mapping[str, Any], readings: Mapping[int, PartReadings]
) -> None:
    parts_v1 = wire.get("parts") or []
    timed_out = bool((wire.get("diagnostics") or {}).get("timed_out"))
    alone = len(parts_v1) == 1
    bases = [_part_base(p, readings.get(i)) for i, p in enumerate(parts_v1)]
    _prime_switches(
        (part.base, p.get("sources") or []) for part, p in zip(bases, parts_v1, strict=True)
    )
    ways_back = _ways_back(parts_v1, bases)
    wire = _restated(wire, ways_back)
    parts = [
        _part(
            i,
            _restated(p, ways_back),
            bases[i],
            wire.get("sentence_plan"),
            alone=alone,
            partial=timed_out,
            readings=readings.get(i),
        )
        for i, p in enumerate(parts_v1)
    ]
    statuses = {p["status"] for p in parts}
    answer["status"] = statuses.pop() if len(statuses) == 1 else "mixed"
    _put(answer, "sentence", _answer_sentence(wire))
    answer["parts"] = parts
    _put(answer, "guides", sorted(wire.get("skills") or {}))
    if any(p.get("steps") and p.get("dataset") for p in parts):
        answer["next"] = [dict(DEFINITION_POST)]


def _answer_sentence(wire: Mapping[str, Any]) -> str | None:
    """The engine's sentence, with what a conversion lacks (`_rate_gap`) in place of the
    engine's general sentence for each part it refused. A sentence several parts share
    states each of theirs once."""
    gaps = {
        i: (p.get("rendered_sentence"), gap)
        for i, p in enumerate(wire.get("parts") or [])
        if (gap := _rate_gap(p.get("no_data") or {}))
    }
    plan = wire.get("sentence_plan")
    if not gaps or not plan:
        return wire.get("rendered_sentence")

    def stated(token: Mapping[str, Any]) -> str:
        owner = token.get("part_index")
        owned = [
            gap
            for i, (general, gap) in gaps.items()
            if owner in (None, i) and token["text"] == general
        ]
        return " ".join(dict.fromkeys(owned)) or token["text"]

    return "".join(map(stated, plan))


def _ways_back(parts: Sequence[Mapping[str, Any]], bases: Sequence[_PartBase]) -> dict[str, str]:
    """The text of every departure that tells how to list a side's members by a member of the
    `/api` request, with the text that names the edit the part offers for it
    (`with_edit_way_back`)."""
    return {
        text: with_edit_way_back(
            text, offered=_listing(part.dataset_id, part.base, d.get("binding_ref")) is not None
        )
        for p, part in zip(parts, bases, strict=True)
        for d in p.get("departures") or []
        if d.get("code") == "whole_total_read" and (text := d.get("text"))
    }


def _restated(stated: Mapping[str, Any], texts: Mapping[str, str]) -> dict[str, Any]:
    """A part, or the answer over its parts, with each departure text in `texts` replaced
    wherever it is stated: in its departures, its sentence and the sentence's plan."""
    out = dict(stated)
    for member in ("departures", "sentence_plan"):
        if out.get(member):
            out[member] = [
                {**entry, "text": texts.get(entry["text"], entry["text"])} for entry in out[member]
            ]
    if sentence := out.get("rendered_sentence"):
        for text, restated in texts.items():
            sentence = sentence.replace(text, restated)
        out["rendered_sentence"] = sentence
    return out


# ---------------------------------------------------------------- part


def _unfinished(p: Mapping[str, Any]) -> bool:
    """Whether the part `p` rests on a search that did not finish and may when the question is
    asked again, which makes it `partial`. On a no_data part its reason is `timed_out`, the
    engine says so of a refusal the reader can act on or of one whose place check did not
    settle (`NoData.search_unfinished`), or a UN read of named variables failed
    (`un_system_unavailable`). On an answered part the engine says so of an answer its binder
    doubted, which that search might have replaced (`DefinitePart.search_unfinished`)."""
    if p["status"] != "no_data":
        return bool(p.get("search_unfinished"))
    nd = p.get("no_data") or {}
    return (
        nd.get("reason") == "timed_out"
        or bool(nd.get("search_unfinished"))
        or any((w.get("params") or {}).get("variables") for w in _un_unavailable(p))
    )


def _unsettled(res: Mapping[str, Any]) -> bool:
    """Whether the reading `res` resolves covers the countries with data alone because its
    place check did not settle (`ResolvedScope.unsettled`)."""
    return bool((res.get("scope") or {}).get("unsettled"))


def _un_unavailable(p: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The `un_system_unavailable` warnings of the part `p`. One without params says that the
    UN System Data Commons' variables were not searched."""
    return [w for w in p.get("warnings") or [] if w.get("code") == UN_SYSTEM_UNAVAILABLE]


@dataclass(frozen=True, slots=True)
class _PartBase:
    """The reading a part states and the dataset its edits apply to: the part's `status`,
    whether it is a no_data part that states the reading it elected (`flagged`), the reading's
    `spec`, its dataset id and engine identity, and `base`, the public definition an edit of
    it applies to, `None` where route 5 refuses every edit of it."""

    status: str
    flagged: bool
    spec: Mapping[str, Any]
    dataset_id: str | None
    document: dict[str, Any] | None
    base: dict[str, Any] | None


def _part_base(p: Mapping[str, Any], readings: PartReadings | None) -> _PartBase:
    status = "candidates" if readings and readings.definite else p["status"]
    nd = p.get("no_data") or {}
    # A no_data part that flags the reading it elected states that reading, and its refusal
    # states why the reading serves nothing. A reading flagged as the nearest one, with none
    # elected, is no reading of the part, which states its refusal alone.
    flagged = (
        status == "no_data"
        and bool(nd.get("flagged_match"))
        and nd.get("elected_count") is not None
    )
    # The Spec the part reads: a definite part's, else a no_data part's elected reading.
    spec = p.get("spec") or (nd["flagged_match"] if flagged else {})
    dataset_id = spec.get("spec_id")
    document = _named(spec)[1] if dataset_id else None
    base = edits.public_of(document, dataset_id=dataset_id) if document is not None else None
    return _PartBase(status, flagged, spec, dataset_id, document, base)


def _part(
    index: int,
    p: Mapping[str, Any],
    part: _PartBase,
    top_plan: Sequence[Mapping[str, Any]] | None,
    *,
    alone: bool,
    partial: bool,
    readings: PartReadings | None = None,
) -> dict[str, Any]:
    status, flagged, spec = part.status, part.flagged, part.spec
    base_id, document, base = part.dataset_id, part.document, part.base
    nd = p.get("no_data") or {}
    unfinished = _unfinished(p)
    res = spec.get("resolved") or {}
    partial = partial or bool(readings and readings.partial) or unfinished or _unsettled(res)
    own_plan, own_sentence = p.get("sentence_plan"), p.get("rendered_sentence")
    if flagged:
        own_plan, own_sentence = None, None
    elif gap := _rate_gap(nd):
        own_plan = [dict(own_plan[0], text=gap)] if own_plan else None
        own_sentence = gap
    plan = own_plan or _spec_plan(p, res, definite=p["status"] == "definite")
    out: dict[str, Any] = {"index": index, "status": status}
    _put(out, "question", p.get("variable_text"))
    if (status == "definite" or flagged) and base_id:
        out["dataset"] = dataset_ref(base_id)
        # The answer's guides that apply to this part's dataset, most specific first.
        _put(out, "guides", res.get("skills"))
    assumed = {a["binding_ref"] for a in p.get("assumptions") or []} | _left_open(spec, res)
    if flagged:
        assumed |= _unasked(p, res)
    measure_asked = words_named_measure(res, (p.get("asked") or {}).get("measure"))
    unnamed = _unnamed_wholes(p)
    tokens = _tokens(plan, assumed, res, measure_asked=measure_asked, unnamed=unnamed)
    # The tokens are the sentence. A part with no sentence plan has no tokens, and its
    # sentence is the engine's rendered words.
    joined = "".join(t["text"] for t in tokens)
    _put(out, "sentence", joined or own_sentence or res.get("rendered_sentence"))
    names = _sentence_names(plan, tokens, res, measure_asked=measure_asked, unnamed=unnamed)
    if status == "candidates":
        names += _asked_measure(index, top_plan, assumed, res, names, measure_asked=measure_asked)
    if flagged:
        names += _replaced_measure(index, top_plan, names)
    if status == "no_data" and not flagged:
        names += _parsed_names(p, names)
    if status == "no_data":
        names += _asked_unit(p, nd, names)
    names += _source_names(p)
    names += [
        {"kind": "code", "text": code["code"], "exact": bool(code.get("exact"))}
        for code in (res.get("stat_vars") or {}).get("source_codes") or []
    ]
    if tokens or status == "no_data":
        out["tokens"] = tokens
    if names or status == "no_data":
        out["names"] = _distinct(names)
    _put(out, "steps", [_step(o) for o in p.get("operations") or []])
    assumptions = [_assumption(a, base_id, base) for a in p.get("assumptions") or []]
    assumptions += _expansions(res, base_id, base)
    _put(out, "assumptions", assumptions)
    narrowed = any(d.get("by_conversion") for d in p.get("departures") or [])
    departures = [
        _departure(d, base_id, base, narrowed=narrowed) for d in p.get("departures") or []
    ]
    departures += _unbound_departures(nd)
    departures += _dropped_departures(res)
    coverage = _coverage(res) if status == "definite" else None
    if coverage is not None:
        departures += _window_departure(spec, coverage, departures, base_id, base)
    _put(out, "departures", departures)
    _put(out, "coverage", coverage)
    _put(out, "members", _members(res))
    if readings and readings.definite:
        partial |= _name_candidates(out, readings, alone=alone)
    elif status == "candidates":
        partial |= _candidates(out, p, alone=alone)
    if status == "definite":
        _put(out, "open_axes", _open_axes(res))
        _put(out, "entity_axes", _entity_axes(res))
        _put(out, "licence", _licence(p, res))
        _put(out, "preview", _preview(res))
    alternatives, truncated = _alternatives(index, p, res, base_id, base, document)
    if status == "no_data":
        unsearched = (
            unfinished
            or bool(nd.get("source_unsearched"))
            or any(not w.get("params") for w in _un_unavailable(p))
        )
        out["refusal"] = _no_data_refusal(nd, alternatives, base, unsearched=unsearched)
    elif status == "unsupported":
        u = p.get("unsupported") or {}
        out["refusal"] = _compact(
            {"code": u.get("code"), "action": _action(u.get("code")), "detail": u.get("detail")}
            | {"pointer": u.get("pointer")}
        )
    _put(out, "alternatives", alternatives)
    if alternatives or truncated:
        out["alternatives_truncated"] = truncated
    warnings = _warnings(p.get("warnings"), base_id)
    if status == "definite":
        warnings += _member_warnings(res)
        warnings += _loose_match(res)
    elif flagged:
        warnings += _component_warnings(res)
    _put(out, "warnings", _of_own_dataset(warnings, out))
    if partial:
        out["partial"] = True
    return out


def _spec_plan(
    p: Mapping[str, Any], res: Mapping[str, Any], *, definite: bool
) -> list[dict[str, Any]] | None:
    """The sentence plan of the reading a part states. For a definite part it is the part's sentence, its
    Spec's heading and byline closed by the part's departures and assumptions
    (`part_sentence_plan`). Otherwise it is the reading's Spec plan as it stands. None when the Spec
    states no plan."""
    plan = res.get("sentence_plan")
    if plan is None or not definite:
        return plan
    tokens = part_sentence_plan(
        [SentenceToken.model_validate(t) for t in plan],
        [d["text"] for d in p.get("departures") or []],
        [a["text"] for a in p.get("assumptions") or []],
    )
    return [t.model_dump(mode="json", exclude_none=True) for t in tokens]


def _tokens(
    plan: Sequence[Mapping[str, Any]] | None,
    assumed: set[str],
    res: Mapping[str, Any],
    *,
    measure_asked: bool,
    unnamed: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """The sentence's tokens, in order, with a segment for every one. Their texts concatenate to the
    part's sentence. A group's token reads the group's published total. The source token
    of a report by the provider has the origin `provider_reported`. The measure token is
    `assumed` unless `measure_asked` (`words_named_measure`). A token that reads a total
    of a side the question named nothing on (`unnamed`, `_unnamed_wholes`) is `assumed`."""
    totals = _totals(res)
    by_axis = res.get("facets") or {}
    reported = _reported(res)
    out: list[dict[str, Any]] = []
    for tok in plan or []:
        segment = tok.get("segment") or "heading"
        text = tok.get("text") or ""
        if tok.get("kind") == "text" or not (tok.get("axis") or tok.get("role")):
            if out and out[-1]["kind"] == "text" and out[-1].get("segment") == segment:
                out[-1]["text"] += text
            elif text:
                out.append({"kind": "text", "text": text, "segment": segment})
            continue
        if not text:
            continue
        refs = tok.get("entity_refs") or []
        ref = tok.get("binding_ref")
        axis = tok.get("axis") or ""
        kind = _ROLE_KIND.get(tok.get("role") or "", _AXIS_KIND.get(axis, axis))
        origin = "assumed" if ref and ref in assumed else "asked"
        if kind == "measure" and not measure_asked:
            origin = "assumed"
        if kind == "source" and reported:
            origin = "provider_reported"
        node = _entity_node(refs, totals, (res.get("entity_groups") or {}).get(tok.get("role")))
        if node is not None and node in unnamed:
            origin = "assumed"
        if node is None and kind in _FACET_AXES:
            node = (by_axis.get(_FACET_AXES[kind]) or {}).get("ref")
        if node is None and kind == "measure":
            node = _ref((res.get("shape") or {}).get("measured_property"))
        if node is None and kind == "slot":
            node = _slot_node(res, ref)
        out.append(
            _compact({"kind": kind, "text": text, "node": node, "origin": origin})
            | _compact({"about": ref, "segment": segment})
        )
    return out


def words_named_measure(res: Mapping[str, Any], asked: Sequence[Mapping[str, Any]] | None) -> bool:
    """Whether the request named what sets the measure a reading `res` elected apart from
    every other count of the flow it offers, an `alternative_measures` entry of axis
    `what`. `asked` is the part's `asked.measure`, the measure-axis values the reading has.
    An entry is `named` where the question's words name it ("commitments" names FinancialObligation and
    Commitment, "gross" names Gross). Otherwise a measure-basis entry binds it or a posted identity
    binds it, else it is `elected`.

    It did when, for every such count, the reading's value on some axis where the count's
    `measure_axis_values` differ is named. "germany adaptation disbursements" names
    Disbursement, which sets it apart from commitments, though the engine elected the
    population type. A reading whose every value the engine elected (gross disbursements
    for "DAC2b other official flows", with net offered) is not. Nor is one beside a
    count with no `measure_axis_values`, whose values no word can be shown to differ from.
    A reading with no other count is named by its words."""
    others = [
        m
        for m in res.get("alternative_measures") or []
        if m.get("axis") == "what"
        and m.get("label")
        and ((m.get("definition") or {}).get("spec_id"))
    ]
    if not others:
        return True
    named = {(a.get("axis"), a.get("value")) for a in asked or [] if a.get("kind") == "named"}
    ours = _axis_values(res.get("measure_axis_values"))
    for other in others:
        theirs = _axis_values(other.get("measure_axis_values"))
        if not theirs or not any(
            (axis, value) in named
            for axis, value in ours.items()
            if value is not None and theirs.get(axis) != value
        ):
            return False
    return True


def _axis_values(values: Sequence[Mapping[str, Any]] | None) -> dict[str, str | None]:
    """A `measure_axis_values` list as the value node on every axis property."""
    return {
        v["axis"]: (v.get("value") or {}).get("ref") or None for v in values or [] if v.get("axis")
    }


def group_node(group: Mapping[str, Any]) -> str | None:
    """The node that names a resolved entity group: its graph node (`ref`), else its
    membership registry id (`group_id`), which DFO's graph surface opens as a node.
    `EntityGroup` has at most one of the two. A whole population with neither has
    no node."""
    return group.get("ref") or group.get("group_id")


def _totals(res: Mapping[str, Any]) -> dict[str, str]:
    """The published total of every group the part resolved that has one, by the group's
    node (`group_node`)."""
    return {node: g["total"] for g in _groups(res) if (node := group_node(g)) and g.get("total")}


def _reported(res: Mapping[str, Any]) -> bool:
    """Whether the part reads a table that is the provider's report of its flows."""
    return any(f.get("account") == "provider" for f in (res.get("facets") or {}).values())


def _served_role(reported: bool) -> str:
    """The role of the source the part serves: `provider_reported` for a table that is the
    provider's report of its flows, else `served`."""
    return "provider_reported" if reported else "served"


def _sentence_names(
    plan: Sequence[Mapping[str, Any]] | None,
    tokens: Sequence[Mapping[str, Any]],
    res: Mapping[str, Any],
    *,
    measure_asked: bool,
    unnamed: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """A name for every token of the sentence other than its text. Its label is the token's words
    and its origin the token's origin, except that the served source has the origin `served`
    (`provider_reported` for a report by the provider). A token whose words name a set of
    entities ("Ghana and Kenya") has the set's first member, and that member's name is
    labelled by the entity, as every later member's is (`_unstated`). The names `_unstated`
    gives follow. The name of a group's published total states the group as `total_of`
    (`_total_of`)."""
    reported = _reported(res)
    totals = _totals(res)
    groups = res.get("entity_groups") or {}
    firsts = {
        refs[0]
        for tok in plan or []
        if len(refs := tok.get("entity_refs") or []) > 1
        and refs[0] not in totals
        and _entity_node(refs, totals, groups.get(tok.get("role"))) == refs[0]
    }
    labels = {e["ref"]: e.get("label") for e in res.get("entities") or [] if e.get("ref")}
    out = []
    for token in tokens:
        if token["kind"] == "text":
            continue
        role = token["origin"]
        if token["kind"] == "source" and token.get("node"):
            role = _served_role(reported)
        node = token.get("node")
        label = (labels.get(node) or node) if node in firsts else token["text"]
        out.append(
            _compact({"kind": token["kind"], "node": node, "label": label})
            | _compact({"origin": role, "about": token.get("about")})
        )
    # A group's published total stands for every member its token names.
    named = {t["node"] for t in tokens if t.get("node")} | {
        ref
        for tok in plan or []
        if (refs := tok.get("entity_refs") or []) and refs[0] in totals
        for ref in refs
    }
    unstated = _unstated(res, named, reported, measure_asked=measure_asked, unnamed=unnamed)
    return _total_of(out + unstated, res)


def _unasked(p: Mapping[str, Any], res: Mapping[str, Any]) -> set[str]:
    """The `binding_ref` of each choice in the reading a refused part states (`res`) that its
    question did not name. A refused part lists no assumptions, so these are read from the
    reading itself: each slot value no word of the question names ("social infrastructure and
    services" for "aid for schools"), and each side a `role_scope_defaulted` warning reads
    whole."""
    filters = (res.get("trace") or {}).get("slot_filters") or []
    unasked = {
        _slot_key(f)
        for f in filters
        if f["key"]["axis"] == "how" and f.get("refs") and f["provenance"] not in _NAMED_BY_WORDS
    }
    return unasked | {
        f"{axis}:"
        for w in p.get("warnings") or []
        if w["code"] == ROLE_SCOPE_DEFAULTED and (axis := (w.get("params") or {}).get("axis"))
    }


def _asked_window(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    """The years the reading `spec` was asked for, as its identity states them in the names of
    a public definition: `{kind, from?, to?}`. An engine identity names them otherwise."""
    identity = (spec.get("definition") or {}).get("identity") or {}
    if (engine := identity.get("requested_window")) is not None:
        return _compact(
            {"kind": engine["kind"], "from": engine.get("start_year"), "to": engine.get("end_year")}
        )
    return identity.get("window") or {"kind": "all"}


def _left_open(spec: Mapping[str, Any], res: Mapping[str, Any]) -> set[str]:
    """The `binding_ref` of the period and of the unit where the request limits neither. Such a
    period is every year with data and such a unit the one DFO chose, and the engine lists no
    assumption for them. The when slot does not tell, since a composite binds it to the years
    it serves (`composite.slots`)."""
    left = {"when:"} if _asked_window(spec)["kind"] == "all" else set()
    unit = (res.get("facets") or {}).get("unit")
    return left | {"unit:"} if unit and not _requested(unit) else left


def _requested(facet: Mapping[str, Any]) -> bool:
    """Whether the request limits the axis of `facet`, which one the engine bound itself
    (`ResolvedFacet.chosen_by_engine`) does not count as, and a unit asked for that the series is
    declared in (`ResolvedFacet.asked_as_declared`) does."""
    bound = facet.get("basis") == "bound" and not facet.get("chosen_by_engine")
    return bound or bool(facet.get("asked_as_declared"))


def _unnamed_wholes(p: Mapping[str, Any]) -> frozenset[str]:
    """The totals the part binds on every side it reads whole that the question named nothing
    on (`AskedQuestion.whole_sides`). DFO chose them, so their tokens and names are
    `assumed` (a question that names no provider shows the official providers (DAC))."""
    question = (p.get("asked") or {}).get("question") or {}
    return frozenset(
        ref for side in question.get("whole_sides") or [] for ref in side.get("entities") or []
    )


def _total_of(names: list[dict[str, Any]], res: Mapping[str, Any]) -> list[dict[str, Any]]:
    """`names`, with every entity name whose node is a total (`name_totals`) with the group it
    stands for as `total_of`. The code index lists a total apart from its group's members
    (`PartyRow.totals`), so a total is not a member and does not have `member_of`."""
    totals = name_totals(res)
    entity_kinds = {*_ROLE_KIND.values(), "place"}
    return [
        n | {"total_of": totals[n["node"]]}
        if n["kind"] in entity_kinds and n.get("node") in totals
        else n
        for n in names
    ]


def group_totals(res: Mapping[str, Any]) -> dict[str, str]:
    """The group every published total stands for, by the total's node: every group the
    resolved Spec `res` lists (`entity_groups`) with a total and a node (`group_node`). A
    group the parse named and resolution did not keep has no entry, nor has a whole
    population with no group ("official providers (DAC)")."""
    return {g["total"]: node for g in _groups(res) if (node := group_node(g)) and g.get("total")}


def name_totals(res: Mapping[str, Any]) -> dict[str, str]:
    """The group every total the resolved Spec `res` names stands for, by the total's node.
    It is the group's node for a group's published total ("DAC countries, total" for DAC
    countries, `group_totals`), the group's node where the dataset publishes the total
    under it (the Group of Seven). It is the total's node for a resolved entity that is a
    total no group names, the whole population of its side ("Official Providers, Total")."""
    own = {
        e["ref"]: e["ref"]
        for e in res.get("entities") or []
        if e.get("ref") and e.get("party_kind") == "total"
    }
    return own | group_totals(res)


def _source_names(p: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A name for every source the part's parse names: origin `asked` for a source it includes,
    `excluded` for one it excludes, its node the reference the words name and its label the
    words, else the reference. Every provenance a declared composite reads as a component
    table that the exclusions remove, and that no excluded source name lists, is an
    `excluded` name. The served source's name comes from `_sentence_names`,
    beside these, so a source the question asks and the source the part serves are two
    names even where they are one node."""
    parse = p.get("restatement") or (p.get("entry") or {}).get("form") or {}
    out: list[dict[str, Any]] = []
    for data in parse.get("sources") or []:
        mention = SourceMention.model_validate(data)
        role = "excluded" if mention.polarity == "exclude" else "asked"
        label = mention.text or mention.ref
        out.append(
            _compact({"kind": "source", "node": mention.ref, "label": label, "origin": role})
        )
    excluded = {n.get("node") for n in out if n["origin"] == "excluded"}
    out += [
        {"kind": "source", "node": ref, "label": ref, "origin": "excluded"}
        for ref in p.get("excluded_sources") or []
        if ref not in excluded
    ]
    return out


def _entity_node(
    refs: Sequence[str], totals: Mapping[str, str], group: Mapping[str, Any] | None
) -> str | None:
    """The node of a token whose words name the entities `refs`: the entity's node, or the
    published total of the group it is. Words that name a group's members ("the 7 Group of
    Seven members") name the group, so their token has the group's total. Failing that it has the group's
    node (`group_node`), and none where the group has no node. Every member then has a name
    (`_unstated`). `group` is the group of the token's role."""
    if not refs:
        return None
    if refs[0] in totals:
        return totals[refs[0]]
    if len(refs) > 1 and isinstance(group, Mapping):
        return group.get("total") or group_node(group)
    return refs[0]


def _unstated(
    res: Mapping[str, Any],
    named: set[str],
    reported: bool,
    *,
    measure_asked: bool,
    unnamed: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """A name for every entity, group, facet and the measure the part resolved whose node no
    sentence token has. A token names one node, so the members of a group and the second
    and later members of a set its words name have one apiece here. Its label is the node's
    label. A unit or method the question bound is asked, one DFO chose is assumed, and so is
    a total of a side the question named nothing on (`unnamed`). The
    measure is asked when the question's words settle it (`words_named_measure`). The
    source is the one the part serves, or every source the trace lists when the part has no
    provenance facet (`_served_sources`)."""
    out: list[dict[str, Any]] = []
    groups = {
        role: g for role, g in (res.get("entity_groups") or {}).items() if isinstance(g, dict)
    }
    entities = [
        g | {"role": role, "ref": node} for role, g in groups.items() if (node := group_node(g))
    ]
    entities += [
        e | {"member_of": _expanded(groups.get(e.get("role")), e)}
        for e in res.get("entities") or []
    ]
    for entity in entities:
        ref = entity.get("ref")
        if not ref or ref in named:
            continue
        kind = _ROLE_KIND.get(entity.get("role") or "", "place")
        label = entity.get("label") or ref
        role = "assumed" if ref in unnamed else "asked"
        out.append(
            {"kind": kind, "node": ref, "label": label, "origin": role}
            | _compact({"member_of": entity.get("member_of")})
        )
        named.add(ref)
    by_axis = res.get("facets") or {}
    for kind, axis in _FACET_AXES.items():
        facet = by_axis.get(axis) or {}
        ref = facet.get("ref")
        if not ref or ref in named:
            continue
        role = "asked" if _requested(facet) else "assumed"
        if kind == "source":
            role = _served_role(reported)
        out.append({"kind": kind, "node": ref, "label": facet.get("label") or ref, "origin": role})
    if not (by_axis.get("provenance") or {}).get("ref"):
        out += _served_sources(res, named, reported)
    shape = res.get("shape") or {}
    measure = _ref(shape.get("measured_property"))
    if measure and measure not in named:
        label = shape.get("label") or measure
        role = "asked" if measure_asked else "assumed"
        out.append({"kind": "measure", "node": measure, "label": label, "origin": role})
    return out


def _served_sources(
    res: Mapping[str, Any], named: set[str], reported: bool
) -> list[dict[str, Any]]:
    """A served name for every source the trace lists (`trace.resolved_sources`) that no
    token names, for a part with no provenance facet: an answer serving several
    provenances, every one of which it reads from."""
    out: list[dict[str, Any]] = []
    for source in (res.get("trace") or {}).get("resolved_sources") or []:
        ref = source.get("ref")
        if not ref or ref in named:
            continue
        label = source.get("label") or ref
        out.append(
            {"kind": "source", "node": ref, "label": label, "origin": _served_role(reported)}
        )
        named.add(ref)
    return out


def _expanded(group: Mapping[str, Any] | None, entity: Mapping[str, Any]) -> str | None:
    """The node of the group `entity` is a member of, where its role's entities are the
    members of a named group the answer expanded ("the 7 Group of Seven members"), else
    None. A role that binds the total a dataset publishes for the group reads the total,
    and its one entity is no member."""
    node = group_node(group) if group else None
    if not group or not node or entity.get("ref") in (node, group.get("total")):
        return None
    return node


def _parsed_names(p: Mapping[str, Any], names: Sequence[Mapping[str, Any]]) -> list[dict]:
    """A name for every entity the question asked about, on a part that elected no reading: the
    resolved names beside the ones DFO could not resolve, which have no node. A place the
    question left out (`ParsedEntity.excluded`) has no name here: a warning names it. An entity a
    name of `names` already has, by its node or by its kind and words, has its name
    already. `_source_names` gives every source its name."""
    form = (p.get("entry") or {}).get("form") or {}
    named = {n["node"] for n in names if n.get("node")}
    worded = {(n["kind"], n.get("label")) for n in names}
    out: list[dict[str, Any]] = []
    for data in form.get("entities") or []:
        entity = ParsedEntity.model_validate(data)
        if entity.excluded:
            continue
        row = request_map._v2_entity(entity.model_copy(update={"role_text": None}))
        if row.get("node") in named:
            continue
        try:
            kind = request_map._v2_role(entity.role_text) if entity.role_text else "place"
        except request_map.NotAskable:
            kind = "place"
        if (kind, row["text"]) in worded:
            continue
        node = row.get("node")
        out.append(_compact({"kind": kind, "node": node, "label": row["text"], "origin": "asked"}))
    return out


def _asked_measure(
    index: int,
    top_plan: Sequence[Mapping[str, Any]] | None,
    assumed: set[str],
    res: Mapping[str, Any],
    names: Sequence[Mapping[str, Any]],
    *,
    measure_asked: bool,
) -> list[dict]:
    """The measure the answer's sentence heads a candidates part with ("Mortality has 2
    readings."), where the part's sentence starts at its readings: the answer's heading
    measure token for the part, named as `_sentence_names` names a sentence token. A part
    whose names include a measure has its name already."""
    if any(n["kind"] == "measure" for n in names):
        return []
    heading = [
        t
        for t in top_plan or []
        if t.get("part_index") == index
        and (t.get("segment") or "heading") == "heading"
        and t.get("axis") == "what"
        and t.get("text")
    ]
    return [
        _compact({"kind": t["kind"], "node": t.get("node"), "label": t["text"]})
        | {"origin": t["origin"]}
        for t in _tokens(heading[:1], assumed, res, measure_asked=measure_asked)
    ]


def _replaced_measure(
    index: int,
    top_plan: Sequence[Mapping[str, Any]] | None,
    names: Sequence[Mapping[str, Any]],
) -> list[dict]:
    """A measure name with no node, giving the measure words the question asked, on a
    no_data part that elected a reading in their place. It is the answer's heading measure slot
    for the part ("No indicator for aid per person is in the form it asks for. The closest
    indicator is ..."). The part's tokens state the elected reading, whose measure is a
    different fact. A measure name of `names` already lists those words and has their name."""
    worded = {n.get("label") for n in names if n["kind"] == "measure"}
    return [
        {"kind": "measure", "label": text, "origin": "asked"}
        for t in top_plan or []
        if t.get("part_index") == index
        and (t.get("segment") or "heading") == "heading"
        and t.get("kind") == "slot"
        and t.get("axis") == "what"
        and (text := t.get("text"))
        and text not in worded
    ][:1]


def _asked_unit(
    p: Mapping[str, Any], nd: Mapping[str, Any], names: Sequence[Mapping[str, Any]]
) -> list[dict]:
    """A unit name with no node, giving the unit words the question asked, on a part refused
    because DFO could not resolve them. The unit of an elected reading is the reading's unit,
    which is a different fact. A unit name of `names` already lists those words and has their name."""
    text = ((p.get("entry") or {}).get("form") or {}).get("unit_text")
    if nd.get("reason") != "unit_not_resolved" or not text:
        return []
    if any(n["kind"] == "unit" and n.get("label") == text for n in names):
        return []
    return [{"kind": "unit", "label": text, "origin": "asked"}]


def _distinct(names: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """`names` without repeats, in first-seen order."""
    seen: set[str] = set()
    out = []
    for name in names:
        key = json.dumps(name, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(name)
    return out


def _component_warnings(res: Mapping[str, Any]) -> list[dict]:
    """`sums_components` and `splices_components` for a reading whose values sum or splice
    components. The engine does not say which components, and a sum of one is no sum."""
    stat_vars = dict(res.get("stat_vars") or {})
    if stat_vars.get("sums_one_component"):
        stat_vars.pop("sums_components", None)
    return [
        _stated_warning(code, detail=_DETAILS[code])
        for code in ("sums_components", "splices_components")
        if stat_vars.get(code)
    ]


def _ref(value: object) -> str | None:
    """The node id of a dumped `GraphRef`."""
    return value.get("ref") if isinstance(value, Mapping) else None


def _slot_key(slot: Mapping[str, Any]) -> str:
    """The slot's `SlotKey.as_ref()`, `axis:property`, from its dumped key."""
    key = slot.get("key") or {}
    return f"{key.get('axis')}:{_ref(key.get('property')) or ''}"


def _slot_node(res: Mapping[str, Any], binding_ref: str | None) -> str | None:
    """The node a slot binds: its one value's node, else the group its set was drawn from.
    None for a literal, a time window, an unbound slot or a set with no group."""
    for slot in res.get("slots") or []:
        if binding_ref is None or _slot_key(slot) != binding_ref:
            continue
        binding = slot.get("binding") or {}
        return _ref((binding.get("value") or {}).get("ref")) or _ref(binding.get("set_ref"))
    return None


def _step(o: Mapping[str, Any]) -> dict[str, Any]:
    return _compact(
        {"verb": o.get("verb"), "phrase": o.get("phrase"), "over": o.get("over")}
        | {"period": o.get("target_year")}
    )


def _assumption(a: Mapping[str, Any], base_id: str | None, base: dict | None) -> dict:
    refs = a.get("refs") or []
    return _compact(
        {"code": a.get("kind"), "about": a.get("binding_ref"), "value": refs[0] if refs else None}
        | {"detail": a.get("text"), "edit": _clear(base_id, base, a.get("binding_ref"))}
    )


def _expansions(res: Mapping[str, Any], base_id: str | None, base: dict | None) -> list[dict]:
    """`expanded_to_children` for every slot the engine widened to its children."""
    out = []
    for slot in res.get("slots") or []:
        added = (slot.get("expansion") or {}).get("added") or []
        if not added:
            continue
        prop = _ref((slot.get("key") or {}).get("property"))
        out.append(
            _compact(
                {
                    "code": "expanded_to_children",
                    "about": f"how:{prop}" if prop else None,
                    "value": [{"id": g["ref"], "label": g.get("label") or g["ref"]} for g in added],
                    "edit": _clear(base_id, base, f"how:{prop}"),
                }
            )
        )
    return out


def _departure(
    d: Mapping[str, Any], base_id: str | None, base: dict | None, *, narrowed: bool
) -> dict:
    """A departure of the part, with the edit that clears it. On a part `narrowed` to the years
    its conversion tables hold (`Departure.by_conversion`), `year_unavailable` has none: the
    unit leaves the other years out, and a build of every year refuses one without a rate."""
    if d.get("code") == "whole_total_read":
        edit = _listing(base_id, base, d.get("binding_ref"))
    elif narrowed and d.get("code") == "year_unavailable":
        edit = None
    else:
        edit = _clear(base_id, base, d.get("binding_ref"))
    return _compact(
        {"code": d.get("code"), "about": d.get("binding_ref"), "asked": d.get("asked")}
        | {"served": d.get("shown"), "detail": d.get("text")}
        | {"edit": edit}
    )


QUALIFIER_DEPARTURES = {"unbound": "measure_not_applied", "no_vocabulary": "measure_not_recognised"}
"""The departure code of a narrowing term a part left unapplied, by its v1 disposition: a
term naming a code row or measure value the answer does not carry, and a term naming no
code at all."""


def _unbound_departures(nd: Mapping[str, Any]) -> list[dict]:
    """A departure per narrowing term a no_data part could not bind (`qualifier_not_bound`):
    asked in its words, served by nothing."""
    out = []
    for q in nd.get("unbound_qualifiers") or []:
        code = QUALIFIER_DEPARTURES.get(q.get("disposition") or "")
        if code is None or not q.get("text"):
            continue
        slot = q.get("slot")
        out.append(
            _compact({"code": code, "about": f"how:{slot}" if slot else None})
            | {"asked": q["text"]}
        )
    return out


def _dropped_departures(res: Mapping[str, Any]) -> list[dict]:
    """A departure per scope entry the part left out (`scope_choices.dropped_entries`), coded
    as v1 codes it: `stated_choice_not_applied` for an option the request's words stated,
    `carried_choice_not_applied` for one an earlier part brought forward. `asked` is the option
    left out and `served` the option the axis has instead, as `{id, label}` objects, the label
    absent where the axis's choice does not list such an option."""
    scope = res.get("scope_choices") or {}
    choices = {c.get("axis"): c for c in scope.get("choices") or []}
    out = []
    for item in scope.get("dropped_entries") or []:
        entry = item.get("entry") or {}
        axis, option_id = entry.get("axis"), entry.get("option_id")
        if not axis or not option_id:
            continue
        choice = choices.get(axis) or {}
        labels = {o.get("option_id"): o.get("label") for o in choice.get("options") or []}

        def option(option_id: str, labels: Mapping[str, Any] = labels) -> dict[str, Any]:
            return _compact({"id": public_option(option_id), "label": labels.get(option_id)})

        active = choice.get("active")
        out.append(
            _compact(
                {
                    "code": item.get("code") or "carried_choice_not_applied",
                    "about": f"{public_axis(axis)}:",
                }
                | {"asked": option(option_id), "served": option(active) if active else None}
            )
        )
    return out


def _window_departure(
    spec: Mapping[str, Any],
    coverage: Mapping[str, Any],
    departures: Sequence[Mapping[str, Any]],
    base_id: str | None,
    base: dict | None,
) -> list[dict]:
    """`year_unavailable` for a part whose served years differ from a year the request's
    range states, where the part states no such departure already. An open bound of the
    range is not a departure."""
    if any(d.get("code") == "year_unavailable" for d in departures):
        return []
    asked = _asked_window(spec)
    if asked["kind"] != "range":
        return []
    start, end = _year(asked.get("from")), _year(asked.get("to"))
    served_from, served_to = coverage.get("from"), coverage.get("to")
    if served_from is None or served_to is None:
        return []
    if (start is None or start == served_from) and (end is None or end == served_to):
        return []
    return [
        _compact(
            {"code": "year_unavailable", "about": "when:"}
            | {"asked": _span(start, end), "served": _span(served_from, served_to)}
            | {"edit": _clear(base_id, base, "when:")}
        )
    ]


def _span(start: int | None, end: int | None) -> str:
    """Years as v1 departures word them: "2015", "2015 to 2024", "from 2015", "to 2024"."""
    if start is not None and end is not None:
        return str(start) if start == end else f"{start} to {end}"
    return f"from {start}" if start is not None else f"to {end}"


def _clear(base_id: str | None, base: dict | None, ref: str | None) -> dict | None:
    return edits.clearing_edit(base_id, base, ref) if base_id else None


def _listing(base_id: str | None, base: dict | None, ref: str | None) -> dict | None:
    return edits.listing_edit(base_id, base, ref) if base_id else None


def _members(res: Mapping[str, Any]) -> dict | None:
    """The part's members: how many have observations at its places (`count`, a floor
    unless `exact`, which is false where its place check did not settle (`_unsettled`), since a
    variable with data at the other places alone is then not counted), how many variables a build of its dataset serves (`served`, absent
    where Search could not settle the membership) and the members' digest. None on a part
    shown without figures (`WITHHELD_REASONS`), as `count` is read from the data."""
    stat_vars = res.get("stat_vars") or {}
    omitted = (res.get("observations") or {}).get("omitted") or {}
    if stat_vars.get("member_count") is None or omitted.get("reason") in WITHHELD_REASONS:
        return None
    exact = False if _unsettled(res) else stat_vars.get("member_count_exact")
    return _compact(
        {"count": stat_vars["member_count"], "exact": exact}
        | {"served": stat_vars.get("served_count")}
        | {"digest": (res.get("shape") or {}).get("member_digest")}
    )


_FLOW_ROLES = frozenset({"origin", "destination"})


def _entity_axes(res: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every role the part names no entity on, with how many entities the dataset has on
    it (`members`, null where Search could not count them), sorted by role. A flow side's
    count is its `role_axis_facts` entry, which leaves out the group totals. The place
    axis, and a flow side with no count, count the members the defaulted `scope` lists,
    null where it lists none or where its place check did not settle (`_unsettled`), since the
    dataset then has places the list lacks, and 0 where its list is empty."""
    counts: dict[str, int | None] = {
        fact["role"]: fact.get("member_count") for fact in res.get("role_axis_facts") or []
    }
    scope = res.get("scope") or {}
    if (axis := scope.get("axis")) and (axis not in _FLOW_ROLES or counts.get(axis) is None):
        members = scope.get("members")
        counts[axis] = None if members is None or _unsettled(res) else len(members)
    bound = {entity.get("role") for entity in res.get("entities") or []}
    axes = [
        {"role": ROLES.get(axis, axis), "members": count}
        for axis, count in counts.items()
        if axis not in bound
    ]
    return sorted(axes, key=lambda entry: entry["role"])


def _year(value: object) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value[:4].isdigit():
        return int(value[:4])
    return None


def _coverage(res: Mapping[str, Any]) -> dict | None:
    """The part's coverage. A part with `download` facts counts its rows and series from
    them alone: zero rows stay zero, and unknown rows stay unknown with `rows_exact` false.
    A part with none states no count of series, and counts the coverage's
    `observation_count` as its rows, exact when the coverage is. Where the place check did not
    settle (`_unsettled`) the dataset has more places and rows than the reading, so neither
    is stated, and `from` and `to` come from a stated window alone, since the served members'
    dates are the countries' only. `years_with_data` and `recent_years` are left out there for
    the same reason."""
    cov = res.get("coverage") or {}
    download = res.get("download")
    head = res.get("headline") or {}
    sv = res.get("stat_vars") or {}
    window = (download or {}).get("window") or cov.get("window") or {}
    dates = {} if _unsettled(res) else sv.get("data_date_range") or {}
    runs = cov.get("held_back") or []
    held = [stated_run(run) for run in runs]
    if missing := head.get("missing_year"):
        held.append(stated_missing(**missing))
    years = res.get("years_with_data") or {}
    return _compact(
        {
            "kind": cov.get("kind"),
            "places": _places(res),
            "from": _year(window.get("start_year") or dates.get("start")),
            "to": _year(window.get("end_year") or dates.get("end")),
            **_counts(res),
            "held_back": held,
            "held_back_runs": [run_entry(run) for run in runs],
            "gaps_known": years.get("gaps_known"),
            "years_with_data": {} if _unsettled(res) else _years_with_data(years),
            "recent_years": [] if _unsettled(res) else _recent_years(res),
        }
    )


_SIDES = {"origin": "providers", "destination": "recipients"}


def _recent_years(res: Mapping[str, Any]) -> list[dict[str, Any]]:
    """How many members each open side of the part (`_entity_axes`) has with data in each
    of three recent years, newest first, from the engine's `Headline.recent_parties`, counted
    as the member count of the axis is. A side or a year the engine did not count is left out."""
    open_axes = {axis["role"] for axis in _entity_axes(res)}
    years = (res.get("headline") or {}).get("recent_parties") or {}
    sides = {axis: side for axis, side in _SIDES.items() if ROLES[axis] in open_axes}
    return [
        {"year": int(year), **stated}
        for year, counts in years.items()
        if (stated := {side: counts[axis] for axis, side in sides.items() if axis in counts})
    ]


def _years_with_data(years: Mapping[str, Any]) -> dict[str, Any]:
    """The years the part's series hold data in, whatever window it reads, from the engine's
    `YearsWithData`. `gap_years` is stated wherever the gaps are known, empty where there are
    none."""
    if not years:
        return {}
    gaps = {"gap_years": years.get("gap_years") or []} if years.get("gaps_known") else {}
    return {"from": years["start_year"], "to": years["end_year"], **gaps}


def _places(res: Mapping[str, Any]) -> int | None:
    """The places the part's rows are about, as a built version counts them
    (`builds.facts.coverage_facts`): the recipients of a flow, or the places of any other
    measure. Known before a build where the part names one, whose rows it serves. Several
    named, a group of them or an open role can include places with no row, so there it is
    None. A group of providers leaves the recipient named beside it alone.
    `_entity_axes` counts an open role, its providers included."""
    named = {e["ref"] for e in res.get("entities") or [] if e.get("role") != "origin"}
    grouped = any(role != "origin" for role in res.get("entity_groups") or {})
    if len(named) != 1 or grouped or _unsettled(res):
        return None
    return 1


def _series_count(res: Mapping[str, Any]) -> int | None:
    """How many series the part serves: the download facts' count of variable and entity
    pairs, None without them. No other fact counts those pairs: `stat_vars.served_count` counts
    variables, so one variable for two places is 1 there, and `headline.series` counts one
    year's."""
    return (res.get("download") or {}).get("series")


def _counts(res: Mapping[str, Any]) -> dict[str, Any]:
    """`series` (`_series_count`), `rows` and `rows_exact` of a part's coverage
    (`_coverage`)."""
    download = res.get("download")
    if download is not None:
        rows = download.get("rows")
        return {
            "series": _series_count(res),
            "rows": rows,
            "rows_exact": rows is not None and bool(download.get("rows_exact")),
        }
    if _unsettled(res):
        return {"rows": None, "rows_exact": False}
    cov = res.get("coverage") or {}
    rows = cov.get("observation_count")
    return {
        "rows": rows,
        # An exact coverage's observation_count is an exact row count.
        "rows_exact": (cov.get("kind") == "exact" and rows is not None) or None,
    }


def _preview(res: Mapping[str, Any]) -> dict | None:
    """The latest reading of the part's one series, or None where the part serves several,
    where their number is unknown, or where the embedded observations cover some of them.

    The number is `_series_count`, as in the part's coverage. The embedded list is no count:
    `order` marks one that shows fewer series than the part serves."""
    observations = res.get("observations") or {}
    embedded = observations.get("series") or []
    if _series_count(res) != 1 or len(embedded) != 1 or observations.get("order"):
        return None
    (series,) = embedded
    points = series.get("points") or []
    if not points:
        return None
    last = points[-1]
    unit = (res.get("facets") or {}).get("unit") or {}
    label = res.get("measure_label") or (series.get("stat_var") or {}).get("label")
    return _compact(
        {"label": label, "period": str(last.get("date")), "unit": unit.get("label")}
    ) | {"value": last.get("value")}


def _open_axes(res: Mapping[str, Any]) -> list[dict]:
    """Every constraint axis that varies across the part's members, with its values: those the
    question left open, then those the definition binds, marked `bound`. Each says whether a
    build sums the members over the axis into one complete series, which the `summable` of the
    slot on the axis's property says, however the slot is bound."""
    summable = {
        ((slot.get("key") or {}).get("property") or {}).get("ref"): bool(slot.get("summable"))
        for slot in res.get("slots") or []
    }
    out = []
    facts = [(fact, False) for fact in res.get("open_axis_facts") or [] if fact.get("varies")]
    facts += [(fact, True) for fact in res.get("bound_axis_facts") or []]
    for fact, bound in facts:
        values = [
            {"value": (v.get("value") or {}).get("ref"), "count": v.get("count") or 0}
            for v in fact.get("values") or []
            if (v.get("value") or {}).get("ref")
        ][:OPEN_AXIS_VALUES]
        out.append(
            {
                "axis": fact.get("property"),
                "values": values,
                "distinct": fact.get("distinct_count") or len(values),
                "unstated": fact.get("undeclared_count") or 0,
                "summable": summable.get(fact.get("property"), False),
            }
            | ({"bound": True} if bound else {})
        )
    return out


def _licence(p: Mapping[str, Any], res: Mapping[str, Any]) -> dict | None:
    """The licence of the source the part serves, with the terms page the catalogue gives
    its provenance. Failing that, the licence of the first upstream source the trace names (a DFO table derived from
    an upstream source has the upstream's licence). A licence without a terms page is
    omitted, since the contract requires both."""
    label = ((res.get("download") or {}).get("licence") or {}).get("label")
    if not label:
        return None
    provenance = (res.get("facets") or {}).get("provenance") or {}
    upstream = ((res.get("trace") or {}).get("resolved_sources")) or []
    refs = [provenance.get("ref"), *(s.get("ref") for s in upstream)]
    url = next((u for ref in refs if ref and (u := _licence_url(ref))), None)
    return {"label": label, "url": url} if url else None


def _licence_url(provenance: str) -> str | None:
    from dfo_data_tools.indexes.binding.catalogue import current_catalogue
    from dfo_data_tools.indexes.source_facts.member_folds import row_licence

    try:
        licence = row_licence(provenance, catalogue=current_catalogue())
    except (KeyError, LookupError, ValueError):
        return None
    return licence.url if licence is not None else None


# ---------------------------------------------------------------- candidates


def _candidates(out: dict[str, Any], p: Mapping[str, Any], *, alone: bool) -> bool:
    """One candidate per reading the engine offers, and whether one the part shows is
    unsettled (`_put_candidates`)."""
    specs = (p.get("candidates") or {}).get("specs") or []
    reading_assumptions = p.get("reading_assumptions") or {}
    readings = []
    for spec in specs:
        dataset_id, document = _named(spec)
        res = spec.get("resolved") or {}
        base = edits.public_of(document, dataset_id=dataset_id)
        candidate = {"dataset": dataset_ref(dataset_id)}
        _put(candidate, "sentence", res.get("rendered_sentence"))
        _put(candidate, "reason", res.get("basis"))
        _put(
            candidate,
            "assumptions",
            [_assumption(a, dataset_id, base) for a in reading_assumptions.get(dataset_id) or []],
        )
        warnings = [
            _warning(w)
            for w in p.get("warnings") or []
            if w.get("spec_id") == dataset_id and served_warnings.served(w.get("code"))
        ]
        _put(candidate, "warnings", warnings + _loose_match(res))
        readings.append(_reading(candidate, res))
    return _put_candidates(out, readings, alone=alone, total=_currencies_fitting(p))


def _currencies_fitting(p: Mapping[str, Any]) -> int | None:
    """How many currencies the question of an exchange rate fits, where the engine's cap left
    some out of the part's candidates. Its warnings list every one. None on any other part."""
    if not p["candidates"]["truncated"]:
        return None
    stated = [
        len(params.get("currencies") or params.get("to_currencies") or [])
        for w in p.get("warnings") or []
        if w.get("code") in (EXCHANGE_RATE_CURRENCY_UNSETTLED, EXCHANGE_RATE_DIRECTION)
        and (params := w.get("params"))
    ]
    return max(stated, default=None)


def _name_candidates(out: dict[str, Any], readings: PartReadings, *, alone: bool) -> bool:
    """One candidate per definite reading of a part's ambiguous names, stated as the
    definite part answering that reading states its dataset, sentence, assumptions and
    warnings, and whether one the part shows is unsettled (`_put_candidates`)."""
    out_readings = []
    for part in readings.definite:
        d = part.model_dump(mode="json", exclude_none=True, context=ROW_IDENTITY_CONTEXT)
        spec = d["spec"]
        dataset_id, document = _named(spec)
        res = spec.get("resolved") or {}
        base = edits.public_of(document, dataset_id=dataset_id)
        candidate = {"dataset": dataset_ref(dataset_id)}
        _put(candidate, "sentence", d.get("rendered_sentence") or res.get("rendered_sentence"))
        candidate["reason"] = NAME_AMBIGUOUS
        _put(
            candidate,
            "assumptions",
            [_assumption(a, dataset_id, base) for a in d.get("assumptions") or []],
        )
        _put(candidate, "warnings", _warnings(d.get("warnings"), dataset_id) + _loose_match(res))
        out_readings.append(_reading(candidate, res))
    return _put_candidates(out, out_readings, alone=alone, total=readings.total)


_WITHHELD = (OBSERVATIONS_WITHDRAWN, WITHDRAWAL_CHECK_FAILED)


def _of_own_dataset(warnings: list[dict], part: Mapping[str, Any]) -> list[dict]:
    """`warnings` without a withheld dataset's that is not the one `part` names as its own. A
    withheld candidate has the warning itself, and the nearest match of a refusal has no
    definition row for the warning's link."""
    own = part.get("dataset")
    return [w for w in warnings if w["code"] not in _WITHHELD or w.get("dataset") in (None, own)]


def _put_candidates(
    out: dict[str, Any], readings: Sequence[Reading], *, alone: bool, total: int | None
) -> bool:
    """Put the part's candidates, distinct and capped, and `candidates_total`, the larger of
    `total` and the number of distinct candidates. Return whether the place check of a
    candidate put there did not settle."""
    distinct = distinct_sentences(readings)
    cap = MAX_CANDIDATES_ALONE if alone else MAX_CANDIDATES
    out["candidates"] = distinct[:cap]
    out["candidates_total"] = max(len(distinct), total or 0)
    unsettled = {reading.dataset_id for reading in readings if reading.unsettled}
    return any(c["dataset"]["id"] in unsettled for c in out["candidates"])


def _reading(candidate: dict[str, Any], res: Mapping[str, Any]) -> Reading:
    heading = "".join(
        token["text"] for token in res.get("sentence_plan") or [] if token["segment"] == "heading"
    )
    return Reading(candidate, marks=_marks(res), unsettled=_unsettled(res), heading=heading)


def _marks(res: Mapping[str, Any]) -> tuple[Mark, ...]:
    """What tells one reading's sentence apart from another's: its entities, qualified by
    their kind, the values that define its measure, what it is broken down by, and the graph
    names of its measure, unit and method."""
    marks = [
        Mark(text=e.get("label") or "", node=e["ref"], qualifier=_kind(e.get("entity_type")))
        for e in res.get("entities") or []
        if e.get("ref")
    ]
    measure = res.get("measure_label") or ""
    for value in res.get("measure_axis_values") or []:
        ref = (value.get("value") or {}).get("ref")
        if ref:
            label = (value.get("value") or {}).get("label")
            marks.append(Mark(text=measure, node=ref, qualifier=label))
    axes = {}
    for slot in res.get("slots") or []:
        key = slot.get("key") or {}
        if key.get("axis") != "how":
            continue
        axis = axes[_ref(key.get("property"))] = key.get("label") or ""
        bound = ((slot.get("binding") or {}).get("value") or {}).get("ref") or {}
        if ref := bound.get("ref"):
            value = humanize_ref(ref, bound.get("label"))
            marks.append(Mark(text=measure, node=ref, qualifier=f"{axis}: {value}"))
    varying = [
        fact["property"]
        for fact in res.get("open_axis_facts") or []
        if fact.get("varies") and axes.get(fact.get("property"))
    ]
    if varying:
        by = breakdown_phrase([axes[prop] for prop in varying])
        marks.append(Mark(text="", node=" ".join(varying), qualifier=f"by {by}"))
    shape, facets = res.get("shape") or {}, res.get("facets") or {}
    marks += [
        Mark(text="", node=f"{member}:{node['ref']}", qualifier=node["label"])
        for holder, members in ((shape, _MEASURE_NAMES), (facets, _FACET_NAMES))
        for member in members
        if (node := holder.get(member)) and node.get("label") not in (None, node.get("ref"))
    ]
    if label := shape.get("label"):
        marks.append(Mark(text="", node=shape["shape_id"], qualifier=label))
    return tuple(marks)


_MEASURE_NAMES = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
_FACET_NAMES = ("unit", "measurement_method", "observation_period")


def _kind(entity_type: str | None) -> str | None:
    """A reader's word for an entity type, such as "country" for `Country`."""
    if not entity_type:
        return None
    words = "".join(f" {c.lower()}" if c.isupper() else c for c in entity_type).strip()
    return words


# ---------------------------------------------------------------- warnings


def _warning(w: Mapping[str, Any]) -> dict[str, Any]:
    """A warning, naming the dataset it is about where the engine names one, with the detail
    and params a public caller may read (`served_warnings.detail`, `served_warnings.params`)."""
    spec_id = w.get("spec_id")
    return _compact(
        {"code": w.get("code"), "severity": w.get("severity") or "info"}
        | {"detail": served_warnings.detail(w), "params": served_warnings.params(w)}
        | {"dataset": dataset_ref(spec_id) if spec_id else None}
    )


def _warnings(items: Iterable[Mapping[str, Any]] | None, spec_id: str | None) -> list[dict]:
    """The warnings of a part or answer whose codes the contract declares
    (`served_warnings.served`). One about another candidate belongs to it."""
    return [
        _warning(w)
        for w in items or []
        if not (w.get("spec_id") and spec_id and w["spec_id"] != spec_id)
        and served_warnings.served(w.get("code"))
    ]


def dataset_warnings(items: Iterable[Mapping[str, Any]], dataset_id: str) -> list[dict]:
    """The engine warnings `items` of a list served for the dataset `dataset_id`, as an answer
    states them."""
    return _warnings(items, dataset_id)


def _loose_match(res: Mapping[str, Any]) -> list[dict]:
    """`loose_match` for a reading matched on a weak or missing retrieval score: the engine
    grades it `medium`, or `low` beside a rival. The only admissible reading with data and a
    posted dataset grade `high`, and a reading with no data at the place is not definite."""
    if res.get("confidence") not in ("medium", "low") or res.get("available_at_place") is False:
        return []
    label = res.get("measure_label") or (res.get("shape") or {}).get("label")
    detail = (
        f"The question matches {label or 'this measure'} only loosely. Check it is the one meant."
    )
    return [_stated_warning("loose_match", {"label": label} if label else None, detail=detail)]


def _groups(res: Mapping[str, Any]) -> list[dict]:
    groups = res.get("entity_groups") or {}
    return [g for g in groups.values() if isinstance(g, dict)]


def _residual_ids(group: str | None) -> dict[str, str]:
    """The dcid of every residual the published total of `group` counts beside its members,
    keyed by the label the engine states it under (`EntityGroup.left_out`), from the bound
    release's code index. Empty when no release is bound or the group has no total."""
    from dfo_data_tools.indexes.binding.release import ReleaseNotBound
    from dfo_data_tools.indexes.code_index.model.shared import get_index

    try:
        index = get_index()
    except ReleaseNotBound:
        return {}
    total = index.totals_by_group.get(group) if group else None
    if total is None:
        return {}
    return {
        row.label or dcid: dcid
        for dcid in total.residuals
        if (row := index.parties.get(dcid)) is not None
    }


def _member_warnings(res: Mapping[str, Any]) -> list[dict]:
    """The warnings that name members: a group's members left out or summing to other than
    its published total, values that sum or splice components, and a unit per `series` entry."""
    labels = {
        e["ref"]: e.get("label") or e["ref"] for e in res.get("entities") or [] if e.get("ref")
    }

    def nodes(refs: Iterable[str]) -> list[dict[str, str]]:
        return [{"id": ref, "label": labels.get(ref, ref)} for ref in refs]

    out = []
    for role, group in (res.get("entity_groups") or {}).items():
        if not isinstance(group, dict):
            continue
        if left := group.get("left_out"):
            # `left_out` lists the residuals' labels. Their ids come from the code index.
            ids = _residual_ids(group_node(group))
            residuals = [{"id": ids.get(label, label), "label": label} for label in left]
            out.append(_member_warning(MEMBERS_LEFT_OUT, residuals))
        # A group read as its members binds them on its role, beside any residuals.
        members = [
            e["ref"]
            for e in res.get("entities") or []
            if e.get("role") == role and e.get("party_kind") != "residual"
        ]
        if group.get("sum_differs") and members:
            out.append(_member_warning("group_total_differs", nodes(members)))
    out += _component_warnings(res)
    facets = (res.get("facets") or {}).values()
    if any(f.get("selection") == "per_series" for f in facets):
        variables, every = _per_series_variables(res)
        if variables:
            named = [{"id": ref, "label": label} for ref, label in variables.items()]
            warning = _member_warning("unit_per_series", named[:UNIT_PER_SERIES_NAMED])
            if every and len(named) > UNIT_PER_SERIES_NAMED:
                warning["params"]["total"] = len(named)
            out.append(warning)
    return out


def _per_series_variables(res: Mapping[str, Any]) -> tuple[dict[str, str], bool]:
    """The variables the answer serves, each id once with its label, and whether they are all
    of them. The read plan names every one. Where the answer states no such list, as a
    composite, which has no plan of its own, its preview names them, and all of them only
    where it shows as many series as the answer has."""
    if members := (res.get("stat_vars") or {}).get("per_series_members"):
        return {m["ref"]: m.get("label") or m["ref"] for m in members}, True
    shown = (res.get("observations") or {}).get("series") or []
    count = (res.get("download") or {}).get("series")
    named = {
        sv["ref"]: sv.get("label") or sv["ref"]
        for s in shown
        if (sv := s.get("stat_var") or {}).get("ref")
    }
    return named, count is not None and len(shown) >= count


def _member_warning(code: str, members: list[dict[str, str]]) -> dict[str, Any]:
    params = {"members": members}
    left_out = code == MEMBERS_LEFT_OUT
    detail = left_out_text(params, of="this answer") if left_out else _DETAILS[code]
    return _stated_warning(code, params, detail=detail)


_DETAILS: Mapping[str, str] = {
    "group_total_differs": "The figures of this group's members do not add up to its published total.",
    "sums_components": "Each figure adds up several published series.",
    "splices_components": "The figures join several published series, each for years of its own.",
    "unit_per_series": (
        "Each series has its own unit, source or method, so their figures may not compare."
    ),
}
OWN_WARNINGS = frozenset({*_DETAILS, MEMBERS_LEFT_OUT, "loose_match"})
"""The codes of the warnings the projection raises itself."""


def _stated_warning(
    code: str, params: Mapping[str, Any] | None = None, *, detail: str
) -> dict[str, Any]:
    """A warning the projection raises itself, from what the engine resolved."""
    warning = {"code": code, "severity": contract.warning_severity(code), "detail": detail}
    return warning | {"params": dict(params)} if params else warning


# ---------------------------------------------------------------- alternatives


def _alternatives(
    index: int,
    p: Mapping[str, Any],
    res: Mapping[str, Any],
    base_id: str | None,
    base: dict | None,
    base_document: Mapping[str, Any] | None,
) -> tuple[list[dict], bool]:
    """Every alternative of a part, every relation capped and the active option of every
    scope axis listed first. `base_document` is the engine identity of the dataset `base_id`,
    whose public definition is `base`, `None` where route 5 refuses every edit of it. A
    measure states no rows where the place check did not settle (`_unsettled`)."""
    edit_base = _edit_base(base, base_document, base_id)
    by_relation: dict[str, list[dict]] = {k: [] for k in ALTERNATIVE_CAPS if k != "scope"}
    scope: dict[str, list[dict]] = {}
    if units := _unit_alternatives(res, base_id, base, edit_base):
        scope["unit"] = units
    for m in res.get("alternative_measures") or []:
        if m.get("axis") == "unit":
            continue
        dataset_id = _named_definition(m["definition"])[0]
        about = ", ".join(
            label
            for v in m.get("measure_axis_values") or []
            if (label := (v.get("value") or {}).get("label"))
        )
        by_relation["measure"].append(
            _compact(
                {"relation": "measure", "label": m.get("label"), "axis": m.get("axis")}
                | {"about": about, "dataset": dataset_ref(dataset_id)}
                | (
                    {}
                    if _unsettled(res)
                    else {"rows": m.get("served_rows"), "rows_exact": m.get("served_rows_exact")}
                )
            )
        )
    group = (res.get("related_group") or {}).get("label")
    for m in res.get("related_measures") or []:
        stat_var = m.get("stat_var") or {}
        by_relation["related"].append(
            _compact(
                {"relation": "related", "label": stat_var.get("label") or stat_var.get("ref")}
                | {"reason": group, "dataset": dataset_ref(_named_definition(m["definition"])[0])}
            )
        )
    nd = p.get("no_data") or {}
    for n in nd.get("nearest_real") or []:
        by_relation["nearest"].append(
            _reading_alternative("nearest", n, {"axis": (n.get("relaxation") or {}).get("axis")})
        )
    if alternate := nd.get("alternate_match"):
        reason = (alternate.get("resolved") or {}).get("basis")
        by_relation["alternate"].append(
            _reading_alternative("alternate", alternate, {"reason": reason})
        )
    record = res.get("scope_choices") or {}
    for choice in record.get("choices") or []:
        settled = _settled(choice, record.get("entries") or [])
        options = choice.get("options") or []
        bindings = [option["binding"] for option in options]
        axis = public_axis(choice["axis"])
        for option in options:
            active = option.get("option_id") == choice.get("active")
            scope.setdefault(choice["axis"], []).append(
                _compact(
                    {"relation": "scope", "axis": axis, "label": option.get("label")}
                    | {"id": public_option(option["option_id"]), "active": active}
                    | (settled if active else {})
                    | _scope_option(option, bindings, active, base_id, base, base_document)
                )
            )
    sources = p.get("sources") or []
    active_listed = any(source.get("current") for source in sources)
    asked_span = _asked_span(res, base)
    for source in sources:
        alternative = _source_alternative(source, base_id, edit_base, active_listed=active_listed)
        if alternative is not None:
            active_listed |= alternative["active"]
            if alternative["available"] and not alternative["active"]:
                _put(alternative, "years", _partial_years(source, asked_span))
            scope.setdefault("source", []).append(alternative)
    out: list[dict] = []
    truncated = False
    for relation, items in by_relation.items():
        truncated |= len(items) > ALTERNATIVE_CAPS[relation]
        out += items[: ALTERNATIVE_CAPS[relation]]
    for axis, items in scope.items():
        cap = None if axis in SCOPE_AXES else ALTERNATIVE_CAPS["scope"]
        truncated |= cap is not None and len(items) > cap
        items.sort(key=lambda a: not a.get("active"))
        out += items[:cap]
    return out, truncated


def _unit_alternatives(
    res: Mapping[str, Any],
    base_id: str | None,
    base: Mapping[str, Any] | None,
    edit_base: Mapping[str, Any] | edits.EditRefused,
) -> list[dict[str, Any]]:
    """The part's options on the unit axis, as `scope` alternatives: the unit it serves,
    active, and every other unit its binding can serve, in this order:

    - every price basis of `price_bases` a unit request reaches, in the served currency;
    - every `unit` entry of `alternative_measures`, a definition counted in another unit;
    - every currency of `unit_conversion.role_currencies`, the national currency of an
      entity the part binds, at every price basis that currency converts.

    A price or currency row states the definition's `unit` member: `currency`, `prices`,
    and at constant prices the base year a question that names none takes
    (`conversion.settled_base_year`). Every row is available with the edit route 5 stores, else unavailable with
    the code and cause route 5, or a build of the edit, refuses it with (`_conversion_choice`,
    `_switch`). A row covers the years its conversion states (`years`) where they are fewer
    than the part serves, and names the dataset's years its rates lack (`years_without_rate`).
    Every row whose label is built from a unit (`unit_label`) states that unit and its noun
    as `params.unit` (`_with_unit`), the served one included. A row of another definition,
    labelled by it, and a served unit whose price basis is unknown, labelled by its name,
    state none. A part with no other unit does not list its served one.

    The served row states `settled_by` (`_unit_settled_by`): `asked` where the question's
    words fixed the price basis, else the default a rule axis's active option states."""
    unit = (res.get("facets") or {}).get("unit") or {}
    conversion = res.get("unit_conversion") or {}
    currencies = {c["code"]: c for c in conversion.get("currencies") or [] if c.get("code")}
    served = unit_in_force(
        (base or {}).get("unit"),
        role_currencies=conversion.get("role_currencies") or {},
        facet_currency=unit.get("currency"),
        served_prices=next(
            (r["prices"] for r in res.get("price_bases") or [] if r.get("via") == "served"),
            None,
        ),
    )
    served_code, served_prices = served.get("currency"), served.get("prices")
    window = (res.get("download") or {}).get("window") or (res.get("coverage") or {}).get("window")
    rows: list[dict[str, Any]] = []

    def price_row(code: str, prices: str) -> None:
        currency = currencies.get(code) or {}
        years = currency.get(f"{prices}_shown", currency.get(f"{prices}_years"))
        target: dict[str, Any] = {"currency": code, "prices": prices}
        if prices == "constant":
            if not (accepted := currency.get("base_years")):
                return
            target["base_year"] = settled_base_year(accepted, conversion["default_base_year"])
        if years is None or (code, prices) == (served_code, served_prices):
            return
        noun = currency.get("noun") or code
        unrated = currency.get(f"{prices}_unrated") or []
        choice = _conversion_choice(base_id, edit_base, target, years=years, unrated=unrated)
        rows.append(
            _compact(
                {"relation": "scope", "axis": "unit"}
                | {"label": unit_label(target, noun), "active": False}
                | _with_unit(choice, target, noun)
                | {"years": _fewer_years(years, window)}
                | {"years_without_rate": [list(run) for run in edits.year_runs(unrated)] or None}
            )
        )

    for route in res.get("price_bases") or []:
        if route.get("via") == "unit_request" and isinstance(served_code, str):
            price_row(served_code, route["prices"])
    for m in res.get("alternative_measures") or []:
        if m.get("axis") == "unit":
            document = _named_definition(m["definition"])[1]
            rows.append(
                _compact(
                    {"relation": "scope", "axis": "unit", "label": m.get("label")}
                    | {"active": False}
                    | _switch(base_id, edit_base, document)
                )
            )
    for code in dict.fromkeys((conversion.get("role_currencies") or {}).values()):
        if code != served_code:
            for prices in ("current", "constant"):
                price_row(code, prices)
    if not rows:
        return []
    noun = (currencies.get(served_code) or {}).get("noun") if served_code else None
    known = noun and served_prices and (served_prices == "current" or "base_year" in served)
    label = unit_label(served, noun) if known else unit.get("label")
    if label:
        active = {"relation": "scope", "axis": "unit", "label": label}
        state = {"active": True, "settled_by": _unit_settled_by(unit), "available": True}
        rows.insert(0, active | (_with_unit(state, served, noun) if known else state))
    return rows


def _unit_settled_by(facet: Mapping[str, Any]) -> str:
    """What settled the served unit, as the `settled_by` of the unit axis's active option:
    `asked` where the unit facet's `request_basis` records the price basis as named by the
    question (`bound`), else the default a rule axis states (`_settled_by`). A currency the
    question names leaves the price basis open, so "in euros" alone is not `asked`."""
    bound = (facet.get("request_basis") or {}).get("prices") == "bound"
    return _settled_by("explicit" if bound else "default")


def unit_in_force(
    stated: Mapping[str, Any] | None,
    *,
    role_currencies: Mapping[Any, str],
    facet_currency: str | None,
    served_prices: str | None,
) -> dict[str, Any]:
    """The unit a part serves, as route 4's active unit option and route 7's `active` state
    it: `currency` an ISO 4217 code, `prices` and, at constant prices, `base_year`.

    A definition that states its unit (`stated`, its `unit` member, which states `prices`
    and, at constant prices, `base_year`) serves that unit. A currency it states as a role's
    national currency is the code the conversion gives that role (`role_currencies`, keyed
    by engine role). A role without a currency in the conversion leaves `currency` absent. A
    definition that states no unit serves the unit facet's currency (`facet_currency`) at
    the price basis the part serves (`served_prices`). A member neither states is absent."""
    if stated:
        unit = {key: stated[key] for key in ("prices", "base_year") if key in stated}
        code = stated.get("currency")
        if isinstance(code, Mapping):
            engine = ENGINE_ROLES.get(code.get("role"))
            code = role_currencies.get(engine) if engine else None
        return unit | ({"currency": code} if isinstance(code, str) else {})
    unit = {"currency": facet_currency, "prices": served_prices}
    return {key: value for key, value in unit.items() if value is not None}


def _with_unit(option: dict[str, Any], unit: Mapping[str, Any], noun: str) -> dict[str, Any]:
    """`option` with `params.unit`: the definition's `unit` member `unit` (`currency`,
    `prices` and, at constant prices, `base_year`) and the `noun` its label is built from
    (`unit_label`), beside any refusal's `cause`."""
    stated = {key: unit[key] for key in ("currency", "prices", "base_year") if key in unit}
    return option | {"params": (option.get("params") or {}) | {"unit": stated | {"noun": noun}}}


def unit_label(unit: Mapping[str, Any], noun: str) -> str:
    """A unit as a reader names it: "Current US dollars", "Constant 2022 US dollars"."""
    if unit["prices"] == "constant":
        return f"Constant {unit['base_year']} {noun}"
    return f"Current {noun}"


def _fewer_years(years: Mapping[str, Any], window: Mapping[str, Any] | None) -> list | None:
    """The span `years` as the `years` of an option, `None` where it covers the part's
    `window` or no window is known."""
    span = [years["start_year"], years["end_year"]]
    if not window or span == [window.get("start_year"), window.get("end_year")]:
        return None
    return [span]


def _unit_choice(
    base_id: str | None,
    base: Mapping[str, Any] | edits.EditRefused,
    unit: Mapping[str, Any],
) -> dict[str, Any]:
    """An option that states `unit` on dataset `base_id`, whose public definition is `base`
    (or the refusal route 5 answers every edit of it with, `_edit_base`). The option is
    available with the edit route 5 stores, else unavailable with the code route 5 refuses
    it with and, where the refusal gives one, its cause in `params` (`edits.unit_edit`)."""
    if not base_id:
        return {"available": False, "reason": "dataset_unknown"}
    return _checked(edits.unit_edit(base_id, base, unit))


def _conversion_choice(
    base_id: str | None,
    base: Mapping[str, Any] | edits.EditRefused,
    unit: Mapping[str, Any],
    *,
    years: Mapping[str, Any],
    unrated: Collection[int],
) -> dict[str, Any]:
    """`_unit_choice` for a unit the part converts to over `years`, whose rates lack the years
    `unrated` of the dataset. Its edit is one a build accepts (`edits.conversion_edit`)."""
    if not base_id or not unrated:
        return _unit_choice(base_id, base, unit)
    span = (years["start_year"], years["end_year"])
    return _checked(edits.conversion_edit(base_id, base, unit, years=span, unrated=unrated))


def _checked(edit: dict[str, Any] | edits.EditRefused) -> dict[str, Any]:
    """An option with `edit`: available with it, else unavailable with the refusal's
    code and, where it gives one, its cause in `params`."""
    if not isinstance(edit, edits.EditRefused):
        return {"available": True, "edit": edit}
    refused: dict[str, Any] = {"available": False, "reason": edit.code}
    if edit.cause is not None:
        refused["params"] = {"cause": edit.cause}
    return refused


def _edit_base(
    base: Mapping[str, Any] | None,
    document: Mapping[str, Any] | None,
    dataset_id: str | None,
) -> Mapping[str, Any] | edits.EditRefused:
    """What an edit of the part's dataset `dataset_id` applies to: its public definition
    `base`, else the refusal route 5 answers every edit of the engine identity `document`
    with (`edits.public_or_refusal`, under the id the part names), `dataset_unknown` where
    the part names no identity."""
    if base is not None:
        return base
    if document is None:
        return edits.EditRefused("dataset_unknown")
    return edits.public_or_refusal(document, dataset_id=dataset_id)


def _settled(choice: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What settled `choice`'s active option, as `settled_by`, and the concept of the entry
    that settled it. A described dataset's default is the option the dataset has (`held`)."""
    settled_by = _settled_by(choice.get("provenance") or "default")
    concept = next(
        (
            entry.get("concept")
            for entry in entries
            if entry.get("axis") == choice.get("axis")
            and entry.get("option_id") == choice.get("active")
        ),
        None,
    )
    return {"settled_by": settled_by, "concept": concept}


def _settled_by(provenance: str) -> str:
    """A scope provenance as `settled_by` (`_SETTLED_BY`). A described dataset's default is
    the option the dataset has (`held`)."""
    settled_by = _SETTLED_BY.get(provenance, "assumed")
    return "held" if settled_by == "assumed" and _DESCRIBED.get() else settled_by


def _scope_option(
    option: Mapping[str, Any],
    bindings: Sequence[Mapping[str, Any]],
    active: bool,
    base_id: str | None,
    base: dict | None,
    document: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Whether a scope option serves, why not, and its ready edit when it is not active. The ready edit is the
    `set` and `clear` of a binding the definition states (`edits.option_edit`, among the
    `bindings` of every option of the axis). Otherwise, for an
    option the answer calls available, it is the edit that switches it on by its id where route 5
    compiles and stores it (`edits.options_edit`). An option route 5 refuses is unavailable
    with the compile's reason, so every available option that is not active has its edit."""
    availability = option.get("availability") or {}
    out: dict[str, Any] = {
        "available": availability.get("status") != "unavailable",
        "reason": availability.get("code"),
        "params": public_params(availability.get("detail") or {}, "entry"),
        "years": [list(span) for span in availability.get("years") or ()],
    }
    if active or not base_id:
        return out
    if edit := edits.option_edit(base_id, base, option["binding"], bindings):
        return out | {"edit": edit}
    if not out["available"] or document is None:
        return out
    checked = edits.options_edit(base_id, document, option["option_id"])
    if isinstance(checked, str):
        return {"available": False, "reason": checked}
    return out | {"edit": checked}


def _reading_alternative(relation: str, spec: Mapping[str, Any], extra: dict) -> dict:
    res = spec.get("resolved") or {}
    sentence = res.get("rendered_sentence")
    label = res.get("measure_label") or (res.get("shape") or {}).get("label") or sentence
    return _compact(
        {"relation": relation, "label": label, "sentence": sentence}
        | extra
        | {"dataset": dataset_ref(_named(spec)[0])}
    )


def _prime_switches(
    parts: Iterable[tuple[Mapping[str, Any] | None, Sequence[Mapping[str, Any]]]],
) -> None:
    """Read in one batch every graph node the checks of the source switches of `parts` read
    (`_source_alternative`), so an answer asks the graph for them once however many parts and
    sources it has. A part is its public definition, `None` where route 5 refuses every edit
    of it, and its sources."""
    nodes = [
        ref
        for base, sources in parts
        if base is not None
        for source in sources
        if not source.get("current") and (identity := source.get("identity"))
        for ref in edits.switched_nodes(base, identity)
    ]
    if nodes:
        edit_checks.prime(nodes, aliases=runtime.runtime_rules().aliases)


def _asked_span(
    res: Mapping[str, Any], base: Mapping[str, Any] | None
) -> tuple[int | None, int | None]:
    """The first and last year a part asks for: those its range states, else those it serves. A
    latest window has no first year, since a source with a newer year serves it as well."""
    window, served = (base or {}).get("window") or {}, _coverage(res) or {}
    if window.get("kind") == "latest":
        return None, served.get("to")
    asked = window if window.get("kind") == "range" else {}
    return asked.get("from") or served.get("from"), asked.get("to") or served.get("to")


def _partial_years(
    source: Mapping[str, Any], asked: tuple[int | None, int | None]
) -> list[list[int]]:
    """The years a source holds, where they leave out a year the part asks for."""
    if (years := source.get("years")) is None:
        return []
    (start, end), first, last = asked, years["first"], years["last"]
    short = (start is not None and first > start) or (end is not None and last < end)
    return [[first, last]] if short else []


def _source_alternative(
    source: Mapping[str, Any],
    base_id: str | None,
    base: Mapping[str, Any] | edits.EditRefused,
    *,
    active_listed: bool,
) -> dict | None:
    """A source of the part as a `scope` alternative on the `source` axis, `base` the part's
    public definition or the refusal route 5 answers every edit of it with (`_edit_base`).
    The current row is the one active option. An offered row that is not current has
    the identity the part reads from it (`PartSource.identity`). Its alternative has
    one action. Where reading from it keeps the family and the measure, it is the edit that turns
    the part's definition into that identity (`_switch`). Where it changes them
    (`_NEW_QUESTION`), it is the dataset the identity mints (`_source_dataset`). An offered row
    route 5 or the identity rules refuse is unavailable with the refusal's code and cause
    (`_switch`). A row whose identity is the part's definition reads the same dataset as
    the active row: it is `None` once an active row is listed (`active_listed`), and the
    active row otherwise."""
    current = bool(source.get("current"))
    identity = source.get("identity") if not current else None
    action: dict[str, Any] = {"available": current or source.get("status") == "offered"}
    if base_id and identity:
        target = edits.public_of(identity)
        if target is not None and target == base:
            if active_listed:
                return None
            current = True
            action = {"available": True}
        elif (
            not isinstance(base, edits.EditRefused)
            and target is not None
            and any(base.get(member) != target.get(member) for member in _NEW_QUESTION)
        ):
            action |= _source_dataset(identity)
        else:
            switched = _switch(base_id, base, identity)
            action |= switched if action["available"] else {"edit": switched.get("edit")}
    key = source.get("key")
    return _compact(
        {"relation": "scope", "axis": "source", "label": source.get("label")}
        | {"node": key if key and key != "default" else None, "active": current}
        | {"reason": source.get("reason")}
        | {"about": _source_about(source, base, identity)}
        | {"caveats": source.get("caveats")}
        | action
    )


def _source_about(
    source: Mapping[str, Any],
    base: Mapping[str, Any] | edits.EditRefused,
    identity: Mapping[str, Any] | None,
) -> str | None:
    """What the figures of an offered source measure and count, where the part's do not: the measure
    ("gross disbursements"), then what of a provider's aid it counts ("bilateral flows only"), as a
    change from DAC1's total ODA to the CRS leaves out the core contributions to multilateral
    organisations. `base` is the part's public definition and `identity` the source's."""
    measure = source.get("measure_label") if source.get("measure_differs") else None
    target = edits.public_of(identity) if identity else None
    counted = provider_scope_words(target) if target is not None else None
    if not isinstance(base, edits.EditRefused) and counted == provider_scope_words(base):
        counted = None
    if measure and target and (target.get("facets") or {}).get("provenance") in DECLARED_COMPOSITES:
        # The measure of a source made of several tables says what it counts.
        counted = None
    return "; ".join(each for each in (measure, counted) if each) or None


_NEW_QUESTION = ("family", "shape")
"""The public definition members whose change makes a source switch another dataset, the
family and the shape."""


def _switch(
    base_id: str | None,
    base: Mapping[str, Any] | edits.EditRefused,
    document: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """An option that turns dataset `base_id`, whose public definition is `base` (or the
    refusal route 5 answers every edit of it with, `_edit_base`), into the engine identity
    `document`. The option is available with the edit route 5 stores, else unavailable with
    the code route 5 refuses it with and, where the refusal gives one, its cause in `params`
    (`edits.edit_to`)."""
    if not base_id or document is None:
        return {"available": False, "reason": "dataset_unknown"}
    return _checked(edits.edit_to(base_id, base, document))


def _source_dataset(identity: Mapping[str, Any]) -> dict[str, Any]:
    """The `dataset` member naming the id that `identity`, a source row's identity document,
    mints. The id and the definition it hashes, the registry form of `identity`, go into the
    projection's map so route 4 stores its row. A document the identity rules refuse is
    unavailable with the rules' category."""
    try:
        recomputed = recompute_identity(identity)
    except IdentityError as refused:
        return {"available": False, "reason": refused.category}
    if (named := _NAMED.get()) is not None:
        hashed = identity
        if identity.get("identity_version") == 2:
            hashed = json.loads(recomputed.identity_bytes)
        named.put(recomputed.spec_id, hashed)
    return {"dataset": dataset_ref(recomputed.spec_id)}


# ---------------------------------------------------------------- refusals


def _names_role_set(nd: Mapping[str, Any]) -> bool:
    """Whether the refusal `nd` names a set by a role word that its data does not mark
    ("donors"). Its sentence says which places to name, and that question may be answered."""
    return nd["reason"] == "entity_role_not_admitted" and any(
        (named := whole_set(term)) is not None and named.role is not None
        for term in nd.get("entity_terms") or []
    )


_PLACE_REASONS = frozenset({"entity_not_resolved", "entity_role_not_admitted"})


def _no_data_refusal(
    nd: Mapping[str, Any],
    part_alternatives: list[dict],
    base: Mapping[str, Any] | None,
    *,
    unsearched: bool,
) -> dict[str, Any]:
    """A no_data refusal: its alternatives are the edits and new questions that change the
    reading, its detail and `params.elected_count` state the readings DFO elected, and its
    `next` names a dataset that serves when one does. Its code is the reason, except that a
    gate refines `no_observations`: there the code is the gate the elected reading failed
    (`refusal_code`). The readings with data are the part's `nearest` and `alternate`
    alternatives (`part_alternatives`). A refusal with readings or edits is fixed by
    choosing one. A unit alternative's edit replaces the currency of `base`'s unit, the
    elected reading's public definition, and leaves the rest. It is offered where route 5
    stores it (`_unit_choice`). A choice no route 4 body states is named in the detail
    (`_left_out`), which then says nothing of other datasets, since the choice may serve. So
    does a conversion the tables cannot make (`_rate_gap`), since the same rows serve in
    another unit, with the cause and the base years that work in `params`. So
    does a set named by a role word (`_names_role_set`), a ratio refused for the party it
    divides by, whose alternatives ask what is held,
    and a part whose search left a data source out (`unsearched`), whether it did not finish
    (`_unfinished`), failed (`NoData.source_unsearched`) or the UN System Data Commons refused
    it."""
    readings = [a for a in part_alternatives if a["relation"] in ("nearest", "alternate")]
    flagged = nd.get("flagged_match") or {}
    base_id = flagged.get("spec_id")
    alternatives: list[dict[str, Any]] = []
    left_out: list[str] = []
    for option in nd.get("options") or []:
        if (alternative := _option(option)) is not None:
            alternatives.append(alternative)
        else:
            left_out.append(option["label"])
    for unit in nd.get("unit_alternatives") or []:
        if base is not None and isinstance(unit.get("currency"), str):
            stated = dict(base.get("unit") or {}) | {"currency": unit["currency"]}
            if edit := _unit_choice(base_id, base, stated).get("edit"):
                alternatives.append({"relation": "edit", "label": unit["label"], "edit": edit})
    serving = [a["dataset"]["id"] for a in readings if a.get("dataset")]
    sentences = []
    # 0 where the part is shown without its figures (`withheld_fields`): the count is theirs.
    if count := nd.get("elected_count"):
        noun = "reading" if count == 1 else "readings"
        sentences.append(f"DFO elected {count} {noun}.")
    gap = _rate_gap(nd)
    if message := gap or nd.get("message"):
        sentences.append(message)
    places = [a["label"] for a in alternatives] if nd["reason"] in _PLACE_REASONS else []
    if left_out:
        sentences.append(_left_out(left_out))
    elif places:
        sentences.append(f"You can ask for {' or '.join(dict.fromkeys(places))} instead.")
    elif not (
        serving
        or gap
        or unsearched
        or (alternatives and nd["reason"] == "denominator_not_available")
        or _names_role_set(nd)
    ):
        sentences.append("No other dataset serves this.")
    code = refusal_code(nd)
    refusal: dict[str, Any] = {
        "code": code,
        "action": _action(code),
        "detail": " ".join(sentences),
    }
    params = {"elected_count": count} if count else {}
    if gap:
        params |= _rate_gap_params(nd)
    _put(refusal, "params", params)
    _put(refusal, "alternatives", alternatives)
    if serving:
        href = f"/v2/datasets/{serving[0]}"
        refusal["next"] = [{"method": "GET", "href": href}]
    return refusal


_GAP_CAUSES = {
    "deflator_missing": "No deflator covers these figures at this base year.",
    "base_year_projected": "The deflators for this base year are projections.",
    "currency_unmapped": "The places of this data have no single national currency on record.",
}


def _rate_gap(nd: Mapping[str, Any]) -> str | None:
    """What a `rate_coverage_gap` refusal lacks, in words: the rate and its years, or the
    deflators, then what converts instead (`_converts_instead`). None for any other
    refusal. The cause names its first years alone, and the rest are those the tables lack
    (`RateGap.unrated`), stated where they hold every year the cause names."""
    cause, gap = nd.get("cause") or {}, nd.get("rate_gap") or {}
    if nd.get("reason") != "rate_coverage_gap" or not cause:
        return None
    if cause["code"] == "rate_missing":
        lacking: dict[str, list[int]] = {}
        for key in cause.get("entities") or []:
            unit, _, year = key.partition("@")
            if year.isdigit():
                lacking.setdefault(unit.removeprefix("Currency"), []).append(int(year))
        cut = bool(cause.get("truncated"))
        unrated = gap.get("unrated") or {}
        if cut and all(
            set(years) <= set(unrated.get(code) or ()) for code, years in lacking.items()
        ):
            lacking, cut = {code: list(years) for code, years in unrated.items()}, False
        named = [
            f"{currency_noun(code, label=None)} in "
            + join_labels([_span(first, last) for first, last in edits.year_runs(years)])
            for code, years in lacking.items()
        ] + (["other years"] if cut else [])
        text = f"There is no exchange rate for {join_labels(named)}." if lacking else ""
    else:
        text = _GAP_CAUSES.get(cause["code"], "")
    text = text or "The conversion tables do not cover these figures in this unit."
    return " ".join([text, *_converts_instead(gap)])


def _converts_instead(gap: Mapping[str, Any]) -> list[str]:
    """The sentences on what converts where a unit request is refused (`RateGap`): at constant
    prices the base years nearest to the one asked at which the same rows convert
    (`nearest_base_years`), or that none does, then the narrower window that converts."""
    out = []
    if (base_years := gap.get("accepted")) is not None:
        if years := nearest_base_years(base_years, gap["asked"]):
            named = " or ".join(map(str, years))
            return [f"Constant prices in this currency work with base year {named}."]
        out.append("No base year converts these figures in this currency.")
    if window := gap.get("window"):
        year = gap.get("window_base_year")
        at = f", with base year {year}" if year is not None else ""
        out.append(f"The years {_span(*window)} convert{at}.")
    return out


def _rate_gap_params(nd: Mapping[str, Any]) -> dict[str, Any]:
    """The `params` of a refusal `_rate_gap` words: what the conversion lacks, and at constant
    prices every base year that converts the same rows, as spans (`edits.year_spans`)."""
    params: dict[str, Any] = {"cause": nd["cause"]["code"]}
    if (base_years := (nd.get("rate_gap") or {}).get("accepted")) is not None:
        params["base_years"] = edits.year_spans(base_years)
    return params


def rate_gap_facts(nd: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The detail and `params` of the v1 `no_data` member `nd`, where the conversion tables
    lack what its unit reads. None for any other refusal."""
    return None if (text := _rate_gap(nd)) is None else (text, _rate_gap_params(nd))


def refusal_code(nd: Mapping[str, Any]) -> str:
    """The refusal code of a v1 `no_data` member: its gate where the gate refines
    `no_observations`, else its reason. A gate beside another reason, such as
    `no_matching_slice`, leaves that reason the code."""
    reason = nd["reason"]
    if reason == "no_observations" and (gate := nd.get("gate")):
        return gate
    return reason


def _left_out(labels: Sequence[str]) -> str:
    """The sentence naming the choices of a refusal that have no alternative, because no
    route 4 body states the rest of the part with them (`_option`)."""
    noun, them = ("choice", "it") if len(labels) == 1 else ("choices", "them")
    return (
        f"{len(labels)} {noun} left out, because a request in parts cannot state the rest of "
        f"the question with {them}: {', '.join(labels)}. Ask the question again and name one."
    )


def _option(option: Mapping[str, Any]) -> dict[str, Any] | None:
    """A re-ask of a no_data part as an `edit` alternative whose `ask` is the v2 request, or
    `None` for a re-ask that no route 4 body states."""
    data_query = ParsedInput.model_validate(option["data_query"])
    try:
        ask = request_map.ask_body(data_query)
    except request_map.NotAskable:
        return None
    return {"relation": "edit", "label": option["label"], "ask": ask}


# ---------------------------------------------------------------- helpers


def _compact(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """`mapping` without members that have no value: `None`, an empty string or an empty
    list or object. `False` and zero are values."""
    return {k: v for k, v in mapping.items() if v is not None and v != "" and v != [] and v != {}}


def _put(target: dict[str, Any], key: str, value: Any) -> None:
    if value is not None and value != "" and value != [] and value != {}:
        target[key] = value
