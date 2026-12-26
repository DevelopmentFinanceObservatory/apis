"""`scripts/replay_v1_v2.py`: the verdict on a pair, the approved list, and a two-case slice
replayed through both routes from a bank recorded over the offline fakes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts.consumer_equality import CAPS, load_register
from scripts.project_consumer_fixtures import route_7_calls
from scripts.replay_v1_v2 import (
    APPROVED,
    CHECKS,
    KEY_RELATIONS,
    CaseBank,
    Entry,
    _CaseStore,
    bound_requests,
    differences,
    failures,
    judge,
    load_approved,
    mapping,
    may_differ,
    measure_named_by_query,
    measure_named_check,
    replay,
    report,
    route_7_differences,
    row_counts,
)
from scripts.replay_v1_v2 import _route_7_pages as route_7_pages
from search.eval.bank import Bank, BankError
from tests.scripts.replay_v2_app_probe import offline_app
from tests.version_2 import version_2

_ENTRY = Entry(
    id="example",
    kind="row",
    names=frozenset({"NoData.message"}),
    v1_part="no_data",
    v2_part="no_data",
    v1_only="*",
    v2_only="*",
    check="contained",
    reason="",
)


def _pair(message: str, detail: str, status: str = "no_data") -> tuple[dict, dict]:
    v1 = {"kind": "resolution", "parts": [{"status": status, "no_data": {"message": message}}]}
    v2 = {
        "status": status,
        "parts": [{"index": 0, "status": status, "refusal": {"detail": detail}}],
    }
    return v1, v2


@pytest.mark.parametrize(
    ("pair", "verdict", "entries"),
    [
        (_pair("No data.", "No data."), "identical", []),
        (_pair("No data.", "No data. Try another."), "approved", ["example"]),
        (_pair("No data.", "No data. Try another.", "definite"), "unapproved", []),
        (_pair("No data.", "Nothing here."), "unapproved", []),
    ],
    ids=["identical", "approved", "outside-its-parts", "failing-its-check"],
)
def test_a_difference_is_approved_only_by_an_entry_naming_its_member_and_parts(
    pair, verdict, entries
):
    judged = judge(*pair, [_ENTRY])
    assert (judged.verdict, judged.entries) == (verdict, entries)
    if verdict == "unapproved":
        assert [d["name"] for d in judged.unapproved] == ["NoData.message"]


def _gate(gate: str | None, code: str) -> tuple[dict, dict]:
    nd = {"reason": "no_observations"} | ({"gate": gate} if gate else {})
    return {"parts": [{"no_data": nd}]}, {"parts": [{"refusal": {"code": code}}]}


def _units(currency: object, alternative: dict, *, flagged: bool = True) -> tuple[dict, dict]:
    nd = {"unit_alternatives": [{"currency": currency, "label": "recipient"}]}
    if flagged:
        nd["flagged_match"] = {"spec_id": "s"}
    alternative = {"relation": "edit", "label": "recipient's currency"} | alternative
    return {"parts": [{"no_data": nd}]}, {"parts": [{"refusal": {"alternatives": [alternative]}}]}


def _years(start: str, end: str, first: int, last: int) -> tuple[dict, dict]:
    dates = {"data_date_range": {"start": start, "end": end}}
    v1 = {"parts": [{"spec": {"resolved": {"stat_vars": dates}}}]}
    return v1, {"parts": [{"coverage": {"from": first, "to": last}}]}


_ISO_EDIT = {"edit": {"base": "s", "set": {"unit": {"currency": "EUR"}}}}
_USD_BOTH = {
    "code": "USD",
    "current_years": {"start_year": 2000, "end_year": 2024},
    "constant_years": {"start_year": 2000, "end_year": 2024},
    "base_year_min": 2000,
    "base_year_max": 2024,
}


def _bases(conversion: dict | None, *rows: dict) -> tuple[dict, dict]:
    """A part served in current US dollars whose Spec reaches constant prices by unit
    request, beside its v2 unit rows `rows`."""
    resolved: dict = {
        "facets": {"unit": {"currency": "USD"}},
        "price_bases": [
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "unit_request"},
        ],
    }
    if conversion is not None:
        resolved["unit_conversion"] = conversion
    alternatives = [{"relation": "scope", "axis": "unit"} | row for row in rows]
    return {"parts": [{"spec": {"resolved": resolved}}]}, {
        "parts": [{"alternatives": alternatives}]
    }


_CONVERTS = {"currencies": [_USD_BOTH], "default_base_year": 2024}
_REFUSED = {"label": "Constant 2024 US dollars", "available": False, "reason": "no_family"}


@pytest.mark.parametrize(
    ("check", "pair", "passes"),
    [
        ("gate_code", _gate("no_member_has_data_at_place", "no_member_has_data_at_place"), True),
        ("gate_code", _gate("no_member_has_data_at_place", "no_observations"), False),
        ("gate_code", _gate(None, "no_observations"), False),
        ("unit_choices", _units({"role": "destination"}, {"ask": {"question": "q"}}), True),
        ("unit_choices", _units({"role": "destination"}, _ISO_EDIT), False),
        ("unit_choices", _units("EUR", _ISO_EDIT), True),
        ("unit_choices", _units("EUR", {"ask": {"question": "q"}}), False),
        ("unit_choices", _units("EUR", {"ask": {"question": "q"}}, flagged=False), True),
        ("years", _years("2012-03", "2025-03", 2012, 2025), True),
        ("years", _years("2012-03", "2025-03", 2012, 2024), False),
        ("unit_basis_unserved", _bases(None), True),
        ("unit_basis_unserved", _bases(_CONVERTS), False),
        ("unit_basis_unserved", _bases(_CONVERTS, _REFUSED), True),
        ("unit_basis_unserved", _bases(_CONVERTS, _REFUSED | {"label": "Current euros"}), False),
    ],
    ids=[
        "gate-is-code",
        "gate-not-code",
        "no-gate",
        "role-ask",
        "role-edit",
        "iso-edit",
        "iso-ask-with-reading",
        "iso-ask-without-reading",
        "same-years",
        "wrong-year",
        "basis-not-converted",
        "basis-converted-and-not-offered",
        "basis-refused-by-route-5",
        "another-unit-refused",
    ],
)
def test_a_named_check_passes_only_the_difference_its_entry_states(check, pair, passes):
    assert CHECKS[check]({}, *pair) is passes


_REGISTER = {row["member"]: row for row in load_register()}


def _sources(count: int, shown: int) -> tuple[dict, dict]:
    keys = [f"provenance/S{i}" for i in range(count)]
    v1 = {"parts": [{"sources": [{"key": k} for k in keys]}]}
    alternatives = [{"relation": "scope", "axis": "source", "node": k} for k in keys[:shown]]
    return v1, {"parts": [{"alternatives": alternatives}]}


def _axis(values: list[str], shown: list[str]) -> tuple[dict, dict]:
    fact = {"property": "sector", "varies": True, "values": [{"value": {"ref": v}} for v in values]}
    v1 = {"parts": [{"spec": {"resolved": {"open_axis_facts": [fact]}}}]}
    axis = {"axis": "sector", "values": [{"value": v} for v in shown]}
    return v1, {"parts": [{"open_axes": [axis]}]}


def _spec_sentence(
    spec: str, *, departure: str = "Shown as members.", clause_first: bool = False
) -> tuple[dict, dict]:
    """A definite part whose Spec states `spec` and whose v2 sentence states "GDP of Kenya."
    closed by a departure and an assumptions clause; the v1 part departs with `departure`
    and assumes every donor, twice. `clause_first` puts the assumptions before the
    departure."""
    closing = [
        {"kind": "text", "text": " Shown as members.", "segment": "departure"},
        {"kind": "text", "text": " Assumed: every donor.", "segment": "assumption"},
    ]
    tokens = [
        {"kind": "text", "text": "GDP of ", "segment": "heading"},
        {"kind": "place", "text": "Kenya", "segment": "heading"},
        {"kind": "text", "text": ".", "segment": "heading"},
        *(closing[::-1] if clause_first else closing),
    ]
    v1_part = {
        "status": "definite",
        "spec": {"resolved": {"rendered_sentence": spec}},
        "departures": [{"text": departure}],
        "assumptions": [{"text": "every donor"}, {"text": "every donor"}],
    }
    sentence = "".join(t["text"] for t in tokens)
    v2_part = {"index": 0, "status": "definite", "sentence": sentence, "tokens": tokens}
    return {"kind": "resolution", "parts": [v1_part]}, {"parts": [v2_part]}


def _folded(stated: str) -> tuple[dict, dict]:
    """Two definite parts on one Spec, the second folded into the first: v1's envelope plan
    states the heading and the first part's departure once, and each v2 part closes with a
    departure, the second's asking for `stated` disbursements."""
    heading = [_text("Aid to Kenya.", None)]
    gross = "You asked for gross disbursements."
    plan = [*heading, _text(" ", 0, "departure"), _text(gross, 0, "departure")]

    def part(departure: str) -> dict:
        return {"status": "definite", "departures": [{"text": departure}]}

    def tokens(departure: str) -> dict:
        closing = {"kind": "text", "segment": "departure", "text": f" {departure}"}
        heading = {"kind": "text", "segment": "heading", "text": "Aid to Kenya."}
        return {"status": "definite", "dataset": {"id": "d"}, "tokens": [heading, closing]}

    net = "You asked for net disbursements."
    v1 = {"sentence_plan": plan, "parts": [part(gross), part(net)]}
    return v1, {"parts": [tokens(gross), tokens(f"You asked for {stated} disbursements.")]}


def _echoed(
    question: str, *, raw_query: str | None = None, parsed: bool = True
) -> tuple[dict, dict]:
    """A v1 answer to the parsed parts "aid" and "ODA", or to the free text "aid to Kenya",
    whose source requests echo `raw_query` (the posted raw query when None), beside a v2
    answer stating `question`."""
    posted = "parsed: aid; ODA" if parsed else "aid to Kenya"
    echo = {"entry_path": "parsed" if parsed else "raw_text", "raw_query": posted}
    sources = [{"request": {"raw_query": raw_query or posted}}]
    parts = [{"status": "definite", "variable_text": t, "sources": sources} for t in ("aid", "ODA")]
    return {"query_echo": echo, "parts": parts}, {"question": question, "parts": []}


def _terms(detail: str) -> tuple[dict, dict]:
    v1 = {"parts": [{"no_data": {"entity_terms": ["Atlantis"]}}]}
    return v1, {"parts": [{"refusal": {"detail": detail}}]}


def _catalogue(href: str) -> tuple[dict, dict]:
    v1 = {"kind": "catalogue", "scope": {"place": {"ref": "country/KEN", "label": "Kenya"}}}
    refusal = {"code": "catalogue_question", "next": [{"href": href}]}
    return v1, {"refusal": refusal, "parts": []}


def _rows(download: int | None, observations: int, rows: int) -> tuple[dict, dict]:
    resolved: dict = {"coverage": {"observation_count": observations}}
    if download is not None:
        resolved["download"] = {"rows": download}
    return {"parts": [{"spec": {"resolved": resolved}}]}, {"parts": [{"coverage": {"rows": rows}}]}


def _served(*sources: tuple[str, str]) -> tuple[dict, dict]:
    facets = {"provenance": {"ref": "provenance/DAC2a"}}
    names = [{"kind": "source", "node": node, "origin": origin} for node, origin in sources]
    return {"parts": [{"spec": {"resolved": {"facets": facets}}}]}, {"parts": [{"names": names}]}


def _declined(reason: str, code: str) -> tuple[dict, dict]:
    v1 = {"kind": "declined", "reason": reason, "scope": {"place": {"ref": "country/MWI"}}}
    return v1, {"status": "declined", "refusal": {"code": code}, "parts": []}


def _slot(text: str, part: int | None, segment: str = "heading") -> dict:
    return {"kind": "slot", "segment": segment, "text": text, "part_index": part}


def _text(text: str, part: int | None, segment: str = "heading") -> dict:
    return {"kind": "text", "segment": segment, "text": text, "part_index": part}


def _two_parts(refused: list[dict], *, period: str = "2015 to 2020") -> tuple[dict, dict]:
    """A two-part answer whose second part is refused: v1's sentence plan and its parts,
    and the v2 parts with `refused` as the refused part's tokens."""
    plan = [
        _text("Answered 1 of 2 parts.", None, "coverage"),
        _slot("Kenya", 0),
        _text("'s ", 0),
        _slot("GDP growth", 0),
        _text(", ", 0),
        _slot(period, 0),
        _text(".", 0),
        _text(" ", None),
        _text("No match for ", 1),
        _slot("weather", 1),
        _text(". Try a different wording.", 1),
    ]
    message = 'Could not match "weather". Try a different wording.'
    v1 = {
        "sentence_plan": plan,
        "parts": [
            {"status": "definite"},
            {"status": "no_data", "sentence_plan": [_text(message, 1)]},
        ],
    }
    definite = [
        {"kind": "place", "segment": "heading", "text": "Kenya"},
        {"kind": "text", "segment": "heading", "text": "'s "},
        {"kind": "measure", "segment": "heading", "text": "GDP growth"},
        {"kind": "text", "segment": "heading", "text": ", "},
        {"kind": "period", "segment": "heading", "text": period},
        {"kind": "text", "segment": "heading", "text": "."},
    ]
    names = [{"kind": "place", "label": "Kenya", "origin": "asked"}]
    v2 = {
        "parts": [
            {"status": "definite", "dataset": {"id": "d"}, "tokens": definite, "names": names},
            {"status": "no_data", "tokens": refused},
        ]
    }
    return v1, v2


def _leading(*tokens: tuple[str, str]) -> tuple[dict, dict]:
    """v1's plan lowers the measure mid-sentence ("... and gross aid to Kenya."); the v2
    part's tokens are `tokens`, (kind, text) pairs."""
    plan = [_slot("gross aid", 0), _text(" to ", 0), _slot("Kenya", 0), _text(".", 0)]
    v1 = {"sentence_plan": plan, "parts": [{"status": "definite"}]}
    part = [{"kind": kind, "segment": "heading", "text": text} for kind, text in tokens]
    return v1, {"parts": [{"status": "definite", "dataset": {"id": "d"}, "tokens": part}]}


_REFUSED_IN_ITS_OWN_WORDS = [
    {
        "kind": "text",
        "segment": "heading",
        "text": 'Could not match "weather". Try a different wording.',
    }
]
_REFUSED_WITH_A_CUT_PERIOD = [
    {"kind": "text", "segment": "heading", "text": "No match for weather"},
    {"kind": "period", "segment": "heading", "text": "2015"},
]


def _heading_slot(*, in_tokens: bool, elected_count: int | None = 1) -> tuple[dict, dict]:
    """A one-part no_data answer whose elected reading v1 heads "Aid to France" with the
    slot "aid per person", or whose nearest reading it does with none elected. v2 names the reading and states the slot in its tokens, or only
    in the refusal detail."""
    measure = {"kind": "measure", "segment": "heading", "text": "Aid to France"}
    slot = {"kind": "slot", "segment": "heading", "text": " aid per person"}
    elected = {"spec_id": "DAC1", "resolved": {"sentence_plan": [measure, slot]}}
    nd = {"flagged_match": elected, "elected_count": elected_count}
    v1 = {
        "sentence_plan": [],
        "parts": [{"status": "no_data", "no_data": nd}],
    }
    part = {
        "index": 0,
        "status": "no_data",
        "dataset": {"id": "DAC1"},
        "refusal": {"detail": "No series for aid per person is in that form."},
        "tokens": [measure, slot] if in_tokens else [measure],
    }
    return v1, {"parts": [part]}


@pytest.mark.parametrize(
    ("check", "member", "pair", "passes"),
    [
        ("tokens", "SentenceToken.text", _heading_slot(in_tokens=True), True),
        ("tokens", "SentenceToken.text", _heading_slot(in_tokens=False), False),
        (
            "tokens",
            "SentenceToken.text",
            _heading_slot(in_tokens=True, elected_count=None),
            False,
        ),
        ("capped", "Part.sources", _sources(8, CAPS["scope"]), True),
        ("capped", "Part.sources", _sources(8, CAPS["scope"] - 1), False),
        ("axis_capped", "OpenAxisValueCount.value", _axis(["a", "b", "c"], ["a", "b", "c"]), True),
        ("axis_capped", "OpenAxisValueCount.value", _axis(["a", "b", "c"], ["b", "a", "c"]), False),
        ("in_detail", "NoData.entity_terms", _terms("No place matches Atlantis."), True),
        ("in_detail", "NoData.entity_terms", _terms("No place matches."), False),
        ("spec_sentence", "ResolvedSpec.rendered_sentence", _spec_sentence("GDP of Kenya."), True),
        ("spec_sentence", "ResolvedSpec.rendered_sentence", _spec_sentence("GDP of Ghana."), False),
        (
            "spec_sentence",
            "ResolvedSpec.rendered_sentence",
            _spec_sentence("GDP of Kenya.", departure="Shown as a total."),
            False,
        ),
        (
            "spec_sentence",
            "ResolvedSpec.rendered_sentence",
            _spec_sentence("GDP of Kenya.", clause_first=True),
            False,
        ),
        ("tokens", "SentenceToken.text", _folded("net"), True),
        ("tokens", "SentenceToken.text", _folded("gross"), False),
        ("own_echo", "DatasetResubmitInput.raw_query", _echoed("aid; ODA"), True),
        ("own_echo", "DatasetResubmitInput.raw_query", _echoed("aid"), False),
        (
            "own_echo",
            "DatasetResubmitInput.raw_query",
            _echoed("aid; ODA", raw_query="parsed: aid"),
            False,
        ),
        ("own_echo", "DatasetResubmitInput.raw_query", _echoed("aid to Kenya", parsed=False), True),
        ("own_echo", "DatasetResubmitInput.raw_query", _echoed("aid; ODA", parsed=False), False),
        ("tokens", "SentenceToken.text", _two_parts(_REFUSED_IN_ITS_OWN_WORDS), True),
        ("tokens", "SentenceToken.text", _two_parts(_REFUSED_WITH_A_CUT_PERIOD), False),
        (
            "tokens",
            "SentenceToken.text",
            _leading(("measure", "Gross aid"), ("text", " to "), ("place", "Kenya")),
            True,
        ),
        (
            "tokens",
            "SentenceToken.text",
            _leading(("measure", "GRoss aid"), ("text", " to "), ("place", "Kenya")),
            False,
        ),
        (
            "tokens",
            "SentenceToken.text",
            _leading(("measure", "Gross aid"), ("text", " to "), ("place", "kenya")),
            False,
        ),
        ("catalogue_place", "GraphRef.ref", _catalogue("/v2/graph/node?id=country%2FKEN"), True),
        ("catalogue_place", "GraphRef.ref", _catalogue("/v2/graph/node?id=country%2FUGA"), False),
        ("download_rows", "Coverage.observation_count", _rows(12, 10, 12), True),
        ("download_rows", "Coverage.observation_count", _rows(None, 10, 10), True),
        ("download_rows", "Coverage.observation_count", _rows(12, 10, 10), False),
        (
            "served_provenance",
            "ProvenanceRef.ref",
            _served(("provenance/DAC2a", "provider_reported"), ("provenance/CRS", "excluded")),
            True,
        ),
        (
            "served_provenance",
            "ProvenanceRef.ref",
            _served(("provenance/DAC2a", "provider_reported"), ("provenance/CRS", "asked")),
            False,
        ),
        (
            "declined_place",
            "GraphRef.ref",
            _declined("requires_analysis", "requires_analysis"),
            True,
        ),
        ("declined_place", "GraphRef.ref", _declined("out_of_scope", "requires_analysis"), False),
    ],
    ids=[
        "elected-reading-states-its-slot",
        "elected-reading-slot-only-in-detail",
        "nearest-reading-is-no-heading-of-the-part",
        "capped-first-six",
        "capped-short",
        "axis-in-order",
        "axis-reordered",
        "term-in-detail",
        "term-missing",
        "spec-sentence-heads-the-part",
        "spec-sentence-another-heading",
        "spec-sentence-another-departure",
        "spec-sentence-clauses-out-of-order",
        "tokens-folded-part-states-its-own-departure",
        "tokens-folded-part-states-another-departure",
        "echo-parsed-part-texts",
        "echo-parsed-first-text",
        "echo-request-another-raw-query",
        "echo-free-text-question",
        "echo-free-text-another-question",
        "tokens-refused-part-in-its-words",
        "tokens-refused-part-cuts-a-period",
        "tokens-leading-capital",
        "tokens-leading-second-character",
        "tokens-capital-past-the-leading-token",
        "catalogue-place-in-next",
        "catalogue-other-place",
        "download-rows",
        "observation-count-without-download",
        "rows-not-download",
        "served-beside-excluded",
        "served-beside-another-source",
        "declined-same-code",
        "declined-other-code",
    ],
)
def test_each_check_approves_its_difference_and_refuses_a_near_miss(check, member, pair, passes):
    assert CHECKS[check](_REGISTER[member], *pair) is passes


def _definite(v1_part: dict, v2_part: dict) -> tuple[dict, dict]:
    v1 = {"kind": "resolution", "parts": [{"status": "definite"} | v1_part]}
    return v1, {"status": "answered", "parts": [{"index": 0, "status": "definite"} | v2_part]}


def _resolved(resolved: dict, v2_part: dict, **v1_part: object) -> tuple[dict, dict]:
    return _definite({"spec": {"spec_id": "s", "resolved": resolved}} | v1_part, v2_part)


def _place_count(
    named: list[str],
    places: int | None,
    *,
    group: str | None = None,
    counts: dict[str, int] | None = None,
) -> tuple[dict, dict]:
    """A part that names one entity on each role of `named`, 74 providers and one recipient
    in its headline year, beside a v2 part whose coverage counts `places`."""
    resolved = {
        "entities": [{"role": role, "ref": f"country/{n}"} for n, role in enumerate(named)],
        "entity_groups": {group: {"label": "a group"}} if group else {},
        "headline": {
            "role_counts": {"financingProvider": 74, "financingRecipient": 1}
            if counts is None
            else counts
        },
    }
    return _resolved(resolved, {"coverage": {} if places is None else {"places": places}})


def _ordered(shown: list[str]) -> tuple[dict, dict]:
    specs = {"ordering": "intent_rank", "specs": [{"spec_id": "a"}, {"spec_id": "b"}]}
    v1 = {"parts": [{"status": "candidates", "candidates": specs}]}
    candidates = [{"dataset": {"id": i}} for i in shown]
    return v1, {"parts": [{"index": 0, "status": "candidates", "candidates": candidates}]}


def _active(label: str) -> tuple[dict, dict]:
    choice = {"axis": "sector", "active": "o1", "options": [{"option_id": "o1", "label": "health"}]}
    alternative = {"relation": "scope", "axis": "sector", "active": True, "label": label}
    return _resolved({"scope_choices": {"choices": [choice]}}, {"alternatives": [alternative]})


def _source_request(edit: dict | None) -> tuple[dict, dict]:
    identity = {"shape": {"kind": "x"}, "facets": {"provenance": {"ref": "p/A"}}}
    target = {"shape": {"kind": "x"}, "facets": {"provenance": {"ref": "p/B"}}}
    source = {"key": "p/B", "current": False, "request": {"entries": [{"identity": target}]}}
    spec = {"spec_id": "s", "definition": {"identity": identity}, "resolved": {}}
    alternative = {"relation": "scope", "axis": "source", "node": "p/B"}
    return _definite(
        {"spec": spec, "sources": [source]},
        {"alternatives": [alternative | ({"edit": edit} if edit else {})]},
    )


def _group(names: list[str]) -> tuple[dict, dict]:
    parse = {"origin": {"group_id": "groups/DAC"}}
    resolved = {"entity_groups": {"origin": {"group_id": "groups/DAC", "total": "DACTotal"}}}
    v2 = {"names": [{"kind": "provider", "node": n} for n in names]}
    return _resolved(resolved, v2, entry={"entity_groups": parse})


def _members(member_of: str) -> tuple[dict, dict]:
    """A registry group read as its members, each member's v2 name stating `member_of`."""
    parse = {"origin": {"group_id": "groups/DAC"}}
    kept = {"origin": {"group_id": "groups/DAC"}}
    entities = [{"role": "origin", "ref": ref} for ref in ("country/FRA", "country/DEU")]
    names = [{"kind": "provider", "node": "groups/DAC"}] + [
        {"kind": "provider", "node": e["ref"], "member_of": member_of} for e in entities
    ]
    resolved = {"entity_groups": kept, "entities": entities}
    return _resolved(resolved, {"names": names}, entry={"entity_groups": parse})


def _basis(asked: str) -> tuple[dict, dict]:
    facets = {"provenance": {"ref": "p/A", "basis": "bound"}}
    names = [
        {"kind": "source", "node": "p/A", "origin": "provider_reported"},
        {"kind": "source", "node": asked, "origin": "asked"},
    ]
    return _resolved({"facets": facets}, {"names": names})


def _concept(stated: str) -> tuple[dict, dict]:
    resolved = {"concept_label": "health", "rendered_sentence": "Aid for health."}
    return _resolved(resolved, {"question": "aid", "names": [{"label": stated}]})


def _warned(v1: list[str], v2: list[str]) -> tuple[dict, dict]:
    return tuple({"parts": [{"warnings": [{"code": c} for c in codes]}]} for codes in (v1, v2))


@pytest.mark.parametrize(
    ("check", "member", "pair", "passes"),
    [
        (
            "dropped_warnings",
            "Warning.code",
            _warned(["observations_omitted", "variables_clamped"], ["variables_clamped"]),
            True,
        ),
        (
            "dropped_warnings",
            "Warning.code",
            _warned(["observations_omitted", "variables_clamped"], []),
            False,
        ),
        ("no_home", "ResolvedSpec.concept_label", _definite({}, {}), True),
        ("no_home", "ResolvedSpec.concept_label", _definite({}, {"question": "aid"}), False),
        ("in_v1_order", "CandidateSet.ordering", _ordered(["a", "b"]), True),
        ("in_v1_order", "CandidateSet.ordering", _ordered(["b", "a"]), False),
        ("active_scope", "ScopeChoice.active", _active("health"), True),
        ("active_scope", "ScopeChoice.active", _active("education"), False),
        (
            "source_edit",
            "PartSource.request",
            _source_request({"base": "s", "set": {"facets": {"provenance": "p/B"}}}),
            True,
        ),
        ("source_edit", "PartSource.request", _source_request(None), False),
        (
            "source_edit",
            "PartSource.request",
            _source_request({"base": "s", "set": {"facets": {"provenance": "p/C"}}}),
            False,
        ),
        ("dropped_group", "EntityGroup.group_id", _group(["DACTotal"]), True),
        ("dropped_group", "EntityGroup.group_id", _group(["country/FRA"]), False),
        ("dropped_group", "EntityGroup.group_id", _members("groups/DAC"), True),
        ("dropped_group", "EntityGroup.group_id", _members("groups/G7"), False),
        ("facet_basis", "ResolvedFacet.basis", _basis("p/A"), True),
        ("facet_basis", "ResolvedFacet.basis", _basis("p/B"), False),
        ("stated_where_v1_states", "ResolvedSpec.concept_label", _concept("health"), True),
        ("stated_where_v1_states", "ResolvedSpec.concept_label", _concept("education"), False),
        ("role_count_places", "BreadthDim.count", _place_count(["destination"], 1), True),
        ("role_count_places", "BreadthDim.count", _place_count(["destination"], 74), False),
        ("role_count_places", "BreadthDim.count", _place_count(["destination"], None), False),
        (
            "role_count_places",
            "BreadthDim.count",
            _place_count(["destination"], 1, group="origin"),
            True,
        ),
        (
            "role_count_places",
            "BreadthDim.count",
            _place_count(["destination"], 1, group="destination"),
            False,
        ),
        ("role_count_places", "BreadthDim.count", _place_count(["origin"], None), True),
        ("role_count_places", "BreadthDim.count", _place_count(["origin"], 74), False),
        ("role_count_places", "BreadthDim.count", _place_count(["destination"] * 2, 1), False),
        (
            "role_count_places",
            "BreadthDim.count",
            _place_count(["observationAbout"], 1, counts={}),
            True,
        ),
    ],
    ids=[
        "warning-the-answer-drops",
        "declared-warning-missing",
        "no-home-empty",
        "no-home-filled",
        "candidates-in-v1-order",
        "candidates-reordered",
        "active-scope-label",
        "active-scope-other-label",
        "source-edit-sets-its-provenance",
        "source-edit-missing",
        "source-edit-other-provenance",
        "kept-group-by-its-total",
        "kept-group-unnamed",
        "members-of-registry-group",
        "members-of-another-group",
        "bound-source-asked-and-served",
        "bound-source-asked-another",
        "concept-stated-where-v1-states-it",
        "concept-dropped",
        "places-the-recipient-named",
        "places-the-providers",
        "places-missing",
        "places-beside-a-provider-group",
        "places-of-a-recipient-group",
        "places-absent-for-a-provider-alone",
        "places-of-a-provider-alone",
        "places-of-several",
        "places-with-no-headline-counts",
    ],
)
def test_each_relation_holds_on_its_values_and_refuses_a_changed_one(check, member, pair, passes):
    assert CHECKS[check](_REGISTER[member], *pair) is passes


def _place_pair(v1_kind: str, code: str) -> tuple[dict, dict]:
    place = {"place": {"ref": "country/MWI", "label": "Malawi"}}
    if v1_kind == "definite":
        v1 = {"kind": "resolution", "scope": place, "parts": [{"status": "definite"}]}
        return v1, {"status": "answered", "parts": [{"index": 0, "status": "definite"}]}
    v1 = {"kind": "declined", "reason": "requires_analysis", "scope": place}
    return v1, {"status": "declined", "refusal": {"code": code}, "parts": []}


@pytest.mark.parametrize(
    ("pair", "approved"),
    [
        (_place_pair("declined", "requires_analysis"), True),
        (_place_pair("declined", "out_of_scope"), False),
        (_place_pair("definite", ""), False),
    ],
    ids=["declined-drops-its-place", "declined-under-another-code", "definite-loses-its-place"],
)
def test_only_a_declined_answer_drops_its_place(pair, approved):
    judged = judge(*pair, load_approved())
    place_rows = {"GraphRef.ref", "GraphRef.label"}
    if approved:
        assert judged.verdict == "approved"
        assert "declined_place_dropped" in judged.entries
    else:
        assert place_rows <= {d["name"] for d in judged.unapproved}


def test_every_role_word_and_its_route_4_word_read_the_same_in_the_engine():
    """Route 4 states a role word as its axis's word or its debt party
    (`request_map._v2_role`), which the replay's mapping check accepts. The engine reads a
    party from a role word only through `role_text._preceding_contradicts`, which answers the
    same for every word of the lexicon and its mapped word, under each preposition."""
    from dfo_apis.search.reading.words.role_text import (
        _preceding_contradicts,
        party_for_text,
    )
    from dfo_apis.v2.answer.request_map import _ROLE_TEXT, _v2_role
    from dfo_data_tools.platform.vocabulary.roles import ROLE_TEXT_AXES, role_axis_for_text

    words = sorted(ROLE_TEXT_AXES)
    assert words
    for word in words:
        mapped = _ROLE_TEXT[_v2_role(word)]
        assert mapped is not None
        axis = role_axis_for_text(word)
        assert axis is not None and role_axis_for_text(mapped) == axis
        parties = (party_for_text(word), party_for_text(mapped))
        for preceding in ([], ["from"], ["to"], ["from", "to"]):
            assert _preceding_contradicts(
                preceding, axis=axis, party=parties[0]
            ) == _preceding_contradicts(preceding, axis=axis, party=parties[1]), (word, preceding)
        assert mapping({"input": {"kind": "parsed", "parts": [_part_with_role(word)]}}) == {
            "kind": "mapped",
            "differences": [],
        }, word


def _part_with_role(word: str) -> dict:
    return {
        "variable_text": "aid",
        "entities": [{"text": "Kenya", "role_text": word}],
        "sources": [],
        "operations": [],
    }


def _readings_pair(reason: str = "entity_ambiguous") -> tuple[dict, dict, list[dict]]:
    """A recorded v1 answer whose one part names an ambiguous place
    (`contract/client/scenarios/choose-place-one-part.json`), the v2 answer route 4's
    `expand_candidates` and `project_named` make of it, and the re-asks as the replay
    records them. The scenario recorded the re-ask of one reading, which answers definite;
    the other has no recording, so its re-ask fails and the part is partial."""
    import json
    import time

    from pydantic import TypeAdapter

    from dfo_apis.search.models.doors.response import ResolveResponse
    from dfo_apis.v2 import edit_checks
    from dfo_apis.v2.answer.expand import expand_candidates
    from dfo_apis.v2.answer.projection import project_named, projection_context

    scenario = (
        Path(__file__).resolve().parents[2] / "contract/client/scenarios/choose-place-one-part.json"
    )
    asked, reask = json.loads(scenario.read_text(encoding="utf-8"))["exchanges"]
    adapter = TypeAdapter(ResolveResponse)
    recorded = {
        json.dumps(reask["request"]["json"]["input"], sort_keys=True): reask["response"]["json"]
    }

    reasks: list[dict] = []

    async def run(parsed):
        asked = parsed.model_dump(mode="json", exclude_none=True)
        key = json.dumps(asked, sort_keys=True)
        if key not in recorded:
            reasks.append({"input": asked, "error": "LookupError"})
            raise LookupError("no recorded answer to this re-ask")
        reasks.append({"input": asked, "v1": recorded[key]})
        return adapter.validate_python(recorded[key])

    v1 = asked["response"]["json"]
    expanded = asyncio.run(
        expand_candidates(adapter.validate_python(v1), run=run, deadline=time.monotonic() + 5)
    )
    context = projection_context(
        release="ab" * 32, as_of=date(2026, 12, 5), question=v1["query_echo"]["raw_query"]
    )
    with edit_checks.unchecked():
        v2 = project_named(expanded, context=context).answer
    v1["parts"][0]["no_data"]["reason"] = reason
    return v1, v2, reasks


def _changed_reading(change: str) -> tuple[dict, dict, list[dict] | None]:
    """`_readings_pair` with one change to its v2 candidates part or its re-asks."""
    v1, v2, reasks = _readings_pair()
    part = v2["parts"][0]
    candidate = part["candidates"][0]
    if change == "dataset":
        new_id = "spec_" + "a" * 32
        assert new_id != candidate["dataset"]["id"]
        candidate["dataset"].update(id=new_id, href=f"/v2/datasets/{new_id}")
    elif change == "sentence":
        candidate["sentence"] = "A different country"
    elif change == "partial":
        assert part.pop("partial") is True
    elif change == "total":
        part["candidates_total"] = 1
    elif change == "no-reasks":
        return v1, v2, None
    return v1, v2, reasks


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ("original", None),
        ("dataset", "Spec.spec_id"),
        ("sentence", "ResolvedSpec.rendered_sentence"),
        ("partial", "partial"),
        ("total", "candidates_total"),
        ("no-reasks", "reasks"),
    ],
)
def test_each_candidate_of_an_ambiguous_name_is_v1s_own_answer_to_its_reading(change, failure):
    """The review's three probes (a schema-valid candidate id with a matching link, another
    sentence, `partial` dropped) each fail on their own, through the reading they change."""
    import jsonschema

    from dfo_apis.v2 import contract

    v1, v2, reasks = _changed_reading(change)
    assert [p["status"] for p in v2["parts"]] == ["candidates"]
    answer = {"$ref": "#/components/schemas/Answer"}
    answer["components"] = contract.document()["components"]
    jsonschema.Draft202012Validator(answer).validate(v2)
    judged = judge(v1, v2, load_approved(), reasks=reasks)
    failed = {d["name"] for d in judged.unapproved if d["kind"] == "reading"}
    if failure is None:
        assert (judged.verdict, failed) == ("approved", set())
        assert judged.entries[0] == "name_readings_as_candidates"
    else:
        assert judged.verdict == "unapproved"
        assert failure in failed


def test_an_ambiguous_name_is_judged_by_its_readings_only_under_entity_ambiguous():
    v1, v2, reasks = _readings_pair("variable_not_resolved")
    judged = judge(v1, v2, load_approved(), reasks=reasks)
    assert judged.verdict == "unapproved"
    assert "name_readings_as_candidates" not in judged.entries


@pytest.mark.parametrize(
    ("line", "refusal"),
    [
        ("e,row,*,part,definite,definite,,,tokens,r", "kind and its members"),
        ("e,*,NoData.message,part,definite,definite,,,tokens,r", "kind and its members"),
        ("e,row,NoData.message,part,definite,definite,,,,r", "named check"),
        ("e,row,NoData.message,part,definite,definite,,,nothing,r", "no check named"),
        ("e,row,NoData.message,whole,definite,definite,,,tokens,r", "scope"),
        ("e,surface,why_panel,part,definite,definite,,node:,tokens,r", "no check named"),
        ("e,row,NoData.message,part,definite,definite,,,asked_sources,r", "no check named"),
        ("e,surface,ai_digest,part,definite,definite,,node:,asked_sources,r", "no surface"),
        ("e,surface,why_panel,part,definite,definite,,thing:,asked_sources,r", "key kinds"),
        ("e,surface,why_panel,part,definite,definite,,,asked_sources,r", "key kinds"),
    ],
    ids=[
        "any-member",
        "any-kind",
        "no-check",
        "unknown-check",
        "unknown-scope",
        "surface-with-a-row-check",
        "row-with-a-key-relation",
        "unknown-surface",
        "unknown-key-kind",
        "no-key-kind",
    ],
)
def test_the_list_refuses_an_entry_that_approves_without_a_relation(tmp_path, line, refusal):
    path = tmp_path / "list.csv"
    path.write_text(
        "id,kind,names,scope,v1_part,v2_part,v1_only,v2_only,check,reason\n" + line + "\n"
    )
    with pytest.raises(ValueError, match=refusal):
        load_approved(path)


def _departure_pair(code: str, dropped: str | None) -> tuple[dict, dict]:
    """A definite part whose v2 states the departure `code` about the unit axis, and whose
    v1 Spec dropped a unit scope entry with the code `dropped` (None: no entry dropped)."""
    entry = {"entry": {"axis": "unit", "option_id": "usd"}, "code": dropped}
    scope = {"dropped_entries": [entry] if dropped else []}
    v1 = {
        "kind": "resolution",
        "parts": [
            {"status": "definite", "spec": {"spec_id": "s", "resolved": {"scope_choices": scope}}}
        ],
    }
    part = {"index": 0, "status": "definite", "dataset": {"id": "s"}}
    part["departures"] = [{"code": code, "about": "unit:"}]
    return v1, {"status": "answered", "parts": [part]}


@pytest.mark.parametrize(
    ("code", "dropped", "licensed"),
    [
        ("stated_choice_not_applied", "stated_choice_not_applied", True),
        ("carried_choice_not_applied", "carried_choice_not_applied", True),
        ("stated_choice_not_applied", None, False),
        ("stated_choice_not_applied", "carried_choice_not_applied", False),
        ("year_unavailable", None, False),
    ],
    ids=[
        "stated-choice",
        "carried-choice",
        "no-dropped-entry",
        "dropped-under-another-code",
        "other-departure",
    ],
)
def test_only_a_gap_departure_may_be_v2_only_on_the_why_panel_and_digest(code, dropped, licensed):
    (part,) = may_differ(*_departure_pair(code, dropped), load_approved())
    expected = {"v1_only": {}, "v2_only": {f"departure:{code}": "gap_departures"}}
    assert part == ({"why_panel": expected, "digest": expected} if licensed else {})


def _keys(check: str, pair: tuple[dict, dict]) -> tuple[list[str], list[str]]:
    (a,), (b,) = pair[0]["parts"], pair[1]["parts"]
    return KEY_RELATIONS[check](a, b)


def _restated(role: str, polarity: str) -> tuple[dict, dict]:
    restatement = {"sources": [{"ref": "dc/s/WorldBank", "polarity": polarity, "text": "WB"}]}
    name = {"kind": "source", "node": "dc/s/WorldBank", "origin": role, "label": "World Bank"}
    return {"parts": [{"restatement": restatement}]}, {"parts": [{"names": [name]}]}


def _flags(confidence: str, warning: str) -> tuple[dict, dict]:
    v1 = {"spec": {"resolved": {"confidence": confidence}}}
    return {"parts": [v1]}, {"parts": [{"warnings": [{"code": warning}]}]}


def _components(flag: str | None, warning: str | None) -> tuple[dict, dict]:
    stat_vars = {flag: True} if flag else {}
    warnings = [{"code": warning}] if warning else []
    return {"parts": [{"spec": {"resolved": {"stat_vars": stat_vars}}}]}, {
        "parts": [{"warnings": warnings}]
    }


def _served(window: dict | None, requested: dict | None) -> tuple[dict, dict]:
    """A v1 exact coverage over 1960 to 2024 with `window`, asked `requested`, and its v2
    exact coverage over the same years."""
    resolved = {
        "coverage": {"kind": "exact", "window": window},
        "stat_vars": {"data_date_range": {"start": "1960", "end": "2024"}},
    }
    v1 = {"spec": {"resolved": resolved}, "entry": {"identity": {"requested_window": requested}}}
    return {"parts": [v1]}, {"parts": [{"coverage": {"kind": "exact", "from": 1960, "to": 2024}}]}


@pytest.mark.parametrize(
    ("check", "pair", "keys"),
    [
        (
            "over_cap",
            _sources(CAPS["scope"] + 2, CAPS["scope"]),
            (["source:provenance/S6", "source:provenance/S7"], []),
        ),
        ("over_cap", _sources(CAPS["scope"], CAPS["scope"]), ([], [])),
        ("asked_sources", _restated("asked", "include"), ([], ["node:dc/s/WorldBank"])),
        ("asked_sources", _restated("excluded", "exclude"), ([], ["node:dc/s/WorldBank"])),
        ("asked_sources", _restated("asked", "exclude"), ([], [])),
        ("derived_flags", _flags("low", "loose_match"), ([], ["warning:loose_match"])),
        ("derived_flags", _flags("high", "loose_match"), ([], [])),
        (
            "component_warnings",
            _components("sums_components", "sums_components"),
            ([], ["warning:sums_components"]),
        ),
        (
            "component_warnings",
            _components("splices_components", "splices_components"),
            ([], ["warning:splices_components"]),
        ),
        (
            "dropped_warnings",
            _warned(["observations_omitted", "variables_clamped"], []),
            (["warning:observations_omitted"], []),
        ),
        ("component_warnings", _components("sums_components", None), ([], [])),
        ("component_warnings", _components(None, "sums_components"), ([], [])),
        ("component_warnings", _components("splices_components", "sums_components"), ([], [])),
        ("served_years", _served(None, None), ([], ["served:1960-2024"])),
        ("served_years", _served(None, {"kind": "all"}), ([], ["served:1960-2024"])),
        (
            "served_years",
            _served({"start_year": 1960, "end_year": 2024}, {"kind": "all"}),
            ([], []),
        ),
        ("served_years", _served(None, {"kind": "latest"}), ([], [])),
    ],
    ids=[
        "sources-past-the-cap",
        "sources-at-the-cap",
        "asked-source",
        "excluded-source",
        "asked-source-v1-excludes",
        "loose-reading",
        "close-reading",
        "sums-flag-and-warning",
        "splices-flag-and-warning",
        "warning-the-answer-drops",
        "sums-flag-without-warning",
        "sums-warning-without-flag",
        "splices-flag-sums-warning",
        "served-no-years-asked",
        "served-all-years-asked",
        "served-v1-window",
        "served-latest-asked",
    ],
)
def test_each_key_relation_gives_the_keys_of_its_pair_and_none_of_a_near_miss(check, pair, keys):
    assert _keys(check, pair) == keys


def test_a_name_whose_readings_hold_licenses_its_refusal_and_candidates():
    v1, v2, reasks = _readings_pair()
    (part,) = may_differ(v1, v2, load_approved(), reasks=reasks)
    candidates = {
        f"candidate:{c['dataset']['id']}": "name_readings_offered"
        for c in v2["parts"][0]["candidates"]
    }
    expected = {"v1_only": {"refusal:entity_ambiguous": "name_readings_offered"}}
    expected["v2_only"] = candidates
    assert candidates
    assert part == {"no_data_callout": expected, "digest": expected}
    changed_v1, changed_v2, changed_reasks = _changed_reading("dataset")
    (changed,) = may_differ(changed_v1, changed_v2, load_approved(), reasks=changed_reasks)
    assert changed == {}


@pytest.mark.parametrize(
    ("flag", "warning", "licensed"),
    [(True, True, True), (True, False, False), (False, True, False)],
    ids=["flag-and-warning", "flag-alone", "warning-alone"],
)
def test_a_component_warning_is_licensed_on_the_digest_only_beside_its_v1_flag(
    flag, warning, licensed
):
    stat_vars = {"sums_components": True} if flag else {}
    spec = {"spec_id": "s", "resolved": {"stat_vars": stat_vars}}
    v1 = {"kind": "resolution", "parts": [{"status": "definite", "spec": spec}]}
    part = {"index": 0, "status": "definite", "dataset": {"id": "s"}}
    warnings = [{"code": "sums_components"}] if warning else []
    v2 = {"status": "answered", "parts": [part | {"warnings": warnings}]}
    expected = {
        "digest": {
            "v1_only": {},
            "v2_only": {"warning:sums_components": "component_flags_as_warnings"},
        }
    }
    assert may_differ(v1, v2, load_approved()) == [expected if licensed else {}]


def _result(**verdicts: str) -> dict:
    counts: dict[str, int] = {}
    for verdict in verdicts.values():
        counts[verdict] = counts.get(verdict, 0) + 1
    cases = {case_id: {"verdict": verdict} for case_id, verdict in verdicts.items()}
    corpus = {"missing": [], "extra": [], "changed": []}
    return {"verdicts": counts, "cases": cases, "approved_by_entry": {}, "corpus": corpus}


@pytest.mark.parametrize(
    ("allowed", "failed"),
    [
        ({"a", "b"}, []),
        ({"a", "c"}, ["unreplayable and not allowed: b"]),
        (set(), ["unreplayable and not allowed: a, b"]),
    ],
    ids=["named", "one-unnamed", "none-named"],
)
def test_only_the_named_cases_may_be_unreplayable(allowed, failed):
    result = _result(a="unreplayable", b="unreplayable", c="approved")
    assert failures(result, allow_unreplayable=allowed, required=()) == failed


def _values(netting: str | None) -> list[dict]:
    values = [{"axis": "measuredProperty", "value": {"ref": "amount"}}]
    if netting is not None:
        values.append({"axis": "nettingBasis", "value": {"ref": netting}})
    return values


def _spec(
    *,
    provenance: str | None = "text_recognized",
    other: str | None = "Net",
    label: str | None = "gross ODA",
    ours: str | None = "Gross",
    axis: str = "what",
) -> dict:
    filters = []
    if provenance is not None:
        key = {"property": {"ref": "nettingBasis"}}
        filters = [{"key": key, "provenance": provenance}]
    alternative = {
        "definition": {"spec_id": "spec_net"},
        "label": "net ODA",
        "axis": axis,
        "measure_axis_values": _values(other) if other is not None else [],
    }
    resolved = {
        "measure_axis_values": _values(ours) if ours is not None else [],
        "alternative_measures": [alternative],
        "trace": {"slot_filters": filters},
    }
    if label is not None:
        resolved["measure_label"] = label
    return {"resolved": resolved}


@pytest.mark.parametrize(
    ("spec", "named"),
    [
        (_spec(), True),
        (_spec(provenance="measure_elected"), False),
        (_spec(provenance=None), False),
        (_spec(other="Gross", provenance="measure_elected"), True),
        (_spec(other=None), False),
        (_spec(label=None), False),
        (_spec(axis="unit"), False),
        ({"resolved": {"measure_label": "ODA", "measure_axis_values": _values("Gross")}}, False),
    ],
    ids=[
        "words-name-gross",
        "elected",
        "no-filter",
        "axis-agrees",
        "other-states-no-values",
        "no-measure-label",
        "price-alternative-only",
        "no-other-count",
    ],
)
def test_v1_measure_named_by_query_follows_the_planners_rule(spec, named):
    assert measure_named_by_query(spec) is named


@pytest.mark.parametrize(
    ("provenance", "named", "role", "verdict", "other"),
    [
        ("text_recognized", ["nettingBasis"], "asked", "agree", "Net"),
        ("text_recognized", ["nettingBasis"], "assumed", "failing", "Net"),
        ("measure_elected", ["nettingBasis"], "asked", "approved", "Net"),
        ("measure_elected", ["measuredProperty"], "asked", "failing", "Net"),
        ("measure_elected", [], "assumed", "agree", "Net"),
        ("measure_elected", ["nettingBasis"], "asked", "failing", None),
    ],
    ids=[
        "agree-named",
        "v2-assumed",
        "named-value-sets-it-apart",
        "shared-value",
        "elected",
        "other-count-without-values",
    ],
)
def test_a_v2_measure_role_is_judged_against_v1s_rule_and_the_named_values(
    provenance, named, role, verdict, other
):
    """v1's rule reads slot filters; a v2 `asked` it does not explain is approved only where
    the request named a value that sets the measure apart from the other count (Gross, not
    Net). Every other disagreement fails the check."""
    measure = [
        {"axis": "measuredProperty", "value": "amount"},
        {"axis": "nettingBasis", "value": "Gross"},
    ]
    asked = {
        "measure": [m | {"kind": "named" if m["axis"] in named else "elected"} for m in measure]
    }
    spec = _spec(provenance=provenance, other=other)
    part = {"status": "definite", "spec": spec, "asked": asked}
    v1 = {"kind": "resolution", "parts": [part | {"variable_text": "gross ODA"}]}
    v2 = {
        "parts": [
            {
                "index": 0,
                "status": "definite",
                "names": [{"kind": "measure", "node": "amount", "label": "x", "origin": role}],
                "alternatives": [{"relation": "measure", "axis": "what", "label": "net ODA"}],
            }
        ]
    }
    (entry,) = measure_named_check(v1, v2)
    assert entry["verdict"] == verdict
    if verdict == "approved":
        assert (entry["words"], entry["named"]) == ("gross ODA", ["nettingBasis=Gross"])
    pairs = {"a": {"status": 200, "request": {}, "v1": v1, "v2": v2}}
    with patch("scripts.replay_v1_v2.mapping", return_value={"kind": "mapped", "differences": []}):
        result = report(pairs, load_approved())
    assert result["measure_named"]["agree"] == (verdict == "agree")
    assert list(result["measure_named"]["approved"]) == (["a"] if verdict == "approved" else [])
    failed = [f for f in failures(result, allow_unreplayable=(), required=()) if "measure" in f]
    assert failed == (["measure named differently on v2: a"] if verdict == "failing" else [])


def test_the_list_opens_with_the_ambiguous_name_and_every_entry_has_a_reason():
    entries = load_approved()
    first = entries[0]
    assert (first.v1_part, first.v2_part) == ("no_data:entity_ambiguous", "candidates")
    assert all(e.reason for e in entries)
    assert all(e.kind in {"row", "surface"} for e in entries)
    assert len({e.id for e in entries}) == len(entries)
    assert APPROVED.exists()


_LONG_QUESTION = "GDP India " + "for each year " * 160
"""A raw-text query past 2000 characters, which route 4's schema refuses."""


@pytest.fixture
def _version_2() -> Iterator[None]:
    with version_2():
        yield


@pytest.mark.usefixtures("_version_2")
def test_a_slice_replays_through_both_routes_and_a_missed_read_fails_only_its_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A recorded question replays to a v1 body and route 4's answer, whose emit step
    writes the definition row of every part's dataset; `std-03`, never recorded, misses its
    model samples and is unreplayable without failing the run; a question past 2000
    characters is route 4's `400 request_invalid` beside v1's `422 query_too_long`."""
    from dfo_apis.search.runtime.clients.llm import LLM
    from search.eval.bank_cli import run_cases
    from search.eval.cases import load_cases
    from search.eval.runner import build_request
    from tests.fixtures import FakeLLM

    (unrecorded,) = (c for c in load_cases() if c.id == "std-03")
    recorded = {
        "input": {"kind": "raw_text", "query": "GDP India"},
        "response_options": {"include_skills": True},
    }
    fake = FakeLLM()

    async def sample(self, *, config, prompt):
        result, usage = await fake.generate_structured(
            system=config.system_instruction, prompt=prompt, schema=config.response_schema
        )
        return result.model_dump_json(), usage

    long = {"input": {"kind": "raw_text", "query": _LONG_QUESTION}}
    assert len(_LONG_QUESTION) > 2000
    monkeypatch.setattr("search.engine.app.create_app", offline_app)
    recording = Bank(tmp_path / "reads.gz", recording=True)
    with patch.object(LLM, "_fetch_text", sample):
        asyncio.run(run_cases(recording, requests={"recorded": recorded}))
    recording.save()

    bank = CaseBank(recording.path)
    requests = {"recorded": recorded, "std-03": build_request(unrecorded), "long": long}
    pairs = asyncio.run(replay(bank, requests, observations=False))

    replayed = pairs["recorded"]
    assert (replayed["status"], replayed["v2_status"]) == (200, 200)
    assert replayed["v2"]["question"] == recorded["input"]["query"]
    assert len(replayed["v2"]["parts"]) == len(replayed["v1"]["parts"])
    datasets = {part["dataset"]["id"] for part in replayed["v2"]["parts"] if "dataset" in part}
    assert datasets
    assert datasets <= set(replayed["v2_written"])
    assert pairs["std-03"]["status"] == "unreplayable"
    assert pairs["std-03"]["misses"]
    assert pairs["long"]["v2_problem"] == "request_invalid"
    assert {i: p["corpus_request"] for i, p in pairs.items()} == requests
    # Route 4's answer names the dataset of each part, and the case reads route 7 for the
    # role of every menu the v1 part prefetched on it.
    calls = route_7_calls(replayed["v1"], replayed["v2"])
    assert calls
    assert [(p["part"], p["role"]) for p in replayed["v2_route_7"]] == [
        (c.part, c.role) for c in calls
    ]
    bank.check()
    # By default v1 asks for the observations route 4 reads and the counts route 7 gives.
    asked = asyncio.run(replay(CaseBank(recording.path), {"long": long}))["long"]["request"]
    assert asked["response_options"] == {
        "include_observations": True,
        "include_option_coverage": True,
    }

    result = report(pairs, load_approved())
    assert result["http"]["long"] == {"v1": 422, "v2": 400}
    (problem,) = result["cases"]["long"]["differences"]
    assert problem == {
        "kind": "problem",
        "name": "code",
        "v1": "query_too_long",
        "v2": "request_invalid",
    }
    assert result["cases"]["std-03"]["verdict"] == "unreplayable"
    # The offline app cannot describe the stored dataset, so route 7 serves no page and every
    # slot row v1 holds differs.
    assert {
        d["name"] for d in result["cases"]["recorded"]["differences"] if d["kind"] == "route_7"
    } >= {"SlotOption.value"}


def test_a_route_4_leg_that_misses_a_read_is_not_evidenced_and_never_a_match():
    pair = {
        "status": 200,
        "v1": {"status": "answered", "parts": []},
        "request": {"input": {"kind": "raw_text", "query": "GDP India"}},
        "v2_status": 503,
        "v2_problem": "upstream_unavailable",
        "v2_misses": ["GET /v2/observation"],
    }
    result = report({"a": pair}, load_approved(), corpus={"a": None})

    assert result["verdicts"] == {"not_evidenced": 1}
    assert result["cases"]["a"] == {"verdict": "not_evidenced", "misses": ["GET /v2/observation"]}
    assert result["http"]["a"] == {"v1": 200, "v2": 503}
    assert failures(result, allow_unreplayable=(), required=()) == [
        "not-evidenced and not allowed: a"
    ]
    assert failures(result, allow_unreplayable={"a"}, required=()) == []


def _unsupported(code: str) -> dict:
    return {"index": 0, "status": "unsupported", "refusal": {"action": "fix", "code": code}}


@pytest.mark.parametrize(
    ("parts", "verdict"),
    [
        ([_unsupported("facet_binding_unsupported")], "approved"),
        ([_unsupported("unit_unsupported")], "unapproved"),
        ([_unsupported("facet_binding_unsupported")] * 2, "unapproved"),
    ],
    ids=["same-code", "other-code", "two-parts"],
)
def test_a_v1_problem_is_approved_only_where_v2_refuses_its_one_part_with_that_code(parts, verdict):
    pair = {
        "status": 501,
        "v1": {"status": 501, "code": "facet_binding_unsupported", "title": "Unsupported"},
        "request": {"input": {"kind": "raw_text", "query": "French aid in SDR"}},
        "v2_status": 200,
        "v2": {"status": "unsupported", "parts": parts},
    }
    result = report({"a": pair}, load_approved())

    assert result["verdicts"] == {verdict: 1}
    if verdict == "approved":
        assert result["cases"]["a"]["entries"] == ["problem_is_the_part_refusal"]
        assert result["approved_by_entry"]["problem_is_the_part_refusal"] == 1
    else:
        assert result["cases"]["a"]["differences"][-1]["kind"] == "problem"


_CLOSEST_MATCH = "This shows economic activity, the closest measure the data holds."
_DESCRIBED = frozenset(
    {
        "Departure.code",
        "Departure.shown",
        "Departure.text",
        "Resolution.rendered_sentence",
        "Resolution.sentence_plan",
    }
)


def _closest_match_pair() -> tuple[dict, dict]:
    """v1 resubmits the original words and states a closest_match departure, closing its
    sentence with it; v2 describes the stored definition and states none."""
    heading = {"kind": "text", "segment": "heading", "text": "India's economic activity."}
    clause = [
        {"kind": "text", "part_index": 0, "segment": "departure", "text": " "},
        {"kind": "text", "part_index": 0, "segment": "departure", "text": _CLOSEST_MATCH},
    ]
    departure = {"code": "closest_match", "shown": "economic activity", "text": _CLOSEST_MATCH}
    v1 = {
        "kind": "resolution",
        "rendered_sentence": f"India's economic activity. {_CLOSEST_MATCH}",
        "sentence_plan": [heading, *clause],
        "parts": [{"status": "definite", "departures": [departure]}],
    }
    v2 = {
        "status": "definite",
        "sentence": "India's economic activity.",
        "parts": [{"index": 0, "status": "definite", "tokens": [heading]}],
    }
    return v1, v2


@pytest.mark.parametrize(
    ("base", "approved"),
    [(True, True), (False, False)],
    ids=["describe-states-none", "question-must-state-it"],
)
def test_only_a_describe_leaves_out_v1s_closest_match_departure(base, approved):
    judged = judge(*_closest_match_pair(), load_approved(), base=base)
    if approved:
        assert (judged.verdict, judged.entries) == (
            "approved",
            ["describe_states_no_closest_match"],
        )
    else:
        assert judged.verdict == "unapproved"
        assert {d["name"] for d in judged.unapproved} == _DESCRIBED


_WHOLE = "official donors (DAC), the source's total for every official donor."
_BY_ROLE = "search again with open_roles ['donor']"
_BY_EDIT = "use the edit offered with this note."
_HEADING = "ODA to Kenya, 2015 to 2022."


def _whole_total_pair(lead: str, way_back: str, /, **v2_side: Any) -> tuple[dict, dict]:
    """v1 states a whole_total_read of `lead` that ends with `way_back`, and v2 the same with
    `_BY_EDIT`, beside its edit. `v2_side` replaces the v2 `heading`, `lead`, `way_back`,
    `code` or `edit`."""

    def side(heading: str, detail: str) -> tuple[list[dict], str]:
        plan = [
            {"kind": "text", "part_index": 0, "segment": "heading", "text": heading},
            {"kind": "text", "part_index": 0, "segment": "departure", "text": f" {detail}"},
        ]
        return plan, f"{heading} {detail}"

    text = f"{lead} To list each donor, {way_back}"
    detail = f"{v2_side.get('lead', lead)} To list each donor, {v2_side.get('way_back', _BY_EDIT)}"
    plan, sentence = side(_HEADING, text)
    tokens, stated = side(v2_side.get("heading", _HEADING), detail)
    code = v2_side.get("code", "whole_total_read")
    v1 = {
        "kind": "resolution",
        "rendered_sentence": sentence,
        "sentence_plan": plan,
        "parts": [
            {
                "status": "definite",
                "spec": {"resolved": {"rendered_sentence": _HEADING}},
                "departures": [{"code": code, "text": text}],
            }
        ],
    }
    departure = {"code": code, "detail": detail, "edit": v2_side.get("edit", {"base": "ds_1"})}
    part = {
        "index": 0,
        "status": "definite",
        "sentence": stated,
        "tokens": tokens,
        "departures": [departure],
    }
    return v1, {"status": "definite", "sentence": stated, "parts": [part]}


_ASKED = f"You asked for official donors (DAC). This shows {_WHOLE}"
_IN_PLACE = f"{_BY_ROLE} in place of official donors (DAC)."


@pytest.mark.parametrize(
    ("lead", "way_back"),
    [
        (f"This shows {_WHOLE}", f"{_BY_ROLE}."),
        (f"No donor was named, so this shows {_WHOLE}", f"{_BY_ROLE}."),
        (f"This shows {_WHOLE} Private donors are outside it.", f"{_BY_ROLE}."),
        (_ASKED, _IN_PLACE),
    ],
    ids=["whole", "none-named", "private-outside", "asked"],
)
def test_a_whole_total_that_names_the_edit_in_place_of_open_roles_is_approved(lead, way_back):
    judged = judge(*_whole_total_pair(lead, way_back), load_approved())

    assert judged.verdict == "approved", judged.unapproved
    assert {d["name"] for d in judged.approved if d["entry"] == "whole_total_names_the_edit"} >= {
        "Departure.text",
        "ResolvedSpec.rendered_sentence",
        "Resolution.rendered_sentence",
        "Resolution.sentence_plan",
    }


@pytest.mark.parametrize(
    ("lead", "way_back", "v2_side"),
    [
        (_ASKED, _IN_PLACE, {"heading": "ODA to Kenya, 2015 to 2021."}),
        (_ASKED, _IN_PLACE, {"lead": _ASKED.replace("shows", "sums")}),
        (_ASKED, _IN_PLACE, {"way_back": "use the edit."}),
        (_ASKED, _IN_PLACE, {"edit": None}),
        (_ASKED, _IN_PLACE, {"code": "official_donors_read"}),
        (_ASKED, f"{_BY_ROLE}.", {}),
        (_ASKED, f"{_BY_ROLE} in place of all donors.", {}),
        (f"This shows {_WHOLE}", "search again with open_roles ['recipient'].", {}),
        (f"This shows {_WHOLE}", 'add "for each donor" to the question.', {}),
    ],
    ids=[
        "heading",
        "lead",
        "other-ending",
        "no-edit",
        "other-code",
        "asked-words-missing",
        "other-words",
        "other-role",
        "question-form",
    ],
)
def test_any_other_change_to_a_whole_total_or_its_sentence_is_unapproved(lead, way_back, v2_side):
    judged = judge(*_whole_total_pair(lead, way_back, **v2_side), load_approved())

    assert judged.verdict == "unapproved"


def _measure(population: str, measured: str, *slots: tuple[str, str]) -> dict:
    """A spec1 identity of France's CRS 15110 flows on one measure, its measure slots
    `slots`."""
    return {
        "identity_version": "spec1",
        "entities": {"origin": ["country/FRA"]},
        "shape": {
            "kind": "statvar_schema",
            "population_type": population,
            "measured_property": measured,
            "measurement_qualifier": "Nominal",
            "stat_type": "measuredValue",
        },
        "slots": sorted(
            [
                {"property": prop, "binding": {"state": "value", "ref": ref}}
                for prop, ref in [("crsPurpose", "CRSPurposeCode15110"), *slots]
            ],
            key=lambda slot: slot["property"],
        ),
    }


def _axes(population: str, *slots: tuple[str, str]) -> list[dict]:
    return [
        {"axis": "populationType", "value": {"ref": population}},
        *({"axis": prop, "value": {"ref": ref}} for prop, ref in slots),
    ]


_GROSS = (("financialFlowType", "Disbursement"), ("nettingBasis", "Gross"))
_NET = (("financialFlowType", "Disbursement"), ("nettingBasis", "Net"))
_COMMITMENTS = (("financialObligationType", "Commitment"),)


def _basis_pair(
    *, net: dict | None = None, options: list[dict] | None = None, rows: int | None = 428
) -> tuple[dict, dict]:
    """v1 lists net disbursements and commitments as alternative measures of gross
    disbursements; v2 offers them as inactive measure_basis scope alternatives."""

    def alternative(label: str, identity: dict, population: str, slots: tuple) -> dict:
        return {
            "axis": "what",
            "label": label,
            "definition": {"spec_id": f"spec_{label}", "identity": identity},
            "measure_axis_values": _axes(population, *slots),
            "served_rows": rows,
            "served_rows_exact": True,
        }

    alternatives = [
        alternative(
            "net disbursements",
            net or _measure("FinancialFlow", "amount", *_NET),
            "FinancialFlow",
            _NET,
        ),
        alternative(
            "commitments",
            _measure("FinancialObligation", "amount", *_COMMITMENTS),
            "FinancialObligation",
            _COMMITMENTS,
        ),
    ]
    spec = {
        "definition": {"identity": _measure("FinancialFlow", "amount", *_GROSS)},
        "resolved": {
            "measure_axis_values": _axes("FinancialFlow", *_GROSS),
            "alternative_measures": alternatives,
        },
    }
    v1 = {"kind": "resolution", "parts": [{"status": "definite", "spec": spec}]}
    basis = [
        {"relation": "scope", "axis": "measure_basis", "label": label, "active": active}
        | {"id": f"measure_basis:{value}", "available": True}
        for value, label, active in [
            ("gross", "gross disbursements, current EUR", True),
            ("net", "net disbursements, current EUR", False),
            ("grant_equivalent", "grant equivalents, current EUR", False),
            ("commitments", "commitments, current EUR", False),
        ]
    ]
    part = {"index": 0, "status": "definite", "alternatives": basis if options is None else options}
    return v1, {"status": "definite", "parts": [part]}


def _without(label: str) -> list[dict]:
    return [o for o in _basis_pair()[1]["parts"][0]["alternatives"] if o["label"] != label]


def _ids_swapped(first: str, second: str) -> list[dict]:
    """The basis options with the ids of options `first` and `second` swapped, their labels
    kept."""
    swap = {first: second, second: first}
    return [
        o | {"id": f"measure_basis:{swap.get(o['id'].split(':')[1], o['id'].split(':')[1])}"}
        for o in _basis_pair()[1]["parts"][0]["alternatives"]
    ]


def _unavailable(label: str) -> list[dict]:
    return [
        o | {"available": o["label"] != label} for o in _basis_pair()[1]["parts"][0]["alternatives"]
    ]


@pytest.mark.parametrize(
    ("pair", "approved"),
    [
        (_basis_pair(), True),
        (_basis_pair(options=_without("net disbursements, current EUR")), False),
        (_basis_pair(options=_unavailable("commitments, current EUR")), False),
        (_basis_pair(rows=0), False),
        (_basis_pair(rows=None), False),
        (_basis_pair(options=_ids_swapped("net", "grant_equivalent")), False),
        (
            _basis_pair(
                net=_measure("FinancialFlow", "amount", *_NET, ("crsTypeOfFlow", "CRSTypeOfFlow10"))
            ),
            False,
        ),
    ],
    ids=[
        "each-basis-measure-is-a-basis-option",
        "a-measure-with-no-option",
        "availability-differs",
        "no-rows-yet-available",
        "rows-uncounted",
        "right-label-wrong-option",
        "differs-off-the-basis",
    ],
)
def test_an_alternative_measure_on_a_basis_alone_is_a_measure_basis_option(pair, approved):
    judged = judge(*pair, load_approved())
    measure_rows = {d["name"] for d in judged.unapproved} & {
        "ResolvedSpec.alternative_measures",
        "SpecAlternativeMeasure.label",
    }
    if approved:
        assert judged.verdict == "approved"
        assert "alternative_measure_as_basis_option" in judged.entries
    else:
        assert measure_rows


def test_a_parse_side_group_ref_the_resolved_spec_dropped_is_approved_by_its_entry():
    v1 = {
        "kind": "resolution",
        "parts": [
            {"status": "definite", "entry": {"entity_groups": {"destination": {"ref": "africa"}}}}
        ],
    }
    v2 = {
        "status": "answered",
        "parts": [{"index": 0, "status": "definite", "names": [{"node": "DACAfrica"}]}],
    }
    names = {d.name for d in differences(v1, v2)}
    assert "EntityGroup.ref" in names
    judged = judge(v1, v2, load_approved())
    assert "EntityGroup.ref" not in {d["name"] for d in judged.unapproved}
    assert "parse_group_named_where_kept" in judged.entries


UNPOPULATED = Path(__file__).with_name("replay_unpopulated_rows.txt")
"""The compared register rows no recorded contract scenario holds equal on both sides, one
member per line, any text after `#` saying why: the rows the mutation test cannot
exercise."""


_CAUGHT_BY_ANOTHER_ROW = frozenset({"NoData.entity_terms"})
"""Rows whose own entry can approve a changed v2 value, so a sibling row on the same v2
path fails the pair: `entity_terms_in_detail` reads the refusal detail, not the row's v2
path."""


def _scenario_pairs() -> list[tuple[str, dict, dict]]:
    """Each committed v2 scenario answer with the recorded v1 answer it projects."""
    import json

    root = Path(__file__).resolve().parents[2] / "contract" / "client"
    pairs = []
    for path in sorted((root / "scenarios-v2").glob("*.exchanges_*_response_json.json")):
        stem, _, rest = path.name.partition(".exchanges_")
        scenario = json.loads((root / "scenarios" / f"{stem}.json").read_text(encoding="utf-8"))
        v1 = scenario["exchanges"][int(rest.split("_")[0])]["response"]["json"]
        pairs.append((path.name, v1, json.loads(path.read_text(encoding="utf-8"))))
    return pairs


def _held_equal(name: str, v1: dict, v2: dict) -> list[tuple[str, dict, dict]]:
    """Pairs built from recorded pair `name` that hold equal the rows no recorded pair does:
    each scope option that serves years offered on v2 over those years, as it is over the
    release it was recorded on (`OptionAvailability.years`), and each part graded medium
    with its loose-match warning (`ResolvedSpec.confidence`)."""
    import copy

    out = []
    graded = copy.deepcopy(v2)
    for a, b in zip(v1.get("parts") or [], graded.get("parts") or [], strict=False):
        options = {
            alt.get("id"): alt
            for alt in b.get("alternatives") or []
            if alt.get("relation") == "scope"
        }
        resolved = (a.get("spec") or {}).get("resolved") or {}
        for choice in (resolved.get("scope_choices") or {}).get("choices") or []:
            for option in choice.get("options") or []:
                years = (option.get("availability") or {}).get("years")
                if years and (alt := options.get(option["option_id"])) is not None:
                    alt.pop("reason", None)
                    alt |= {"available": True, "years": [list(span) for span in years]}
    if graded != v2:
        out.append((f"{name} served over its years", v1, graded))
    loose = copy.deepcopy(v1), copy.deepcopy(v2)
    for a, b in zip(loose[0].get("parts") or [], loose[1].get("parts") or [], strict=False):
        resolved = (a.get("spec") or {}).get("resolved")
        if resolved and resolved.get("confidence") == "high":
            resolved["confidence"] = "medium"
            warning = {"code": "loose_match", "severity": "info", "params": {"label": "x"}}
            b["warnings"] = [*(b.get("warnings") or []), warning]
            out.append((f"{name} graded medium", *loose))
            break
    return out


def _perturbed(value: object) -> object:
    """`value` with every leaf changed: a text reversed behind a marker, a flag flipped, a
    number moved by one."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if isinstance(value, str):
        return "x" + value[::-1]
    if isinstance(value, list):
        return [_perturbed(item) for item in value]
    if isinstance(value, dict):
        return {key: _perturbed(item) for key, item in value.items()}
    return value


def test_every_compared_row_fails_the_pair_when_its_v2_value_changes():
    """For each compared register row, the first recorded scenario pair on which the row is
    equal with a value at its v2 path, with every v2 leaf at the row's path changed (a row
    whose v1 member is a whole object, which compares only that its home is filled, has its
    home dropped), is unapproved. Pairs built from recorded ones (`_held_equal`) follow the
    recorded pairs. The rows no pair holds equal are listed in `UNPOPULATED`."""
    import copy

    from scripts import consumer_equality as eq
    from scripts.replay_v1_v2 import compared_rows

    entries = load_approved()
    pairs = _scenario_pairs()
    pairs += [held for recorded in pairs for held in _held_equal(*recorded)]
    unpopulated: list[str] = []
    passed: list[str] = []
    for row in compared_rows():
        paths = [p.strip() for p in row["v2_path"].split("|")]
        # A pair equal with nothing at the v2 path (a map's `-`) has no v2 value to change.
        pair = next(
            (
                p
                for p in pairs
                if eq.outcome(row, p[1], p[2])[0] == "equal"
                and any(_ for path in paths for _ in eq.walk(p[2], path))
            ),
            None,
        )
        if pair is None:
            unpopulated.append(row["member"])
            continue
        name, v1, v2 = pair
        changed = copy.deepcopy(v2)
        spots = {
            (id(parent), key): (parent, key)
            for path in paths
            for parent, key, _ in eq.walk(changed, path)
            if isinstance(parent, dict)
        }
        whole = any(
            isinstance(item, dict)
            for path in eq.envelope_paths(row)
            for _, _, leaf in eq.walk(v1, path)
            for item in (leaf if isinstance(leaf, list) else [leaf])
        )
        for parent, key in spots.values():
            if whole:
                del parent[key]
            else:
                parent[key] = _perturbed(parent[key])
        judged = judge(v1, changed, entries)
        caught = {d["name"] for d in judged.unapproved}
        if row["member"] in _CAUGHT_BY_ANOTHER_ROW and judged.verdict == "unapproved":
            caught.add(row["member"])
        if row["member"] not in caught:
            passed.append(f"{row['member']} on {name}: {judged.verdict}")
    assert passed == []
    lines = UNPOPULATED.read_text(encoding="utf-8").splitlines()
    expected = [member for line in lines if (member := line.split("#")[0].strip())]
    assert sorted(unpopulated) == expected


def _problem_pair(v1_status: int, retryable: bool, v2_status: int, action: str) -> dict:
    return {
        "status": v1_status,
        "v1": {"status": v1_status, "code": "upstream_unavailable", "retryable": retryable},
        "request": {"input": {"kind": "raw_text", "query": "GDP India"}},
        "v2_status": v2_status,
        "v2_problem": "upstream_unavailable",
        "v2_action": action,
    }


@pytest.mark.parametrize(
    ("pair", "differ"),
    [
        (_problem_pair(503, True, 503, "retry"), []),
        (_problem_pair(400, False, 503, "retry"), ["status", "recovery"]),
        (_problem_pair(503, False, 503, "retry"), ["recovery"]),
        (_problem_pair(503, True, 502, "retry"), ["status"]),
    ],
    ids=["same", "v1-400-v2-503", "recovery", "status"],
)
def test_a_problem_with_one_code_matches_only_with_the_same_status_and_recovery(pair, differ):
    with patch("scripts.replay_v1_v2.mapping", return_value={"kind": "mapped", "differences": []}):
        result = report({"a": pair}, load_approved())

    case = result["cases"]["a"]
    assert case["verdict"] == ("unapproved" if differ else "problem")
    assert [d["name"] for d in case["differences"]] == differ


def test_a_pair_answering_another_request_under_its_id_fails_the_binding():
    request = {"input": {"kind": "raw_text", "query": "GDP India"}}
    pair = {"status": "unreplayable", "corpus_request": request}
    changed = {"input": {"kind": "raw_text", "query": "GDP Kenya"}}
    result = report({"a": pair, "b": pair}, load_approved(), corpus={"a": changed, "c": request})

    assert result["corpus"] == {"missing": ["c"], "extra": ["b"], "changed": ["a"]}
    assert failures(result, allow_unreplayable={"a", "b"}, required=()) == [
        "missing cases: c",
        "extra cases: b",
        "changed cases: a",
    ]


@pytest.mark.parametrize(
    "corpus",
    [{"a": {"q": 2}}, {}],
    ids=["changed-request", "case-left"],
)
def test_the_run_refuses_a_corpus_the_bank_did_not_record(monkeypatch, corpus):
    from search.eval.bank import digest

    metadata = {"answers": {"a": {}}, "requests_sha256": digest({"a": {"q": 1}})}
    monkeypatch.setattr("search.eval.bank_cli.case_requests", lambda _ids: corpus)
    with pytest.raises(BankError):
        bound_requests(metadata, ())


def _topped_bank(root: Path, monkeypatch: pytest.MonkeyPatch, *, live: str) -> dict:
    """A full bank in `root` holding one read, with every input of `top_up` but the bank's
    files stubbed: the staged release records `dc_serving_revision` "rev-a", the mixer
    serves `live`, and the replay adds one read, `model-added`. Returns the replayed cases."""
    import gzip
    import hashlib
    from types import SimpleNamespace

    from search.eval.bank import canonical

    reads = root / "reads.json.gz"
    reads.write_bytes(gzip.compress(canonical({"http-kept": 1}).encode(), mtime=0))
    metadata = {
        "scope": "full",
        "files": {"graph-release-head/x": "1"},
        "stages": {"bind": "1"},
        "reads_sha256": hashlib.sha256(reads.read_bytes()).hexdigest(),
    }
    (root / "manifest.json").write_text(canonical(metadata) + "\n")
    replayed: dict = {}

    async def replaying(bank, requests, **_):
        replayed.update(requests)
        bank.remember("model-added", 2)
        return {}

    release = SimpleNamespace(manifest=SimpleNamespace(dc_serving_revision="rev-a"))
    monkeypatch.setattr("search.eval.bank_cli.staged_inputs", lambda _root: metadata["files"])
    monkeypatch.setattr("search.eval.bank_cli.configure", lambda *_, **__: None)
    monkeypatch.setattr("search.eval.bank_cli.replay_inputs", lambda *_, **__: nullcontext())
    monkeypatch.setattr("search.eval.bank_model.stage_versions", lambda: metadata["stages"])
    monkeypatch.setattr(
        "dfo_data_tools.indexes.binding.release.bound_release_or_none", lambda: release
    )
    monkeypatch.setattr("scripts.replay_v1_v2._serving_revision", lambda: live)
    monkeypatch.setattr("scripts.replay_v1_v2.bound_requests", lambda *_: {"a": {}})
    monkeypatch.setattr("scripts.replay_v1_v2.replay", replaying)
    return replayed


def _bank_reads(root: Path) -> dict:
    """The reads of the bank in `root`, refusing a reads file its manifest's digest does not
    name, as a replay does."""
    import gzip
    import hashlib

    from search.eval.bank_cli import reads_path

    metadata = json.loads((root / "manifest.json").read_text())
    reads = reads_path(root, metadata)
    assert hashlib.sha256(reads.read_bytes()).hexdigest() == metadata["reads_sha256"]
    return json.loads(gzip.decompress(reads.read_bytes()))


def test_a_top_up_stopped_after_writing_its_reads_leaves_a_usable_bank(tmp_path, monkeypatch):
    """The manifest swap is the top-up's only commit point: a top-up stopped once its new
    reads and manifest are written still leaves a bank whose manifest names reads with its
    digest, and the next top-up runs over it."""
    from scripts.replay_v1_v2 import top_up

    _topped_bank(tmp_path, monkeypatch, live="rev-a")
    with (
        patch("scripts.replay_v1_v2.shutil.rmtree", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        top_up(tmp_path)

    assert _bank_reads(tmp_path) == {"http-kept": 1, "model-added": 2}
    assert top_up(tmp_path)["added"] == {}
    assert _bank_reads(tmp_path) == {"http-kept": 1, "model-added": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "manifest.json",
        json.loads((tmp_path / "manifest.json").read_text())["reads"],
    ]


def test_a_top_up_refuses_when_the_mixer_serves_another_revision_than_the_staged_release(
    tmp_path, monkeypatch
):
    from scripts.replay_v1_v2 import top_up

    replayed = _topped_bank(tmp_path, monkeypatch, live="rev-b")
    manifest = (tmp_path / "manifest.json").read_bytes()
    with pytest.raises(BankError):
        top_up(tmp_path)

    assert replayed == {}
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    assert _bank_reads(tmp_path) == {"http-kept": 1}


def test_a_full_run_fails_on_an_approval_no_pair_used():
    entries = load_approved()
    result = report({}, entries, corpus={}, full=True)

    rows = sorted(e.id for e in entries if e.kind == "row")
    assert result["unused"] == rows
    assert failures(result, allow_unreplayable=(), required=()) == [
        f"approved no pair: {', '.join(rows)}"
    ]
    assert report({}, entries, corpus={})["unused"] is None


def test_the_route_7_rows_a_judged_pair_holds_are_compared_and_none_blocked():
    route_7 = {r["member"] for r in load_register() if r["v2_path"] == "route 7"}
    counts = row_counts([], route_7=route_7)

    assert counts["blocked"] == sum(bool(r["blocked"]) for r in load_register())
    assert counts["compared"] == len(route_7)


_SLOT_MENU = {
    "key": {"axis": "how", "property": {"ref": "crsCooperationModality", "label": "modality"}},
    "options": [
        {
            "value": {"ref": {"ref": "ModalityB", "label": "pooled"}, "value_kind": "enum_value"},
            "relation": "root",
            "served_rows": 7,
            "served_rows_exact": True,
        }
    ],
    "truncated": False,
    "source": "observed",
}
_SLOT_V1 = {"parts": [{"spec": {"resolved": {"slot_options": [_SLOT_MENU]}}}]}
_SLOT_V2 = {"parts": [{"dataset": {"id": "spec_x"}}]}
_SLOT_PAGE = {
    "part": 0,
    "role": "crsCooperationModality",
    "currency": None,
    "status": 200,
    "items": [{"id": "ModalityB", "label": "pooled", "rows": 7, "rows_exact": True, "edits": []}],
    "partial": False,
}


@pytest.mark.parametrize(
    ("pages", "different"),
    [
        pytest.param([_SLOT_PAGE], False, id="page-states-the-menu"),
        pytest.param([], True, id="no-page"),
        pytest.param(None, True, id="pair-without-pages"),
        pytest.param([_SLOT_PAGE | {"partial": True}], None, id="cut-page"),
        pytest.param(
            [{k: v for k, v in _SLOT_PAGE.items() if k != "partial"}], None, id="unmarked"
        ),
    ],
)
def test_a_held_route_7_row_is_judged_against_the_page_the_case_read(pages, different):
    """A slot menu the v1 part prefetched on a part route 4 named a dataset for is judged
    against route 7's page; with no page, as for a pair recorded before the replay read
    route 7, every slot row v1 holds differs. A `200` page route 7 marked partial, or did
    not mark complete, evidences no row. The slot stream event, which the buffered menu
    mirrors, is judged with it."""
    out, evidenced = route_7_differences(_SLOT_V1, _SLOT_V2, pages)

    if different is None:
        assert (out, evidenced) == ([], set())
        return
    slot_rows = {
        r["member"]
        for r in load_register()
        if r["v2_path"] == "route 7" and r["member"].startswith(("SlotOption.", "stream.key"))
    }
    assert {"SlotOption.value", "stream.key"} <= evidenced
    assert evidenced <= slot_rows
    assert {d["name"] for d in out} == (evidenced if different else set())


def test_a_part_route_4_named_no_dataset_for_reads_no_route_7():
    out, evidenced = route_7_differences(_SLOT_V1, {"parts": [{"status": "no_data"}]}, [])
    assert (out, evidenced) == ([], set())


_ROUTE_7_PARAMETERS = frozenset({"axis", "currency", "page_size", "page_token"})


def test_the_case_reads_every_page_of_route_7_and_keeps_its_problems():
    """Two pages of the slot menu's role, followed by its token, partial when either page
    is, and a problem for the currency, each kept as route 7 answered it."""
    import httpx

    seen: list[dict[str, str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        query = dict(request.url.params)
        seen.append(query)
        assert request.url.path == "/v2/datasets/spec_x/options"
        # Route 7 refuses a query without `axis` and a name it does not take.
        unknown = sorted(set(query) - _ROUTE_7_PARAMETERS)
        if unknown or "axis" not in query:
            return httpx.Response(
                400, json={"code": "request_invalid", "parameter": (unknown or ["axis"])[0]}
            )
        if query["axis"] == "currency":
            return httpx.Response(503, json={"code": "service_unavailable"})
        if "page_token" not in query:
            return httpx.Response(
                200, json={"items": [{"id": "a"}], "partial": True, "next_page_token": "t"}
            )
        return httpx.Response(200, json={"items": [{"id": "b"}], "partial": False})

    v1 = {
        "parts": [
            {
                "spec": {
                    "resolved": {
                        "slot_options": [_SLOT_MENU],
                        "unit_conversion": {"currencies": []},
                    }
                }
            }
        ]
    }

    async def read() -> list:
        transport = httpx.MockTransport(answer)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            return await route_7_pages(client, v1, _SLOT_V2)

    pages = asyncio.run(read())

    assert pages == [
        {
            "part": 0,
            "role": "crsCooperationModality",
            "currency": None,
            "status": 200,
            "items": [{"id": "a"}, {"id": "b"}],
            "partial": True,
        },
        {
            "part": 0,
            "role": "currency",
            "currency": None,
            "status": 503,
            "code": "service_unavailable",
        },
    ]
    assert [q.get("page_token") for q in seen] == [None, "t", None]
    assert {q["page_size"] for q in seen} == {"500"}


@pytest.mark.parametrize(
    ("action", "refs", "change", "different"),
    [
        pytest.param("refused", [], {}, False, id="graph-miss"),
        pytest.param("refused-offer", [], {}, True, id="graph-miss-offered"),
        pytest.param("capped", [], {}, False, id="at-limit"),
        pytest.param("overflow", [], {}, True, id="above-limit"),
        pytest.param("partial", [], {}, True, id="wrong-country-on-partial-page"),
        pytest.param("stored", ["GHA", "KEN", "NGA"], {}, False, id="stored-members"),
        pytest.param("none", [], {}, True, id="all-actions-missing"),
        pytest.param("edit-only", [], {}, True, id="add-missing"),
        pytest.param("add-only", [], {}, True, id="edit-missing"),
        pytest.param("unknown", [], {}, True, id="directional-coverage-and-actions-missing"),
        pytest.param("years", [], {}, False, id="directional-years-only-on-v2"),
        pytest.param("bad-years", [], {}, True, id="directional-years-reversed"),
        pytest.param("changed-years", [], {}, True, id="directional-years-differ"),
        pytest.param("place", [], {}, False, id="place-coverage-unknown"),
        pytest.param("no-remove", [], {}, True, id="remove-missing"),
        pytest.param("set", ["KEN"], {}, False, id="replace"),
        pytest.param("set", ["KEN"], {"base": "spec_other"}, True, id="other-part"),
        pytest.param("set", ["UGA"], {}, True, id="other-country"),
        pytest.param("set", ["KEN"], {"clear": ["roles.provider"]}, True, id="drops-provider"),
        pytest.param("add", ["GHA", "KEN", "NGA"], {}, False, id="add"),
        pytest.param("add", ["GHA", "NGA", "UGA"], {}, True, id="adds-another"),
        pytest.param("add", ["KEN"], {}, True, id="drops-members"),
        pytest.param("remove", ["NGA"], {}, False, id="remove"),
        pytest.param("remove", ["GHA"], {}, True, id="removes-another"),
        pytest.param("remove", [], {}, True, id="clears-role"),
    ],
)
def test_route_7_entity_choice_changes_only_the_named_country(action, refs, change, different):
    import json

    scenario = (
        Path(__file__).resolve().parents[2] / "contract/client/scenarios/answer-definite-fetch.json"
    )
    spec = json.loads(scenario.read_bytes())["exchanges"][0]["response"]["json"]["parts"][0]["spec"]
    spec["definition"]["identity"]["entities"]["destination"] = ["country/GHA", "country/NGA"]
    country = "country/GHA" if action in {"remove", "no-remove"} else "country/KEN"
    if action in {"refused", "refused-offer"}:
        country = "country/NOWHERE"
    option = {"value": {"ref": {"ref": country, "label": country}}}
    if action not in {"unknown", "place"}:
        option["coverage"] = {"has_data": True, "window": {"start_year": 2015, "end_year": 2022}}
    menu = {"role": "observationAbout" if action == "place" else "destination", "options": [option]}
    spec["resolved"] = {"entity_options": [menu]}
    v1 = {"parts": [{"spec": spec}]}
    edit = {"base": "spec_x", "set": {"roles": {"recipient": [country]}}}
    selection = {"recipient": [f"country/{ref}" for ref in refs]}
    toggle = {"base": "spec_x", "set": {"roles": selection}, **change}
    item = {"id": country, "label": country}
    offers = {"set": edit}
    if "coverage" in option:
        item["coverage"] = {"from": 2015, "to": 2022}
    if action in {"set", "add-only", "years", "bad-years", "changed-years"}:
        offers["add"] = {
            "base": "spec_x",
            "set": {"roles": {"recipient": ["country/GHA", country, "country/NGA"]}},
        }
    if action in {"set", "add", "remove"}:
        offers[action] = toggle
    if action in {"none", "unknown", "place", "add-only"}:
        del offers["set"]
    page = {"part": 0, "role": "recipient", "status": 200, "items": [item], "partial": False}

    if action in {"years", "bad-years"}:
        del option["coverage"]
    if action == "bad-years":
        item["coverage"]["to"] = 2010
    if action == "changed-years":
        item["coverage"]["to"] = 2021
    if action == "place":
        page["role"] = "place"
    if action in {"refused", "refused-offer"}:
        from scripts.replay_v1_v2 import _refused_members

        page["refused_members"] = _refused_members("recipient", {country: None})
        assert page["refused_members"] == [country]
        if action == "refused":
            del offers["set"]
    if action == "partial":
        page["partial"] = True
        edit["set"]["roles"]["recipient"] = ["country/UGA"]
    if action in {"capped", "overflow"}:
        from dfo_apis.v2.answer.edits import public_of

        members = [f"country/X{i:04d}" for i in range(1024)]
        base = public_of(spec["definition"]["identity"])
        base["roles"]["recipient"] = members
        page["definition"] = base
        if action == "overflow":
            offers["add"] = {"base": "spec_x", "set": {"roles": {"recipient": [country, *members]}}}
    if action == "stored":
        from dfo_apis.v2.answer.edits import public_of

        page["definition"] = public_of(spec["definition"]["identity"])
        spec["definition"]["identity"]["entities"]["destination"] = ["country/UGA"]
        offers["add"] = toggle
    item["edits"] = [
        {"label": country, "change": change, "edit": edit} for change, edit in offers.items()
    ]

    differences, evidenced = route_7_differences(v1, _SLOT_V2, [page])

    assert evidenced
    assert bool(differences) is different


def test_a_posted_base_reads_the_stored_dataset_of_its_case() -> None:
    """Route 4 opens the store with the request's deadline to describe a posted `base`."""
    from dfo_apis.stores.specs.reader import StoredDefinition
    from dfo_apis.v2.builds import stored_dataset
    from tests.apis.v2.options_support import StoredDatasets

    held = StoredDefinition(
        spec_id="spec_x",
        schema_version=1,
        identity={},
        identity_bytes=b"{}",
        identity_digest="sha256:replay",
        identity_version="2",
    )
    case = SimpleNamespace(stored=StoredDatasets({"spec_x": held}))

    assert stored_dataset(_CaseStore(lambda: case), "spec_x").id == "spec_x"
