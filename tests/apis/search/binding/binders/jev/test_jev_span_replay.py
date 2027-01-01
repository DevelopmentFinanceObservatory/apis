"""Recorded Jev binds (`jev-1.13.0`, against dev) replayed through the pure assembly: the span rule
on real answers. The menu is rebuilt as the one shape the recordings elect, so the replay reads
the question ids, positions and taxonomy the bind did.

`recorded_drafts` follow the rule under test only for DPPG 2020's fourth run and PCBK's fourth, so
the replays assert `_SPANNED`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from dfo_apis.search.binding.bind import _QualifierMenu
from dfo_apis.search.binding.binders.base import BindRequest
from dfo_apis.search.binding.binders.jev.assemble import (
    Confidence,
    JevAnswers,
    assemble,
    span_round,
)
from dfo_apis.search.binding.binders.jev.menu import JevMenu, Prop
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.terms.vocab import Axis
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from tests.apis.search.support._binders import keep_the_pick

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


SPAN = Path(__file__).parents[5] / "fixtures" / "jev" / "span"


def _record(name: str) -> dict[str, Any]:
    return json.loads((SPAN / f"{name}.json").read_text())


def _prop(slot: str) -> Prop:
    axis, prop = slot.split(":")
    return cast(Axis, axis), prop


def recorded_menu(record: dict[str, Any]) -> JevMenu:
    slots = [(_prop(s["slot"]), s) for s in record["slots"]]
    props = [p for p, _s in slots]
    union = {p: [v["dcid"] for v in s["values"]] for p, s in slots}
    offered = {p: s.get("offered", union[p]) for p, s in slots}
    labels = {v["dcid"]: v["label"] for s in record["slots"] for v in s["values"]}
    shape = ShapeDraft(
        shape_id="recorded",
        label=record["variable"],
        pop_type_dcid="Thing",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=tuple(
            SlotKeyDraft(axis=axis, property_dcid=prop, label=s["label"])
            for (axis, prop), s in slots
        ),
        slot_taxonomy={f"{a}:{p}": values for (a, p), values in offered.items()},
        value_labels=labels,
    )
    fixed = tuple(
        QualifierMatch(
            code_system=prop, code_dcid=dcid, label=dcid, source="code", matched_text=dcid
        )
        for (_axis, prop), s in slots
        for dcid in s.get("fixed", ())
    )
    request = BindRequest(
        variable=record["variable"],
        shapes=[shape],
        query_text=record["query"],
        apply_policies=keep_the_pick,
    )
    return JevMenu(
        request,
        (_QualifierMenu(fixed=fixed, groups=()),),
        (tuple(props),),
        (offered,),
        {p: (s["label"], union[p]) for p, s in slots},
        labels,
        (),
    )


def recorded_answers(run: dict[str, Any]) -> JevAnswers:
    return JevAnswers(nouls=run["nouls"], choices=run["choices"])


def replay(record: dict[str, Any], run: dict[str, Any]) -> tuple[dict[str, list[str]], Confidence]:
    population = record["population"]
    output, conf = assemble(
        recorded_menu(record),
        recorded_answers(run),
        stated_form=None,
        populations={0: tuple(population)} if population is not None else None,
    )
    return _named(output.bindings), conf


def _named(drafts: list[SlotBindingDraft] | list[dict[str, Any]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for d in drafts:
        draft = d if isinstance(d, SlotBindingDraft) else SlotBindingDraft.model_validate(d)
        if draft.kind in ("value", "set") and draft.evidence == "mentioned":
            out[draft.property_dcid or ""] = sorted(draft.value_dcids)
    return out


_AO = {"financialPositionType": ["AmountOutstanding"]}
_PPG = {"guaranteeStatus": ["PublicOrPubliclyGuaranteed"]}

_SPANNED = {
    # "debt stocks" is the measure's, so amount outstanding stays as measure-worded. The debtor's
    # "public" loses to PPG's words.
    "kenya_words": {**_AO, **_PPG},
    "dppg_kenya": {**_AO, **_PPG},
    "dppg_kenya_2020": {**_AO, **_PPG},
    # Jev gives "public" and "publicly guaranteed" higher probabilities than PPG's four words, but
    # those are PPG's label.
    "ppg_kenya_ghana": _PPG,
    # "private sector" names the debtor (w 1.8) and the private creditors (w -0.1).
    "dpng_zambia": {
        **_AO,
        "guaranteeStatus": ["NotPubliclyGuaranteed"],
        "idsDebtorType": ["IDSDebtorTypePrivateSector"],
    },
    # The loan's "debt" is the measure's, and no member pairs a loan with commercial banks.
    "pcbk_bangladesh": {**_AO, "idsCreditorType": ["IDSCreditorTypePCBK"]},
    # "loans" is the measure's word. The finance type stays because members pair a health purpose
    # with a debt instrument.
    "health_loans": {
        "crsPurpose": ["CRSPurposeCode120"],
        "crsTypeOfFinance": ["CRSTypeOfFinance420"],
    },
    # Both typed values stay though no member has them together: the engine refuses on what the user
    # wrote.
    "public_sector_ppg": {**_AO, "idsDebtorType": ["IDSDebtorTypePS"], **_PPG},
}

# The guarantee status is drafted as a set, and its claimed words lie within PPG's label, so PPG
# keeps them.

_RUNS = [
    pytest.param(name, k, id=f"{name}-run{k}")
    for name in _SPANNED
    for k in range(len(_record(name)["runs"]))
]


@pytest.mark.parametrize(("name", "k"), _RUNS)
def test_a_recorded_bind_keeps_the_values_the_phrase_pays_for(name: str, k: int):
    record = _record(name)

    named, _conf = replay(record, record["runs"][k])

    assert named == _SPANNED[name]


@pytest.mark.parametrize("k", range(3))
def test_the_typed_pair_drops_only_the_instrument_whose_words_kept_values_hold(k: int):
    record = _record("public_sector_ppg")

    _named, conf = replay(record, record["runs"][k])

    assert conf.inferred == {"how:financingResource": ("DebtInstrument",)}


@pytest.mark.parametrize(
    "name", ["net_oda", "female_literacy_p0", "female_literacy_p1", "neonatal"]
)
def test_a_bind_naming_one_slot_asks_no_span_round_and_keeps_its_drafts(name: str):
    record = _record(name)
    (run,) = record["runs"]

    spans = span_round(recorded_menu(record), recorded_answers(run), stated_form=None)
    named, _conf = replay(record, run)

    assert spans.questions == {}
    assert named == _named(run["recorded_drafts"])


@pytest.mark.parametrize("name", list(_SPANNED))
def test_the_recorded_span_round_asks_what_the_rebuilt_menu_asks(name: str):
    record = _record(name)

    for run in record["runs"]:
        spans = span_round(recorded_menu(record), recorded_answers(run), stated_form=None)
        assert sorted(spans.questions) == sorted(q for q in run["choices"] if q.startswith("span|"))
