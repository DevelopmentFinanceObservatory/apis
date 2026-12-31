"""``measure``: the answer's five-tuple, slot bindings and, where pinned, statistical variables.

A measure matches when one of its forms (one per family, or the inline shape) matches on
every shape key it gives, every bound slot (a value, or a list for a set binding), every
open slot, and the exact `StatVar` set when it pins one. On a candidates part, one candidate
must match the shape and slots, and each pinned `StatVar` must be served by a distinct
candidate. Extra candidates pass and their count is not asserted. The shape and slots are read
from the stored definition of each dataset the part names (``native.slot_bindings``) and the
members from ``ScoreContext.members``. Slots the form does not name are not asserted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_spec_kit.identity import IdentityError

from search.eval.cases import BoundValue, Gl, MeasureForm, StatusExpect
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    MembersRefused,
    PartView,
    Result,
    ScoreContext,
    all_of,
    any_of,
    fail,
    infra_error,
    pairs_one_to_one,
    register_part,
    unconfirmed,
    unverifiable,
)
from search.eval.checks.native import dataset_ids, open_slot, refused_members, slot_bindings


def _bound(
    slot: str, expected: BoundValue, bindings: Mapping[str, frozenset[str] | None]
) -> Result:
    if unconfirmed(expected):
        return unverifiable(f"slot {slot} is unconfirmed")
    want = frozenset(map(str, expected if isinstance(expected, list) else [expected]))
    got = bindings.get(slot)
    if got != want:
        shown = sorted(got) if got is not None else "unbound"
        return fail(f"slot {slot}: got {shown}, expected {sorted(want)}")
    return PASS


@register_part("measure")
def measure(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer matches one of the expected measure's forms."""
    expected = block.measure
    if expected is None:
        return NA
    return _native_measure(expected.forms, part, ctx)


def _native_measure(forms: list[MeasureForm], part: PartView, ctx: ScoreContext) -> Result:
    """Score the stored definitions and exact membership of the datasets the part names."""
    if ctx.datasets is None:
        return unverifiable("measure: no public dataset reader")
    ids = dataset_ids(part)
    if ids is None:
        return unverifiable("measure: dataset references are missing or incomplete")
    try:
        datasets = [(dataset_id, ctx.datasets(dataset_id)) for dataset_id in ids]
        return any_of(_native_form(form, datasets, part, ctx) for form in forms)
    except MembersRefused as exc:
        return refused_members(exc).at("stat_vars")
    except READ_ERRORS as exc:
        return infra_error(f"measure: dataset or membership read failed: {exc}")


def _native_form(
    form: MeasureForm,
    datasets: list[tuple[str, Mapping[str, Any]]],
    part: PartView,
    ctx: ScoreContext,
) -> Result:
    if form.unconfirmed or isinstance(form.shape, Gl):
        return unverifiable("measure: shape or bound slots are unconfirmed")
    readings = []
    for _dataset_id, dataset in datasets:
        definition = dataset.get("definition")
        if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
            readings.append(unverifiable("measure: base definition is unavailable"))
            continue
        shape = definition.get("shape")
        if not isinstance(shape, Mapping):
            readings.append(unverifiable("measure: the definition has no readable shape"))
            continue
        if "variable" in shape and (form.shape or form.bound or form.open):
            readings.append(unverifiable("measure: the pinned variable does not state its shape"))
            continue
        results = []
        for key, expected in form.shape.items():
            if unconfirmed(expected):
                results.append(unverifiable(f"shape {key} is unconfirmed"))
                continue
            got = shape.get("measure" if key == "measured_property" else key)
            if key == "measurement_denominator" and isinstance(got, Mapping):
                if got.get("unresolved") is True:
                    results.append(unverifiable("shape denominator is unresolved"))
                    continue
                got = got.get("ref")
            if got != expected:
                results.append(fail(f"shape {key}: got {got!r}, expected {expected!r}"))
        try:
            bindings = slot_bindings(definition)
        except IdentityError as exc:
            readings.append(unverifiable(f"measure: the definition's slots are unreadable: {exc}"))
            continue
        results.extend(_bound(slot, value, bindings) for slot, value in form.bound.items())
        results.extend(
            unverifiable(f"open slot {slot} is unconfirmed")
            if unconfirmed(slot)
            else open_slot(str(slot), definition, bindings)
            for slot in form.open
        )
        readings.append(all_of(results) if results else PASS)
    reading = any_of(readings)
    if form.stat_vars is None:
        return reading
    if unconfirmed(form.stat_vars):
        return all_of([reading, unverifiable("stat_vars are unconfirmed")])
    if ctx.members is None:
        return all_of([reading, unverifiable("stat_vars: no complete membership reader")])
    wanted = list(map(str, form.stat_vars))
    try:
        member_sets = [
            set(ctx.members(dataset_id, dataset.get("definition") or {}))
            for dataset_id, dataset in datasets
        ]
    except MembersRefused as exc:
        return all_of([reading, refused_members(exc).at("stat_vars")])
    if part.status == "candidates":
        matched = pairs_one_to_one(
            len(wanted), len(member_sets), lambda i, j: wanted[i] in member_sets[j]
        )
    else:
        matched = len(member_sets) == 1 and sorted(member_sets[0]) == sorted(wanted)
    return all_of([reading, PASS if matched else fail("stat_vars: exact membership did not match")])
