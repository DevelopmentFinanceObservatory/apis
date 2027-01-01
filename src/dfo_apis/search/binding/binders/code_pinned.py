"""Bind a part named only by a publisher code without a model call.

One menu shape whose members agree on every constraint value leaves the model nothing to choose.
"""

from __future__ import annotations

from collections.abc import Collection

from dfo_apis.search.binding.bind import (
    _listed_slots,
    _qualifier_menu,
    _UniversalBindOutput,
    ground_bind_output,
)
from dfo_apis.search.binding.binders.assembly import anchored_draft, elected_result
from dfo_apis.search.binding.binders.base import BindRequest, BindResult
from dfo_apis.search.binding.binders.house_policy import PolicyPool
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import member_constraint_values

CODE_PINNED_BINDER = "code"


def binds_on_code(request: BindRequest, *, members: Collection[str]) -> bool:
    """Whether the model has nothing to decide about `members`. A dropped phrase rules it out, since
    a model would read it as asking for every value of a slot.
    """
    return (
        len(request.shapes) == 1
        and not request.refused
        and not any(request.admitted_ties)
        and not any(request.candidate_menus)
        and not any(request.nominated_words)
        and not request.dropped_qualifier_phrases
        and members_agree(members)
    )


def members_agree(members: Collection[str]) -> bool:
    """Whether every member has an index row and they agree on every constraint value.

    A code covers variables across every value of an open slot (DT.DOD.DECT.CD leaves debtor type
    and maturity open).
    """
    rows = member_constraint_values(members)
    return rows is not None and all(row == rows[0] for row in rows[1:])


def code_pinned_bind(request: BindRequest) -> BindResult:
    (shape,) = request.shapes
    matches = request.admitted_qualifiers[0] if request.admitted_qualifiers else ()
    fixed = _qualifier_menu(shape, tuple(matches), (), request.withheld_measure_axes).fixed
    drafts: list[SlotBindingDraft] = []
    for slot in _listed_slots(shape, request.withheld_measure_axes):
        assert slot.property_dcid is not None  # `_listed_slots` keeps none without one
        anchors = [m for m in fixed if m.code_system == slot.property_dcid]
        drafted = None
        if slot.axis != "source":
            drafted = anchored_draft(shape, slot.axis, slot.property_dcid, anchors)
        drafts.append(
            drafted
            or SlotBindingDraft(axis=slot.axis, property_dcid=slot.property_dcid, kind="unbound")
        )
    grounded = ground_bind_output(
        _UniversalBindOutput(chosen_shape_index=0, bindings=drafts), [shape]
    )
    pool = PolicyPool(measuring=(0,))
    choice = request.apply_policies(pool, holds={0: True}, drafts=grounded.bindings)
    return elected_result(
        request,
        elected=0,
        drafts=grounded.bindings,
        drafted=grounded.drafted,
        binder=CODE_PINNED_BINDER,
        pool=pool,
        choice=choice,
    )
