from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_data_tools.platform.vocabulary.columns import plural_noun, role_noun
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from dfo_data_tools.platform.vocabulary.roles import (
    GENERIC_ROLE_WORDING,
    RoleAxis,
    residual_members_text,
)

_ROLE_SCOPE_MAX_NAMED_LABELS = 3


type AxisRoleNames = Mapping[str, str]
"""The graph role an answer's StatVars declare on each flow axis, whose noun names the axis as the
frame's column does.
"""


NO_ROLE_NAMES: AxisRoleNames = MappingProxyType({})


def _role_noun(axis: EntityRoleKey, role_names: AxisRoleNames) -> str:
    role = role_names.get(axis)
    return axis_noun(axis) if role is None else role_noun(role)


def _role_scope_axis_clause(axis: EntityRoleKey, role_names: AxisRoleNames) -> str:
    return f"No {_role_noun(axis, role_names)} was named"


def role_scope_defaulted_base(axis: EntityRoleKey, role_names: AxisRoleNames) -> str:
    clause = _role_scope_axis_clause(axis, role_names)
    return f"{clause}, so the answer covers every {_role_noun(axis, role_names)} with data"


def _role_scope_counted_base(
    axis: EntityRoleKey, member_count: int, residual_count: int, role_names: AxisRoleNames
) -> str:
    noun = _role_noun(axis, role_names)
    parties = member_count - residual_count
    counted = {1: f"the one {noun}", 2: f"both {plural_noun(noun)}"}.get(
        parties, f"all {parties} {plural_noun(noun)}"
    )
    if residual_count:
        residual_axis: RoleAxis = "destination" if axis == "destination" else "origin"
        residual_noun = dataclasses.replace(
            GENERIC_ROLE_WORDING.noun(residual_axis), singular=noun, plural=plural_noun(noun)
        )
        residuals = residual_members_text(residual_axis, residual_count, residual_noun)
        counted = f"{counted} and {residuals}" if parties else residuals
    clause = _role_scope_axis_clause(axis, role_names)
    return f"{clause}, so the answer covers {counted} with data"


def role_scope_defaulted_message(
    axis: EntityRoleKey,
    *,
    member_count: int | None,
    residual_count: int = 0,
    bound_dcids: Sequence[str],
    label_of: Callable[[Sequence[str]], Sequence[str]],
    role_names: AxisRoleNames = NO_ROLE_NAMES,
) -> str:
    """The warning for a defaulted scope on open `axis`.

    `member_count` counts the members the read plan serves, totals left out, `residual_count` of
    them residual. It is None when a response's answers serve different members. `label_of` returns
    labels in input order.
    """
    if member_count is None:
        base = role_scope_defaulted_base(axis, role_names)
    else:
        base = _role_scope_counted_base(axis, member_count, residual_count, role_names)
    if not bound_dcids:
        return f"{base}."
    preposition = "from" if axis == "destination" else "to"
    if len(bound_dcids) > _ROLE_SCOPE_MAX_NAMED_LABELS:
        opposite: EntityRoleKey = "origin" if axis == "destination" else "destination"
        named = f"any of the {len(bound_dcids)} {plural_noun(_role_noun(opposite, role_names))}"
    else:
        labels = label_of(bound_dcids)
        if len(labels) == 1:
            named = labels[0]
        elif len(labels) == 2:
            named = f"{labels[0]} or {labels[1]}"
        else:
            named = f"{', '.join(labels[:-1])}, or {labels[-1]}"
    return f"{base} {preposition} {named}."
