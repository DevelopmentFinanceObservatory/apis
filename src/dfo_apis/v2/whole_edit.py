"""The whole of a stored dataset on one axis, the `whole` member of route 5's edit form: the same
figure with every other choice kept and one axis widened. It calls no model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dfo_apis.search.models.request import WholeRequest
from dfo_apis.search.models.spec.scope import DerivedWhole, PartScope
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import ScopeAxis
from dfo_apis.search.scope.edits import ScopeTableError
from dfo_apis.search.scope.rules import AXIS_RULES
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.stored_scope import read_stored_scope
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.search.scope.vocabulary import option_axis
from dfo_apis.v2.answer.identity_entry import (
    NotDescribable,
    PinnedVariable,
    describe_entry,
    is_derived,
)
from dfo_apis.v2.known import KnownDefinition
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.scope_edit import public_v2
from dfo_apis.v2.scope_names import (
    engine_axis,
    engine_option,
    public_axis,
    public_cause,
    public_option,
)
from dfo_data_tools.indexes.series_coverage.shared import (
    CoverageSnapshot,
    get_coverage_service,
)
from search.scope.whole import SIDE_RULES, WholeRefusal, derive_whole

_WHOLE_MEMBERS = frozenset({"axis", "option"})
_WHOLE_AXES = frozenset({"flow_scope", "donor", "recipient"})


@dataclass(frozen=True)
class StoredWhole:
    scope: PartScope
    member: dict[str, Any]


def checked_whole(value: object) -> WholeRequest:
    """Raises `ProblemError` (`400 request_invalid`) at `/whole` or the member it refuses."""
    if not isinstance(value, dict) or "axis" not in value:
        raise ProblemError("request_invalid", detail="whole is {axis, option?}.", pointer="/whole")
    if extra := sorted(frozenset(value) - _WHOLE_MEMBERS):
        raise ProblemError(
            "request_invalid", detail="whole has axis and option.", pointer=f"/whole/{extra[0]}"
        )
    axis = value["axis"]
    if not isinstance(axis, str) or axis not in _WHOLE_AXES:
        raise ProblemError(
            "request_invalid",
            detail="axis is flow_scope for every stream the base counts, donor for every donor, "
            "or recipient for every recipient.",
            pointer="/whole/axis",
        )
    option = value.get("option")
    try:
        if option is not None and not str(option).startswith(f"{axis}:"):
            raise ValueError
        option_id = None if option is None else engine_option(option)
        return WholeRequest.model_validate({"axis": engine_axis(axis), "option_id": option_id})
    except ValueError:
        raise ProblemError(
            "request_invalid",
            detail=f"option is an option on the {axis} axis.",
            pointer="/whole/option",
        ) from None


def whole_definition(
    runtime: DatasetsRuntime, known: KnownDefinition, request: WholeRequest
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The identity version 2 definition of the whole of `known`, and the response's `whole` member.

    Call it with the release bound.

    Raises:
        ProblemError: as `stored_base` and `scope_edit.public_v2` raise, and `422` for a refused
            whole or one whose options the base cannot take.
    """
    dataset_id = known.dataset.id
    base = stored_base(known)
    with runtime.request_scope():
        coverage = get_coverage_service().snapshot()
        try:
            found = stored_whole(base, request, coverage=coverage)
        except ScopeTableError as exc:
            raise ProblemError(
                "requested_option_unavailable",
                detail=f"The whole of {dataset_id} on {public_axis(request.axis)} cannot apply: {exc}.",
                pointer="/whole",
                cause="option_not_applicable",
            ) from None
        if isinstance(found, WholeRefusal):
            raise refused_whole(found, base_id=dataset_id, axis=public_axis(request.axis))
        return public_v2(found.scope.compiled.identity), found.member


def stored_base(known: KnownDefinition) -> BaseIdentity:
    """The identity of the edit base `known` as stored.

    Raises:
        ProblemError: `400 request_invalid` at `/base` for a derived or unreadable base, and `422
            pinned_variable` for a base that names one variable.
    """
    if known.stored is None:
        raise unreadable_base(known.dataset.id)
    try:
        return describe_entry(known.stored).identity
    except PinnedVariable:
        raise ProblemError(
            "pinned_variable",
            detail=f"{known.dataset.id} names one variable, which this edit cannot apply to.",
            pointer="/base",
        ) from None
    except NotDescribable:
        if not is_derived(known.stored.identity):
            raise unreadable_base(known.dataset.id) from None
        raise ProblemError(
            "request_invalid",
            detail="A derived dataset has no scope, roles, window, unit or facets to edit.",
            pointer="/base",
        ) from None


def unreadable_base(dataset_id: str) -> ProblemError:
    return ProblemError(
        "request_invalid",
        detail=f"{dataset_id} has no identity version 2 base definition to edit.",
        pointer="/base",
    )


def stored_whole(
    base: BaseIdentity, request: WholeRequest, *, coverage: CoverageSnapshot
) -> StoredWhole | WholeRefusal:
    """Call it with the release bound."""
    stored = read_stored_scope(base, coverage=coverage, identity_version=2)
    part = stored.compile()
    assert isinstance(part, PartScope), "a stored scope posts no entry to refuse"
    records, facts = stored.records, stored.facts
    whole = derive_whole(part, request, records=records, facts=facts, held=stored.tables.held)
    if isinstance(whole, WholeRefusal):
        return whole
    assert whole.derived is not None
    return StoredWhole(scope=whole, member=_member(part, whole.derived, records, facts))


def refused_whole(refusal: WholeRefusal, *, base_id: str, axis: str) -> ProblemError:
    alternatives = [
        {
            "relation": "edit",
            "label": label,
            "edit": {"base": base_id, "whole": {"axis": axis, "option": public_option(option_id)}},
        }
        for option_id, label in refusal.alternatives
    ]
    cause = public_cause(refusal.cause)
    return ProblemError(
        refusal.code,
        detail=f"The whole of {base_id} on {axis} cannot be derived: {cause}.",
        pointer="/whole",
        cause=cause,
        alternatives=alternatives,
    )


def _member(
    part: PartScope,
    derived: DerivedWhole,
    records: dict[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
) -> dict[str, Any]:
    member: dict[str, Any] = {
        "axis": public_axis(derived.axis),
        "kind": derived.kind,
        "option": _labelled(part, derived.axis, derived.whole.option_id, records, facts),
    }
    if derived.rebind is not None:
        side = option_axis(derived.rebind)
        member["rebind"] = _labelled(part, side, derived.rebind, records, facts)
    return member


def _labelled(
    part: PartScope,
    axis: ScopeAxis,
    option_id: str,
    records: dict[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
) -> dict[str, str]:
    rule = SIDE_RULES[axis] if axis in SIDE_RULES else AXIS_RULES[axis]
    table = rule(part.compiled.identity, records.get(axis), facts)
    option = None if table is None else table.option(option_id)
    assert option is not None, f"the whole derived {option_id}, which its table offers"
    return {"id": public_option(option_id), "label": option.label}
