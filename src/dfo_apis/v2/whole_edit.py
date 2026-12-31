"""The whole of a stored dataset on one axis, the `whole` member of route 5's edit form.

`{"base": "spec_...", "whole": {"axis": ..., "option": ...}}` asks for the base's whole,
the same figure with every other choice of the base kept and one axis widened. `flow_scope`
widens to the option that counts every stream the base counts, and a flow side (`donor`,
`recipient`) to its published total or its members summed. `flow_scope` is Search's `provider`
scope axis, whose option ids begin with `provider:`. It has a name of its own here because a role
of a definition is called `provider` too, and a caller who asks for the whole of that role wants
every donor. The base is described as stored
(`stored_scope.read_stored_scope`), its whole derived with the records and facts that scope
is built over (`scope.whole.derive_whole`). The identity the whole compiles to is the
edited dataset, in its identity version 2 public form (`scope_edit.public_v2`). No model is
called. `option` names an option the axis offers as its whole or in its place, and its
absence the whole the axis declares.

The response states the pair once, in its `whole` member. It has the axis, the kind (`option`,
`published_total` or `sum_of_members`), the whole's option with its label. `rebind` is
the side option a provider whole takes beside it (DAC2a's total ODA to all recipients),
absent where no side moves. A refused whole answers 422 with the code and cause the whole
derivation gives, and as `alternatives` a ready edit for every option whose whole derives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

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
from dfo_data_tools.indexes.series_coverage.shared import (
    CoverageSnapshot,
    get_coverage_service,
)
from search.scope.whole import SIDE_RULES, WholeRefusal, derive_whole

_WHOLE_MEMBERS = frozenset({"axis", "option"})
_SCOPE_AXES: Mapping[str, Literal["provider", "donor", "recipient"]] = {
    "flow_scope": "provider",
    "donor": "donor",
    "recipient": "recipient",
}
"""Search's scope axis for each `axis` of a whole."""
_WIRE_AXES: Mapping[str, str] = {scope: axis for axis, scope in _SCOPE_AXES.items()}


@dataclass(frozen=True)
class StoredWhole:
    """The whole of a stored dataset: its scope, which states the pair in `derived`, and the
    route 5 response's `whole` member."""

    scope: PartScope
    member: dict[str, Any]


def checked_whole(value: object) -> WholeRequest:
    """The `whole` member as posted: an axis and, optionally, an option on it.

    Raises:
        ProblemError: `400 request_invalid` at `/whole`, or at the member it refuses.
    """
    if not isinstance(value, dict) or "axis" not in value:
        raise ProblemError("request_invalid", detail="whole is {axis, option?}.", pointer="/whole")
    if extra := sorted(frozenset(value) - _WHOLE_MEMBERS):
        raise ProblemError(
            "request_invalid", detail="whole has axis and option.", pointer=f"/whole/{extra[0]}"
        )
    axis = value["axis"]
    if not isinstance(axis, str) or axis not in _SCOPE_AXES:
        raise ProblemError(
            "request_invalid",
            detail="axis is flow_scope for every stream the base counts, donor for every donor, "
            "or recipient for every recipient.",
            pointer="/whole/axis",
        )
    try:
        return WholeRequest.model_validate(
            {"axis": _SCOPE_AXES[axis], "option_id": value.get("option")}
        )
    except ValidationError:
        raise ProblemError(
            "request_invalid",
            detail=f"option is an option on the {axis} axis.",
            pointer="/whole/option",
        ) from None


def whole_definition(
    runtime: DatasetsRuntime, known: KnownDefinition, request: WholeRequest
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The identity version 2 public definition of the whole of the edit base `known` on
    `request.axis`, and the response's `whole` member, compiled under the bound release's
    coverage.

    Raises:
        ProblemError: as `stored_base` raises, the 422 of a refused whole (`refused_whole`),
            `422 requested_option_unavailable` at `/whole` with the cause
            `option_not_applicable` for a whole whose options the base's identity cannot
            take, and as `scope_edit.public_v2` raises for the whole.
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
                detail=f"The whole of {dataset_id} on {_WIRE_AXES[request.axis]} cannot apply: {exc}.",
                pointer="/whole",
                cause="option_not_applicable",
            ) from None
        if isinstance(found, WholeRefusal):
            raise refused_whole(found, base_id=dataset_id, axis=_WIRE_AXES[request.axis])
        return public_v2(found.scope.compiled.identity), found.member


def stored_base(known: KnownDefinition) -> BaseIdentity:
    """The identity of the edit base `known` as stored, at either identity version, which its
    describe entry states (`identity_entry.describe_entry`).

    Raises:
        ProblemError: `400 request_invalid` at `/base` for a derived base, and for a base
            whose definition this process does not read or the describe entry cannot state,
            such as a version 2 base kept in its public form (`unreadable_base`), as route 5's
            set and clear answer it. `422 pinned_variable` at `/base` for a base that names one
            variable.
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
    """The `400 request_invalid` at `/base` for the base `dataset_id`, a dataset whose
    definition this process does not read, so it has no definition to edit."""
    return ProblemError(
        "request_invalid",
        detail=f"{dataset_id} has no identity version 2 base definition to edit.",
        pointer="/base",
    )


def stored_whole(
    base: BaseIdentity, request: WholeRequest, *, coverage: CoverageSnapshot
) -> StoredWhole | WholeRefusal:
    """The whole of the stored definition `base` on `request.axis`, or its refusal. The part
    is `base` described as stored (`stored_scope.StoredScope.compile`), and the whole
    derives over the records, facts and stored options that scope is built over. Call it with
    the release bound."""
    stored = read_stored_scope(base, coverage=coverage, identity_version=2)
    part = stored.compile()
    assert isinstance(part, PartScope), "a stored scope posts no entry to refuse"
    records, facts = stored.records, stored.facts
    whole = derive_whole(part, request, records=records, facts=facts, held=stored.tables.held)
    if isinstance(whole, WholeRefusal):
        return whole
    assert whole.derived is not None
    return StoredWhole(scope=whole, member=_member(part, whole.derived, records, facts))


_MOVES = "whole_moves_"
"""What the cause of a whole that moves another axis starts with, before that axis."""


def refused_whole(refusal: WholeRefusal, *, base_id: str, axis: str) -> ProblemError:
    """The 422 of `refusal`, the whole of `base_id` on `axis`: its code, its cause, and a
    ready edit asking for every option whose whole derives."""
    alternatives = [
        {
            "relation": "edit",
            "label": label,
            "edit": {"base": base_id, "whole": {"axis": axis, "option": option_id}},
        }
        for option_id, label in refusal.alternatives
    ]
    cause = refusal.cause
    if cause.startswith(_MOVES):
        moved = cause.removeprefix(_MOVES)
        cause = f"{_MOVES}{_WIRE_AXES.get(moved, moved)}"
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
    """The response's `whole` member for `derived`, with every option labelled as the table of the
    part's axis gives it."""
    member: dict[str, Any] = {
        "axis": _WIRE_AXES[derived.axis],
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
    """`{id, label}` of `option_id`, labelled as `part`'s table on `axis` gives it."""
    rule = SIDE_RULES[axis] if axis in SIDE_RULES else AXIS_RULES[axis]
    table = rule(part.compiled.identity, records.get(axis), facts)
    option = None if table is None else table.option(option_id)
    assert option is not None, f"the whole derived {option_id}, which its table offers"
    return {"id": option_id, "label": option.label}
