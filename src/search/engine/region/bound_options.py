"""The other values a resubmit offers for its bound slots where the graph walk decides the
family: which values the family includes, and the members the mint resolves for each."""

from __future__ import annotations

import dataclasses
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from dfo_apis.search.families.series.member_facts import MemberFacts, walked_member_facts
from dfo_apis.search.families.values.bound_values import RoleClassWalks
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import OPTION_COVERAGE_PROBE_FAILED
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_apis.search.runtime.errors import (
    FamilyNotResolvableError,
    MembershipTooBroadError,
    RoleSignatureError,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    index_decides,
    listed_family_arcs,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    SINGLE_READ_CONCURRENCY,
    DegenerateObservationProperties,
    ProvisionalDenominatorReader,
    candidate_properties,
    filter_covered_expectations,
    matches_filter_covered,
)
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding, reverse_request
from dfo_data_tools.indexes.statvar_members.role_elections import confirm_member, read_alone
from dfo_data_tools.platform.runtime.executor import map_in_threads
from search.engine.region.promote_state import _PromoteState

type BoundOptions = dict[str, dict[str, dict[str, MemberFacts] | None]]
"""By bound property and option value, the members a pick of the value reads, or None for a
value whose members are undecided."""

_COUNTING: ContextVar[bool] = ContextVar("counting_bound_options", default=False)


@contextmanager
def counting_bound_options() -> Generator[None]:
    """Mark the answers the block runs as answers that list and count the other values of a
    bound slot of a graph-walked family: a resubmit reads them (`read_bound_options`) and a
    first answer counts those the code index lists (`option_coverage._known_option_members`).
    Route 7 of `/v2` runs its answers in this block, as does the description of a base, whose
    route 4 answer counts no menu (`unshown_reads`). Outside it a bound slot of a
    graph-walked family lists its bound value alone, uncounted."""
    token = _COUNTING.set(True)
    try:
        yield
    finally:
        _COUNTING.reset(token)


def counts_bound_options() -> bool:
    """Whether the running request's answers count the other values of a bound slot
    (`counting_bound_options`)."""
    return _COUNTING.get()


def read_bound_options(
    state: _PromoteState, query: FamilyQuery, axes: Sequence[str], walks: RoleClassWalks
) -> BoundOptions:
    """The values each bound slot of `axes` offers beside `query`'s other bindings
    (`_offered_values`), and the members the mint resolves for a pick of each
    (`_option_members`). A slot whose values cannot be listed whole is left out.

    Every read runs under `fail_open_read_budget_s`. A lost read, or the end of the budget,
    starts no further one: a slot whose values were not yet listed is left out, and a value
    whose members were not yet resolved is undecided. The `option_coverage_probe_failed`
    warning then keeps the answer out of every cache and marks a page built from it partial.
    The bound values resolve first, from the walk that elected the answer."""
    options: BoundOptions = {}
    complete = False
    with fail_open_reads(
        "bound slot options",
        budget_s=settings().fail_open_read_budget_s,
        about={"shape_id": state.regenerated_shape_id, "axes": list(axes)},
    ):
        for axis in axes:
            values = _offered_values(state, query, axis)
            if values is not None:
                options[axis] = dict.fromkeys(values)
        picks = [(axis, value) for axis, values in options.items() for value in values]
        picks.sort(key=lambda pick: query.slots[pick[0]] != ("value", pick[1]))

        def resolve(pick: tuple[str, str]) -> None:
            axis, value = pick
            options[axis][value] = _option_members(state, query, axis, value, walks)

        map_in_threads(
            resolve,
            picks,
            max_workers=SINGLE_READ_CONCURRENCY,
            thread_name_prefix="bound-option",
        )
        complete = True
    if not complete:
        state.warnings.append(
            Warning(
                code=OPTION_COVERAGE_PROBE_FAILED,
                severity="warn",
                message=(
                    "some other options of this answer's bound slots could not be read; "
                    "they are missing or listed without a row count."
                ),
            ).losing("slot")
        )
    return options


def _offered_values(state: _PromoteState, query: FamilyQuery, axis: str) -> list[str] | None:
    """The values of `axis` that a variable of `query`'s five-tuple includes together with
    its other bound slots, or None when more than `resubmit_axis_sample` variables may.

    The code index lists some five-tuples whole (`listed_family_arcs`). For any other, one
    reverse read takes the variables that name `axis` as a constraint and match the other
    value-bound slots, and one batch read takes their arcs. A batch read can drop an arc, so
    a variable is read again alone when its arcs lack what the reverse read established
    (`matches_filter_covered`, and `axis` in `constraintProperties`) or when its rejection
    rests on an absent arc.

    A variable the mint cannot admit is skipped: one whose `observationProperties` names
    `observationAbout` (`DegenerateObservationProperties`, the one error `confirm_member`
    raises for an untrusted read), and one with several values for a constraint."""
    slots: dict[str, SlotBinding] = {**query.slots, axis: ("unbound",)}

    scalars, constraints = filter_covered_expectations(query.five_tuple, slots)

    def value_of(dcid: str, arcs: Mapping[str, tuple[str, ...]] | None) -> tuple[str | None, bool]:
        """The value `dcid` gives `axis`, and whether an arc a read may have dropped decided
        there is none."""
        if (
            arcs is None
            or axis not in arcs.get("constraintProperties", ())
            or not matches_filter_covered(arcs, scalars, constraints)
        ):
            return None, True
        try:
            found = confirm_member(dcid, arcs, five_tuple=query.five_tuple, slots=slots)
        except DegenerateObservationProperties:
            return None, False
        if found.member is None:
            return None, found.absence_rejected
        return found.member.constraints[axis], False

    listed = listed_family_arcs(get_index(), query)
    if listed is not None:
        values = [value_of(dcid, arcs)[0] for dcid, arcs in listed.items()]
        return list(dict.fromkeys(value for value in values if value is not None))
    reader = state.materialise_graph
    if reader is None:
        return None
    if query.five_tuple.denominator_unresolved:
        reader = ProvisionalDenominatorReader(reader)
    request = reverse_request(query.five_tuple, slots)
    page = reader.node_subjects(
        request.dcid,
        property=request.property,
        filters={**request.filters, "constraintProperties": axis},
        max_results=settings().resubmit_axis_sample,
        deadline=state.deadline,
    )
    if page.truncated:
        return None
    properties = candidate_properties(slots)
    arcs = dict(reader.node_arcs_many(page.dcids, properties=properties))
    suspects = [dcid for dcid in page.dcids if value_of(dcid, arcs.get(dcid))[1]]
    arcs.update(read_alone(reader, suspects, properties=properties))
    values = [value_of(dcid, arcs.get(dcid))[0] for dcid in page.dcids]
    return list(dict.fromkeys(value for value in values if value is not None))


def _option_members(
    state: _PromoteState, query: FamilyQuery, axis: str, value: str, walks: RoleClassWalks
) -> dict[str, MemberFacts] | None:
    """The members the mint resolves for `query` with `axis` bound to `value`
    (`RoleClassWalks.family`), as a resubmit of that pick resolves them. None when the walk
    settles no member, refuses the family, or leaves it to the code index."""
    index = get_index()
    codes = index.expansion(value)
    binding: SlotBinding = ("value", codes[0]) if len(codes) == 1 else ("set", codes)
    pick = dataclasses.replace(query, slots={**query.slots, axis: binding})
    if index_decides(index, pick):
        return None
    try:
        walked = walks.family(pick, (), deadline=state.deadline).value
    except (RoleSignatureError, FamilyNotResolvableError, MembershipTooBroadError):
        return None
    if walked is None or not walked.group.members:
        return None
    return {
        member.stat_var: walked_member_facts(query.five_tuple, member)
        for member in walked.group.members
    }
