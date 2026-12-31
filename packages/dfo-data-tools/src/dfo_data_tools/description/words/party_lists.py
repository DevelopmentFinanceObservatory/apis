"""How a sentence names the parties or places that a definition binds to one role.

Up to four read by name. A longer list reads as the group whose countries it has ("the 54
countries in Africa"), with up to three others by name, else by its first names and how many follow
them ("Afghanistan, Burundi, Eritrea and 22 other recipients"). The residual members, which have the
amounts a source gives to no one party, follow by number, as an answer words them.

`PartyList.unnamed` has the members that such words do not tell, so a reader of the text that needs
them all can list them.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.party_kinds import party_split
from dfo_data_tools.platform.memo import membership_day
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    RoleNoun,
    members_phrase,
    residual_members_text,
    unnamed_text,
)

if TYPE_CHECKING:
    from dfo_data_tools.indexes.entity_resolution.pack.membership import (
        Membership,
        MembershipPolicy,
    )

MAX_NAMED = 3
"""The most members that a list names one by one."""

_DAC_REGION = "groups/OECD.DAC.Region."
"""The start of the id of each region as the OECD counts it, which reads as a region does."""

_WITH_ARTICLE = frozenset({"Americas", "Caribbean", "Middle East (DAC)"})
"""The regions whose name a sentence puts "the" before."""


@dataclass(frozen=True, slots=True)
class PartyList:
    """The `text` that names the members of a role, the `unnamed` ones that it does not tell, and the
    `group` whose countries they are, by its id, `None` where the text names none."""

    text: str
    unnamed: tuple[str, ...] = ()
    group: str | None = None


def party_list(
    refs: Sequence[str],
    *,
    name: Callable[[str], str | None],
    noun: RoleNoun,
    axis: RoleAxis | None,
    index: CodeIndex,
    datasets: Collection[str] = (),
    count_unnamed: bool = False,
) -> PartyList | None:
    """The words for `refs`, the members of a role on the flow `axis` (`None` for places), each
    named by `name` and counted by `noun`. `datasets` are the sources whose residual members count
    as such, every one where none is given. The members that the text names and that have no name
    are counted where `count_unnamed`, else the answer is `None`."""
    parties, residuals = _split(refs, axis=axis, index=index, datasets=datasets)
    found = None if len(parties) <= MAX_NAMED else _named_group(frozenset(parties))
    pieces: list[str] = []
    unnamed: list[str] = []
    if found is not None:
        pieces.append(found.phrase)
        named: Sequence[str] = found.others
    elif len(parties) <= MAX_NAMED:
        named = parties
    elif len(parties) == MAX_NAMED + 1:
        # The name of the last one is no longer than "1 other recipient".
        named = parties
    else:
        named, unnamed = parties[:MAX_NAMED], parties[MAX_NAMED:]
    labels = sorted(label for ref in named if (label := name(ref)) is not None)
    pieces += labels
    if nameless := len(named) - len(labels):
        if not count_unnamed:
            return None
        pieces.append(unnamed_text(nameless, noun))
    if unnamed:
        pieces.append(f"{len(unnamed)} other {noun.plural}")
    if residuals and axis is not None:
        pieces.append(residual_members_text(axis, len(residuals), noun))
        if found is None or set(residuals) != _residuals_of(found.ref, axis, index, datasets):
            unnamed += residuals
    text = pieces[0] if len(pieces) == 1 else f"{', '.join(pieces[:-1])} and {pieces[-1]}"
    return PartyList(text, tuple(unnamed), None if found is None else found.ref)


def _split(
    refs: Collection[str], *, axis: RoleAxis | None, index: CodeIndex, datasets: Collection[str]
) -> tuple[list[str], tuple[str, ...]]:
    """The parties of `refs`, sorted, and the residual members among them. A list that names each of
    its members has them all as parties."""
    listed = sorted(set(refs))
    if axis is None or len(listed) <= MAX_NAMED:
        return listed, ()
    residuals = party_split(listed, axis=axis, parties=index.parties, datasets=datasets).residuals
    return [ref for ref in listed if ref not in residuals], tuple(residuals)


def named_group(
    refs: Collection[str], *, axis: RoleAxis | None, index: CodeIndex, datasets: Collection[str]
) -> str | None:
    """The id of the group that `party_list` names `refs` by, `None` where it names none."""
    parties, _ = _split(refs, axis=axis, index=index, datasets=datasets)
    found = None if len(parties) <= MAX_NAMED else _named_group(frozenset(parties))
    return None if found is None else found.ref


def residuals_left_out(
    group: str,
    bound: Collection[str],
    *,
    axis: RoleAxis,
    index: CodeIndex,
    datasets: Collection[str],
) -> tuple[str, ...]:
    """The residual members that one of `datasets` counts in its total of `group`, and that `bound`,
    the members of a role on `axis` read for that group, has none of. The sum of `bound` is short
    of the total by them."""
    held = _residuals_of(group, axis, index, datasets)
    return tuple(sorted(held.difference(bound)))


def _residuals_of(
    group: str, axis: RoleAxis, index: CodeIndex, datasets: Collection[str]
) -> frozenset[str]:
    total = index.totals_by_group.get(group)
    if total is None:
        return frozenset()
    return frozenset(
        ref
        for ref in total.residuals
        if (party := index.parties.get(ref)) is not None and party.publishes(axis, datasets)
    )


@dataclass(frozen=True, slots=True)
class _Group:
    ref: str
    phrase: str
    others: tuple[str, ...] = ()


def _named_group(members: frozenset[str]) -> _Group | None:
    """The largest group or region whose countries are all among `members`, with the few others
    that `members` has, or with every other state and territory of it. `None` where there is none."""
    # Imported here: a reader of a stored text needs no resolver.
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    clock = membership_day.get()
    day = date.today() if clock is None else clock()
    for membership, countries, every in _groups(policy, day):
        if not countries <= members:
            continue
        others = members - countries
        region = membership.kind == "region" or membership.ref.startswith(_DAC_REGION)
        label = f"the {membership.label}" if membership.label in _WITH_ARTICLE else membership.label
        if len(others) <= MAX_NAMED:
            places = "countries" if region else None
            phrase = members_phrase(len(countries), label, places=places)
            return _Group(membership.ref, phrase, tuple(sorted(others)))
        if region and members == every:
            return _Group(membership.ref, f"the {len(every)} countries and territories in {label}")
    return None


@functools.lru_cache(maxsize=2)
def _groups(
    policy: MembershipPolicy, _day: date
) -> tuple[tuple[Membership, frozenset[str], frozenset[str]], ...]:
    """Each membership of `policy` with more than `MAX_NAMED` countries on that day, with them and
    with every country, state and territory of it: the largest first, and of those with the same
    countries a region, then the one of the shortest name."""
    from dfo_data_tools.indexes.entity_resolution.pack.membership import (
        COUNTRY_PROJECTIONS,
        DEFAULT_PROJECTION,
    )

    def held() -> Iterator[tuple[Membership, frozenset[str], frozenset[str]]]:
        for membership in policy:
            of = {
                projection: frozenset(found)
                for projection in COUNTRY_PROJECTIONS
                if isinstance(found := membership.members(projection), tuple)
            }
            countries = of.get(DEFAULT_PROJECTION, frozenset())
            if len(countries) > MAX_NAMED:
                yield membership, countries, frozenset().union(*of.values())

    return tuple(
        sorted(
            held(),
            key=lambda each: (
                -len(each[1]),
                each[0].kind != "region",
                len(each[0].label),
                each[0].ref,
            ),
        )
    )


__all__ = [
    "MAX_NAMED",
    "PartyList",
    "named_group",
    "party_list",
    "residuals_left_out",
]
