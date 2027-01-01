"""What a member that a sum leaves out covers: the cells whose rows go with it or may include its
amounts. A stored calculation is judged by it, since a change of coverage makes another sum.
"""

from __future__ import annotations

from collections.abc import Collection

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_analysis_engine.verbs.leave_out import Covered
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_text
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.core_contributions import is_country
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def member_covers(
    index: CodeIndex,
    column: str,
    member: str,
    *,
    datasets: Collection[str] | None,
    depths: Collection[int] = (),
) -> Covered:
    """What `member` of `column` covers in rows of `datasets`.

    A name that may stand for a group (an unknown code or party, a non-country place) is
    `Covered.unlisted`. A group with no known members covers nothing, which the engine refuses. A
    party the datasets do not publish may be inside the row of a party above it.
    """
    system = column.removeprefix(STAT_VAR_PREFIX)
    if system in index.declarations:
        return _code_covers(index, member, system=system, depths=depths)
    axis = role_key_axis(column)
    if axis is None:
        members = policy_members(member)
        return Covered(
            refs=members,
            group=bool(members),
            unlisted=not all(is_country(index, one) for one in members or {member}),
        )
    return _party_covers(index, member, axis=axis, datasets=named_datasets(index, datasets))


def named_datasets(index: CodeIndex, datasets: Collection[str] | None) -> frozenset[str]:
    """`None` means every dataset that publishes a party."""
    if datasets is None:
        return frozenset(
            dataset for party in index.parties.values() for dataset, _ in party.published
        )
    return frozenset(dataset.removeprefix("dcid:") for dataset in datasets)


def policy_members(group: str) -> frozenset[str]:
    """Imported here because building the policy loads resolvekit, which importing
    `dfo_apis.datasets` must not.
    """
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    return frozenset(shared_membership_policy().places(group))


def _code_covers(index: CodeIndex, code: str, *, system: str, depths: Collection[int]) -> Covered:
    """A parent's row holds its children only where `disjoint_from_children` is false. Elsewhere a
    sum up to one of `depths` moves a code's amounts to its ancestor at that depth alone.
    """
    row = index.code_by_dcid(code)
    if row is None or row.code_system != system:
        return Covered(unlisted=code not in index.declarations[system].not_stated)
    declaration = index.declarations[system]
    if declaration.disjoint_from_children:
        below = set(index.expansion(code))
        rolled = {index.ancestor_at_depth(code, depth) for depth in depths}
        above = {one for one in rolled if one is not None and one != code}
    else:
        listed = [one.dcid for one in index.codes_by_system[system]]
        below = {code, *(one for one in listed if index.code_within(one, code))}
        above = {one for one in listed if index.code_within(code, one)}
    own, shared = _labels(index, below, system=system)
    above_own, above_shared = _labels(index, above, system=system)
    unstated = declaration.not_stated - below
    unstated_own, _ = _labels(index, unstated, system=system)
    return Covered(
        refs=frozenset(below | own),
        held_by=frozenset(above | shared | above_own | above_shared),
        unstated=frozenset(unstated | unstated_own),
    )


def _labels(index: CodeIndex, codes: Collection[str], *, system: str) -> tuple[set[str], set[str]]:
    """Labels of `codes`, then those another code shares. The first are in the coverage the op-spec
    hashes, so a relabel cannot change which rows a stored recipe over label cells sums.
    """
    own: set[str] = set()
    shared: set[str] = set()
    for code in codes:
        row = index.code_by_dcid(code)
        if row is None:
            continue
        label = fold_text(row.label)
        named = {
            hit.dcid
            for hit in index.codes_by_text(row.label)
            if hit.code_system == system and fold_text(hit.label) == label
        }
        (own if named <= set(codes) else shared).add(row.label)
    return own, shared


def _party_covers(
    index: CodeIndex, party: str, *, axis: RoleAxis, datasets: frozenset[str]
) -> Covered:
    row = index.parties.get(party)
    total = index.totals_by_group.get(party) if row is None else row
    group = party if row is None else row.totals
    if row is not None and (row.kind_over(axis, datasets) or row.kind) != "total":
        members, group_held = frozenset({party}), False
    else:
        members = frozenset() if group is None else policy_members(group)
        group_held = row is not None or bool(members)
        if not group_held:
            members = frozenset({party})
    refs = {
        body
        for member in members
        for body in (member, *index.party_closure(member, axis=axis, datasets=datasets))
    }
    held_by: frozenset[str] = frozenset()
    if group_held and total is not None:
        held_by = frozenset({total.dcid})
        if refs:
            refs.update(total.residuals)
    elif refs == {party} and row is not None and not row.publishes(axis, datasets):
        held_by = frozenset(index.party_ancestors(party))
    return Covered(
        refs=frozenset(refs),
        held_by=held_by,
        group=group_held,
        unlisted=row is None and not group_held,
        classes={ref: _class_of(index, ref, axis=axis, datasets=datasets) for ref in refs},
    )


def _class_of(
    index: CodeIndex, party: str, *, axis: RoleAxis, datasets: frozenset[str]
) -> str | None:
    """`None` for a party the index does not list, which may be inside any total."""
    row = index.parties.get(party)
    if row is None:
        return None
    return row.class_of(row.kind_over(axis, datasets) or row.kind)


__all__ = ["member_covers", "named_datasets", "policy_members"]
