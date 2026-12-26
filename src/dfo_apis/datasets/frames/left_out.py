"""What a member that a sum leaves out covers: the cells of its column whose rows go with it, and those
that may include its amounts, by the code index and the membership policy.

A calculation reads it as it sums (`dfo_apis.datasets.analysis.runner.covering`), and a stored one is
judged by it, since its rows are those of another sum once a name covers something else
(`dfo_apis.datasets.serving.builds.staleness`).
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
    """What `member` of `column` covers in rows of `datasets`, `None` where one is not known:

    - A code covers itself and the codes below it, and is held by the codes above it where a
      parent's row totals its children's (`_code_covers`). The codes its system declares for
      amounts with no stated code go with it, to be counted where they stay. `depths` are those that
      the rows were summed up to, which change what holds a code alone.
    - A party covers its bodies in the datasets (`CodeIndex.party_closure`).
    - A party total with a declared group, or a group the membership policy lists, covers its
      current members (`policy_members`), each with its bodies, and the residuals the total
      counts beside them. One with no known members covers nothing, which the engine refuses.
    - Any other place covers itself.

    A code its system neither lists nor declares for amounts with no stated code, a party the
    index does not list and a place that is no country may be the name of a group, so each is
    `Covered.unlisted`. A party that the datasets do not publish, nor any body below it, may be
    inside the row of a party above it, as an agency is inside its country's on the CRS.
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
    """`datasets` as the index names them, every dataset that publishes a party where they are not
    known."""
    if datasets is None:
        return frozenset(
            dataset for party in index.parties.values() for dataset, _ in party.published
        )
    return frozenset(dataset.removeprefix("dcid:") for dataset in datasets)


def policy_members(group: str) -> frozenset[str]:
    """The members the membership policy lists for `group`, empty when it lists none, as
    `dfo_apis.search.scope.axes.region.policy_members` reads them. The policy is imported here, as
    `dfo_apis.search.models.terms.role_kinds` imports it, since building it loads resolvekit, which importing
    `dfo_apis.datasets` must not."""
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    if group not in policy:
        return frozenset()
    held = policy.members(group).members
    return frozenset(held) if isinstance(held, tuple) else frozenset()


def _code_covers(index: CodeIndex, code: str, *, system: str, depths: Collection[int]) -> Covered:
    """What `code` covers in a column of `system`'s codes. In a system whose parent rows total
    their children's (`CodeSystemDeclaration.disjoint_from_children` false), every code above it
    holds it. In any other, a parent's row is apart from its children's, and a read summed up
    to one of `depths` moves a code's amounts to its ancestor at that depth alone
    (`CodeIndex.ancestor_at_depth`)."""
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
    """The labels of `codes`, which a frame stored under the `axis_label` render format has as
    cells in place of dcids (`versions.EARLIER_RENDER_FORMATS`): those naming only codes of
    `codes`, then those another code of `system` shares. The first are part of the coverage the
    op-spec hashes, since a stored recipe over such a frame would sum other rows once a code is
    relabelled if it took its labels from the index of the day."""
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
    """What `party` covers on `axis` in `datasets`, with the class of each party."""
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
    """The class of `party`, `None` for one the index does not list, which may be inside any
    total."""
    row = index.parties.get(party)
    if row is None:
        return None
    return row.class_of(row.kind_over(axis, datasets) or row.kind)


__all__ = ["member_covers", "named_datasets", "policy_members"]
