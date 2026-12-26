"""What each member an `aggregate` leaves out covers in the frames it reads, for the engine
(`dfo_analysis_engine.verbs.leave_out.Covers`), from the code index and the membership policy.

Leaving out one cell can leave the member's money in the sum. On IATI the United Kingdom's rows
sit under its agencies, and a CRS sector's records are apart from its sub-sectors'. So a party
covers the bodies below it, a code the codes below it, and a group its members, each with their
own bodies.

What a name covers is part of the op-spec (`LeaveOut.covered`), so a changed membership or code
index gives a request another id. `with_left_out` fills it before the request key is taken. A
step takes it from the code index. A stored recipe's step keeps the coverage it holds while its
roots are read at the versions the recipe names, and takes it from the code index once one of
them moves, since a body that joined a member since would otherwise stay in the sum. The recipe's
normal form leaves coverage out (`dfo_analysis_engine.spec.recipe`), so a card stored on the
recipe is drawn on either frame.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from functools import cache
from typing import Any

from dfo_analysis_engine.run.evaluate import REPLAYED
from dfo_analysis_engine.verbs.leave_out import Covered, Covers, with_coverage
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot
from dfo_apis.datasets.analysis.runner.planning import PlannedRoot, leave_out_entries
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_PREFIX,
    ResolvedRoot,
    policy_members,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_text
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def left_out_covers(
    codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], Covers] | None:
    """For the indices of the roots of `resolved` whose rows a call reads, what the member a
    `leave_out` names covers in a column, `None` with no code index:

    - A code covers itself and the codes below it, and is held by the codes above it where a
      parent's row totals its children's (`_code_covers`).
    - A party covers its bodies in the datasets the roots read (`CodeIndex.party_closure`).
    - A party total with a declared group, or a group the membership policy lists, covers its
      current members (`policy_members`), each with its bodies, and the residuals the total
      counts beside them. One with no known members covers nothing, which the engine refuses.
    - Any other place covers itself.
    """
    if codes is None:
        return None
    index = codes

    def for_roots(roots: frozenset[int]) -> Covers:
        read = [resolved[root] for root in sorted(roots)]
        datasets = _datasets_read(index, read)
        rolled_up = frozenset(axis for root in read for axis in _rolled_up_axes(root))

        @cache
        def covers(column: str, member: str) -> Covered:
            system = column.removeprefix(STAT_VAR_PREFIX)
            if system in index.declarations:
                return _code_covers(index, member, system=system, rolled_up=system in rolled_up)
            axis = role_key_axis(column)
            if axis is None:
                members = policy_members(member)
                return Covered(refs=members, group=bool(members))
            return _party_covers(index, member, axis=axis, datasets=datasets)

        return covers

    return for_roots


def with_left_out(
    working: dict[str, Any],
    resolved: Sequence[ResolvedRoot],
    *,
    codes: CodeIndex | None,
    moved: Collection[int] = (),
) -> dict[str, Any]:
    """The working tree `working` over `resolved`, each `leave_out` entry given its coverage from
    `codes`. A stored op-spec that states it keeps it and is marked `REPLAYED` while its data's
    roots are all outside `moved`, the indices of roots read at another version than the recipe
    names (`moved_roots`). Otherwise the stored coverage is dropped and filled again. A tree with
    no `leave_out` is unchanged. With no code index an entry to fill has no coverage, which the
    engine refuses."""
    for_roots = left_out_covers(codes, resolved)

    def filled(node: dict[str, Any]) -> dict[str, Any]:
        if "root" in node:
            return node
        node = {**node, "inputs": {slot: filled(child) for slot, child in node["inputs"].items()}}
        step = node.get("step")
        parameters = node["op_spec"]["parameters"] if step is None else step.arguments
        entries = leave_out_entries(parameters)
        if not entries or len(entries) != len(parameters["leave_out"]):
            return node
        roots = _data_roots(node)
        if step is None and all("covered" in entry for entry in entries):
            if not roots.intersection(moved):
                return {**node, REPLAYED: True}
            entries = [
                {name: value for name, value in entry.items() if name != "covered"}
                for entry in entries
            ]
        if for_roots is not None:
            entries = with_coverage(entries, for_roots(roots))
        parameters = {**parameters, "leave_out": entries}
        if step is None:
            return {**node, "op_spec": {**node["op_spec"], "parameters": parameters}}
        return {**node, "step": step.model_copy(update={"arguments": parameters})}

    return filled(working)


def moved_roots(planned: Sequence[PlannedRoot], resolved: Sequence[ResolvedRoot]) -> set[int]:
    """The indices of `resolved` read at another version than `planned` names, a root that names
    none included."""
    return {
        index
        for index, (named, read) in enumerate(zip(planned, resolved, strict=True))
        if not isinstance(named.root, DatasetRoot)
        or named.root.content_version != read.dataset.content_version
    }


def _data_roots(node: Mapping[str, Any]) -> frozenset[int]:
    """The indices of the roots under `node`'s inputs, whose rows its step reads."""
    if "root" in node:
        return frozenset({node["root"]})
    return frozenset().union(*(_data_roots(child) for child in node["inputs"].values()))


def _datasets_read(index: CodeIndex, roots: Sequence[ResolvedRoot]) -> frozenset[str]:
    """The datasets `roots` read rows from, every dataset that publishes a party when one of them
    does not name its own."""
    if any(root.datasets is None for root in roots):
        return frozenset(
            dataset for party in index.parties.values() for dataset, _ in party.published
        )
    return frozenset(
        dataset.removeprefix("dcid:") for root in roots for dataset in root.datasets or ()
    )


def _rolled_up_axes(root: ResolvedRoot) -> Collection[str]:
    """The axes `root` was read summed up to a depth of (`GroupbyOptions.levels`), where a
    parent's row has its children's amounts."""
    options: Any = root.record.get("options") or {}
    return ((options.get("groupby") or {}).get("levels") or {}).keys()


def _code_covers(index: CodeIndex, code: str, *, system: str, rolled_up: bool) -> Covered:
    """What `code` covers in a column of `system`'s codes. In a system whose parent rows total
    their children's (`CodeSystemDeclaration.disjoint_from_children` false), and in one read
    `rolled_up`, the codes above it hold it."""
    row = index.code_by_dcid(code)
    if row is None or row.code_system != system:
        return Covered()
    totals_children = not index.declarations[system].disjoint_from_children
    siblings = [one.dcid for one in index.codes if one.code_system == system]
    below = (
        {code, *(one for one in siblings if index.code_within(one, code))}
        if totals_children
        else set(index.expansion(code))
    )
    above = (
        {one for one in siblings if index.code_within(code, one)}
        if totals_children or rolled_up
        else set()
    )
    own, shared = _labels(index, below, system=system)
    above_own, above_shared = _labels(index, above, system=system)
    return Covered(
        refs=frozenset(below | own), held_by=frozenset(above | shared | above_own | above_shared)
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
    return Covered(
        refs=frozenset(refs),
        held_by=held_by,
        group=group_held,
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
