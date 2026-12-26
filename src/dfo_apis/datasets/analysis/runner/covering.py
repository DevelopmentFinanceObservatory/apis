"""What each member an `aggregate` leaves out covers in the frames it reads, for the engine
(`dfo_analysis_engine.verbs.leave_out.Covers`), from the code index and the membership policy.

Leaving out one cell can leave the member's money in the sum. On IATI the United Kingdom's rows
sit under its agencies, and a CRS sector's records are apart from its sub-sectors'. So a party
covers the bodies below it, a code the codes below it, and a group its members, each with their
own bodies, and its own total too on a column the sum groups by, where no total is settled.

What a name covers is part of the op-spec (`LeaveOut.covered`), so a changed membership or code
index gives a request another id. `with_left_out` fills it before the request key is taken. A
step takes it from the code index. A stored recipe keeps the coverage it holds while all its
roots are read at the versions it names. Once one of them moves, every sum of the recipe takes
its coverage from the code index, since a body that joined a member since would otherwise stay
in the sum, or go from one side of a comparison alone. Under `rolling: "tree"` it takes it from
the code index whatever its roots' versions (`planning._follow_tree`). The three keys of a
calculation differ in whether they name coverage (`dfo_analysis_engine.spec.recipe`): the normal
form leaves it out, so a card stored on the recipe is drawn on either frame.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict
from functools import cache
from typing import Any

from dfo_analysis_engine.run.evaluate import REPLAYED, CoreContributors, data_roots
from dfo_analysis_engine.spec.recipe import left_out_coverage
from dfo_analysis_engine.verbs.leave_out import (
    Covered,
    Covers,
    LeavingOut,
    judged_cells,
    with_coverage,
)
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot
from dfo_apis.datasets.analysis.runner.planning import PlannedRoot, leave_out_entries
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_PREFIX,
    ResolvedRoot,
    policy_members,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_text
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.core_contributions import (
    holds_a_multilateral,
    is_country,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def left_out_covers(
    codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], Covers] | None:
    """For the indices of the roots of `resolved` whose rows a call reads, what the member a
    `leave_out` names covers in a column, `None` with no code index:

    - A code covers itself and the codes below it, and is held by the codes above it where a
      parent's row totals its children's (`_code_covers`). The codes its system declares for
      amounts with no stated code go with it, to be counted where they stay.
    - A party covers its bodies in the datasets the roots read (`CodeIndex.party_closure`).
    - A party total with a declared group, or a group the membership policy lists, covers its
      current members (`policy_members`), each with its bodies, and the residuals the total
      counts beside them. One with no known members covers nothing, which the engine refuses.
    - Any other place covers itself.

    A code of no axis, a party the index does not list and a place that is no country may be the
    name of a group, so each is `Covered.unlisted`. A party that the datasets do not publish, nor
    any body below it, may be inside the row of a party above it, as an agency is inside its
    country's on the CRS.
    """
    if codes is None:
        return None
    index = codes

    def for_roots(roots: frozenset[int]) -> Covers:
        read = [resolved[root] for root in sorted(roots)]
        datasets = _datasets_read(index, read)

        @cache
        def covers(column: str, member: str) -> Covered:
            system = column.removeprefix(STAT_VAR_PREFIX)
            if system in index.declarations:
                depths = {depth for root in read if (depth := _depth(root, system)) is not None}
                return _code_covers(index, member, system=system, depths=depths)
            axis = role_key_axis(column)
            if axis is None:
                members = policy_members(member)
                return Covered(
                    refs=members,
                    group=bool(members),
                    unlisted=not all(is_country(index, one) for one in members or {member}),
                )
            return _party_covers(index, member, axis=axis, datasets=datasets)

        return covers

    return for_roots


def core_contributors(
    codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], CoreContributors] | None:
    """For the indices of the roots of `resolved` whose rows a call reads, the members it leaves
    out whose core contributions stay in the sum, `None` with no code index. A member is one
    where it is a country, or a group with a country among its members or the rows that went, on
    the provider side, while the sum still adds a multilateral's figures
    (`holds_a_multilateral`). A multilateral left out takes its own figure with it. There is
    none unless every root is known to leave core contributions out of a provider's own figure
    (`ResolvedRoot.bilateral_flows_alone`): in a total that counts them, they went with the
    country."""
    if codes is None:
        return None
    index = codes

    def members_of(party: str) -> frozenset[str]:
        row = index.parties.get(party)
        group = party if row is None else row.totals
        return frozenset() if group is None else policy_members(group)

    def for_roots(roots: frozenset[int]) -> CoreContributors:
        read = [resolved[root] for root in sorted(roots)]

        def contributors(leaving_out: LeavingOut) -> list[str]:
            if not all(
                root.bilateral_flows_alone is not None and root.bilateral_flows_alone()
                for root in read
            ):
                return []
            datasets = _datasets_read(index, read)
            multilateral = {
                column
                for column, cells in leaving_out.cells_kept
                if role_key_axis(column) == "origin"
                and any(
                    holds_a_multilateral(index, cell, members=members_of(cell), datasets=datasets)
                    for cell in cells
                )
            }
            return [
                one.member
                for one in leaving_out.members
                if one.column in multilateral
                and any(
                    is_country(index, party)
                    for party in (
                        one.member,
                        *((*one.refs, *members_of(one.member)) if one.group else ()),
                    )
                )
            ]

        return contributors

    return for_roots


def with_left_out(
    working: dict[str, Any],
    resolved: Sequence[ResolvedRoot],
    *,
    codes: CodeIndex | None,
    moved: Collection[int] = (),
) -> dict[str, Any]:
    """The working tree `working` over `resolved`, each `leave_out` entry given its coverage from
    `codes`. Each stored recipe in it is decided whole. It keeps the coverage it states, each sum
    that leaves members out and each op-spec above one marked `REPLAYED`, while its roots are all
    outside `moved`, the indices of roots read at another version than the recipe names
    (`moved_roots`). Once one of them moves, or where the recipe follows the request's tree
    (`planning._follow_tree`), all its coverage is dropped and filled again. A tree with
    no `leave_out` is unchanged. With no code index an entry to fill has no coverage, which the
    engine refuses."""
    for_roots = left_out_covers(codes, resolved)

    def filled(node: dict[str, Any], *, kept: bool | None = None) -> dict[str, Any]:
        """`node` with its coverage. `kept` is whether the stored recipe around it keeps its
        own, `None` outside one."""
        if not _leaves_out(node):
            return node
        step = node.get("step")
        if kept is None and step is None:
            kept = data_roots(node).isdisjoint(moved) and None not in left_out_coverage(node)
        inputs = {slot: filled(child, kept=kept) for slot, child in node["inputs"].items()}
        node = {**node, "inputs": inputs}
        if kept:
            return {**node, REPLAYED: True}
        parameters = _parameters(node)
        entries = leave_out_entries(parameters)
        if not entries or len(entries) != len(parameters["leave_out"]):
            return node
        # A request states no coverage (`planning`), so what is dropped is a stored op-spec's.
        entries = [
            {name: value for name, value in entry.items() if name != "covered"} for entry in entries
        ]
        if for_roots is not None:
            entries = with_coverage(
                entries,
                for_roots(data_roots(node)),
                grouped=_grouped(entries, parameters.get("group_by")),
            )
        parameters = {**parameters, "leave_out": entries}
        if step is None:
            return {**node, "op_spec": {**node["op_spec"], "parameters": parameters}}
        return {**node, "step": step.model_copy(update={"arguments": parameters})}

    return filled(working)


def _parameters(node: Mapping[str, Any]) -> Mapping[str, Any]:
    """The parameters of the derived working node `node`, a request's step or a stored
    op-spec."""
    step = node.get("step")
    return node["op_spec"]["parameters"] if step is None else step.arguments


def _leaves_out(node: Mapping[str, Any]) -> bool:
    """Whether a sum at or under the working node `node` leaves members out."""
    return "root" not in node and (
        bool(leave_out_entries(_parameters(node))) or any(map(_leaves_out, node["inputs"].values()))
    )


def _grouped(entries: Sequence[Mapping[str, Any]], group_by: object) -> set[str]:
    """The columns of `entries`, as they spell them, that `group_by` names too. A request may
    name one column by its flow axis in one place and by its own name in the other. The axis is
    refused where several columns are on it (`planning.column_for`), so the two are one."""
    words = (
        [word for word in group_by if isinstance(word, str)] if isinstance(group_by, list) else []
    )

    def names(column: str, word: str) -> bool:
        axis = role_key_axis(column)
        return column == word or (axis == role_key_axis(word) and axis in (column, word))

    columns = {column for one in entries if isinstance(column := one.get("column"), str)}
    return {column for column in columns if any(names(column, word) for word in words)}


def moved_roots(planned: Sequence[PlannedRoot], resolved: Sequence[ResolvedRoot]) -> set[int]:
    """The indices of `resolved` read at another version than `planned` names, a root that names
    none included, or under another enrichment stamp than a recipe's record of it states. A
    version keeps its `content_version` across a change of party kinds, which moves the stamp
    alone (`dfo_analysis_engine.spec.recipe.root_identity`)."""
    return {
        index
        for index, (named, read) in enumerate(zip(planned, resolved, strict=True))
        if not isinstance(named.root, DatasetRoot)
        or named.root.content_version != read.dataset.content_version
        or named.recorded_stamps - {read.record.get("enrichment_stamp")}
    }


def holders_digest(
    working: Mapping[str, Any], resolved: Sequence[ResolvedRoot], *, codes: CodeIndex | None
) -> str | None:
    """The sha256 of what `codes` says of each cell the engine judges for a member the tree
    `working` leaves out (`judged_cells`), at the sum that leaves it out and at every node above,
    which may pool a column that sum lists. `None` where no node is checked. What may hold a cell,
    its class and whether the index lists it decide refusals alone, so the op-spec leaves them out
    (`Covered`) and the request key has them (`answers.request_key`)."""
    for_roots = left_out_covers(codes, resolved)
    if for_roots is None:
        return None
    judged: list[object] = []

    def walk(node: Mapping[str, Any]) -> list[tuple[str, str, frozenset[str]]]:
        """Record what `node` is checked for, and return each member left out at or under it:
        its column, its name and the cells the op-spec says it covers."""
        if "root" in node:
            return []
        below = [one for _, child in sorted(node["inputs"].items()) for one in walk(child)]
        own = [
            (column, value, frozenset(covered[value]["refs"]))
            for entry in leave_out_entries(_parameters(node))
            if isinstance(column := entry.get("column"), str)
            and isinstance(covered := entry.get("covered"), dict)
            for value in entry["values"]
        ]
        left_out = [*own, *below]
        if left_out and not node.get(REPLAYED):
            covers = for_roots(data_roots(node))
            judged.extend(
                [column, cell, asdict(held)]
                for column, member, covered in left_out
                for cell, held in judged_cells(column, member, covered, covers)
            )
        return left_out

    walk(working)
    if not judged:
        return None
    # `sorted` gives each set of cells one order.
    text = json.dumps(judged, default=sorted, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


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


def _depth(root: ResolvedRoot, system: str) -> int | None:
    """The depth `root` was read with `system`'s codes summed up to (`GroupbyOptions.levels`),
    `None` where it was read by its own codes."""
    options: Any = root.record.get("options") or {}
    return ((options.get("groupby") or {}).get("levels") or {}).get(system)


def _code_covers(index: CodeIndex, code: str, *, system: str, depths: Collection[int]) -> Covered:
    """What `code` covers in a column of `system`'s codes. In a system whose parent rows total
    their children's (`CodeSystemDeclaration.disjoint_from_children` false), every code above it
    holds it. In any other, a parent's row is apart from its children's, and a read summed up
    to one of `depths` moves a code's amounts to its ancestor at that depth alone
    (`CodeIndex.ancestor_at_depth`)."""
    row = index.code_by_dcid(code)
    if row is None or row.code_system != system:
        return Covered(unlisted=True)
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
