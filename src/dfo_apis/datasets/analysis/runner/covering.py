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

A build of a derived version takes the coverage from its source's rules (`SourceRules`), which
keep it for the version's facts. A rebuild takes what the version recorded, and every step of it is
marked `REPLAYED`, as a sum over an input that lists the members beside one left out was judged
when the version was first built.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict
from functools import cache
from typing import Any

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_analysis_engine.run.evaluate import REPLAYED, data_roots
from dfo_analysis_engine.run.policy import CoreContributors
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
    ResolvedRoot,
    SourceRules,
    role_scope_of,
)
from dfo_apis.datasets.frames.left_out import member_covers, named_datasets, policy_members
from dfo_apis.datasets.versions.manifests.description_facts import (
    minted_flow_family,
    resolved_variables,
)
from dfo_apis.stores.dataset_records.trace_sources import trace_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.core_contributions import (
    counts_bilateral_flows_alone,
    holds_a_multilateral,
    is_country,
)
from dfo_data_tools.platform.vocabulary.roles import role_key_axis


def left_out_covers(
    codes: CodeIndex | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], Covers] | None:
    """For the indices of the roots of `resolved` whose rows a call reads, what the member a
    `leave_out` names covers in a column (`frames.left_out.member_covers`), `None` with no code
    index."""
    if codes is None:
        return None
    index = codes

    def for_roots(roots: frozenset[int]) -> Covers:
        read = [resolved[root] for root in sorted(roots)]
        datasets = _datasets_read(read)

        @cache
        def covers(column: str, member: str) -> Covered:
            system = column.removeprefix(STAT_VAR_PREFIX)
            depths = {depth for root in read if (depth := _depth(root, system)) is not None}
            return member_covers(index, column, member, datasets=datasets, depths=depths)

        return covers

    return for_roots


def source_covers(
    codes: CodeIndex | None, rules: SourceRules[Any] | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], Covers] | None:
    """What a member covers in the roots `resolved` (`left_out_covers`), as the `rules` of a
    build's source give it, or else by `codes`."""
    return left_out_covers(codes, resolved) if rules is None else rules.covers(resolved)


def bilateral_flows_alone(
    identity: Mapping[str, object], trace: Mapping[str, Any], *, codes: CodeIndex
) -> bool:
    """Whether a version of `identity` and `trace` holds aid whose every variable leaves a
    provider's core contributions out of its own figure (`counts_bilateral_flows_alone`), over
    the destinations its identity binds."""
    return minted_flow_family(
        identity, trace, code_index=codes
    ) == "aid" and counts_bilateral_flows_alone(
        codes,
        stat_vars=[ref for ref, count in resolved_variables(trace) if count != 0],
        datasets={ref.removeprefix("dcid:") for ref in trace_datasets(trace)},
        destinations=role_scope_of(identity).get("destination"),
    )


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
            providers = {
                column: cells
                for column, cells in leaving_out.cells_kept
                if role_key_axis(column) == "origin"
            }
            if not providers or not all(
                root.bilateral_flows_alone is not None and root.bilateral_flows_alone()
                for root in read
            ):
                return []
            datasets = named_datasets(index, _datasets_read(read))
            multilateral = {
                column
                for column, cells in providers.items()
                if any(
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


def source_core_contributors(
    codes: CodeIndex | None, rules: SourceRules[Any] | None, resolved: Sequence[ResolvedRoot]
) -> Callable[[frozenset[int]], CoreContributors] | None:
    """The `core_contributors` of the roots `resolved`, as the `rules` of a build's source give
    them, or else by `codes`."""
    return (
        core_contributors(codes, resolved) if rules is None else rules.core_contributors(resolved)
    )


def with_left_out(
    working: dict[str, Any],
    resolved: Sequence[ResolvedRoot],
    *,
    codes: CodeIndex | None,
    rules: SourceRules[Any] | None = None,
    moved: Collection[int] = (),
) -> dict[str, Any]:
    """The working tree `working` over `resolved`, each `leave_out` entry given its coverage by
    `source_covers`, or as the version that the `rules` rebuild recorded it. The `rules` keep what
    each entry was given, and a rebuild has every step marked `REPLAYED`. Each stored recipe in the
    tree is decided whole. It keeps the coverage it states, each sum
    that leaves members out and each op-spec above one marked `REPLAYED`, while its roots are all
    outside `moved`, the indices of roots read at another version than the recipe names
    (`moved_roots`). Once one of them moves, or where the recipe follows the request's tree
    (`planning._follow_tree`), all its coverage is dropped and filled again. Any other tree with
    no `leave_out` is unchanged. With no code index an entry to fill has no coverage, which the
    engine refuses."""
    for_roots = source_covers(codes, rules, resolved)

    replays = rules is not None and rules.replays

    def filled(node: dict[str, Any], *, kept: bool | None = None) -> dict[str, Any]:
        """`node` with its coverage. `kept` is whether the stored recipe around it keeps its
        own, `None` outside one."""
        if "root" in node or not (replays or _leaves_out(node)):
            return node
        step = node.get("step")
        if kept is None and step is None:
            kept = data_roots(node).isdisjoint(moved) and None not in left_out_coverage(node)
        inputs = {slot: filled(child, kept=kept) for slot, child in node["inputs"].items()}
        node = {**node, "inputs": inputs}
        if kept or replays:
            node[REPLAYED] = True
        if kept:
            return node
        parameters = _parameters(node)
        entries = leave_out_entries(parameters)
        if not entries or len(entries) != len(parameters["leave_out"]):
            return node
        # A request states no coverage (`planning`), so what is dropped is a stored op-spec's.
        entries = [
            {name: value for name, value in entry.items() if name != "covered"} for entry in entries
        ]
        roots = data_roots(node)
        read = [resolved[root] for root in sorted(roots)]
        grouped = _grouped(entries, parameters.get("group_by"))
        recorded = None if rules is None else rules.recorded_covers(read, grouped=grouped)
        if recorded is not None:
            entries = with_coverage(entries, recorded, grouped=grouped)
        elif for_roots is not None:
            entries = with_coverage(entries, for_roots(roots), grouped=grouped)
        if rules is not None:
            rules.record_left_out(read, entries, grouped=grouped)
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


def _datasets_read(roots: Sequence[ResolvedRoot]) -> frozenset[str] | None:
    """The datasets `roots` read rows from, `None` when one of them does not name its own."""
    found: set[str] = set()
    for root in roots:
        if root.datasets is None:
            return None
        found.update(root.datasets)
    return frozenset(found)


def _depth(root: ResolvedRoot, system: str) -> int | None:
    """The depth `root` was read with `system`'s codes summed up to (`GroupbyOptions.levels`),
    `None` where it was read by its own codes."""
    options: Any = root.record.get("options") or {}
    return ((options.get("groupby") or {}).get("levels") or {}).get(system)
