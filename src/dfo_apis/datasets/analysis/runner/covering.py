"""What each member an `aggregate` leaves out covers in the frames it reads.

Leaving out one cell can leave the member's money in the sum, as the United Kingdom's IATI rows sit
under its agencies. So a party covers the bodies below it, a code the codes below it, and a group
its members with their bodies. Coverage is part of the op-spec, so a changed membership or code
index gives a request another id.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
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
    with_coverage,
)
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
    """The function returned takes the indices of the roots a call reads."""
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
    return left_out_covers(codes, resolved) if rules is None else rules.covers(resolved)


def bilateral_flows_alone(
    identity: Mapping[str, object], trace: Mapping[str, Any], *, codes: CodeIndex
) -> bool:
    """Whether the version has aid whose every variable leaves a provider's core contributions out
    of its figure, over the destinations the identity binds.
    """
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
    """The members a call leaves out whose core contributions stay in the sum, by the indices of the
    roots it reads. `None` with no code index.

    Such a member is a provider that is a country, or a group with a country among its members or
    the rows that went, while the sum still adds a multilateral's figures. A multilateral left out
    takes its figure with it. There is none unless every root is known to leave core contributions
    out of a provider's figure, since in a total that counts them they went with the country.
    """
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
    """`working` with the coverage of each `leave_out` entry filled. With no code index an entry has
    none, which the engine refuses.

    A tree that states all its coverage, as a stored recipe does, keeps it while none of its roots
    is in `moved`. Once one moves, all its coverage is filled again, since a body that has since
    joined a member would otherwise stay in the sum, or go from one side of a comparison alone.
    """
    for_roots = source_covers(codes, rules, resolved)

    replays = rules is not None and rules.replays

    def filled(node: dict[str, Any], *, kept: bool | None = None) -> dict[str, Any]:
        """`kept` is whether the tree around `node` keeps its coverage, `None` at its top."""
        if "root" in node or not (replays or _leaves_out(node)):
            return node
        if kept is None:
            kept = data_roots(node).isdisjoint(moved) and None not in left_out_coverage(node)
        inputs = {slot: filled(child, kept=kept) for slot, child in node["inputs"].items()}
        node = {**node, "inputs": inputs}
        if kept or replays:
            node[REPLAYED] = True
        if kept:
            return node
        parameters = node["op_spec"]["parameters"]
        entries = leave_out_entries(parameters)
        if not entries or len(entries) != len(parameters["leave_out"]):
            return node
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
        return {**node, "op_spec": {**node["op_spec"], "parameters": parameters}}

    return filled(working)


def _leaves_out(node: Mapping[str, Any]) -> bool:
    return "root" not in node and (
        bool(leave_out_entries(node["op_spec"]["parameters"]))
        or any(map(_leaves_out, node["inputs"].values()))
    )


def _grouped(entries: Sequence[Mapping[str, Any]], group_by: object) -> set[str]:
    """The columns of `entries`, as they spell them, that `group_by` names too. One may use the flow
    axis and the other the column's name. The two are one column, since `planning.column_for`
    refuses an axis with several.
    """
    words = (
        [word for word in group_by if isinstance(word, str)] if isinstance(group_by, list) else []
    )

    def names(column: str, word: str) -> bool:
        axis = role_key_axis(column)
        return column == word or (axis == role_key_axis(word) and axis in (column, word))

    columns = {column for one in entries if isinstance(column := one.get("column"), str)}
    return {column for column in columns if any(names(column, word) for word in words)}


def moved_roots(planned: Sequence[PlannedRoot], resolved: Sequence[ResolvedRoot]) -> set[int]:
    """The indices of roots read at another version than planned, or under another enrichment stamp
    than the recipe records. A change of party kinds moves the stamp alone.
    """
    return {
        index
        for index, (named, read) in enumerate(zip(planned, resolved, strict=True))
        if named.root.content_version != read.dataset.content_version
        or named.recorded_stamps - {read.record.get("enrichment_stamp")}
    }


def _datasets_read(roots: Sequence[ResolvedRoot]) -> frozenset[str] | None:
    found: set[str] = set()
    for root in roots:
        if root.datasets is None:
            return None
        found.update(root.datasets)
    return frozenset(found)


def _depth(root: ResolvedRoot, system: str) -> int | None:
    """The depth `system`'s codes were summed up to, `None` where they were not."""
    options: Any = root.record.get("options") or {}
    return ((options.get("groupby") or {}).get("levels") or {}).get(system)
