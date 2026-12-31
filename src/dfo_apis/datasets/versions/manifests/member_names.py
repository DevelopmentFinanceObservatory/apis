"""The name of each place, party and code that a sentence states, where the graph gives it none.

A node can have a later name under the node aliases, and the graph then holds it under that one. A
published party, a code, and a group of the membership policy can have no node in the graph at all,
and the release or the policy names them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from dfo_apis.stores.specs.node_names import later_names, node_names
from dfo_apis.stores.specs.runtime import enabled_rules

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex


def names_to_read(refs: Iterable[str]) -> list[str]:
    """Each of `refs` once, with every other name of its node."""
    aliases = enabled_rules().aliases
    later = later_names(aliases)
    return list(
        dict.fromkeys(name for ref in refs for name in (ref, *node_names(ref, aliases, later)))
    )


def with_known_names(
    fields: Mapping[str, Mapping[str, str]], refs: Iterable[str], *, index: CodeIndex
) -> dict[str, Mapping[str, str]]:
    """The graph `fields` of `names_to_read(refs)`, with a `label` for each of `refs` that they lack
    one of and that has a name elsewhere: the graph's under another name of the node, else the one
    that `index` or the membership policy has (`listed_name`)."""
    # Imported where used, since the membership policy loads resolvekit.
    from dfo_data_tools.indexes.entity_resolution.shared import listed_name

    aliases = enabled_rules().aliases
    named = dict(fields)
    for ref in refs:
        if named.get(ref, {}).get("label"):
            continue
        names = (ref, *node_names(ref, aliases))
        label = next(
            (label for name in names if (label := fields.get(name, {}).get("label"))), None
        ) or next((label for name in names if (label := listed_name(name, index=index))), None)
        if label:
            named[ref] = {**named.get(ref, {}), "label": label}
    return named


def known_labels(
    labels: Mapping[str, str], refs: Iterable[str], *, index: CodeIndex
) -> dict[str, str]:
    """The name of each of `refs` that `labels` has none for and that has one elsewhere
    (`with_known_names`). A label that repeats its ref is no name."""
    fields = {ref: {"label": label} for ref, label in labels.items() if label != ref}
    lacking = [ref for ref in dict.fromkeys(refs) if ref not in fields]
    if not lacking:
        return {}
    named = with_known_names(fields, lacking, index=index)
    return {ref: named[ref]["label"] for ref in lacking if ref in named}


__all__ = ["known_labels", "names_to_read", "with_known_names"]
