from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache

from dfo_data_tools.datacommons.graph.wire.records import ArcTarget
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index


@cache
def _index_provenances(index: CodeIndex) -> dict[str, tuple[str, ...]]:
    """Keyed on the index object's identity, so a synthetic index gets a separate map."""
    return {row.dcid: row.datasets for row in index.statvars}


def index_provenance(stat_var: str) -> str | None:
    provenances = _index_provenances(get_index()).get(stat_var, ())
    return provenances[0] if len(provenances) == 1 else None


def facet_provenance(stat_var: str, raw: Mapping[str, object]) -> str | None:
    """A fixture naming none means the code index's dataset, which a mint and a Search read plan
    serve the member from.
    """
    stated = raw.get("provenanceId")
    return stated if isinstance(stated, str) else index_provenance(stat_var)


def arc_targets(
    read: Mapping[str, Mapping[str, tuple[str, ...]] | None],
    nodes: Mapping[str, Mapping[str, Sequence[str]]],
) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
    return {
        dcid: None
        if arcs is None
        else {
            prop: tuple(
                ArcTarget(
                    value=value,
                    name=next(iter(nodes.get(value, {}).get("name", ())), None),
                    types=tuple(nodes.get(value, {}).get("typeOf", ())),
                )
                for value in values
            )
            for prop, values in arcs.items()
        }
        for dcid, arcs in read.items()
    }
