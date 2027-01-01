"""Graph-ref and provenance helpers for region grounding.

Provenance is named from the bound catalogue first, else from the graph. Production admission drops
unlisted provenances, so the graph read is empty there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Final

from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.role_kinds import RoleKindRefused, TypesRead, check_role_kinds
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.retrieval.graph_reads.ground import ref_from_label
from dfo_apis.search.runtime.degraded_reads import note_lost_read
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.datacommons.graph.presence import presence_checked
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.reads.provenance_doc import ProvenanceNameReader, provenance_names
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.vocabulary.roles import FlowFamily
from dfo_data_tools.platform.wire.named import named_capped

# A request runs at most `SEARCH_MAX_VARIABLE_CONCURRENCY` (8) parts, each with at most three
# workers. A read that finds none free runs on the waiting thread.
_LABEL_WORKERS: Final[int] = 16
_LABEL_POOL: Final = ThreadPoolExecutor(
    max_workers=_LABEL_WORKERS, thread_name_prefix="grounding-labels"
)
"""The offline engine tests replace it with one that runs each read as submitted."""


def side_by_side[PooledT, HereT](
    pooled: Callable[[], PooledT], here: Callable[[], HereT]
) -> tuple[PooledT, HereT]:
    """Run `pooled` on `_LABEL_POOL` while the caller runs `here`.

    A `pooled` still queued when `here` returns runs on the caller, so nesting cannot deadlock a
    busy pool. It is dropped if `here` raises.
    """
    future = submit_with_context(_LABEL_POOL, pooled)
    try:
        result = here()
    except BaseException:
        future.cancel()
        raise
    return (pooled() if future.cancel() else future.result()), result


def _ref_or_miss(dcid: str, labels: dict[str, str]) -> GraphRef:
    return ref_from_label(dcid, labels.get(dcid))


def _refs_present(dcids: list[str], labels: dict[str, str]) -> list[GraphRef]:
    return [GraphRef(ref=d, label=labels[d]) for d in dcids if d in labels]


def _where_slot_refs(
    dcids: list[str],
    labels: dict[str, str],
    roles: Mapping[str, EntityRoleKey] | list[tuple[str, EntityRoleKey]],
) -> list[GraphRef]:
    """Echo confirmed DCIDs that have no label. Callers warn about them."""
    role_dcids = roles if isinstance(roles, Mapping) else {dcid for dcid, _role in roles}
    refs = []
    for d in dcids:
        if d in labels:
            refs.append(GraphRef(ref=d, label=labels[d]))
        elif d in role_dcids:
            refs.append(GraphRef(ref=d, label=d))
    return refs


def provenance_labels(
    dcids: Sequence[str], graph: ProvenanceNameReader, *, deadline: float | None
) -> dict[str, str]:
    """A failed read keeps the catalogue's names and is noted as lost, so no cache stores the
    answer.
    """
    names, lost = provenance_names(graph, dcids, catalogue=current_catalogue(), deadline=deadline)
    if lost is not None:
        note_lost_read("provenance names", lost, beside=True)
    return names


def confirm_dcids_present[V](
    dcid_groups: Mapping[str, Sequence[str]],
    *,
    read: Callable[[list[str]], Mapping[str, V]],
    pointer_for: Callable[[str, list[str]], str],
    noun: str = "reference",
) -> dict[str, V]:
    """Batch-read distinct DCIDs and return the confirmed values.

    Raises `invalid_role_ref` (422) for the first group with an absent or unlabelled value. A failed
    or dropped read raises `GraphInfraError` (503, retryable), so only a real absence is a 422.
    """
    all_dcids = list(dict.fromkeys(dcid for dcids in dcid_groups.values() for dcid in dcids))
    if not all_dcids:
        return {}
    with presence_checked():
        confirmed = dict(read(all_dcids))
    for group, dcids in dcid_groups.items():
        absent = sorted({dcid for dcid in dcids if dcid not in confirmed})
        if absent:
            detail = f"posted entity {noun}(s) not found in the graph: {named_capped(absent)}"
            raise EngineInputError(
                detail,
                code="invalid_role_ref",
                status=422,
                pointer=pointer_for(group, absent),
            )
    return confirmed


def refuse_wrong_kind(
    entities: Mapping[str, Sequence[str]],
    *,
    read_types: TypesRead,
    family: FlowFamily | None,
    pointer_prefix: str,
) -> None:
    try:
        check_role_kinds(entities, read_types=read_types, code_index=get_index(), family=family)
    except RoleKindRefused as refused:
        raise EngineInputError(
            str(refused),
            code="invalid_role_ref",
            status=422,
            pointer=f"{pointer_prefix}/entities/{refused.role}",
        ) from refused
