"""Shared graph-ref and provenance helpers for region grounding.

Provenance comes from facet `provenanceId`. Every provenance is named by
`provenance_labels`, which is `dfo_data_tools.materialise.reads.provenance_doc.provenance_names`: the
bound origin catalogue's name for a listed one, with no graph read, else its
parent Dataset's name or the provenance's name. A listed provenance also takes its source and
Data Commons from the catalogue, and an unlisted one includes neither. Admission
drops every unlisted provenance in production, so the graph read is empty there.
Other label helpers preserve input order, omit unresolved refs, or raise
`GroundingMiss` as specified. `confirm_dcids_present` batch-checks posted refs
and raises `invalid_role_ref` (422) for the first group with an absent or
unlabelled value.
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

# A request runs at most `SEARCH_MAX_VARIABLE_CONCURRENCY` (8) parts at once. Each part has at
# most three workers: its grounding labels, its scope members, and those members' labels. A
# read that finds no free worker runs on the thread that waits for it.
_LABEL_WORKERS: Final[int] = 16
_LABEL_POOL: Final = ThreadPoolExecutor(
    max_workers=_LABEL_WORKERS, thread_name_prefix="grounding-labels"
)
"""Threads that run, process-wide, an answer's label and scope reads beside its other reads
(`side_by_side`). The offline engine tests replace it with one that runs each read as it is
submitted (`tests/apis/search/conftest.py`)."""


def side_by_side[PooledT, HereT](
    pooled: Callable[[], PooledT], here: Callable[[], HereT]
) -> tuple[PooledT, HereT]:
    """What `pooled` and `here` return, `pooled` run on `_LABEL_POOL` while the calling thread
    runs `here`. A `pooled` still queued when `here` returns is cancelled and run on the
    calling thread, so a busy pool costs no more than the two run one after the other, and a
    `pooled` that itself calls this waits for no worker. When `here` raises, a `pooled` still
    queued is dropped."""
    future = submit_with_context(_LABEL_POOL, pooled)
    try:
        result = here()
    except BaseException:
        future.cancel()
        raise
    return (pooled() if future.cancel() else future.result()), result


def _ref_or_miss(dcid: str, labels: dict[str, str]) -> GraphRef:
    """Build a GraphRef from cached labels or raise `GroundingMiss` if absent."""
    return ref_from_label(dcid, labels.get(dcid))


def _refs_present(dcids: list[str], labels: dict[str, str]) -> list[GraphRef]:
    """Build refs for labelled DCIDs in input order, omitting unresolved values."""
    return [GraphRef(ref=d, label=labels[d]) for d in dcids if d in labels]


def _where_slot_refs(
    dcids: list[str],
    labels: dict[str, str],
    roles: Mapping[str, EntityRoleKey] | list[tuple[str, EntityRoleKey]],
) -> list[GraphRef]:
    """Build where-slot refs in input order, echoing confirmed DCIDs without labels.

    Omit DCIDs absent from `labels` and `roles`. Callers warn about echoed labels.
    """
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
    """The name of each provenance of `dcids` (`dfo_data_tools.materialise.reads.provenance_doc.provenance_names`),
    its graph read bounded by `deadline`. A failed read keeps the catalogue's names and notes
    the lost read (`degraded_reads.note_lost_read`), so no cache stores the answer. An id
    nothing names is absent."""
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
    """Batch-read distinct DCIDs once and return the confirmed values.

    The first group with absent or unlabelled DCIDs raises `invalid_role_ref`
    (422), using its sorted missing values and `pointer_for`'s pointer. The read
    runs inside `dfo_data_tools.datacommons.graph.presence.presence_checked()`, so `read` leaves out only
    a DCID the graph answered without the value, and a read that fails or drops
    a requested DCID raises `GraphInfraError` (503, retryable).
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
    """Refuse an entity in `entities`, by role key, whose kind its flow role does not take
    (`dfo_apis.search.models.terms.role_kinds.check_role_kinds`, the rule the Datasets mint refuses by) as
    `invalid_role_ref` (422) at `{pointer_prefix}/entities/{role}`, naming the role in the
    wording of the observation group's flow `family`."""
    try:
        check_role_kinds(entities, read_types=read_types, code_index=get_index(), family=family)
    except RoleKindRefused as refused:
        raise EngineInputError(
            str(refused),
            code="invalid_role_ref",
            status=422,
            pointer=f"{pointer_prefix}/entities/{refused.role}",
        ) from refused
