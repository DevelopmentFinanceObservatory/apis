"""Draw a component on its named immutable frame."""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from heapq import nlargest
from itertools import islice
from typing import Any

import pyarrow.parquet as pq
from dfo_frame_grammar import (
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
    FrameError,
    parse_time_period,
)

from dfo_apis.datasets.admission.classes import current_classes
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_apis.presentation.store.v2_component_reads import ComponentRevision, ReadPageItem
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.pinned_map import pinned_version_under
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import Version, get_version
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import (
    available_version,
    data_href,
    rebuild_request,
    version_href,
    wire_time,
)
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.errors import (
    AssemblerRefusal,
    ReleaseMismatch,
    ResourceExhausted,
)
from dfo_data_tools.assembler.core.ports import (
    TRANSIENT_FRAME_REASONS,
    DraftNotFound,
    FrameRef,
    FrameStore,
    FrameUnavailable,
)
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
    export_component_data,
)
from dfo_data_tools.platform.runtime.config import PublicSiteSettings

ROW_LIMIT = 2_000
ROW_ENVELOPE_BYTES = 2 * 1024 * 1024
CHART_SERIES_LIMIT = 24
LINE_SELECT_LIMIT = 8
_ROWS_KINDS = frozenset({"line", "bar", "table", "key_number"})


def encoded(body: object) -> bytes:
    """Use one stable JSON representation for drawing and the edit validator."""
    return json.dumps(
        body, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str
    ).encode()


def limited(detail: str) -> ProblemError:
    return ProblemError("select_limit_exceeded", detail=detail, pointer="/select")


def bounded_rows(
    rows: Iterable[dict[str, Any]], *, limit: int | None = None
) -> list[dict[str, Any]]:
    """Keep selected rows in source order and enforce the drawing budget."""
    selected: list[dict[str, Any]] = []
    size = 2
    for row in rows if limit is None else islice(rows, limit):
        if len(selected) == ROW_LIMIT:
            raise limited(f"A component can draw at most {ROW_LIMIT} rows.")
        size += len(encoded(row)) + 1
        if size > ROW_ENVELOPE_BYTES:
            raise limited("A component's rows must fit in 2 MiB.")
        selected.append(row)
    return selected


def _as_rows(parquet: pq.ParquetFile) -> Iterable[dict[str, Any]]:
    for batch in parquet.iter_batches(batch_size=256):
        yield from batch.to_pylist()


def _selected(
    rows: Iterable[dict[str, Any]], *, kind: str, series: str | None
) -> Iterable[dict[str, Any]]:
    series_values: set[str] = set()
    for row in rows:
        if row.get(STATUS_COLUMN) is not None or row.get(VALUE_COLUMN) is None:
            continue
        if series is not None:
            if series not in row:
                raise ProblemError(
                    "binding_invalid",
                    detail="The series column is absent from the source frame.",
                    pointer="/select/series",
                )
            series_values.add(str(row[series]))
            limit = LINE_SELECT_LIMIT if kind == "line" else CHART_SERIES_LIMIT
            if kind in {"line", "bar"} and len(series_values) > limit:
                raise limited(f"The selected {kind} series can have at most {limit} values.")
        yield row


def _end_period(row: Mapping[str, Any]) -> tuple[str, str]:
    label = row.get(TIME_PERIOD_COLUMN)
    if not isinstance(label, str):
        return "", ""
    period = parse_time_period(label)
    return period.end, period.start


def version_rows(
    runtime: DatasetsRuntime, version: Version, *, kind: str, select: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Read the selected observations without loading a whole Parquet file into memory."""
    if kind not in _ROWS_KINDS:
        return []
    limit = select.get("limit", 1 if kind == "key_number" else None)
    if limit is not None and (type(limit) is not int or not 1 <= limit <= ROW_LIMIT):
        raise limited(f"Select at most {ROW_LIMIT} rows.")
    if "parquet" not in version.files:
        raise ProblemError("service_unavailable", detail="The version's frame is not ready.")
    tier, name = file_location(version, "parquet")
    try:
        pages = runtime.page_reads.holding() if current_classes() is None else nullcontext(True)
        with pages as acquired:
            if not acquired:
                raise ProblemError("capacity_exhausted", detail="Component frame readers are busy.")
            with runtime.files.open(tier, name) as stream:
                parquet = pq.ParquetFile(stream)
                series = select.get("series")
                rows = _selected(_as_rows(parquet), kind=kind, series=series)
                if kind == "key_number":
                    return bounded_rows(nlargest(limit or 1, rows, key=_end_period))
                return bounded_rows(rows, limit=limit)
    except FrameError:
        raise ProblemError(
            "binding_invalid",
            detail="The source frame has an invalid time period.",
            pointer="/select",
        ) from None
    except ObjectMissing:
        raise ProblemError(
            "version_expired",
            detail="The frame is no longer stored. Rebuild the recorded version to read it again.",
            next_requests=[rebuild_request(version.dataset_id, version.version_id)],
        ) from None


@dataclass(frozen=True, slots=True)
class LegacyFrames:
    """A compatibility reader that reproduces the saved card and exact frame."""

    store: FrameStore
    presentation: DatasetStore
    site: PublicSiteSettings

    def rows(self, component: ComponentRevision, frame: FrameRef) -> list[dict[str, Any]]:
        from dfo_apis.presentation.store.revisions import LivePresentationStore

        component_id = component.editing_state["legacy_component_id"]
        revision = component.editing_state["legacy_revision"]
        revisions = LivePresentationStore(store=self.presentation)
        try:
            saved = revisions.read_revision(component_id=component_id, revision=revision)
            if saved is None:
                raise ProblemError("not_found", detail="The saved card revision is unavailable.")
            recorded = saved.stored_intent.get("frame_ref", {})
            target = (
                frame
                if recorded != {"spec_id": frame.spec_id, "content_version": frame.content_version}
                else None
            )
            exported = export_component_data(
                component_id=component_id,
                revision=revision,
                format="parquet",
                bundle=False,
                revision_store=revisions,
                frame_store=self.store,
                site_url=self.site.public_site_url,
                target_frame=target,
                release_registry=BakedReleaseRegistry(),
            )
        except FrameUnavailable as exc:
            if exc.reason in TRANSIENT_FRAME_REASONS:
                raise ProblemError(
                    "service_unavailable", detail="The saved frame is temporarily unavailable."
                ) from None
            raise ProblemError(
                "version_expired", detail="The exact rows of this saved card are unavailable."
            ) from None
        except PresentationStoreUnavailable as exc:
            if exc.sqlstate is not None and not (
                exc.connection_broken or exc.sqlstate.startswith(("08", "40", "53", "55", "57"))
            ):
                raise
            raise ProblemError(
                "service_unavailable", detail="The saved card is temporarily unavailable."
            ) from None
        except ResourceExhausted as exc:
            raise limited(exc.detail) from None
        except AssemblerRefusal as exc:
            raise ProblemError("binding_invalid", detail=exc.detail, pointer=exc.pointer) from None
        except ReleaseMismatch:
            raise ProblemError(
                "binding_invalid", detail="This deployment cannot draw the saved chart intent."
            ) from None
        except (DraftNotFound, ComponentHoldsNoData, ComponentExportMismatch):
            raise ProblemError(
                "version_expired", detail="The exact rows of this saved card are unavailable."
            ) from None
        return bounded_rows(_as_rows(pq.ParquetFile(io.BytesIO(exported.data))))


def _legacy_frame(component: ComponentRevision, saved: ReadPageItem | None) -> FrameRef | None:
    state = component.editing_state
    if "legacy_component_id" not in state:
        return None
    dataset = (saved.frame_spec_id if saved else None) or state.get("legacy_frame_spec_id")
    version = (saved.frame_content_version if saved else None) or state.get(
        "legacy_frame_content_version"
    )
    if isinstance(dataset, str) and isinstance(version, str):
        return FrameRef(spec_id=dataset, content_version=version)
    return None


def attach_drawing(
    body: dict[str, Any],
    component: ComponentRevision,
    *,
    runtime: DatasetsRuntime,
    legacy_frames: Callable[[], LegacyFrames | None],
    saved: ReadPageItem | None = None,
) -> str | None:
    """Attach exactly the rows this revision draws and return the drawn version's cache tag."""
    if not component.current and saved is None:
        return None
    frame = _legacy_frame(component, saved)
    source = body.get("source") or {}
    version_id = (
        (saved.frame_content_version or component.drawn_version) if saved else component.drawn_on
    )
    version: Version | None = None
    if frame is not None:
        with runtime.store.transaction() as tx:
            mapping = pinned_version_under(tx, frame.spec_id, frame.content_version)
            recorded = get_version(tx, frame.content_version)
            equivalent = mapping.new_version if mapping is not None else frame.content_version
            drawn = component.drawn_on
            live = saved is None and source.get("version") is None
            if (
                live
                and drawn is not None
                and drawn != equivalent
                and isinstance(source.get("dataset"), str)
            ):
                version = available_version(tx, dataset_id=source["dataset"], version_id=drawn)
                frame = FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
            elif mapping is not None:
                version = available_version(
                    tx, dataset_id=mapping.dataset_id, version_id=mapping.new_version
                )
            elif recorded is not None and recorded.dataset_id == frame.spec_id:
                version = available_version(
                    tx, dataset_id=recorded.dataset_id, version_id=recorded.version_id
                )
        if component.kind in _ROWS_KINDS:
            legacy = legacy_frames()
            if legacy is None:
                raise ProblemError(
                    "service_unavailable", detail="Saved legacy frames are unavailable."
                )
            body["payload"] = {"rows": legacy.rows(component, frame)}
    elif isinstance(version_id, str) and isinstance(source.get("dataset"), str):
        with runtime.store.transaction() as tx:
            version = available_version(tx, dataset_id=source["dataset"], version_id=version_id)
        if component.kind in _ROWS_KINDS:
            rows = version_rows(
                runtime, version, kind=component.kind, select=body.get("select", {})
            )
            body["payload"] = {"rows": rows}
    if saved is not None:
        body.pop("drawn_on", None)
        body.pop("history", None)
        if version is not None:
            body["drawn_on"] = {"version": version.version_id}
    if component.owner_kind in {None, "guest"}:
        warning: dict[str, Any] = {
            "code": "not_kept",
            "severity": "warn",
            "detail": "This component does not keep its version.",
        }
        if version is not None and version.expires_at is not None:
            warning["params"] = {
                "version": version.version_id,
                "expires_at": wire_time(version.expires_at),
            }
        body["warnings"] = [warning]
    if version is None:
        return None
    links = body.setdefault("links", {})
    links["data"] = data_href(version.dataset_id, version.version_id, "csv")
    if body.get("cite") is True:
        links["version"] = version_href(version.dataset_id, version.version_id)
    return version.version_id
