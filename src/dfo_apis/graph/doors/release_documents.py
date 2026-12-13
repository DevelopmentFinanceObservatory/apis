"""Publish Graph documents before the release pointer moves and seed the v1 caches.

Run this module as the release job to opt into publication. The side file leaves the
release id and the parts older revisions read unchanged. It is specific to the origin
catalogue and UN switch as well as the release. A producer can also prepare an existing
release with --current after a catalogue change.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict

from dfo_apis.graph.config import SCHEMA_FLIGHT_TIMEOUT_SECONDS, GraphSettings
from dfo_apis.graph.doors.schema import (
    UN_TERMS_KEY,
    SchemaKey,
    UsageKey,
    freeze,
    freeze_schema,
)
from dfo_apis.graph.doors.variables import load_variables, publish_variables
from dfo_apis.graph.reads.deps import GraphDeps
from dfo_apis.graph.schema.dataset_usage import PROVENANCE_NODE_PROPERTIES, build_usage
from dfo_apis.graph.schema.origin_usage import OriginUsageKey, UsageOrigin, build_origin_usage
from dfo_apis.graph.schema.schema_document import Schema, build_schema
from dfo_apis.graph.schema.schema_models import DatasetUsage, SchemaTerms
from dfo_apis.graph.schema.un_terms import build_un_terms
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release, release_uri
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import candidate_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    CataloguePublishDeferred,
    EncodedBuild,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import UnGeneration
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueSettings,
    get_catalogue_service,
    release_catalogue_service,
)
from dfo_data_tools.platform.generation.serving_revision import CloudRunAdmin
from dfo_data_tools.platform.publication.jobs import LEASE_FILE, acquire_lease, release_lease
from dfo_data_tools.platform.publication.uri import (
    join_uri,
    read_uri_bytes,
    read_uri_bytes_and_generation,
    write_uri_bytes_if_unchanged,
)
from dfo_data_tools.platform.web.static_response import FrozenJSON
from dfo_data_tools.release.format import LoadedRelease, open_release, read_pointer
from dfo_data_tools.release.serving.origin import release_origin
from dfo_data_tools.release.serving.service import Release, build_release_views


class Documents(BaseModel):
    """JSON with a base64-encoded Parquet table. Bump the directory on format changes."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64", extra="forbid")
    release_id: str
    catalogue_id: str
    model: Schema
    usage: DatasetUsage
    origins: dict[UsageOrigin, DatasetUsage]
    un_terms: SchemaTerms | None
    un_stamp: str | None
    variables: bytes
    split_entries: dict[str, str]


def _uri(root: str) -> str:
    catalogue = current_catalogue()
    key = hashlib.sha256(f"{catalogue.build_id}:{catalogue.un_system_enabled}".encode()).hexdigest()
    return join_uri(root, "graph-documents-v1", current_release().release_id, f"{key}.json.gz")


def _build(catalogue: CatalogueSnapshot) -> Documents:
    release = current_release()
    settings = GraphSettings.from_env()
    index = release.views.code_index
    with build_graph_client(
        base_url=settings.dcp_base_url,
        token=settings.dcp_token,
        un_base_url=settings.un_base_url,
    ) as graph:
        model = build_schema(
            reader=graph,
            code_index=index,
            catalogue=catalogue,
            generation=release.manifest.dc_serving_revision,
            deadline=time.monotonic() + SCHEMA_FLIGHT_TIMEOUT_SECONDS,
        )
        nodes = graph.node_arcs_many(
            sorted(index.variables_by_provenance),
            properties=PROVENANCE_NODE_PROPERTIES,
            individual_probe_budget=None,
            deadline=time.monotonic() + SCHEMA_FLIGHT_TIMEOUT_SECONDS,
        )
        origins: dict[UsageOrigin, DatasetUsage] = {"base": build_origin_usage(catalogue, "base")}
        un_terms = None
        un_stamp = None
        if catalogue.un_system_enabled:
            un_stamp = UnGeneration().stamp().key
            un_terms = build_un_terms(
                reader=graph.un_graph(),
                catalogue=catalogue,
                deadline=time.monotonic() + SCHEMA_FLIGHT_TIMEOUT_SECONDS,
            )
            origins["un_system"] = build_origin_usage(catalogue, "un_system")
    body, split = publish_variables()
    return Documents(
        release_id=release.release_id,
        catalogue_id=catalogue.build_id,
        model=model,
        usage=build_usage(code_index=index, coverage=release.views.coverage, nodes=nodes),
        origins=origins,
        un_terms=un_terms,
        un_stamp=un_stamp,
        variables=body,
        split_entries=dict(split),
    )


def prepare(root: str, loaded: LoadedRelease) -> Callable[[], None]:
    """Keep the bundle local until the job verifies the mixer revision."""
    service = get_catalogue_service()
    try:
        catalogue = service.snapshot()
        if not isinstance(catalogue, CatalogueSnapshot):
            raise RuntimeError("Graph documents require a loaded origin catalogue")
        return _prepare(root, loaded, catalogue)
    finally:
        release_catalogue_service(service)


def _prepare(root: str, loaded: LoadedRelease, catalogue: CatalogueSnapshot) -> Callable[[], None]:
    release = Release(
        loaded=loaded, views=build_release_views(loaded), origin=release_origin(loaded)
    )
    with bound_release(release), bound_catalogue(catalogue):
        data = gzip.compress(_build(catalogue).model_dump_json().encode(), mtime=0)
        uri = _uri(root)

    def write() -> None:
        if not write_uri_bytes_if_unchanged(uri, data, expected_generation=None):
            with bound_release(release), bound_catalogue(catalogue):
                _read(root)

    return write


@contextmanager
def prepare_catalogue(
    build: EncodedBuild, *, graph_base_url: str, ttl_seconds: float
) -> Generator[Callable[[], None]]:
    """Serialize both producers so each publishes documents for the pair it creates."""
    root = release_uri()
    if not root:
        raise RuntimeError("GRAPH_RELEASE_URI is required to publish Graph documents")
    if GraphSettings.from_env().dcp_base_url.rstrip("/") != graph_base_url.rstrip("/"):
        raise ValueError("The Graph documents and catalogue job must use the same mixer")
    # Match the release hold's safety margin. Allow two 180s GCS operations
    # (conditional upload and confirming read) and 60s of clock skew.
    write_by = time.monotonic() + ttl_seconds - 420
    lease = acquire_lease(root, build_id=build.manifest.build_id, ttl_seconds=ttl_seconds)
    if lease is None:
        raise CataloguePublishDeferred(
            "release_lease_held",
            "Graph release publication in progress, retry catalogue publication",
        )

    def before_commit() -> None:
        current = read_uri_bytes_and_generation(join_uri(root, LEASE_FILE))
        if current is None or current[1] != lease.generation or time.monotonic() >= write_by:
            raise CataloguePublishDeferred("release_lease_expired", "No safe time to publish")

    try:
        with (
            TemporaryDirectory() as directory,
            closing(CloudRunAdmin(service=os.environ["DATACOMMONS_SERVICE_NAME"])) as admin,
        ):
            loaded = open_release(root, local_dir=Path(directory))
            if admin.serving().token != loaded.manifest.dc_serving_revision:
                raise CataloguePublishDeferred(
                    "serving_revision_moved", "The mixer is no longer serving the current release"
                )
            catalogue = candidate_catalogue(
                build, un_system_enabled=CatalogueSettings().un_system_enabled
            )
            write = _prepare(root, loaded, catalogue)
            if admin.serving().token != loaded.manifest.dc_serving_revision:
                raise CataloguePublishDeferred(
                    "serving_revision_moved", "The mixer changed while building Graph documents"
                )
            write()
        yield before_commit
    finally:
        release_lease(root, lease)


def _read(root: str) -> Documents:
    bundle = Documents.model_validate_json(gzip.decompress(read_uri_bytes(_uri(root))))
    release = current_release()
    catalogue = current_catalogue()
    if (
        bundle.release_id != release.release_id
        or bundle.catalogue_id != catalogue.build_id
        or bundle.model.document.generation != release.manifest.dc_serving_revision
        or bundle.model.terms.generation != release.manifest.dc_serving_revision
        or (bundle.un_terms is not None) != catalogue.un_system_enabled
        or set(bundle.origins)
        != ({"base", "un_system"} if catalogue.un_system_enabled else {"base"})
    ):
        raise ValueError("Graph documents do not match the bound release and catalogue")
    return bundle


class MixerMismatch(RuntimeError):
    """The serving generation cannot safely consume this release's documents."""


class MissingPair(FileNotFoundError):
    """No published documents exist for the bound release and catalogue."""


def release_pointer_moved() -> bool:
    """Check only the pointer, without acquiring the release service's swap lock."""
    root = release_uri()
    pointer = read_pointer(root) if root else None
    return pointer is not None and pointer.release_id != current_release().release_id


def _seed(deps: GraphDeps, root: str) -> tuple[Documents, FrozenJSON | None]:
    release = current_release()
    stamp = deps.generation.stamp()
    if stamp.token is None or stamp.token != release.manifest.dc_serving_revision:
        raise MixerMismatch("Graph documents do not match the serving mixer")
    try:
        bundle = _read(root)
    except FileNotFoundError as exc:
        raise MissingPair(str(exc)) from exc
    index = release.views.code_index.stamp.content_hash
    key = SchemaKey(release.manifest.dc_serving_revision, index, bundle.catalogue_id)
    # A release swap can reuse a previous key. Leave its live entry intact.
    if not deps.schema.offer(
        key, freeze_schema(bundle.model), stamp_key=stamp.key
    ) and key not in deps.schema.cached_many([key]):
        raise MixerMismatch("Graph generation changed while loading the schema")
    usage_key = UsageKey(index, release.release_id)
    if not deps.dataset_usage.offer(
        usage_key, freeze(bundle.usage), stamp_key=stamp.key
    ) and usage_key not in deps.dataset_usage.cached_many([usage_key]):
        raise MixerMismatch("Graph generation changed while loading usage")
    for origin, usage in bundle.origins.items():
        deps.origin_usage.offer(
            OriginUsageKey(origin, release.content_key),
            freeze(usage),
            stamp_key=deps.origin_usage.stamp_key(),
        )
    terms = None
    if bundle.un_terms is not None:
        if deps.un_terms is None or bundle.un_stamp is None:
            raise RuntimeError("UN terms require a UN reader and generation")
        terms = freeze(bundle.un_terms)
        # A previous UTC day's entry can serve while today's first read refreshes it.
        deps.un_terms.cache.offer(UN_TERMS_KEY, terms, stamp_key=bundle.un_stamp)
    return bundle, terms


async def load(deps: GraphDeps, *, startup: bool = True) -> None:
    """Refuse startup on missing, stale or unreadable documents."""
    root = release_uri()
    if not root:
        raise RuntimeError("GRAPH_RELEASE_URI is required to load Graph documents")
    await deps.generation.refresh_if_stale()
    bundle, terms = await asyncio.to_thread(_seed, deps, root)
    if startup and deps.un_terms is not None:
        deps.un_terms.served = terms
    await load_variables(deps.coverage, bundle.variables, bundle.split_entries)


if __name__ == "__main__":
    from dfo_data_tools.release.jobs import job

    settings = job.JobSettings()
    if GraphSettings.from_env().dcp_base_url.rstrip("/") != settings.graph_base_url.rstrip("/"):
        raise ValueError("The Graph documents and release job must use the same mixer")
    if sys.argv[1:] == ["--current"]:
        root = settings.release_uri
        with (
            TemporaryDirectory() as directory,
            closing(CloudRunAdmin(service=settings.datacommons_service)) as admin,
        ):
            loaded = open_release(root, local_dir=Path(directory))
            if admin.serving().token != loaded.manifest.dc_serving_revision:
                raise RuntimeError("The mixer is no longer serving the current release")
            write = prepare(root, loaded)
            if admin.serving().token != loaded.manifest.dc_serving_revision:
                raise RuntimeError("The mixer changed while building Graph documents")
            write()
    else:
        job.main(prepare=prepare)
