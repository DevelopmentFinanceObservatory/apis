"""Publish Graph documents before the release pointer moves and seed the Graph caches.

Run this module as the release job to opt into publication. The side file leaves the
release id and the parts older revisions read unchanged. It is specific to the origin
catalogue and UN switch as well as the release. A producer can also prepare an existing
release with --current after a catalogue change.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import logging
import sys
import time
from collections.abc import Callable, Generator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict

from dfo_apis.graph.config import SCHEMA_FLIGHT_TIMEOUT_SECONDS, GraphSettings
from dfo_apis.graph.operations.schema import (
    UN_TERMS_KEY,
    SchemaKey,
    UsageKey,
    freeze,
    freeze_schema,
)
from dfo_apis.graph.operations.variables import (
    PreparedVariables,
    VariablesMismatch,
    decode_variables,
    load_variables,
    publish_variables,
)
from dfo_apis.graph.reads.deps import GraphDeps
from dfo_apis.graph.schema.dataset_usage import PROVENANCE_NODE_PROPERTIES, build_usage
from dfo_apis.graph.schema.origin_usage import OriginUsageKey, UsageOrigin, build_origin_usage
from dfo_apis.graph.schema.schema_document import Schema, build_schema
from dfo_apis.graph.schema.schema_models import DatasetUsage, SchemaTerms
from dfo_apis.graph.schema.un_terms import build_un_terms
from dfo_data_tools.datacommons.graph.errors import GraphReadError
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
from dfo_data_tools.indexes.origin_catalogue.tables.registry import packaged_registry, registry_hash
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.serving_revision import CloudRunAdmin
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.publication.jobs import LEASE_FILE, acquire_lease, release_lease
from dfo_data_tools.platform.publication.reader_formats import check_reader_formats
from dfo_data_tools.platform.publication.uri import (
    join_uri,
    read_uri_bytes,
    read_uri_bytes_and_generation,
    write_uri_bytes_if_unchanged,
)
from dfo_data_tools.platform.web.static_response import FrozenJSON
from dfo_data_tools.release.format import LoadedRelease, Manifest, open_release, read_pointer
from dfo_data_tools.release.serving.origin import release_origin
from dfo_data_tools.release.serving.service import Release, build_release_views


class Documents(BaseModel):
    """JSON with a base64-encoded Parquet table. Bump the directory on format changes."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64", extra="forbid")
    release_id: str
    catalogue_id: str
    registry_digest: str | None = None
    model: Schema
    usage: DatasetUsage
    origins: dict[UsageOrigin, DatasetUsage]
    un_terms: SchemaTerms | None
    un_stamp: str | None
    variables: bytes
    split_entries: dict[str, str]


@cache
def _registry_digest() -> str:
    """The source filters depend on the registry in this image, even when the catalogue stays fixed."""
    return registry_hash(packaged_registry().read_bytes())


def _uri(root: str, *, manifest: Manifest | None = None) -> str:
    manifest = manifest or current_release().manifest
    catalogue = current_catalogue()
    key = hashlib.sha256(f"{catalogue.build_id}:{catalogue.un_system_enabled}".encode()).hexdigest()
    return join_uri(root, "graph-documents-v1", manifest.release_id, f"{key}.json.gz")


def _publish_reference(
    root: str, *, release_id: str, catalogue: CatalogueSnapshot, uri: str
) -> None:
    """Expose the completed pair to deployment checks without exporting the cache key recipe."""
    variant = "un" if catalogue.un_system_enabled else "base"
    pointer = join_uri(
        root, "graph-documents-v1", "refs", release_id, catalogue.build_id, f"{variant}.json"
    )
    key = uri.removeprefix(root.rstrip("/") + "/")
    data = json.dumps({"document": key}, sort_keys=True).encode()
    created = write_uri_bytes_if_unchanged(pointer, data, expected_generation=None)
    if not created and read_uri_bytes(pointer) != data:
        raise ValueError("The published Graph document reference conflicts with this pair")


def _build(catalogue: CatalogueSnapshot, *, allow_cold_un: bool) -> Documents:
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
            try:
                un_terms = build_un_terms(
                    reader=graph.un_graph(),
                    catalogue=catalogue,
                    deadline=time.monotonic() + SCHEMA_FLIGHT_TIMEOUT_SECONDS,
                )
            except (GraphReadError, TimeoutError):
                # The catalogue may reuse its previous UN stage during an outage.
                # Omit only the terms cache. Its reader retries on demand.
                if not allow_cold_un:
                    raise
                logging.getLogger(__name__).warning(
                    "Publishing catalogue with cold UN terms", exc_info=True
                )
            else:
                un_stamp = UnGeneration().stamp().key
            origins["un_system"] = build_origin_usage(catalogue, "un_system")
    body, split = publish_variables()
    return Documents(
        release_id=release.release_id,
        catalogue_id=catalogue.build_id,
        registry_digest=_registry_digest(),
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


def _prepare(
    root: str, loaded: LoadedRelease, catalogue: CatalogueSnapshot, allow_cold_un: bool = False
) -> Callable[[], None]:
    release = Release(
        loaded=loaded, views=build_release_views(loaded), origin=release_origin(loaded)
    )
    with bound_release(release), bound_catalogue(catalogue):
        data = gzip.compress(
            _build(catalogue, allow_cold_un=allow_cold_un).model_dump_json().encode(), mtime=0
        )
        uri = _uri(root)

    def write() -> None:
        if not write_uri_bytes_if_unchanged(uri, data, expected_generation=None):
            with bound_release(release), bound_catalogue(catalogue):
                _read(root)
        _publish_reference(root, release_id=release.release_id, catalogue=catalogue, uri=uri)

    return write


@contextmanager
def prepare_catalogue(
    build: EncodedBuild,
    *,
    graph_base_url: str,
    ttl_seconds: float,
    datacommons_service: str | None = None,
) -> Generator[Callable[[], None]]:
    """Serialize both producers so each publishes documents for the pair it creates."""
    root = release_uri()
    if not root:
        raise RuntimeError("GRAPH_RELEASE_URI is required to publish Graph documents")
    if GraphSettings.from_env().dcp_base_url.rstrip("/") != graph_base_url.rstrip("/"):
        raise ValueError("The Graph documents and catalogue job must use the same mixer")

    def busy() -> CataloguePublishDeferred:
        return CataloguePublishDeferred(
            "release_lease_held",
            "Graph release publication in progress, retry catalogue publication",
        )

    # The first release may still be under construction. Do not try to open
    # a missing manifest while its producer owns the lease.
    pointer = read_pointer(root)
    if pointer is None and read_uri_bytes_and_generation(join_uri(root, LEASE_FILE)):
        raise busy()

    with TemporaryDirectory() as directory, ExitStack() as stack:
        try:
            loaded = open_release(root, local_dir=Path(directory))
        except FileNotFoundError as exc:
            if pointer is None or read_pointer(root) is None:
                raise CataloguePublishDeferred(
                    "release_pointer_missing", "Wait for a published Graph release"
                ) from exc
            raise
        if not datacommons_service:
            raise ValueError("Graph publication requires DATACOMMONS_SERVICE_NAME")
        admin = stack.enter_context(closing(CloudRunAdmin(service=datacommons_service)))
        revision = loaded.manifest.dc_serving_revision
        if admin.serving().token != revision:
            raise CataloguePublishDeferred(
                "serving_revision_moved", "The mixer is no longer serving the current release"
            )
        catalogue = candidate_catalogue(
            build, un_system_enabled=CatalogueSettings().un_system_enabled
        )
        write = _prepare(root, loaded, catalogue, True)

        # Serialise only the pair publication and catalogue pointer update.
        # Reserve two 180s GCS operations and 60s of clock skew.
        write_by = time.monotonic() + ttl_seconds - 420
        lease = acquire_lease(root, build_id=build.manifest.build_id, ttl_seconds=ttl_seconds)
        if lease is None:
            raise busy()

        def before_commit() -> None:
            current = read_uri_bytes_and_generation(join_uri(root, LEASE_FILE))
            if current is None or current[1] != lease.generation or time.monotonic() >= write_by:
                raise CataloguePublishDeferred("release_lease_expired", "No safe time to publish")

        try:
            current = read_pointer(root)
            if current != pointer or (
                current is not None and current.release_id != loaded.manifest.release_id
            ):
                raise CataloguePublishDeferred(
                    "release_pointer_moved", "Graph release changed while preparing documents"
                )
            # Keep mixed-generation documents out of the create-only pair.
            # A retry can reuse the same catalogue and release ids.
            if admin.serving().token != revision:
                raise CataloguePublishDeferred(
                    "serving_revision_moved", "The mixer changed while building Graph documents"
                )
            write()
            yield before_commit
        finally:
            release_lease(root, lease)


class PairMismatch(ValueError):
    """A readable document names different inputs."""


def _read(root: str, *, manifest: Manifest | None = None) -> Documents:
    manifest = manifest or current_release().manifest
    data = read_uri_bytes(_uri(root, manifest=manifest))
    bundle = Documents.model_validate_json(gzip.decompress(data))
    _validate(bundle, manifest)
    return bundle


def _validate(bundle: Documents, manifest: Manifest) -> None:
    catalogue = current_catalogue()
    if (
        bundle.release_id != manifest.release_id
        or bundle.catalogue_id != catalogue.build_id
        or bundle.model.document.generation != manifest.dc_serving_revision
        or bundle.model.terms.generation != manifest.dc_serving_revision
        or (bundle.un_terms is not None) != (bundle.un_stamp is not None)
        or (bundle.un_terms is not None and not catalogue.un_system_enabled)
        or set(bundle.origins)
        != ({"base", "un_system"} if catalogue.un_system_enabled else {"base"})
    ):
        raise PairMismatch("Graph documents do not match the bound release and catalogue")


class MixerMismatch(RuntimeError):
    """The serving generation cannot safely consume this release's documents."""


class MissingPair(FileNotFoundError):
    """No published documents exist for the bound release and catalogue."""


def release_pointer_moved() -> bool:
    """Check only the pointer, without acquiring the release service's swap lock."""
    root = release_uri()
    pointer = read_pointer(root) if root else None
    return pointer is not None and pointer.release_id != current_release().release_id


def _check_mixer(deps: GraphDeps, manifest: Manifest) -> GenerationStamp:
    """A provider whose stamp follows the bound release is checked on its last source read,
    since its stamp token is the release's revision."""
    generation = deps.generation
    stamp = generation.stamp()
    token = (
        generation.mixer_token()
        if isinstance(generation, GraphGeneration) and generation.follows_release
        else stamp.token
    )
    if token is None or token != manifest.dc_serving_revision:
        raise MixerMismatch("Graph documents do not match the serving mixer")
    return stamp


@dataclass(frozen=True)
class StagedDocuments:
    bundle: Documents
    variables: PreparedVariables


def stage(deps: GraphDeps, manifest: Manifest) -> StagedDocuments:
    """Check the mixer and download for a bound catalogue before taking swap guards."""
    root = release_uri()
    if not root:
        raise RuntimeError("GRAPH_RELEASE_URI is required to load Graph documents")
    generation = deps.generation
    # Search may have acquired the shared provider well before Graph startup.
    if isinstance(generation, GraphGeneration) and not generation.refresh_for_swap(timeout_s=10.0):
        raise MixerMismatch("Could not verify the serving mixer")
    _check_mixer(deps, manifest)
    try:
        bundle = _read(root, manifest=manifest)
    except FileNotFoundError as exc:
        raise MissingPair(str(exc)) from exc
    # A previous image may have published this immutable pair. It remains
    # valid for that image, but this process must rebuild its source filters.
    if bundle.registry_digest != _registry_digest():
        raise PairMismatch("Graph documents use a different source registry")
    try:
        return StagedDocuments(bundle, decode_variables(bundle.variables, bundle.split_entries))
    except VariablesMismatch as exc:
        raise PairMismatch(str(exc)) from exc


def _seed(deps: GraphDeps, bundle: Documents) -> FrozenJSON | None:
    release = current_release()
    stamp = _check_mixer(deps, release.manifest)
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
        assert deps.un_terms is not None and bundle.un_stamp is not None
        terms = freeze(bundle.un_terms)
        # A previous UTC day's entry can serve while today's first read refreshes it.
        deps.un_terms.cache.offer(UN_TERMS_KEY, terms, stamp_key=bundle.un_stamp)
    return terms


async def install(deps: GraphDeps, staged: StagedDocuments, *, startup: bool = False) -> None:
    """Revalidate the staged documents against the built release before offering caches."""
    bundle = staged.bundle
    manifest = current_release().manifest
    _validate(bundle, manifest)
    _check_mixer(deps, manifest)
    if bundle.un_terms is not None and (deps.un_terms is None or bundle.un_stamp is None):
        raise RuntimeError("UN terms require a UN reader and generation")
    try:
        await load_variables(deps.coverage, staged.variables)
    except VariablesMismatch as exc:
        raise PairMismatch(str(exc)) from exc
    terms = await asyncio.to_thread(_seed, deps, bundle)
    if startup and deps.un_terms is not None:
        deps.un_terms.served = terms


async def load(deps: GraphDeps, *, startup: bool = True) -> None:
    """Load both phases together at startup or on a catalogue swap."""
    if startup and not isinstance(deps.generation, GraphGeneration):
        await deps.generation.refresh_if_stale()
    bundle = await asyncio.to_thread(stage, deps, current_release().manifest)
    await install(deps, bundle, startup=startup)


def main() -> None:
    """Prepare a Graph release or refresh documents for the current release."""
    from dfo_data_tools.release.jobs import job

    check_reader_formats()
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


if __name__ == "__main__":
    main()
