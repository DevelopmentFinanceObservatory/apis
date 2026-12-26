"""Sign an already authorised stored artefact location."""

from dfo_apis.datasets.models.manifest import CitationModel
from dfo_apis.datasets.render.bundle import stored_artifact_file_name
from dfo_apis.datasets.runtime.config import DOWNLOAD_SIGNED_URL_TTL
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest_facts
from dfo_apis.datasets.wire.codes.snapshot import SnapshotSigningFailed
from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.stores.artifacts.errors import ArtifactSigningError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import ServableVersion, StoredArtifactLocation


def signed_download_url(
    digest: str,
    *,
    tier: Tier,
    bucket: str,
    object_name: str,
    media_type: str,
    file_name: str,
    artifact_store: ArtifactStore,
) -> str:
    """A URL signed for `DOWNLOAD_SIGNED_URL_TTL` over a location the caller has, naming the
    download `file_name`. Raises `SnapshotSigningFailed` when signing fails."""
    try:
        with phase("sign"):
            url = artifact_store.signed_location_url(
                digest,
                tier=tier,
                bucket=bucket,
                object_name=object_name,
                ttl=DOWNLOAD_SIGNED_URL_TTL,
                response_type=media_type,
                response_disposition=artifact_content_disposition(file_name),
            )
    except ArtifactSigningError as exc:
        # Copy safe fields here, then raise outside the handler so Python leaves
        # `__context__` unset.
        failure = (exc.error_class_name, exc.status_code)
    else:
        return url
    raise SnapshotSigningFailed(
        bucket=bucket,
        object_name=object_name,
        digest=digest,
        error_class_name=failure[0],
        status_code=failure[1],
    )


def artifact_file_name(location: StoredArtifactLocation, *, stored: ServableVersion) -> str:
    """The download name of the version's file at `location`, as the mint names it."""
    facts = stored_manifest_facts(stored.version)
    return stored_artifact_file_name(
        location,
        citation=CitationModel.model_validate(facts.citation),
        prepared_at=facts.prepared_at,
        content_version=stored.version.content_version,
    )
