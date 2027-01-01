"""Doubles for v2 build tests: the build core's deps over a fake graph and SDMX feed, with the
registry and spec reader on a live store, a bucket kept in a directory so a killed process's
objects outlive it, and an artefact store that refuses every call, so a build that touched v1
storage fails. `DirectoryCopies` copies between two such buckets as `GcsNamedCopies` does."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import hashlib
import os
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO, override

import httpx

from dfo_apis.datasets.analysis.builds.derived_version import derived_facts
from dfo_apis.datasets.identities.adapter import build_identity_document
from dfo_apis.datasets.identities.shape import resolve_shape
from dfo_apis.datasets.models.options import Scope
from dfo_apis.datasets.serving.builds.facts import STORED_FILE_FORMATS
from dfo_apis.datasets.serving.builds.publication import (
    WORKING_OBJECT_LIFETIME,
    BuiltVersion,
    Publication,
    publish_version,
)
from dfo_apis.datasets.serving.operations.jobs import Job, LiveJobStore
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.artifacts.named import (
    CopyDiffers,
    ObjectMissing,
    ObjectNameTaken,
    SourceObjectMissing,
)
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.stored_facts import BUILD_RULES, BuildFacts
from dfo_apis.stores.database.v2_versions import RecordedFile
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.release import bound_release_or_none, bound_served_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.release.serving.service import get_release_service
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._statvar_feed import (
    _CSV_HEADER,
    _FACET,
    _STAT_VAR,
    _STAT_VAR_REF,
    _csv_row,
)
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

REFRESH_DATE = "2026-10-07"
ATTRIBUTION = "OECD (2026), DAC2A, <https://oecd.example/dac2a>"
LABELS = {"OECD_DAC2A": "OECD DAC2a", "country/KEN": "Kenya"}
# The periods the feed holds, a year or a `YYYY-MM` month, and whose years the coverage index
# holds, a row of value `year - 2014` thousand each.
YEARS: tuple[int | str, ...] = (2015, 2016)


class BoundThread(threading.Thread):
    """A thread under the graph release its caller has bound, as each thread of the service that
    builds, publishes or takes down runs. A plain one binds none."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._context = contextvars.copy_context()

    @override
    def run(self) -> None:
        self._context.run(super().run)


class NoV1Artifacts:
    """An artefact store every call of which fails the test: a v2 build writes none."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"the v2 build called the v1 artefact store's {name!r}")


def sdmx(years: tuple[int | str, ...] = YEARS) -> SdmxClient:
    body = _CSV_HEADER + "".join(
        _csv_row(
            recipient="country/KEN", year=str(year), value=str((int(str(year)[:4]) - 2014) * 1000)
        )
        for year in years
    )
    return SdmxClient(
        base_url="https://datacommons.one.org/core/api",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                text=body,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        ),
    )


def coverage(years: tuple[int | str, ...] = YEARS) -> FakeCoverageService:
    held = sorted({int(str(year)[:4]) for year in years})
    index = build_coverage_index(
        [(_STAT_VAR, "facet1", ABSENT_ENTITY, "country/KEN", held)],
        role_names={_STAT_VAR: RoleNames(donor=None, recipient="recipient")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)


def graph(labels: Mapping[str, str] = LABELS) -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _STAT_VAR: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
            "OECD_DAC2A": {
                "typeOf": ("Provenance",),
                "source": ("dc/s/Oecd",),
                "lastDataRefreshDate": (REFRESH_DATE,),
                "licenseAttribution": (ATTRIBUTION,),
                "sourceReleaseFrequency": ("P3M",),
                "dataTransformationDescription": (
                    "## Drop the totals\\n\\nNo group is counted twice.",
                ),
            },
            "dc/s/Oecd": {"typeOf": ("Source",), "name": ("OECD",)},
            # The unit and method `_FACET` publishes under, nodes route 5's facet check reads.
            "USD": {"typeOf": ("UnitOfMeasure",)},
            "GrantEquivalent": {"typeOf": ("MeasurementMethodEnum",)},
            # The label read of a v2 build (`facts.read_entity_fields`) reads `name` arcs.
            "country/KEN": {
                "typeOf": ("Place",),
                "name": (labels["country/KEN"],),
                "countryAlpha3Code": ("KEN",),
            },
        },
        facets={(_STAT_VAR, "country/KEN"): [_FACET]},
        labels=dict(labels),
    )


def build_deps(
    store: DatasetStore,
    *,
    labels: Mapping[str, str] = LABELS,
    years: tuple[int | str, ...] = YEARS,
) -> DefinitionDeps:
    """The deps a worker build reads, with the registry and spec reader on `store` and every
    v1 writer left at its null default. The feed and the coverage index hold `years`."""
    reader = graph(labels)
    return DefinitionDeps(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=reader,
        sdmx=sdmx(years),
        artifact_store=NoV1Artifacts(),  # ty: ignore[invalid-argument-type]
        materialiser_build="test-build",
        capability_version="dset_test",
        ceiling=1_000_000,
        member_concurrency=4,
        enumerator=MemberEnumerator(),
        enrichment=EnrichmentLookup(reader),
        code_index=get_index(),
        rate_cache=RateTableCache(),
        coverage=coverage(years),
        head_recheck_interval=timedelta(0),
        head_max_age=timedelta(0),
    )


def register_definition(deps: DefinitionDeps, *, window: Mapping[str, object] | None = None) -> str:
    """Register the definition a `statvar_set` mint of `_STAT_VAR_REF` registers, over
    `window` when given, and return its `spec_` id."""
    scope = Scope.model_validate(
        {
            "entities": {"recipient": ["country/KEN"]},
            "facets": {
                "provenance": {"ref": "OECD_DAC2A"},
                "measurementMethod": {"ref": "GrantEquivalent"},
                "unit": {"ref": "USD"},
            },
        }
        | ({"window": window} if window is not None else {})
    )
    shape = resolve_shape(_STAT_VAR_REF, graph=deps.graph)
    recomputed = recompute_identity(build_identity_document(shape, scope=scope, graph=deps.graph))
    deps.registry.register_definition(
        identity_definition=recomputed.identity,
        schema_version=1,
        supplied_spec_id=recomputed.spec_id,
    )
    return recomputed.spec_id


def grant_for(bucket: object, *names: str) -> WriteGrant:
    """A grant of `names` in `bucket`'s tier, for a test that places objects itself. The
    service gets a grant only from `write_grants.register`."""
    tier = getattr(bucket, "tier", None) or "working"
    return WriteGrant(version_id=names[0].split("/", 1)[0], tier=tier, names=frozenset(names))


class DirectoryObjects:
    """`NamedObjects`, `NamedReads` and `NamedDeletes` kept as files under `root`, the bucket of
    `tier`: an object lands by a hard link from a temporary file, which fails when the name
    exists, so a write is create-only and a process killed mid-write leaves no object. A create
    needs a grant of the name in `tier`, as the GCS store does. A tombstone is an empty file
    with a `.part-tombstone` sibling marker, which `names` does not list. Every read treats a
    tombstone as no object, as `GcsNamedObjects` does."""

    def __init__(self, root: Path, *, tier: str = "working") -> None:
        self.root = root
        self.tier = tier

    @property
    def bucket(self) -> str:
        return self.tier

    @contextmanager
    def create(
        self, object_name: str, *, grant: WriteGrant, content_type: str
    ) -> Generator[BinaryIO]:
        grant.require(object_name, tier=self.tier)
        target = self.root / object_name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.part-{os.getpid()}")
        try:
            with temporary.open("wb") as sink:
                yield sink
            try:
                os.link(temporary, target)
            except FileExistsError as exc:
                raise ObjectNameTaken(bucket=self.bucket, object_name=object_name) from exc
        finally:
            temporary.unlink(missing_ok=True)

    def names(self, prefix: str = "") -> list[str]:
        return sorted(
            name
            for path in self.root.rglob("*")
            if path.is_file()
            and ".part-" not in path.name
            and (name := str(path.relative_to(self.root))).startswith(prefix)
        )

    def live_names(self, prefix: str = "") -> list[str]:
        """The names `names` lists that are not tombstones."""
        return [name for name in self.names(prefix) if not self.is_tombstone(name)]

    def delete(self, object_name: str) -> bool:
        path = self.root / object_name
        if not path.is_file():
            return False
        path.unlink()
        return True

    def tombstone(self, object_name: str) -> bool:
        if self.is_tombstone(object_name):
            return False
        target = self.root / object_name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.part-writing-tombstone")
        temporary.write_bytes(b"")
        temporary.replace(target)
        self._marker(object_name).write_bytes(b"")
        return True

    def is_tombstone(self, object_name: str) -> bool:
        return self._marker(object_name).is_file() and (self.root / object_name).is_file()

    def _marker(self, object_name: str) -> Path:
        target = self.root / object_name
        return target.with_name(f"{target.name}.part-tombstone")

    def sha256(self, object_name: str) -> str:
        return hashlib.sha256((self.root / object_name).read_bytes()).hexdigest()

    def exists(self, object_name: str) -> bool:
        return (self.root / object_name).is_file() and not self.is_tombstone(object_name)

    def read(self, object_name: str) -> bytes:
        if not self.exists(object_name):
            raise ObjectMissing(bucket=self.bucket, object_name=object_name)
        return (self.root / object_name).read_bytes()

    @contextmanager
    def open_reader(self, object_name: str, *, size: int | None = None) -> Generator[BinaryIO]:
        path = self.root / object_name
        if not self.exists(object_name):
            raise ObjectMissing(bucket=self.bucket, object_name=object_name)
        with path.open("rb") as reader:
            yield reader


class DirectoryCopies:
    """`NamedCopies` from the `DirectoryObjects` bucket `source` to a directory `target`: a
    copy lands by a hard link from a temporary file, so it is create-only and a process killed
    mid-copy leaves no object. A copy found in the target counts when its size and SHA-256
    match. `copied` lists the names this instance copied."""

    def __init__(self, source: DirectoryObjects, target: Path) -> None:
        self.source = source
        self.target = DirectoryObjects(target, tier="pinned")
        self.copied: list[str] = []

    def copy(self, object_name: str, *, grant: WriteGrant, size: int, sha256: str) -> bool:
        grant.require(object_name, tier=self.target.tier)
        if self._found(object_name, size=size, sha256=sha256):
            return False
        source = self.source.root / object_name
        if not source.is_file():
            raise SourceObjectMissing(bucket="working", object_name=object_name)
        if source.stat().st_size != size:
            raise CopyDiffers(bucket="working", object_name=object_name)
        try:
            with self.target.create(object_name, grant=grant, content_type="") as sink:
                sink.write(source.read_bytes())
        except ObjectNameTaken:
            if self._found(object_name, size=size, sha256=sha256):
                return False
            raise
        self.copied.append(object_name)
        return True

    def _found(self, object_name: str, *, size: int, sha256: str) -> bool:
        path = self.target.root / object_name
        if not path.is_file():
            return False
        if self.target.is_tombstone(object_name):
            raise ObjectNameTaken(bucket="pinned", object_name=object_name)
        data = path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise CopyDiffers(bucket="pinned", object_name=object_name)
        return True


def assert_expiry_within_working_objects(store: DatasetStore, version_id: str) -> None:
    """Assert the unkept version's `expires_at` is at most `WORKING_OBJECT_LIFETIME` after the
    earliest working-tier registration of any name its `files` record, so no read outlives an
    object the working bucket's lifecycle deletes."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT v.expires_at, min(w.registered_at) AS registered "
            "FROM datasets.v2_version v JOIN datasets.version_write w "
            "ON w.version_id = v.id AND w.tier = 'working' "
            "AND w.object_name IN (SELECT f ->> 'object' FROM jsonb_each(v.files) AS e(k, f)) "
            "WHERE v.id = %s GROUP BY v.expires_at",
            (version_id,),
        )
    assert row is not None, f"{version_id} has no working registration of its files"
    assert row["expires_at"] is not None
    assert row["expires_at"] <= row["registered"] + WORKING_OBJECT_LIFETIME


def publish_registered(store: DatasetStore, *, built: BuiltVersion, **kwargs) -> Publication:
    """`publish_version` of `built` after registering its file names in the working tier, as
    a build attempt registers them before it writes (`write_grants.register`). The names are
    inserted directly, so a test's names need not lie under `{cv}/`."""
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_write (version_id, tier, object_name, inputs) "
            "SELECT %s, 'working', name, %s FROM unnest(%s::text[]) AS name "
            "ON CONFLICT (version_id, tier, object_name) DO NOTHING",
            (
                built.version_id,
                sorted(set(built.inputs.values()) - {built.version_id}),
                sorted({recorded.object_name for recorded in built.files.values()}),
            ),
        )
    return publish_version(store, built=built, **kwargs)


class DispatchedJobs(list[Job]):
    """A `BuildServices.dispatch` that lists the jobs it is given and, in `delays`, how far ahead
    each is to run."""

    def __init__(self) -> None:
        super().__init__()
        self.delays: list[int] = []

    def __call__(self, job: Job, /, *, delay_seconds: int = 0) -> None:
        self.append(job)
        self.delays.append(delay_seconds)


_ESTIMATE = Estimate(rows=2, requests=1)


def _claimed(
    jobs: LiveJobStore, dataset: str, *, mode: str = "latest", build_rule: str = "r1"
) -> Job:
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=dataset,
        mode=mode,
        build_rule=build_rule,
        estimate=_ESTIMATE,
        inline=False,
    )
    claimed = jobs.claim(job.id, submission_count=job.submission_count)
    assert claimed is not None
    return claimed


_ACTIVATION = 10
_BUILT_FILES = {"csv": RecordedFile(object_name="cv/job.1/data.csv", bytes=1, sha256="0")}


def _built_facts() -> dict[str, object]:
    """A copy of `_one_row_facts` that a test can change."""
    return copy.deepcopy(_one_row_facts())


@functools.cache
def _one_row_facts() -> dict[str, object]:
    """The facts a production writer (`derived_version.derived_facts`) stores for a one-row frame, so a
    `_built` version reads on route 10 as a built one does. The writer records both stored
    files and reads the bound release's code index; a call from a test's own thread binds the
    release the session's release service serves."""
    frame = frame_of_rows(
        ("stat_var", "financingRecipient", "time_period", "value", "unit"),
        [("dcid:SV", "country/KEN", "2024", 1.0, "USD")],
    )
    files = {
        file_format: RecordedFile(object_name=f"cv/job.1/data.{file_format}", bytes=1, sha256="0")
        for file_format in STORED_FILE_FORMATS
    }
    bound = bound_release_or_none() is not None
    with contextlib.nullcontext() if bound else bound_served_release(get_release_service()):
        return derived_facts(
            lambda: iter([frame]),
            rows_sha256="0" * 64,
            fields={},
            files=files,
            release="f" * 64,
            build=BuildFacts(rules=BUILD_RULES),
        )


def _built(dataset: str, *, read_at: datetime, **fields) -> BuiltVersion:
    return BuiltVersion(
        **{
            "dataset_id": dataset,
            "version_id": "cv_" + "a" * 32,
            "read_at": read_at,
            "release": "f" * 64,
            "release_read_at": read_at,
            "activation": _ACTIVATION,
            "files": _BUILT_FILES,
            "facts": _built_facts(),
            "sources": (),
            **fields,
        }
    )
