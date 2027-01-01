"""`build_and_publish`: builds a v2 version of a dataset from the build core and publishes it.

The build starts at `serve.materialise_definition`, so it writes no v1 version record, materialisation row, head
or artefact inventory row. It reads one graph release from start to end, the one bound to the
calling context, and takes the job's `claimed_at`, the database clock at the attempt's claim,
as `read_at`. Under one ledger reservation of the build's charge (`build_charge`: the flat
build charge, or a party-totals cut's price by its estimated rows), every step that reads the
frame runs in `_build_version`: it materialises the definition, cuts the group totals out of a
definition that leaves party totals out (`without_party_totals`), mints the `cv_` from the
dataset id and the canonical rows (`version_id.base_version_id`), compares the rows with the
source rows an operator named (`withheld.refused_rows`), registers the names its
files take (`write_grants.register`), which stops at a withdrawn `cv_` before it uploads
anything, reads the graph fields of every node the frame names once
(`facts.read_build_fields`), which the named files, the codebook and the facts all read, and
whose failure fails the attempt retryable, writes the attempt's files
(`files.write_version_files`), where a name a takedown's tombstone took stops the build as
withdrawn (`publication.fenced_withdrawal`), takes the preview rows, describes
the build as v1 describes a version (`facts.describe_build`) and computes the version's facts
(`facts.version_facts`). It returns a `BuiltVersion`, which has no frame, so the frame is
freed before the reservation's bytes go back to the ledger. Publication then runs on that
value alone: `publication.refuse_withdrawn` for a withdrawn `cv_`, else
`publication.publish_version` with the v1 manifest facts the description gives, encoded as
v1's version record stores them (`build_record.BuildRecord`), which Presentation's frame
store loads the version from, and with the version's description record under its `cv_`
(`BuiltVersion.description`).

A version 2 definition stating `party_totals: left_out` is cut as v1 cuts a `without_party_totals`
rendering (`dfo_apis.datasets.frames.party_totals`): for each open party role of the query
(`open_party_roles`), the rows whose party the code index declares a total in the row's dataset
leave the frame, cell by cell. The cut replaces the materialisation's result before any read of
it, so the `cv_`, the files, the preview, the `series_statistics`, the coverage counts, the
output profile and the v1 manifest all describe the cut rows (`leave_party_totals_out`). The v1
manifest's trace lists the totals left out under `party_totals_left_out`, the key a v1 cut
version records, and the facts name each party left out (`party_totals_left_out`). A cut that
leaves nothing out keeps the frame, so its rows are those a `kept` definition's frame gives. A
build whose uncut rows make a withdrawn version of the `kept` definition, or of its own dataset, is
refused, as v1 refuses a cut of a withdrawn version (`BuiltVersion.uncut_versions`).

Before that cut, the rows of figures that are known to be wrong leave the frame in the same way
(`leave_wrong_figures_out`), and the version names their places and years.

The version records the release id and the instant the release read the graph
(`release_read_time`). The activation of the pointer that named the release, with `read_at`,
is the build's observation for the dataset's head (`release_observation`),
each source it read with its revision and how the revision was known (`VersionSource`), the
window its definition resolved from the clock and the periods a `latest` read elected. A
source is known by the release when the origin catalogue lists every member provenance of its
dataset as DFO's (`dfo_source`), whatever else the build read. Its
revision is the one the release gives it (`Release.source_revision`): the revision of the
provenances it reads where the release records one per provenance, the imported-data digest
where it does not. Otherwise a source with a refresh date is known by it, and one without by
its age. The same revisions go with the build's observation of the dataset's head
(`publication.publish_version`), which the staleness rule reads.

`JobProgress` is the row counter an attempt's build reports to: a writer thread writes the rows
written, the estimate and the instance's memory use over its limit every `interval`, each
write renewing the attempt's lease (`LiveJobStore.progress`). A write the fence refuses, or
an inline attempt's stop (`v2_jobs.InlineStop`), cancels the build at its next chunk.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Protocol, cast, override

from dfo_frame_grammar import TIME_PERIOD_COLUMN
from dfo_frame_grammar.frame import Frame

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import (
    bounded_materialise_slot,
    refuse_async_over_ceiling,
    sync_estimate,
)
from dfo_apis.datasets.admission.ledger import ByteLedger, rss_bytes
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.frames.party_totals import (
    YEARS_DIMENSION,
    cut_party_totals,
    open_party_roles,
)
from dfo_apis.datasets.frames.withheld import checked_rows, refused_rows
from dfo_apis.datasets.identities.adapter import identity_composite
from dfo_apis.datasets.models.manifest import PartyTotalsLeftOutModel
from dfo_apis.datasets.runtime.config import container_memory_limit
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.builds.dataset_sentence import definition_refs
from dfo_apis.datasets.serving.builds.engine_query import definition_to_build
from dfo_apis.datasets.serving.builds.facts import (
    Described,
    describe_build,
    frame_refs,
    frame_units,
    preview_rows,
    read_build_fields,
    read_entity_fields,
    resolved_period_facts,
    unserved_places,
    version_facts,
)
from dfo_apis.datasets.serving.builds.files import (
    CsvEnrichment,
    attempt_names,
    write_version_files,
)
from dfo_apis.datasets.serving.builds.group_members import (
    members_left_out,
    members_left_out_cautions,
)
from dfo_apis.datasets.serving.builds.keeping import lost_files
from dfo_apis.datasets.serving.builds.left_out_series import LeftOut, series_left_out
from dfo_apis.datasets.serving.builds.price_basis import native_prices
from dfo_apis.datasets.serving.builds.publication import (
    BuiltVersion,
    Publication,
    began_reading_at,
    fenced_withdrawal,
    publish_version,
    refuse_withdrawn,
    sound_head,
)
from dfo_apis.datasets.serving.builds.refused_reads import RefusedRead
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.builds.version_units import built_units
from dfo_apis.datasets.serving.builds.wrong_figures import (
    FiguresKnownWrong,
    WrongYears,
    without_refused,
    wrong_figures_cautions,
    wrong_years,
)
from dfo_apis.datasets.serving.builds.years_not_final import (
    not_final_caution,
    projected_prices_caution,
)
from dfo_apis.datasets.serving.operations.jobs import Job, JobStore
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps, serve_deps
from dfo_apis.datasets.serving.reads.other_amounts import other_amounts_caution
from dfo_apis.datasets.serving.reads.persisted_responses import (
    raw_fetch_guard,
    refs_from_resolved_stat_vars,
)
from dfo_apis.datasets.serving.reads.serve import materialise_definition
from dfo_apis.datasets.versions.manifests.coverage import year_members
from dfo_apis.datasets.versions.manifests.member_names import names_to_read, with_known_names
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.stores.artifacts.named import NamedCopies, NamedObjects, NamedReads, ObjectNameTaken
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import takedown_causes, v2_versions, withheld_rows, write_grants
from dfo_apis.stores.database.build_record import BuildRecord
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.stored_facts import SERVED_PERIODS
from dfo_apis.stores.database.v2_versions import VersionSource
from dfo_apis.stores.database.version_id import base_version_id, other_party_totals
from dfo_apis.stores.database.withdrawals import block_of_rows
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.candidates import bound_variable_breadth
from dfo_data_tools.materialise.frames.content_version import (
    mint_version_from_digest,
    stream_frame_sha256,
)
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.output.profile import measure_output_profile_from_chunks
from dfo_data_tools.materialise.run.dependencies import Dependencies
from dfo_data_tools.materialise.run.request import MaterialisationRequest, MaterialisationResult
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace
from dfo_data_tools.materialise.vocabulary.named_members import newer_year_warning
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from dfo_data_tools.materialise.vocabulary.window import RecordedRead
from dfo_data_tools.release.serving.service import Release

logger = logging.getLogger(__name__)

# How often an attempt writes its progress, which renews its 120 s lease.
PROGRESS_WRITE_SECONDS = 1.5


class JobDispatch(Protocol):
    """Creates the task of a `pending` job, to run `delay_seconds` ahead."""

    def __call__(self, job: Job, /, *, delay_seconds: int = 0) -> object: ...


@dataclass(frozen=True)
class BuildServices:
    """What a v2 build writes to besides the build core's reads: the dataset store its
    publication transaction runs on and the working bucket its files go to.

    A file job (`later_files`) also reads a version's stored files through `reads`, by the
    tier `keeping.file_location` gives, copies a kept version's file to the pinned bucket
    through `copies`, and links its bundle under `site_url`, else under
    `DFO_PUBLIC_SITE_URL`. `dispatch` creates the task of a file job the publication left
    `pending` (`dispatch.dispatch_job_if_due`). Without it the `recover` task dispatches them."""

    store: DatasetStore
    objects: NamedObjects
    reads: Mapping[Tier, NamedReads] = field(default_factory=dict)
    copies: NamedCopies | None = None
    dispatch: JobDispatch | None = None
    site_url: str | None = None


def memory_fraction() -> float:
    """This process's resident memory over the instance's memory limit, 0.0 where the limit
    is unknown."""
    limit = container_memory_limit()
    return 0.0 if not limit else rss_bytes() / limit


class JobProgress(RowProgress):
    """The progress of one build attempt. `add` counts rows in memory; while `writing` runs,
    a writer thread writes the count, the estimate and `memory` every `interval` seconds,
    fenced on the attempt. A write the fence refuses cancels the build, and so does `stopped`
    once it answers true: an inline attempt's request stopped waiting for it. A store failure
    is logged and the next write tries again."""

    def __init__(
        self,
        *,
        job: Job,
        job_store: JobStore,
        interval: float = PROGRESS_WRITE_SECONDS,
        memory: Callable[[], float] = memory_fraction,
        stopped: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__()
        self._stopped = stopped
        self._job = job
        self._job_store = job_store
        self._interval = interval
        self._memory = memory
        self._estimated = job.estimate.rows
        self._stopping = threading.Event()
        self._writer: threading.Thread | None = None

    def estimate(self, rows: int) -> None:
        self._estimated = rows

    @property
    @override
    def cancelled(self) -> bool:
        return super().cancelled or (self._stopped is not None and self._stopped())

    @override
    def raise_if_cancelled(self) -> None:
        if self._stopped is not None and self._stopped():
            self.cancel()
        super().raise_if_cancelled()

    @contextmanager
    def writing(self) -> Generator[None]:
        """Run the writer thread for the block, with one write as it ends or as `stop` runs."""
        self.start()
        try:
            yield
        finally:
            self.stop()

    def start(self) -> None:
        """Start the writer thread, or start it again after `stop`."""
        self._stopping.clear()
        self._writer = threading.Thread(
            target=self._write_until_stopped, name=f"progress-{self._job.id}", daemon=True
        )
        self._writer.start()

    def stop(self) -> None:
        """Make the writer's last write and wait for it. `build_and_publish` stops the writer
        before publication, which ends the job's `running` state, so every write the fence
        refuses means another attempt took the job."""
        self._stopping.set()
        if self._writer is not None:
            self._writer.join()

    def _write_until_stopped(self) -> None:
        while True:
            stopping = self._stopping.wait(self._interval)
            self.write()
            if stopping or self.cancelled:
                return

    def write(self) -> None:
        """Write the progress once, cancelling the build when the fence refuses it."""
        try:
            written = self._job_store.progress(
                self._job.id,
                attempt=self._job.attempt_count,
                rows_written=self.value,
                rows_estimated=self._estimated,
                memory_fraction=self._memory(),
            )
        except Exception:
            logger.warning(
                "Datasets job %r: progress write failed; the next write tries again",
                self._job.id,
                exc_info=True,
            )
            return
        if written is None:
            logger.warning(
                "Datasets job %r: attempt %d lost the job to another attempt; cancelling its build",
                self._job.id,
                self._job.attempt_count,
            )
            self.cancel()


def build_and_publish(
    *,
    job: Job,
    stored: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: DefinitionDeps,
    services: BuildServices,
    progress: JobProgress | None = None,
) -> Publication:
    """Build the version of `job.dataset` that `stored` and its resolved `requests` define, under
    `job`'s claimed attempt, and publish it (`publication.publish_version`), replacing the files of
    a row that lost one (`keeping.lost_files`). `stored` is the job's dataset's definition, served
    at version 1 and registered at version 2, whose id the `cv_` hashes. The build core reads its
    query (`engine_query.definition_to_build`), and the v1 manifest facts record that query
    under `stored`'s id, the form v1 readers parse. A definition stating `party_totals: left_out`
    builds the frame `leave_party_totals_out` cuts.

    Raises `DefinitionNotBuildable` for a version 2 definition the build core cannot read, and
    what the build core raises for the definition: an estimate over the async limits
    refuses with `OverCeilingError` before any fetch, and materialisation refusals propagate,
    as does `MaterialisationCancelled` once the attempt lost its job."""
    release = current_release()
    read_at = began_reading_at(services.store, job)
    snapshot = deps.coverage.snapshot()
    query = definition_to_build(stored)
    estimate = sync_estimate(
        requests,
        index=snapshot.index,
        member_concurrency=deps.member_concurrency,
        composite=identity_composite(MemberQuery(query.identity), code_index=deps.code_index),
    )
    if progress is not None:
        progress.estimate(estimate.rows)
    refuse_async_over_ceiling(
        estimate,
        async_max_rows=deps.settings.async_max_rows,
        async_max_requests=deps.settings.async_max_requests,
    )
    with (
        bounded_materialise_slot(
            deps.materialise_ledger,
            charge=build_charge(
                stored, rows=estimate.rows, deps=deps, ledger=deps.materialise_ledger
            ),
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        ),
        bound_variable_breadth(deps.variable_breadth, refuse_unread=True),
    ):
        built = _build_version(
            job=job,
            stored=stored,
            query=query,
            requests=requests,
            deps=deps,
            services=services,
            release=release,
            read_at=read_at,
            snapshot=snapshot,
            estimate=estimate,
            progress=progress,
        )
    sound = (
        sound_head(
            services.store,
            job,
            reads=services.reads,
            index=deps.code_index,
            serving=ServingRelease.of(release),
        )
        if isinstance(built, _Withdrawn) and built.rows is not None
        else None
    )
    if progress is not None:
        progress.stop()
    if isinstance(built, _Withdrawn):
        return refuse_withdrawn(
            services.store,
            job=job,
            dataset_id=job.dataset,
            version_id=built.version_id,
            observation=release_observation(
                release, read_at=read_at, scope_unsettled=built.scope_unsettled
            ),
            sources=built.sources,
            inputs=[
                *_recorded_inputs(job).values(),
                *built.uncut_versions,
            ],
            read=RefusedRead(
                version_id=built.version_id,
                uncut=built.uncut_versions,
                knows_source=built.knows_source,
                rows=built.rows,
                activation=release.activation,
                read_at=read_at,
                rows_sha256=built.rows_sha256,
            ),
            sound=sound,
        )
    # Read after the last heartbeat, so a release that flips while it writes reaches the
    # publication's revision comparison.
    served = release.service.snapshot() if release.service is not None else release
    with phase("publish"):
        return publish_version(
            services.store,
            job=job,
            built=built,
            serving=ServingRelease.of(served),
            copies=services.copies,
            lost=lost_files(services.store, services.reads, built.version_id),
        )


def build_charge(
    stored: StoredDefinition, *, rows: int, deps: DefinitionDeps, ledger: ByteLedger | None
) -> pricing.Price:
    """The bytes a build of `stored`, estimated at `rows`, reserves: the build charge, or for a
    definition that leaves party totals out, the cut's price by its rows
    (`pricing.party_totals_cut_build`), checked against the class cap of `ledger`, the ledger
    of the process the build runs in.

    Raises:
        CapacityOverCeiling: a cut past the ledger's class cap, refused before the build
            reserves or reads anything.
    """
    if stored.identity.get("party_totals") == "left_out":
        return pricing.party_totals_cut_build(
            deps.settings.materialise_build_charge_bytes,
            rows=rows,
            ledger=ledger,
        )
    return pricing.build(deps.settings.materialise_build_charge_bytes)


@dataclass(frozen=True)
class _Withdrawn:
    """A build whose `cv_` is withdrawn: it uploads nothing and publication refuses it.
    `scope_unsettled` and `uncut_versions` are `BuiltVersion`'s. `rows` are source rows it read
    that an operator named, where those refuse it, and `rows_sha256` the digest of its rows, where a
    version with the same rows does. `knows_source` is `takedown_causes.Build`'s."""

    version_id: str
    sources: tuple[VersionSource, ...]
    scope_unsettled: bool
    uncut_versions: tuple[str, ...] = ()
    knows_source: bool = False
    rows: WithheldRows | None = None
    rows_sha256: str | None = None


def _build_version(
    *,
    job: Job,
    stored: StoredDefinition,
    query: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: DefinitionDeps,
    services: BuildServices,
    release: Release,
    read_at: datetime,
    snapshot: CoverageSnapshot,
    estimate: Estimate,
    progress: JobProgress | None,
) -> BuiltVersion | _Withdrawn:
    """Every step of `build_and_publish` that reads the frame, run under its reservation:
    materialise, cut the party totals, mint the `cv_`, refuse a withdrawn one, read the labels,
    write the files, take the preview, describe the build and compute its facts. The
    `BuiltVersion` it returns has no frame, so the frame is freed before the reservation's
    bytes go back to the ledger."""
    serve = serve_deps(deps)
    materialised = materialise_definition(
        stored=query,
        requests=requests,
        deps=serve,
        ceiling=raw_fetch_guard(estimate, floor=deps.ceiling),
        coverage_index=snapshot.index,
        progress=progress,
    )
    left_out: tuple[PartyTotalsLeftOutModel, ...] | None = None
    uncut_rows = materialised.result.frame_sha256
    variables = [request.stat_var for request in requests]
    right, refused = leave_wrong_figures_out(materialised.result, variables=variables, deps=deps)
    materialised = replace(materialised, result=right)
    # The rows before each cut, and the datasets that a version of them can be of.
    uncut = dict.fromkeys((uncut_rows, right.frame_sha256))
    uncut_of = (job.dataset,) if refused else ()
    if stored.identity.get("party_totals") == "left_out":
        kept = other_party_totals(stored.identity_bytes)
        assert kept is not None
        uncut_of = (kept, job.dataset)
        cut_result, left_out = leave_party_totals_out(
            materialised.result, identity=query.identity, parties=deps.code_index.parties
        )
        materialised = replace(materialised, result=cut_result)
    result = materialised.result
    if progress is not None:
        progress.raise_if_cancelled()
    version_id = base_version_id(dataset_id=job.dataset, rows_sha256=result.frame_sha256)
    sources = version_sources(result.dependencies, release=release)
    with services.store.transaction() as tx:
        named = withheld_rows.refusing(tx, read_at=read_at)
        same_rows = block_of_rows(tx, result.frame_sha256, read_at=read_at)
    read = refused_rows(
        (chunk.table for chunk in result.frame_chunks()),
        named,
        trace=result.trace,
        index=deps.code_index,
        variables=result.output_profile.stat_vars,
    )
    if read is not None:
        return _Withdrawn(
            version_id=version_id,
            sources=sources,
            scope_unsettled=materialised.unsettled,
            rows=read,
        )
    if same_rows is not None:
        return _Withdrawn(
            version_id=version_id,
            sources=sources,
            scope_unsettled=materialised.unsettled,
            rows_sha256=result.frame_sha256,
        )
    # A cut that leaves nothing out makes the version of its uncut rows.
    uncut_versions = tuple(
        each
        for rows in uncut
        for dataset in uncut_of
        if (each := base_version_id(dataset_id=dataset, rows_sha256=rows)) != version_id
    )
    cut = result.frame_sha256 != uncut_rows
    inputs = sorted(set(_recorded_inputs(job).values()))
    build = takedown_causes.Build(read_at=read_at, knows_source=cut or bool(inputs))
    # A withdrawn cv_ is refused before its bytes reach the bucket again.
    with services.store.transaction() as tx:
        withdrawn = takedown_causes.uncut_withdrawal(tx, uncut_versions, read_at=read_at)
        grant = withdrawn or write_grants.register(
            tx,
            version_id,
            "working",
            attempt_names(version_id=version_id, job_id=job.id, attempt=job.attempt_count),
            inputs=inputs,
            build=build,
        )
    if isinstance(grant, v2_versions.Withdrawal):
        return _Withdrawn(
            version_id=version_id,
            sources=sources,
            scope_unsettled=materialised.unsettled,
            uncut_versions=() if withdrawn is None else uncut_versions,
            knows_source=build.knows_source,
        )
    left_out_refs = _left_out_refs(left_out or ())
    late = {
        (str(latest.served), *latest.newer)
        for _, latest in result.dependencies.latest_years
        if latest.newer is not None
    }
    lacking = [place for _, _, places in late for place in places]
    trace = result.trace.to_dict()
    definition = public_definition(dict(stored.identity))
    lacks = members_left_out(definition, index=deps.code_index, datasets=source_refs_of(trace))
    lacking_year = series_left_out(
        result,
        requests=requests,
        index=snapshot.index,
        code_index=deps.code_index,
        totals_left_out=left_out is not None,
    )
    unlisted = [
        *lacking,
        *(ref for refs in lacks.values() for ref in refs),
        *(ref for series in lacking_year.listed for ref in series.refs),
    ]
    with phase("labels"):
        fields = read_build_fields(
            deps.enrichment,
            [
                *frame_refs(result.frame_chunks),
                *left_out_refs,
                *unserved_places(result.warnings),
                *refused,
                *names_to_read(unlisted),
                *definition_refs(definition),
            ],
            deadline=deps.deadline,
        )
    if unlisted:
        fields = with_known_names(fields, unlisted, index=deps.code_index)
    prices = native_prices(
        job.dataset, identity=query.identity, trace=trace, code_index=deps.code_index
    )
    units = built_units(
        frame_units(result.frame_chunks), fields=fields, basis_of=prices.named_basis()
    )
    try:
        with phase("write_files"):
            files = write_version_files(
                result.frame_chunks,
                version_id=version_id,
                job_id=job.id,
                attempt=job.attempt_count,
                objects=services.objects,
                grant=grant,
                enrichment=CsvEnrichment(fields=fields, code_index=deps.code_index, units=units),
                progress=progress,
            )
    except ObjectNameTaken:
        if fenced_withdrawal(services.store, version_id, inputs=inputs, build=build) is None:
            raise
        return _Withdrawn(
            version_id=version_id,
            sources=sources,
            scope_unsettled=materialised.unsettled,
        )
    preview = preview_rows(result.frame_chunks)
    years = year_members(result, requests=requests, index=snapshot.index)
    if progress is not None:
        progress.raise_if_cancelled()
    dependencies = result.dependencies
    encoded = dependencies.as_json()
    with phase("describe"):
        described = describe_build(
            materialised,
            stored=query,
            requests=requests,
            deps=serve,
            coverage_index=snapshot.index,
            year_members=years,
            party_totals_left_out=left_out or (),
        )
    if progress is not None:
        progress.raise_if_cancelled()
    figures = result.series_statistics.figures
    facts = version_facts(
        described=described,
        rows_sha256=result.frame_sha256,
        statistics=result.series_statistics.data,
        series_count=figures.series,
        span=figures.span,
        preview=preview,
        fields=fields,
        files=files,
        release=release.release_id,
        prices=prices,
        units=units,
        definition=definition,
        members_left_out=lacks,
        continuing=continued_series_of_trace(trace),
        party_totals_left_out=None if left_out is None else left_out_refs,
        left_out=lacking_year,
    )
    shape = cast("Mapping[str, object]", query.identity.get("shape") or {})
    cautions = wrong_figures_cautions(
        refused=refused,
        cautioned=wrong_years(result.frame_chunks, "caution", variables=variables),
        fields=fields,
    )
    if (caution := other_amounts_caution(requests, shape)) is not None:
        cautions.append(caution)
    cautions += members_left_out_cautions(
        lacks, label=lambda ref: fields.get(ref, {}).get("label") or ref
    )
    cautions += _not_final_cautions(facts, described=described, result=result)
    cautions += [newer_year_warning(*each, fields=fields) for each in sorted(late)]
    if cautions:
        facts["warnings"] = [*cast("list[object]", facts.get("warnings") or []), *cautions]
    record = described.record
    return BuiltVersion(
        dataset_id=job.dataset,
        version_id=version_id,
        read_at=read_at,
        release=release.release_id,
        release_read_at=release_read_time(release),
        activation=release.activation,
        files=files,
        facts=facts,
        sources=sources,
        window_end=None if dependencies.window is None else {"window": encoded["window"]},
        resolved_periods=_resolved_periods(dependencies, fields=fields, left_out=lacking_year),
        inputs=_recorded_inputs(job),
        manifest=BuildRecord.of(described.facts).document,
        description=(
            None
            if record is None
            else StoredDescription(record.model_copy(update={"content_version": version_id}))
        ),
        scope_unsettled=materialised.unsettled,
        uncut_versions=uncut_versions,
        cut=cut,
        rows_checked=checked_rows(named, [result.output_profile.stat_vars]),
    )


def _not_final_cautions(
    facts: Mapping[str, object], *, described: Described, result: MaterialisationResult
) -> list[dict[str, object]]:
    """The warnings of the figures of `result`, with the stored `facts`, that are not final
    (`years_not_final`)."""
    coverage = cast("Mapping[str, int | None]", facts["coverage"])
    records = [each for each in result.member_conversion_records.values() if each is not None]
    cautions = (
        not_final_caution(
            [run.model_dump(mode="json") for run in described.manifest.coverage.held_back or ()],
            first=coverage["from"],
            last=coverage["to"],
        ),
        projected_prices_caution(
            result.trace.to_dict(),
            years={year for record in records for year in record.projected_years},
        ),
    )
    return [caution for caution in cautions if caution is not None]


def leave_wrong_figures_out(
    result: MaterialisationResult, *, variables: Iterable[str], deps: DefinitionDeps
) -> tuple[MaterialisationResult, WrongYears]:
    """`result`, of `variables`, less its figures that are known to be wrong (`wrong_figures`), and
    their places and years. One with none of them is `result` itself.

    Raises:
        FiguresKnownWrong: it has no other rows.
    """
    refused = wrong_years(result.frame_chunks, "refuse", variables=variables)
    if not refused:
        return result, refused
    kept = without_refused(result.frame_chunks)
    if next(kept(), None) is None:
        refs = refs_from_resolved_stat_vars(result.trace.resolved_stat_vars) or ()
        variables = tuple(map(bare_dcid, refs))
        fields = read_entity_fields(deps.enrichment, [*variables, *refused], deadline=deps.deadline)
        raise FiguresKnownWrong(variables=variables, refused=refused, fields=fields)
    return _of_rows(result, kept, parties=deps.code_index.parties), refused


def leave_party_totals_out(
    result: MaterialisationResult,
    *,
    identity: Mapping[str, object],
    parties: Mapping[str, PartyRow],
) -> tuple[MaterialisationResult, tuple[PartyTotalsLeftOutModel, ...]]:
    """`result` less the group totals of the open party roles of the query `identity`, as v1's
    `without_party_totals` rendering cuts them (`party_totals.cut_party_totals`), with kinds from
    the code index's `parties`, and the cut's trace entries (`PartyTotalsCut.trace_entries`).

    The cut result reads the cut frame alone: its chunks, hash and `content_version`, its
    coverage counts and refs, its `series_statistics`, counted with the continuations its trace
    records, and its output
    profile. Every other member describes the materialisation's reads, which the cut leaves as
    they were. A frame with no rows, or no total to cut, is `result` itself with no entries."""
    first = next(iter(result.frame_chunks()), None)
    if first is None:
        return result, ()
    entity_columns = frame_entity_columns(first.columns)
    party_cut = cut_party_totals(
        result.frame_chunks, roles=open_party_roles(identity, entity_columns), parties=parties
    )
    if not party_cut.left_out:
        return result, ()
    return (
        _of_rows(result, party_cut.chunks(result.frame_chunks), parties=parties),
        tuple(party_cut.trace_entries()),
    )


def _of_rows(
    result: MaterialisationResult,
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    parties: Mapping[str, PartyRow],
) -> MaterialisationResult:
    """`result` with the rows `frame_chunks` passes over, some of its own, in their place."""
    entity_columns = frame_entity_columns(next(result.frame_chunks()).columns)
    sha256 = stream_frame_sha256(frame_chunks())
    labels = [
        label
        for dimension in result.coverage.dimensions
        if (label := str(dimension["label"])) in entity_columns
    ]
    rows = 0
    refs: dict[str, set[str | int]] = {label: set() for label in (*labels, YEARS_DIMENSION)}
    statistics = SeriesStatisticsSink(continuing=continued_series_of_trace(result.trace.to_dict()))
    for chunk in frame_chunks():
        rows += chunk.table.num_rows
        statistics.write(compute_series_statistics_table(chunk))
        for label in labels:
            values = chunk.table.column(label).unique().to_pylist()
            refs[label].update(value for value in values if value is not None)
        periods = chunk.table.column(TIME_PERIOD_COLUMN).unique().to_pylist()
        refs[YEARS_DIMENSION].update(int(str(period)[:4]) for period in periods if period)
    coverage = replace(
        result.coverage,
        rows=rows,
        dimensions=tuple(
            {**dimension, "count": len(refs[label])}
            if (label := str(dimension["label"])) in refs
            else dimension
            for dimension in result.coverage.dimensions
        ),
        entity_refs={label: frozenset(values) for label, values in refs.items()},
    )
    return replace(
        result,
        frame_chunks=frame_chunks,
        frame_sha256=sha256,
        content_version=mint_version_from_digest(sha256),
        coverage=coverage,
        series_statistics=statistics.finish(),
        output_profile=measure_output_profile_from_chunks(
            frame_chunks, role_columns=entity_columns, parties=parties
        ),
    )


def _left_out_refs(entries: Sequence[PartyTotalsLeftOutModel]) -> tuple[str, ...]:
    """Each party the cut's trace `entries` name, once, in entry order."""
    return tuple(dict.fromkeys(ref for entry in entries for ref in entry["entities"]))


def under_recorded_window(
    requests: Sequence[MaterialisationRequest], window_end: Mapping[str, object] | None
) -> tuple[MaterialisationRequest, ...]:
    """`requests` as a rebuild of a recorded version reads them: a range whose definition left
    the end unstated ends at the year the version recorded (`window_end`, as `build_and_publish`
    writes it) in place of the year the clock gives today. Every other window, and every request
    of a version that recorded no window end, stays as it is."""
    recorded = window_end.get("window") if window_end is not None else None
    end_year = recorded.get("end_year") if isinstance(recorded, Mapping) else None
    if not isinstance(end_year, int):
        return tuple(requests)
    return tuple(
        replace(request, window=replace(request.window, end_year=end_year))
        if request.window.kind == "range" and request.window.end_unstated
        else request
        for request in requests
    )


def _resolved_periods(
    dependencies: Dependencies,
    *,
    fields: Mapping[str, Mapping[str, str]],
    left_out: LeftOut,
) -> dict[str, object] | None:
    """The `resolved_periods` of a base version: what each `latest` read resolved (`latest_years`, which
    `under_recorded_periods` reads), and what a reader gets of them (`resolved_period_facts`).
    `None` where nothing was read so."""
    if not dependencies.latest_years:
        return None
    served = resolved_period_facts(dependencies, fields=fields, left_out=left_out)
    return {
        "latest_years": dependencies.as_json()["latest_years"],
        **({} if served is None else {SERVED_PERIODS: served}),
    }


def under_recorded_periods(
    requests: Sequence[MaterialisationRequest], resolved_periods: Mapping[str, object] | None
) -> tuple[MaterialisationRequest, ...]:
    """`requests` as a rebuild of a recorded version reads them: each `latest` request whose
    `StatVar` the version recorded (`resolved_periods`, as `build_and_publish` writes it)
    repeats that read (`RequestedWindow.recorded`, a `RecordedRead`), so every reader sends
    the same exact periods and checks the same expectation.

    A `StatVar` the version served reads the year its rows had and the one period they had
    in it (`served_period`), and expects rows at that period alone, so a newer month of the
    same year does not displace it. It states again the newer year the version gave up. A `StatVar` the version served nothing of sat out of its
    group, its component's members in a composite: it reads the year and the periods its
    siblings in that group served and expects no row, so a rebuild that now finds a row for
    it there refuses, and a row at another period is not read. With no sibling serving a
    year it reads the year the index elected, and none when it elected none either.

    A version recorded before reads recorded their period carries a year and no period: its
    rebuild reads the whole recorded year, as the version's own read did, and checks only
    that an unserved `StatVar` still has no row. Every other request, and every request of a
    version that recorded no periods, stays as it is."""
    recorded = resolved_periods.get("latest_years") if resolved_periods is not None else None
    served: dict[str, tuple[int, str | None]] = {}
    newer: dict[str, tuple[str, tuple[str, ...]]] = {}
    elected: dict[str, int | None] = {}
    for entry in recorded if isinstance(recorded, list) else ():
        if not isinstance(entry, Mapping):
            continue
        stat_var = entry.get("stat_var")
        if not isinstance(stat_var, str):
            continue
        year = entry.get("served")
        period = entry.get("served_period")
        if isinstance(year, int):
            served[stat_var] = (year, period if isinstance(period, str) else None)
            if late := entry.get("newer"):
                newer[stat_var] = (late["period"], tuple(late["without"]))
        else:
            elected_year = entry.get("elected")
            elected[stat_var] = elected_year if isinstance(elected_year, int) else None
    reads = {
        stat_var: RecordedRead(
            year=year,
            periods=(period,) if period is not None else (),
            newer=newer.get(stat_var),
        )
        for stat_var, (year, period) in served.items()
    }
    # Each component of a composite materialises as its own group, and a group serves one
    # year: a `StatVar` that served nothing reads the year and the periods its own group's
    # siblings served in it. A sibling recorded with no period makes the record one that
    # predates periods, read by the year alone.
    component = {request.stat_var: request.component for request in requests}
    for stat_var, elected_year in elected.items():
        group = [
            (year, period)
            for sibling, (year, period) in served.items()
            if component.get(sibling) == component.get(stat_var)
        ]
        group_year = max((year for year, _ in group), default=None)
        group_periods = [period for year, period in group if year == group_year]
        sibling_periods = (
            tuple(sorted({p for p in group_periods if p is not None}))
            if None not in group_periods
            else ()
        )
        reads[stat_var] = (
            RecordedRead(year=group_year, periods=sibling_periods, served=False)
            if group_year is not None
            else RecordedRead(year=elected_year, served=False)
        )
    return tuple(
        replace(request, window=replace(request.window, recorded=reads[request.stat_var]))
        if request.window.kind == "latest" and request.stat_var in reads
        else request
        for request in requests
    )


def release_read_time(release: Release) -> datetime:
    """When `release` read the graph, its manifest's `read_timestamp` in UTC. Releases are
    built in the order they read, so a later instant names a newer release."""
    return datetime.fromisoformat(release.manifest.read_timestamp).astimezone(UTC)


def release_observation(
    release: Release, *, read_at: datetime, scope_unsettled: bool = False
) -> v2_versions.Observation:
    """A build's observation for the dataset's head: the activation of the pointer that named
    `release` (`Release.activation`), then `read_at`, when the build began reading its
    sources, and whether it took the countries for the full list of places
    (`Dependencies.scope_unsettled`)."""
    return v2_versions.Observation(
        activation=release.activation,
        read_at=read_at,
        release_read_at=release_read_time(release),
        scope_unsettled=scope_unsettled,
    )


def version_sources(dependencies: Dependencies, *, release: Release) -> tuple[VersionSource, ...]:
    """Each source and rate-table source the build read, with its revision and how the
    revision was known, sorted by source. A source is known by `release`, the release the
    build read under, when it is DFO's (`dfo_source`) or the whole run is keyed on the import
    (`Dependencies.imported_data`), and its revision is the one `release` gives it
    (`Release.source_revision`). A DFO source keeps that classification when the run also read
    a base or UN source, or ranked one as an alternative, which leaves the run unkeyed."""
    tokens = dict(dependencies.sources) | dict(dependencies.conversion_sources)
    keyed = dependencies.imported_data is not None
    return tuple(
        VersionSource(source=source, revision=release.source_revision(source), known_by="release")
        if keyed or dfo_source(source, release=release)
        else VersionSource(source=source, revision=token, known_by="refresh_date")
        if token is not None
        else VersionSource(source=source, revision="", known_by="age")
        for source, token in sorted(tokens.items())
    )


def dfo_source(source: str, *, release: Release) -> bool:
    """Whether the bound origin catalogue lists every member provenance of `source`'s dataset
    in `release`'s code index as DFO's, so an import into the graph moves its rows. `False`
    with no catalogue bound, and for a source with a member the catalogue does not list."""
    try:
        catalogue = current_catalogue()
    except CatalogueNotBound:
        return False
    index = release.views.code_index
    members = index.provenances_of(index.dataset_of(source))
    return bool(members) and all(
        (row := catalogue.provenance(member)) is not None and row.data_commons == DFO
        for member in members
    )


def _recorded_inputs(job: Job) -> Mapping[str, str]:
    """The input versions the attempt recorded on the job row, by input name. A base
    dataset's build records none."""
    if not job.inputs:
        return {}
    return {name: str(version) for name, version in job.inputs.items()}


__all__ = [
    "PROGRESS_WRITE_SECONDS",
    "BuildServices",
    "JobDispatch",
    "JobProgress",
    "build_and_publish",
    "build_charge",
    "dfo_source",
    "leave_party_totals_out",
    "leave_wrong_figures_out",
    "memory_fraction",
    "under_recorded_periods",
    "under_recorded_window",
    "version_sources",
]
