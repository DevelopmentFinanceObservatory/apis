# ruff: noqa: F811 (tests take the imported fixtures by name)
"""How a build issues a version again after a takedown and a lift, and which builds may not, on
`/v2` (`builds.publication`) and behind `/api` (`version_store`), against a migrated Postgres
clone."""

from __future__ import annotations

import shlex
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.builds.publication import (
    Published,
    Refused,
    began_reading_at,
    fenced_withdrawal,
    publish_version,
    refuse_withdrawn,
)
from dfo_apis.datasets.serving.builds.takedown import (
    reconcile_withdrawn,
    unwithdrawn_revocations,
)
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionWrite
from dfo_apis.maintenance import cli, takedown_command
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import (
    takedown_causes,
    v2_versions,
    withdrawals,
    write_grants,
)
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader, SnapshotRevoked
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from tests.apis.datasets import _party_totals_doubles as party_fixture
from tests.apis.datasets.serving.builds import test_build_live as builds
from tests.apis.datasets.serving.builds._support import (
    build_deps,
    publish_registered,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import (
    _built,
    _claimed,
    _sql,
    v2_identity,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _v1_record,
    lift,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_takedown_lift_live import (
    _CUT_ROWS,
    _OLD,
    _OLD_CUT,
    _OTHER,
    _ROWS,
    _blocked,
    _closed,
    _leave_only_api_versions,
    close,  # noqa: F401 (fixture)
    family,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _DERIVED,
    _copies,
    _take_down,
    buckets,  # noqa: F401 (fixture)
    command,  # noqa: F401 (fixture)
    imports_to_no_other_id,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
    recover,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_SOUND = "d" * 64


def _soon() -> datetime:
    """A time after every lift the test has made."""
    return datetime.now(UTC) + timedelta(seconds=1)


def _build(store, jobs, buckets, dataset: str, version: str, **fields):
    """Publish `version` as a build does: it registers its names, writes a CSV, and publishes.
    `None` when the registration refuses it."""
    built = _built(dataset, version_id=version, **{"read_at": _soon(), **fields})
    # A build refused before it is published leaves its job open, which another would join.
    job = _claimed(jobs, dataset, build_rule=uuid4().hex)
    name = f"{version}/{job.id}.1/data.csv"
    built = replace(built, files={"csv": replace(built.files["csv"], object_name=name, bytes=1)})
    with store.transaction() as tx:
        grant = write_grants.register(
            tx, version, "working", [name], inputs=[*built.inputs.values()], build=built.build
        )
    if not isinstance(grant, WriteGrant):
        # Publication refuses it by itself too.
        assert isinstance(
            publish_registered(store, job=job, built=built, serving=None, copies=_copies(buckets)),
            Refused,
        )
        return None
    with buckets[Tier.working].create(name, grant=grant, content_type="text/csv") as sink:
        sink.write(b"x")
    digest = buckets[Tier.working].sha256(name)
    built = replace(built, files={"csv": replace(built.files["csv"], sha256=digest)})
    return publish_version(store, job=job, built=built, serving=None, copies=_copies(buckets))


def _cut_with(store, jobs, buckets, dataset: str, monkeypatch, *, total: int = 900):
    """A build of the definition `dataset` over the party fixture, whose DAC total is `total`."""
    body = party_fixture._CSV_BODY.replace(",2020,900,", f",2020,{total},")
    deps = replace(
        builds._party_deps(store),
        sdmx=SdmxClient(
            base_url="https://datacommons.one.org/core/api", transport=_transport(body)
        ),
    )
    job = _claimed(jobs, dataset)
    builds.run_build_job(
        job=job,
        job_store=jobs,
        deps=deps,
        services=BuildServices(store=store, objects=buckets[Tier.working]),
    )
    final = jobs.get(job.id)
    assert final is not None
    return final


def _transport(body: str):
    return httpx.MockTransport(
        lambda _: httpx.Response(
            200,
            text=body,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


@pytest.mark.parametrize("correct", ["source", "takedown"])
def test_a_cut_of_withdrawn_rows_returns_only_once_its_source_is_sound_or_named(
    store, jobs, buckets, lift, v2_identity, monkeypatch, correct
):
    """A build of the dataset that leaves party totals out compares the id its uncut rows had, which
    conversion can store as a version of it. The total is wrong, and the cut of the corrected rows
    is the same version. When the figures were right, a lift names the uncut rows alone."""
    definition = {
        "facets": {
            "measurement_method": "GrantEquivalent",
            "provenance": party_fixture._PROVENANCE,
            "unit": "USD",
        },
        "identity_version": 2,
        "open_roles": ["provider"],
        "roles": {"recipient": [party_fixture._KENYA]},
        "shape": {"measure": "amount", "population_type": "DevelopmentFinance"},
        "window": {"kind": "all"},
    }
    twin, dataset = (
        builds._store_v2(store, dict(definition, party_totals=each))
        for each in ("kept", "left_out")
    )
    digests = []
    for each in (twin, dataset):
        made = _cut_with(store, jobs, buckets, each, monkeypatch).result_version
        with store.transaction() as tx:
            digests.append(str(v2_versions.get_version(tx, made).facts["rows_sha256"]))
    _leave_only_api_versions()
    uncut, cut = digests
    _leave_only_api_versions()
    version = base_version_id(dataset_id=dataset, rows_sha256=cut)
    whole = base_version_id(dataset_id=dataset, rows_sha256=uncut)
    assert isinstance(_build(store, jobs, buckets, dataset, whole), Published)
    _take_down(store, buckets, whole)
    lift(dataset, "--apply")

    refused = _cut_with(store, jobs, buckets, dataset, monkeypatch)

    assert (refused.status, refused.result_version) == ("failed", None)
    assert refused.problem["code"] == "version_withdrawn"
    assert _sql("SELECT id FROM datasets.v2_version") == [(whole,)]

    if correct == "source":
        total = 800
        # A refused dataset with no version is built again after `staleness.SCOPE_RETRY`.
        _sql("UPDATE datasets.operation SET updated_at = updated_at - interval '16 minutes'")
    else:
        # The takedown was a mistake. No build issues the uncut rows under an id of this dataset.
        total = 900
        lift(dataset, "--reissue", whole, "--apply")

    sound = _cut_with(store, jobs, buckets, dataset, monkeypatch, total=total)

    assert (sound.status, sound.result_version) == ("succeeded", version)
    assert _closed(store, version) == set()


def _write(store, dataset: str, version: str, rows: str, base: str | None = None):
    """What `/api` answers for a build of `rows`, or for a grouping of the stored `base`."""
    record = replace(_v1_record(dataset, version, base=base), frame_sha256=rows)
    writer = LiveVersionRecordWriter(store=store)
    if base is not None:
        try:
            writer.record_version(record)
        except SnapshotRevoked:
            return "refused"
    else:
        writer.write_version(VersionWrite(record=record, read_at=_soon()))
    state = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS).read_version_state(
        dataset, version
    )
    return "refused" if state is None or state.revocation is not None else "served"


@pytest.mark.parametrize("path", ["v2", "api"])
def test_no_build_of_the_same_rows_issues_a_closed_version_after_a_lift(
    store, jobs, buckets, close, lift, family, path
):
    """The source is unchanged. A build of the rows of a cut alone cannot tell where they are from,
    so it is refused too."""
    if path == "api":
        _leave_only_api_versions()
    close(family.named(path), matches=3 if path == "v2" else 1)
    lift(family.dataset, "--apply")
    stored = _sql("SELECT count(*) FROM datasets.v2_version")

    for dataset in (family.dataset, family.posted):
        assert _write(store, dataset, _OLD, _ROWS) == "refused"
        assert _write(store, dataset, _OLD_CUT, _CUT_ROWS, base=_OLD) == "refused"
    assert _write(store, family.dataset, _OLD_CUT, _CUT_ROWS) == "refused"
    if path == "v2":
        assert _build(store, jobs, buckets, family.dataset, family.root) is None
        inputs = {"inputs": {"x": family.root}}
        assert _build(store, jobs, buckets, family.derived, _DERIVED, **inputs) is None
        uncut = {"uncut_versions": (family.root,), "cut": True}
        cut = base_version_id(dataset_id=family.dataset, rows_sha256=_CUT_ROWS)
        assert isinstance(_build(store, jobs, buckets, family.dataset, cut, **uncut), Refused)
    assert _sql("SELECT count(*) FROM datasets.v2_version") == stored
    assert _sql("SELECT 1 FROM datasets.withdrawal_ended") == []


def test_a_build_that_cannot_name_its_source_needs_the_lift_to_name_the_version(
    store, jobs, buckets, lift, family
):
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--apply")
    assert _build(store, jobs, buckets, family.derived, _DERIVED) is None
    lift(family.dataset, "--reissue", _DERIVED, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.derived, _DERIVED), Published)


@pytest.mark.parametrize("row", ["unexpired", "kept", "expired", "gone"])
def test_a_named_version_is_issued_again_whole_and_can_be_taken_down_again(
    store, jobs, buckets, command, lift, family, row
):
    root = family.root
    if row == "kept":
        # The keep finds the copy the bucket has.
        _sql(
            "UPDATE datasets.v2_version SET kept_at = now(), expires_at = NULL WHERE id = %s", root
        )
    command(buckets, root)
    if row == "expired":
        _sql("UPDATE datasets.v2_version SET expires_at = now() WHERE id = %s", root)
    elif row == "gone":
        _leave_only_api_versions()
    began_before = _claimed(jobs, family.dataset).claimed_at
    # An image without the column leaves the description when it withdraws a version.
    _sql("UPDATE datasets.v2_version SET description = '{\"format\": 1}' WHERE id = %s", root)
    lift(family.dataset, "--reissue", root, "--apply")
    assert _build(store, jobs, buckets, family.dataset, root, read_at=began_before) is None
    assert _closed(store, root) == {root}

    outcome = _build(store, jobs, buckets, family.dataset, root)

    assert isinstance(outcome, Published) and outcome.latest
    assert _closed(store, root) == set()
    with store.transaction() as tx:
        version = v2_versions.get_version(tx, root)
        assert not v2_versions.get_withdrawal(tx, root)
        assert v2_versions.get_descriptions(tx, [root]) == {}
    assert version is not None and "preview" in version.facts
    tier = Tier.pinned if row == "kept" else Tier.working
    assert keeping.file_location(version, "csv")[0] == tier
    assert buckets[tier].read(version.files["csv"].object_name) == b"x"
    # The pair with the same rows was not named.
    assert _write(store, family.dataset, _OLD, _ROWS) == "refused"
    # A build of the public version is any other one.
    assert isinstance(_build(store, jobs, buckets, family.dataset, root), Published)

    command(buckets, root, again=True)

    assert _closed(store, root) == {root} and _blocked(store, family.dataset)
    assert _build(store, jobs, buckets, family.dataset, root) is None
    assert buckets[tier].live_names(f"{root}/") == []


def test_a_named_api_version_takes_groupings_again(store, buckets, close, lift, family):
    """A pair that the map binds to a withdrawn v2 version is read through it, so it stays shut."""
    close(family.root, matches=3)
    bound, pair = (f"{each}@{_OLD}" for each in (family.dataset, family.posted))
    lift(family.dataset, "--reissue", bound, "--reissue", pair, "--apply")

    assert _closed(store, bound, pair, family.root) == {family.root}
    assert _write(store, family.posted, _OLD, _ROWS) == "served"
    assert _write(store, family.posted, _OLD_CUT, _CUT_ROWS, base=_OLD) == "served"
    assert _write(store, family.dataset, "cv_" + "3" * 32, "3" * 64, base=_OLD) == "refused"


def test_a_grouping_stays_closed_with_its_api_version_when_v2_issued_the_rows_again(
    store, jobs, buckets, lift, family
):
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--reissue", family.root, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.dataset, family.root), Published)

    assert _write(store, family.dataset, _OLD_CUT, _CUT_ROWS, base=_OLD) == "refused"

    pairs = {f"{family.dataset}@{each}" for each in (_OLD, _OLD_CUT)}
    assert _closed(store, *pairs) == pairs


def test_a_sound_api_cut_returns_with_the_corrected_version_it_is_made_from(
    store, buckets, lift, family
):
    """Its record named the withdrawn version as its base, for which every read refuses it."""
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--apply")
    corrected = mint_content_version(frame_sha256=_SOUND)
    assert _write(store, family.dataset, corrected, _SOUND) == "served"

    assert _write(store, family.dataset, _OLD_CUT, _CUT_ROWS, base=corrected) == "served"
    assert _write(store, family.dataset, _OLD, _ROWS) == "refused"


def test_a_grouping_of_a_version_with_no_digest_stays_closed(store, buckets, lift, family):
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--apply")
    unknown = "cv_" + "8" * 32
    LiveVersionRecordWriter(store=store).record_version(_v1_record(family.dataset, unknown))
    assert _write(store, family.dataset, _OLD_CUT, _CUT_ROWS, base=unknown) == "refused"


def test_the_files_of_a_build_of_a_freed_version_are_left_alone(
    store, buckets, lift, recover, family
):
    """Before the build is published the version is still withdrawn, and a repeated takedown and
    `recover` go over its names."""
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--reissue", family.root, "--apply")
    name = f"{family.root}/job_new.1/data.csv"
    build = takedown_causes.Build(read_at=_soon(), knows_source=False)
    with store.transaction() as tx:
        grant = write_grants.register(tx, family.root, "working", [name], build=build)
    assert isinstance(grant, WriteGrant)
    with buckets[Tier.working].create(name, grant=grant, content_type="") as sink:
        sink.write(b"x")

    def tombstone() -> None:
        reconcile_withdrawn(
            store, buckets, tombstone=True, verified_by="test", versions=[family.root]
        )

    tombstone()
    assert buckets[Tier.working].live_names(f"{family.root}/") == [name]
    assert recover(buckets)[1] == []
    _take_down(store, buckets, family.root, again=True)
    assert buckets[Tier.working].live_names(f"{family.root}/") == []


def test_work_that_a_new_issue_overtakes_leaves_the_public_version_alone(
    store, jobs, buckets, lift, family, monkeypatch
):
    """A repeated takedown lists the files as a build issues the version again, and another build
    was refused just before."""
    root = family.root
    _take_down(store, buckets, root)
    _sql("DELETE FROM datasets.withdrawal_purge WHERE version_id = %s", root)
    lift(family.dataset, "--reissue", root, "--apply")
    late = _built(family.dataset, version_id=root, read_at=_soon())
    assert fenced_withdrawal(store, root) is not None
    assert fenced_withdrawal(store, root, build=late.build) is None
    with store.transaction() as tx:
        [withdrawal] = v2_versions.withdrawals_of(tx, [root])
    listed = buckets[Tier.working].names

    def issued_while_listing(prefix: str = "") -> list[str]:
        monkeypatch.setattr(buckets[Tier.working], "names", listed)
        assert isinstance(_build(store, jobs, buckets, family.dataset, root), Published)
        return listed(prefix)

    monkeypatch.setattr(buckets[Tier.working], "names", issued_while_listing)
    reconcile_withdrawn(store, buckets, tombstone=True, verified_by="test", versions=[root])

    with store.transaction() as tx:
        version = v2_versions.get_version(tx, root)
        now = v2_versions.database_now(tx)
        assert not withdrawals.insert_purge(
            tx,
            version_id=root,
            withdrawn_at=withdrawal.withdrawn_at,
            listed_at=now,
            verified_by="test",
        )
    assert version is not None
    assert buckets[Tier.working].read(version.files["csv"].object_name) == b"x"
    job = _claimed(jobs, family.dataset)
    refused = refuse_withdrawn(
        store,
        job=job,
        dataset_id=family.dataset,
        version_id=root,
        observation=v2_versions.Observation(
            activation=None, read_at=late.read_at, release_read_at=late.read_at
        ),
        sources=late.sources,
    )
    assert isinstance(refused, Refused)
    assert refused.problem["code"] == "version_withdrawn"


def test_recover_asks_for_no_takedown_of_a_version_issued_again(store, jobs, buckets, lift, family):
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--reissue", family.root, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.dataset, family.root), Published)
    assert _closed(store, f"{family.dataset}@{_OLD}")
    assert unwithdrawn_revocations(store) == []
    # A later revocation of the pair is no part of the takedown that ended.
    _sql("UPDATE datasets.version_revocation SET revoked_at = now()")
    assert [each.version_id for each in unwithdrawn_revocations(store)] == [family.root]


_SLOTS_REFUSAL = takedown_command._slots_refusal


def test_a_second_takedown_passes_the_check_of_live_slots(
    store, jobs, buckets, command, lift, family, monkeypatch
):
    """With no component pass scheduled the check plans the takedown by itself."""
    monkeypatch.setattr(takedown_command.component_live, "scheduling_enabled", lambda: False)
    monkeypatch.setattr(takedown_command, "_slots_refusal", _SLOTS_REFUSAL)
    command(buckets, family.root)
    lift(family.dataset, "--reissue", family.root, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.dataset, family.root), Published)

    status, _ = command(buckets, family.root)
    assert (status, _closed(store, family.root)) == (1, set())
    command(buckets, family.root, again=True)
    assert _closed(store, family.root) == {family.root}


def _taken(lines: list[dict[str, object]], *, dry_run: bool) -> dict[str, object]:
    event = "datasets_takedown_planned" if dry_run else "datasets_version_taken_down"
    return next(line for line in lines if line["event"] == event)


def _parsed(printed: str) -> dict[str, object]:
    """The arguments of `takedown_command` that the program's parser reads from `printed`."""
    given: dict[str, object] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "takedown_command", lambda **options: given.update(options) or 0)
        assert cli.main(shlex.split(printed)[1:]) == 0
    del given["reason"], given["by"]
    return given


@pytest.mark.parametrize("path", ["v2", "api"])
@pytest.mark.parametrize("corrected", [False, True], ids=["source-wrong", "source-corrected"])
def test_the_command_a_dry_run_prints_closes_what_it_planned(store, close, family, path, corrected):
    """The line of the run names each version that a build can issue again, which is what the source
    was corrected for."""
    if path == "api":
        _leave_only_api_versions()
    named = family.named(path)
    status, lines = close(named, dry_run=True, source_corrected=corrected)
    planned = _taken(lines, dry_run=True)
    assert (status, planned["matches"]) == (4, 3 if path == "v2" else 1)

    options = _parsed(planned["command"])
    assert (options["dry_run"], options["matches"]) == (
        False,
        planned["approvals"]["matches"],
    )
    status, lines = close(**options)

    done = _taken(lines, dry_run=False)
    assert (status, done["state"]) == (0, "purged")
    closed = {*done["withdrawn"], *done["revoked_pairs"]}
    assert closed == {
        *planned["versions"],
        *planned["would_revoke"],
        *planned["versions_with_matches"],
    }
    assert _closed(store, *closed) == closed
    freed = {family.cut, *([_DERIVED, _OTHER] if path == "v2" else [])}
    assert done["not_closed"] == (dict.fromkeys(freed, "freed") if corrected else {})
    assert _blocked(store, family.dataset) is not corrected


def test_the_command_an_unfinished_run_prints_finishes_it(store, close, family):
    status, lines = close(family.root)
    assert (status, lines[-1]["event"]) == (4, "datasets_takedown_unfinished")
    status, lines = close(**_parsed(lines[-1]["command"]))
    assert (status, _taken(lines, dry_run=False)["state"]) == (0, "purged")
    assert _closed(store, *family.same_rows) == family.same_rows


def test_a_repeat_names_what_a_build_issued_again(store, jobs, buckets, close, lift, family):
    """The rows are in force no more after the lift, so a repeat closes nothing by itself."""
    close(family.root, matches=3)
    lift(family.dataset, "--reissue", _DERIVED, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.derived, _DERIVED), Published)

    _, lines = close(family.root)

    said = _taken(lines, dry_run=False)
    assert said["not_closed"] == {_DERIVED: "public", _OTHER: "freed", family.cut: "freed"}
    assert (said["withdrawn"], said["revoked_pairs"], said["rows_in_force"]) == ([], [], False)


def test_a_build_reads_when_it_began_from_the_database_clock(store, jobs):
    """A lift is stamped by the database, so a host whose clock is fast must not say when a build
    began."""
    job = _claimed(jobs, register_definition(build_deps(store)))
    assert began_reading_at(store, job) == job.claimed_at
    began = began_reading_at(store, replace(job, claimed_at=None))
    [(late,)] = _sql("SELECT clock_timestamp()")
    assert job.claimed_at < began < late
