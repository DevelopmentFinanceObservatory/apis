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

from dfo_apis.datasets.identities import dataset_ids
from dfo_apis.datasets.identities.import_v1 import V2Ids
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
    take_down_api,
    unwithdrawn_revocations,
)
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionWrite
from dfo_apis.maintenance import cli, upkeep
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import (
    takedown_causes,
    takedown_closure,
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
    _count_rows,
    _v1_record,
    lift,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_takedown_lift_live import (
    _CUT_ROWS,
    _OLD,
    _OLD_CUT,
    _ROWS,
    _blocked,
    _closed,
    _end,
    _leave_only_api_versions,
    _standing,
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
    """`/api` has the uncut rows under the dataset that leaves party totals out, so the takedown
    withdraws them under that id, and under none of the twin that keeps the totals. A build of the
    cut knows the uncut rows alone. The total is wrong, and the cut of the corrected rows is the
    same version. When the figures were right, a lift names the uncut rows alone."""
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
    old, old_cut = (mint_content_version(frame_sha256=each) for each in digests)
    writer = LiveVersionRecordWriter(store=store)
    writer.record_version(replace(_v1_record(dataset, old), frame_sha256=uncut))
    writer.record_version(replace(_v1_record(dataset, old_cut, base=old), frame_sha256=cut))
    _count_rows()
    version = base_version_id(dataset_id=dataset, rows_sha256=cut)
    take_down_api(store, buckets, (dataset, old), reason="r", withdrawn_by="ops")
    lift(dataset, "--apply")
    assert _closed(store, version, base_version_id(dataset_id=twin, rows_sha256=uncut)) == {version}
    with store.transaction() as tx:
        assert version in takedown_causes.freed_at(tx, [version])

    refused = _cut_with(store, jobs, buckets, dataset, monkeypatch)

    assert (refused.status, refused.result_version) == ("failed", None)
    assert refused.problem["code"] == "version_withdrawn"
    assert _closed(store, version) == {version}
    assert _sql("SELECT 1 FROM datasets.v2_version") == []

    if correct == "source":
        total = 800
        # A refused dataset with no version is built again after `staleness.SCOPE_RETRY`.
        _sql("UPDATE datasets.operation SET updated_at = updated_at - interval '16 minutes'")
    else:
        # The takedown was a mistake. No build issues the uncut rows under an id of this dataset.
        total = 900
        whole = base_version_id(dataset_id=dataset, rows_sha256=uncut)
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
def test_the_withdrawn_rows_stay_closed_under_every_id_after_a_lift(
    store, jobs, buckets, command, lift, family, path
):
    """The source is unchanged. A build that found the rows of the cut alone cannot tell where they
    are from, so it is refused too."""
    if path == "api":
        _leave_only_api_versions()
    command(buckets, family.root if path == "v2" else f"{family.dataset}@{_OLD}")
    lift(family.dataset, "--apply")
    stored = _sql("SELECT count(*) FROM datasets.v2_version")

    for dataset in (family.dataset, family.posted):
        uncut, cut = (
            base_version_id(dataset_id=dataset, rows_sha256=each) for each in (_ROWS, _CUT_ROWS)
        )
        assert _build(store, jobs, buckets, dataset, uncut) is None
        assert _build(store, jobs, buckets, dataset, cut) is None
        with_source = {"uncut_versions": (uncut,), "cut": True}
        assert isinstance(_build(store, jobs, buckets, dataset, cut, **with_source), Refused)
        assert _write(store, dataset, _OLD, _ROWS) == "refused"
        assert _write(store, dataset, _OLD_CUT, _CUT_ROWS) == "refused"
        assert _write(store, dataset, _OLD_CUT, _CUT_ROWS, base=_OLD) == "refused"
    if path == "v2":
        inputs = {"inputs": {"x": family.root}}
        assert _build(store, jobs, buckets, family.derived, _DERIVED, **inputs) is None
    assert _sql("SELECT count(*) FROM datasets.v2_version") == stored
    assert _sql("SELECT 1 FROM datasets.withdrawal_ended") == []


def test_a_build_that_cannot_name_its_source_needs_the_lift_to_name_the_version(
    store, jobs, buckets, lift, family
):
    _take_down(store, buckets, family.root)
    cut = base_version_id(dataset_id=family.dataset, rows_sha256=_CUT_ROWS)
    lift(family.dataset, "--apply")
    assert _build(store, jobs, buckets, family.dataset, cut) is None
    lift(family.dataset, "--reissue", cut, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.dataset, cut), Published)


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


def test_a_named_api_version_is_issued_again_with_its_groupings(store, buckets, lift, family):
    """Its rows stay withdrawn in v2, whose ids the lift did not name."""
    _take_down(store, buckets, family.root)
    pair = f"{family.dataset}@{_OLD}"
    lift(family.dataset, "--reissue", pair, "--apply")
    assert _write(store, family.dataset, _OLD_CUT, _CUT_ROWS, base=_OLD) == "refused"

    assert _write(store, family.dataset, _OLD, _ROWS) == "served"

    assert _closed(store, pair, family.root) == {family.root}
    assert _write(store, family.dataset, _OLD, _ROWS) == "served"
    assert _write(store, family.dataset, _OLD_CUT, _CUT_ROWS, base=_OLD) == "served"
    assert _write(store, family.dataset, "cv_" + "5" * 32, "5" * 64, base=_OLD) == "served"
    assert _write(store, family.posted, _OLD, _ROWS) == "refused"


def test_a_grouping_stays_closed_with_its_api_version_when_v2_issued_the_rows_again(
    store, jobs, buckets, lift, family
):
    _take_down(store, buckets, family.root)
    ids = [
        base_version_id(dataset_id=each, rows_sha256=_ROWS)
        for each in (family.dataset, family.posted)
    ]
    lift(family.dataset, *(word for each in ids for word in ("--reissue", each)), "--apply")
    for dataset, version in zip((family.dataset, family.posted), ids, strict=True):
        assert isinstance(_build(store, jobs, buckets, dataset, version), Published)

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


def test_a_cut_refused_under_more_ids_than_its_base_is_closed_for_its_rows(
    store, buckets, lift, family, monkeypatch
):
    """No record says what the uncut rows are, so they are withdrawn under the dataset's own ids
    alone, and a build under another id could not tell that they are."""
    possible = "spec_" + "9" * 32
    monkeypatch.setattr(
        dataset_ids,
        "_computed",
        lambda *_: V2Ids(imported=frozenset(), possible=frozenset({possible})),
    )
    _leave_only_api_versions()
    _sql("UPDATE datasets.version_record SET coverage = NULL WHERE base_content_version IS NULL")
    take_down_api(store, buckets, (family.dataset, _OLD), reason="r", withdrawn_by="ops")
    cut = base_version_id(dataset_id=possible, rows_sha256=_CUT_ROWS)
    assert _closed(store, cut, base_version_id(dataset_id=possible, rows_sha256=_ROWS)) == {cut}

    lift(family.dataset, "--apply")

    assert _standing(store, cut) == {cut: {(f"{family.dataset}@{_OLD}", "rows")}}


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
    _sql(
        "INSERT INTO datasets.pinned_version_map "
        "(old_dataset, old_version, dataset_id, new_version, support) "
        "VALUES (%s, %s, %s, %s, 'single')",
        family.dataset,
        _OLD,
        family.dataset,
        family.root,
    )
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--reissue", family.root, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.dataset, family.root), Published)
    assert _closed(store, f"{family.dataset}@{_OLD}")
    assert unwithdrawn_revocations(store) == []
    # A later revocation of the pair is no part of the takedown that ended.
    _sql("UPDATE datasets.version_revocation SET revoked_at = now()")
    assert [each.version_id for each in unwithdrawn_revocations(store)] == [family.root]


_REFUSES_LIVE_SLOTS = upkeep._refuses_live_slots


def test_a_second_takedown_passes_the_check_of_live_slots(
    store, jobs, buckets, command, lift, family, monkeypatch
):
    """With no component pass scheduled the check plans the takedown by itself."""
    monkeypatch.setattr(upkeep.component_live, "scheduling_enabled", lambda: False)
    monkeypatch.setattr(upkeep, "_refuses_live_slots", _REFUSES_LIVE_SLOTS)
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


def _named_by(family, path: str) -> tuple[str, str, set[str]]:
    """The version that a takedown names, another id of its rows, and what is made from it."""
    if path == "v2":
        return family.root, f"{family.dataset}@{_OLD}", {_DERIVED, *family.cuts}
    _leave_only_api_versions()
    return f"{family.posted}@{_OLD}", f"{family.dataset}@{_OLD}", family.cuts


def _parsed(printed: str) -> dict[str, object]:
    """The arguments of `takedown_command` that the program's own parser reads from `printed`."""
    given: dict[str, object] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "takedown_command", lambda **options: given.update(options) or 0)
        assert cli.main(shlex.split(printed)[1:]) == 0
    del given["reason"], given["by"]
    return given


def _issue_from_the_corrected_source(store, dataset: str) -> None:
    """`/api` answers the cut again, from a version with other uncut rows."""
    corrected = mint_content_version(frame_sha256=_SOUND)
    assert _write(store, dataset, corrected, _SOUND) == "served"
    assert _write(store, dataset, _OLD_CUT, _CUT_ROWS, base=corrected) == "served"


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "run"])
@pytest.mark.parametrize("path", ["v2", "api"])
@pytest.mark.parametrize(
    ("before", "corrected"),
    [
        ("closed", ""),
        ("lifted", ""),
        ("named", ""),
        ("issued", ""),
        ("accepted", ""),
        ("cut rebuilt", ""),
        ("nothing", "now"),
        ("closed", "first now"),
        ("cut issued", "first now"),
        ("named", "first now"),
        ("closed", "first"),
        ("lifted", "now"),
    ],
)
def test_a_takedown_is_done_only_when_each_id_is_closed_or_accepted(
    store, buckets, command, lift, family, monkeypatch, before, corrected, path, dry_run
):
    """`before` is what happened since the first takedown: a lift that freed the cuts, one that
    `named` an id of the rows too, a build that `issued` that id or a cut again, one that made the cut
    from a corrected version, or all of it accepted by name. `corrected` says which run had
    `--source-corrected`, the `first` one or the one `now`. A command that a run prints ends as that
    run did, and accepts no id by a name that the operator did not give."""
    named, back, made_from = _named_by(family, path)
    cut = f"{family.dataset}@{_OLD_CUT}"
    if before != "nothing":
        assert command(buckets, named, source_corrected="first" in corrected)[0] == 0
    left: dict[str, str] = {}
    if corrected or before != "closed":
        left = dict.fromkeys(made_from, "freed")
    if before in ("named", "issued", "accepted"):
        lift(family.dataset, "--reissue", back, "--apply")
        left[back] = "freed"
    elif before in ("lifted", "cut rebuilt"):
        lift(family.dataset, "--apply")
    if before in ("issued", "accepted"):
        assert _write(store, family.dataset, _OLD, _ROWS) == "served"
        left[back] = "public"
    if before == "cut issued":
        assert _end(store, cut) == {cut}
        left[cut] = "public"
    if before == "cut rebuilt":
        _issue_from_the_corrected_source(store, family.dataset)
        left[cut] = "public"
        # The comparison meets it as any other public version, whose file holds no frame here.
        met = {cut: takedown_closure.Standing("not_compared:rows", family.dataset)}
        monkeypatch.setattr(upkeep, "_sharing_rows", lambda _: (met, set()))
    # The id of a dataset accepts none of them.
    options = {"accept_standing": [*left] if before == "accepted" else [family.dataset]}

    status, lines = command(
        buckets, named, dry_run=dry_run, source_corrected="now" in corrected, **options
    )

    accepted = {*left} if before == "accepted" else set()
    if "now" in corrected and before != "lifted":
        # Only what the takedown freed itself, and nobody has published.
        accepted = {each for each in made_from if left[each] == "freed"}
    owed = {each: state for each, state in left.items() if each not in accepted}
    assert status == (4 if owed else 0)
    said = _taken(lines, dry_run=dry_run)
    assert said["not_closed"] == left
    option = "--accept-standing" if before == "accepted" else "--source-corrected"
    assert said["not_closed_accepted"].keys() == accepted
    assert all(why.startswith(option) for why in said["not_closed_accepted"].values())
    named_on = [line for line in lines if line["event"] == "datasets_takedown_not_closed"]
    assert [line["versions"] for line in named_on] == ([left] if left else [])
    if owed:
        again, *own = named_on[0]["commands"]
        assert "--again" in again and "--source-corrected" not in again
        # The takedown does not reach a cut whose record names another version now.
        apart = {_parsed(each)["version"] for each in own}
        assert (cut in apart) == (before == "cut rebuilt") and apart <= family.cuts
    if not dry_run:
        done = "purged" if path == "v2" else "revoked"
        open_now = "public" if "public" in owed.values() else "freed"
        assert said["state"] == (open_now if owed else "accepted" if left else done)
        if owed:
            assert all(each in lines[-1]["not_done"][0] for each in owed)
    if before != "nothing":
        # The repeat changed nothing.
        assert said["would_revoke" if dry_run else "revoked_pairs"] == []
        public = {each for each, state in left.items() if state == "public"}
        assert _closed(store, back, cut) == {back, cut} - public
        assert _blocked(store, family.dataset) == (before == "closed" and not corrected)
    printed = [each for line in named_on for each in line["commands"]]
    if dry_run or owed:
        printed.append(said["command"] if dry_run else lines[-1]["command"])
    assert printed or not (dry_run or owed)
    typed = {*options["accept_standing"]}
    for each in printed:
        assert not {*_parsed(each)["accept_standing"]} & left.keys() - typed
    if printed:
        options = _parsed(printed[-1])
        assert options["dry_run"] is False
        repeated, lines = command(buckets, **options)
        assert repeated == status
        after = _taken(lines, dry_run=False)
        assert after["not_closed"] == left
        assert after["not_closed_accepted"].keys() == accepted


def test_a_sound_cut_that_came_back_in_v2_is_accepted_by_the_name_that_is_printed(
    store, jobs, buckets, command, lift, family
):
    """The `/api` record of the cut is closed still, and ties the rows of the new one to those
    withdrawn."""
    command(buckets, family.root)
    lift(family.dataset, "--apply")
    sound = base_version_id(dataset_id=family.dataset, rows_sha256=_SOUND)
    assert isinstance(_build(store, jobs, buckets, family.dataset, sound), Published)
    cut = base_version_id(dataset_id=family.dataset, rows_sha256=_CUT_ROWS)
    source = {"uncut_versions": (sound,), "cut": True}
    assert isinstance(_build(store, jobs, buckets, family.dataset, cut, **source), Published)

    status, lines = command(buckets, family.root, accept_standing=[family.dataset])
    said = _taken(lines, dry_run=False)
    assert (status, said["standing_versions"][cut]) == (4, "cut")
    assert cut not in said["standing_accepted"]
    options = _parsed(lines[-1]["command"])
    options["accept_standing"] += said["not_closed"]

    status, lines = command(buckets, **options)

    said = _taken(lines, dry_run=False)
    assert (status, said["state"]) == (0, "accepted")
    assert cut in said["standing_accepted"]


@pytest.mark.parametrize("path", ["v2", "api"])
@pytest.mark.parametrize("corrected", [False, True], ids=["source-wrong", "source-corrected"])
def test_the_dry_run_gives_each_id_the_state_that_the_run_leaves_it_in(
    store, buckets, command, lift, family, path, corrected
):
    """On a first takedown, and on one with `--again`."""
    named, back, made_from = _named_by(family, path)
    freed = dict.fromkeys(made_from, "freed") if corrected else {}

    def both(**options) -> None:
        options["source_corrected"] = corrected
        planned = command(buckets, named, dry_run=True, **options)
        done = command(buckets, named, **options)
        assert planned[0] == done[0] == 0
        for (_, lines), dry_run in ((planned, True), (done, False)):
            said = _taken(lines, dry_run=dry_run)
            assert said["not_closed"] == freed
            assert said["not_closed_accepted"].keys() == freed.keys()

    both()
    lift(family.dataset, "--reissue", back, "--apply")
    if corrected:
        assert _write(store, family.dataset, _OLD, _ROWS) == "served"
        both(again=True)
        assert command(buckets, named, again=True)[0] == 0
    else:
        # The source was corrected after the lift, so the option does not cover what that freed.
        options = {"again": True, "source_corrected": True}
        planned = command(buckets, named, dry_run=True, **options)
        done = command(buckets, named, **options)
        assert planned[0] == done[0] == 4
        assert _taken(planned[1], dry_run=True)["not_closed_accepted"] == {}
        assert _taken(done[1], dry_run=False)["not_closed_accepted"] == {}
        assert command(buckets, named, again=True)[0] == 0
    assert _closed(store, back, *made_from) == {back, *made_from}


def test_an_id_that_left_the_takedown_is_named_with_a_command_of_its_own(
    store, buckets, command, family
):
    """Its record is gone, so a repeat with `--again` would not reach it."""
    command(buckets, family.root)
    gone = f"spec_{'9' * 32}@{_OLD}"
    _sql(
        "INSERT INTO datasets.takedown_cause (closed, root, why, set_by) "
        "VALUES (%s, %s, 'rows', 'ops')",
        gone,
        family.root,
    )

    status, lines = command(buckets, family.root)

    assert (status, _taken(lines, dry_run=False)["not_closed"]) == (4, {gone: "public"})
    (line,) = [each for each in lines if each["event"] == "datasets_takedown_not_closed"]
    assert [each.split()[3] for each in line["commands"]] == [gone]


def test_a_repeat_still_lists_a_version_of_another_dataset_issued_again_before_it(
    store, jobs, buckets, command, lift, family
):
    """Its rows are those withdrawn, whatever closed it once."""
    root = family.root
    command(buckets, root)
    lift(family.dataset, "--reissue", root, "--apply")
    assert isinstance(_build(store, jobs, buckets, family.dataset, root), Published)
    other = register_definition(build_deps(store), window={"kind": "range", "start_year": 1999})
    copy = base_version_id(dataset_id=other, rows_sha256=_ROWS)
    assert isinstance(_build(store, jobs, buckets, other, copy), Published)

    for _ in range(2):
        status, lines = command(buckets, copy)
        said = _taken(lines, dry_run=False)
        assert (status, said["standing_versions"][root]) == (4, "same_rows")
        assert said["state"] == "unfinished"
        # The version was issued again, so its takedown is refused without the option.
        (step,) = [each for each in lines[-1]["next"] if f"takedown {root} " in each]
        assert "--again" in step


def test_a_build_reads_when_it_began_from_the_database_clock(store, jobs):
    """A lift is stamped by the database, so a host whose clock is fast must not say when a build
    began."""
    job = _claimed(jobs, register_definition(build_deps(store)))
    assert began_reading_at(store, job) == job.claimed_at
    began = began_reading_at(store, replace(job, claimed_at=None))
    [(late,)] = _sql("SELECT clock_timestamp()")
    assert job.claimed_at < began < late
