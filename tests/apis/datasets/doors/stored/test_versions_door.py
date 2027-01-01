"""`GET /api/datasets/{id}/versions` is open to every caller and lists the versions the snapshot
door serves under the path id: under every served id bound to it and the posted id itself,
each once, newest first, with revoked versions left out, one page at a time.

One `FakeVersionRecordDatasetStore` backs the version writer and the version lister, so the
listing SQL runs against the rows the writer stored.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.doors.stored.versions import VERSIONS_PAGE_MAX
from dfo_apis.datasets.frames.frame_name import link_name
from dfo_apis.datasets.runtime import timings
from dfo_apis.datasets.runtime.delivery import delivering
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.datasets.wire.records.versions import (
    NO_PARTY_ROLE,
    ArtifactRecord,
    RenderingName,
    VersionRecord,
    VersionsPageKey,
)
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.dataset_records.version_facts import FrameLineage, ManifestFacts, VersionFacts
from dfo_apis.stores.specs.errors import IdentityQuarantined
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._snapshot_doubles import FakeSpecReader
from tests.apis.datasets._version_facts import facts_from_body, golden_cases
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

_FRAME1_RENDERING = {"format": "frame1"}
_STATISTICS_RENDERING = {"statistics": "series"}
_PLAIN_RENDERING = {"format": "parquet", "bundle": False, "layout": "frame"}
_GROUPBY = {"by": ["recipient"], "op": "sum"}
_LEVELLED_GROUPBY = {"by": ["recipient", "sector"], "op": "sum", "levels": {"sector": 0}}

_VERSIONS_PATH = "/api/datasets/spec_a/versions"


def _cv(n: int) -> str:
    return f"cv_{n:032d}"


class _ServingSpecReader(FakeSpecReader):
    """Binds each id in `served` to its served ids, and quarantines the ids in
    `quarantined`, as the registry's `read_served_spec_ids` does."""

    def __init__(
        self,
        *,
        spec_ids: Sequence[str],
        served: Mapping[str, tuple[str, ...]] | None = None,
        quarantined: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(spec_ids=spec_ids)
        self._served = dict(served or {})
        self._quarantined = quarantined

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        if spec_id in self._quarantined:
            raise IdentityQuarantined(subject_id=spec_id, id_kind="spec")
        known = super().read_served_spec_ids(spec_id)
        return None if known is None else self._served.get(spec_id, known)


class _Rig:
    def __init__(self) -> None:
        self.store = FakeVersionRecordDatasetStore()
        self.artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=self.store),
            client=FakeGCSClient(),
        )
        self.now = datetime(2026, 6, 1, tzinfo=UTC)
        self.version_writer = LiveVersionRecordWriter(store=self.store, now=lambda: self.now)

    def client(self, spec_reader: FakeSpecReader | None = None) -> TestClient:
        return make_client(
            registry=LiveSpecRegistry(store=FakeDatasetStore()),
            spec_reader=spec_reader or FakeSpecReader(spec_ids=["spec_a", "spec_b"]),
            snapshot_reader=LiveSnapshotReader(store=self.store, facts_stamp=EVERY_FACTS_ROW),
            artifact_store=self.artifact_store,
            version_writer=self.version_writer,
            version_lister=LiveVersionLister(store=self.store),
            recipe_store=LiveRecipeStore(store=self.store),
            description_store=LiveDescriptionStore(store=self.store),
        )

    def record_version(
        self,
        *,
        content_version: str,
        subject_id: str = "spec_a",
        base_content_version: str | None = None,
        renderings: tuple[dict[str, object], ...] = (),
        facts: VersionFacts | None = None,
        enrichment_digest: str | None = None,
    ) -> tuple[str, ...]:
        """Record a version with one stored file linked under it per entry of `renderings`,
        each salted with `enrichment_digest`, an hour after the version recorded before it,
        and return the files' digests. `facts` default to a published frame's."""
        self.now += timedelta(hours=1)
        artifacts = tuple(
            ArtifactRecord(
                artifact_digest=self.artifact_store.put(
                    f"{subject_id}:{content_version}:{index}".encode(), tier=Tier.working
                ).digest,
                rendering=rendering,
                media_type="application/vnd.apache.parquet",
                enrichment_digest=enrichment_digest,
            )
            for index, rendering in enumerate(renderings)
        )
        self.version_writer.record_version(
            VersionRecord(
                subject_id=subject_id,
                subject_kind="spec",
                content_version=content_version,
                schema_version=1,
                facts=facts if facts is not None else FrameLineage(input_content_versions=[]),
                artifacts=artifacts,
                base_content_version=base_content_version,
                frame_summed=None if base_content_version is None else True,
            )
        )
        return tuple(artifact.artifact_digest for artifact in artifacts)

    def revoke(self, *, content_version: str, subject_id: str = "spec_a") -> None:
        with self.store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.version_revocation "
                "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, %s)",
                (subject_id, content_version, "takedown", self.now),
            )


@pytest.fixture
def rig() -> _Rig:
    return _Rig()


def _listed(response) -> list[str]:
    assert response.status_code == 200, response.text
    return [version["content_version"] for version in response.json()["versions"]]


def test_versions_list_is_newest_first_with_each_version_s_rendering_for_any_caller(
    rig: _Rig,
) -> None:
    rig.record_version(
        content_version=_cv(1),
        base_content_version=_cv(0),
        renderings=(_FRAME1_RENDERING, {**_PLAIN_RENDERING, "groupby": _LEVELLED_GROUPBY}),
    )
    # A raw version lists as plain whatever is linked under it.
    rig.record_version(
        content_version=_cv(3),
        renderings=(_FRAME1_RENDERING, _PLAIN_RENDERING, {**_PLAIN_RENDERING, "groupby": _GROUPBY}),
    )
    rig.record_version(
        content_version=_cv(2),
        base_content_version=_cv(3),
        renderings=(
            _STATISTICS_RENDERING,
            _FRAME1_RENDERING,
            {**_PLAIN_RENDERING, "groupby": _GROUPBY},
        ),
    )
    # A collapse holding only its frame1 and statistics files records no groupby.
    rig.record_version(
        content_version=_cv(4),
        base_content_version=_cv(3),
        renderings=(_FRAME1_RENDERING, _STATISTICS_RENDERING),
    )
    # A party-totals cut records the option on its file, alone or beside the groupby.
    rig.record_version(
        content_version=_cv(5),
        base_content_version=_cv(3),
        renderings=(_FRAME1_RENDERING, {**_PLAIN_RENDERING, "without_party_totals": True}),
    )
    rig.record_version(
        content_version=_cv(6),
        base_content_version=_cv(3),
        renderings=(
            _FRAME1_RENDERING,
            {**_PLAIN_RENDERING, "groupby": _GROUPBY, "without_party_totals": True},
        ),
    )
    rig.record_version(
        subject_id="spec_b",
        content_version=_cv(9),
        base_content_version=_cv(8),
        renderings=({**_PLAIN_RENDERING, "groupby": {"by": ["donor"], "op": "sum"}},),
    )

    # The request sends no principal header, since the route is open.
    response = rig.client().get(_VERSIONS_PATH)

    assert response.status_code == 200, response.text
    # No version here stored an output profile or a `NO_PARTY_ROLE` link, so each lists the
    # digest.
    digest = get_index().enrichment_digest
    assert response.json() == {
        "schema_version": 1,
        "spec_id": "spec_a",
        "enrichment_stamp": digest,
        "versions": [
            {
                "content_version": _cv(6),
                "base_content_version": _cv(3),
                "rendering": "groupby",
                "groupby": _GROUPBY,
                "without_party_totals": True,
                "enrichment_stamp": digest,
            },
            {
                "content_version": _cv(5),
                "base_content_version": _cv(3),
                "rendering": "without_party_totals",
                "groupby": None,
                "without_party_totals": True,
                "enrichment_stamp": digest,
            },
            {
                "content_version": _cv(4),
                "base_content_version": _cv(3),
                "rendering": "not_recorded",
                "groupby": None,
                "enrichment_stamp": digest,
            },
            {
                "content_version": _cv(2),
                "base_content_version": _cv(3),
                "rendering": "groupby",
                "groupby": _GROUPBY,
                "enrichment_stamp": digest,
            },
            {
                "content_version": _cv(3),
                "base_content_version": None,
                "rendering": "plain",
                "groupby": None,
                "enrichment_stamp": digest,
            },
            {
                "content_version": _cv(1),
                "base_content_version": _cv(0),
                "rendering": "groupby",
                "groupby": _LEVELLED_GROUPBY,
                "enrichment_stamp": digest,
            },
        ],
        "next_cursor": None,
        "complete": True,
    }


def test_versions_list_is_empty_for_a_registered_dataset_with_no_stored_version(
    rig: _Rig,
) -> None:
    response = rig.client().get(_VERSIONS_PATH)

    assert response.status_code == 200, response.text
    assert response.json()["versions"] == []
    assert response.json()["complete"] is True
    assert response.json()["enrichment_stamp"] == get_index().enrichment_digest


_LONG_RENDERING = {"format": "parquet", "bundle": False}


def _dataset_facts(*roles: str) -> VersionFacts:
    """A dataset version's facts whose output profile lists `roles` as its role columns."""
    facts = facts_from_body(golden_cases()["definition"]["body"])
    assert isinstance(facts, ManifestFacts)
    profile = {
        "schema_version": 1,
        "rows": 1,
        "columns": [
            {"name": role, "kind": "role", "droppable": False, "distinct": 1} for role in roles
        ],
        "pivots": [],
        "enrichments": [],
    }
    return replace(facts, output_profile=profile)


@pytest.mark.parametrize(
    "spec_reader",
    [
        pytest.param(None, id="one-subject"),
        pytest.param(
            _ServingSpecReader(spec_ids=["spec_a"], served={"spec_a": ("spec_served", "spec_a")}),
            id="served-ids",
        ),
    ],
)
def test_each_listed_version_states_the_stamp_a_kind_file_of_it_carries_now(
    rig: _Rig, spec_reader: FakeSpecReader | None
) -> None:
    """A version whose stored output profile holds no party role, or whose kind file is linked
    under `NO_PARTY_ROLE`, lists no stamp; every other version lists the serving digest. The
    keyset query of one subject and the grouped query of several read the same facts."""
    digest = get_index().enrichment_digest
    rig.record_version(content_version=_cv(1), facts=_dataset_facts("observationAbout"))
    rig.record_version(content_version=_cv(2), facts=_dataset_facts("donor", "recipient"))
    # A version with no output profile is read from the salt of its kind files' links.
    rig.record_version(
        content_version=_cv(3), renderings=(_LONG_RENDERING,), enrichment_digest=NO_PARTY_ROLE
    )
    rig.record_version(content_version=_cv(4), renderings=(_LONG_RENDERING,))

    response = rig.client(spec_reader).get(_VERSIONS_PATH)

    assert response.status_code == 200, response.text
    stamps = {
        version["content_version"]: version.get("enrichment_stamp")
        for version in response.json()["versions"]
    }
    assert stamps == {_cv(4): digest, _cv(3): None, _cv(2): digest, _cv(1): None}
    assert response.json()["enrichment_stamp"] == digest


@pytest.mark.parametrize(
    ("spec_reader", "status", "code"),
    [
        pytest.param(FakeSpecReader(), 404, "spec_not_found", id="unregistered"),
        pytest.param(
            _ServingSpecReader(spec_ids=["spec_a"], quarantined=frozenset({"spec_a"})),
            500,
            "identity_quarantined",
            id="quarantined",
        ),
    ],
)
def test_versions_list_refuses_an_id_the_snapshot_door_refuses(
    rig: _Rig, spec_reader: FakeSpecReader, status: int, code: str
) -> None:
    rig.record_version(content_version=_cv(1))

    response = rig.client(spec_reader).get(_VERSIONS_PATH)

    assert response.status_code == status, response.text
    assert response.json()["code"] == code


def test_versions_list_refuses_an_id_outside_the_dataset_grammar(rig: _Rig) -> None:
    response = rig.client().get("/api/datasets/ops_abc123/versions")

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "not_found"


@pytest.mark.parametrize(
    ("revoked", "subject_id"),
    [
        pytest.param(_cv(2), "spec_a", id="the-version"),
        pytest.param(_cv(1), "spec_a", id="its-base-version"),
        pytest.param(_cv(2), "spec_served", id="under-a-served-id"),
    ],
)
def test_versions_list_leaves_out_a_revoked_version(
    rig: _Rig, revoked: str, subject_id: str
) -> None:
    """A version revoked, or whose base version is revoked, under the path id or a served id
    bound to it lists nowhere, as the snapshot door refuses it."""
    rig.record_version(content_version=_cv(1))
    rig.record_version(content_version=_cv(2), base_content_version=_cv(1))
    rig.record_version(content_version=_cv(3))
    if subject_id != "spec_a":
        # A revocation names a version recorded under its subject.
        rig.record_version(content_version=revoked, subject_id=subject_id)
    rig.revoke(content_version=revoked, subject_id=subject_id)
    reader = _ServingSpecReader(spec_ids=["spec_a"], served={"spec_a": ("spec_served", "spec_a")})

    listed = _listed(rig.client(reader).get(_VERSIONS_PATH))

    assert _cv(2) not in listed
    assert _cv(3) in listed
    assert (_cv(1) in listed) is (revoked != _cv(1))


_SERVED_FIRST = _ServingSpecReader(
    spec_ids=["spec_a", "spec_served"], served={"spec_a": ("spec_served", "spec_a")}
)


@pytest.mark.parametrize(
    ("bases", "revoked", "served"),
    [
        pytest.param({"spec_a": _cv(1)}, None, True, id="first-record-missing"),
        pytest.param({"spec_a": _cv(1)}, _cv(1), False, id="only-record-s-base-revoked"),
        pytest.param(
            {"spec_served": _cv(1), "spec_a": _cv(8)},
            _cv(1),
            False,
            id="first-record-s-base-revoked",
        ),
        pytest.param(
            {"spec_served": _cv(1), "spec_a": _cv(8)},
            _cv(8),
            True,
            id="later-record-s-base-revoked",
        ),
        pytest.param(
            {"spec_served": _cv(1), "spec_a": _cv(8)},
            _cv(2),
            False,
            id="version-revoked-under-the-posted-id",
        ),
    ],
)
def test_versions_list_holds_a_version_exactly_when_the_snapshot_door_serves_it(
    rig: _Rig, bases: Mapping[str, str], revoked: str | None, served: bool
) -> None:
    """`_cv(2)` is recorded as a dataset version under each subject of `bases`, on the base
    version it names, which is recorded under the posted id, and `revoked`, when set, is
    revoked under the posted id. The snapshot door reads the first subject in served order
    that records the version and checks revocation against that record, and the history
    lists the version exactly when that read serves it, as `served` states."""
    for base in sorted(set(bases.values())):
        rig.record_version(content_version=base)
    for subject_id in ("spec_served", "spec_a"):
        if subject_id in bases:
            rig.record_version(
                subject_id=subject_id,
                content_version=_cv(2),
                base_content_version=bases[subject_id],
                renderings=(_FRAME1_RENDERING,),
                facts=_dataset_facts("observationAbout"),
            )
    if revoked is not None:
        rig.revoke(content_version=revoked)
    client = rig.client(_SERVED_FIRST)

    snapshot = client.get(f"/api/datasets/spec_a/{_cv(2)}")

    assert snapshot.status_code == (200 if served else 410), snapshot.text
    assert (_cv(2) in _listed(client.get(_VERSIONS_PATH))) is served


def test_a_version_recorded_under_several_ids_lists_the_chosen_record_s_lineage_and_files(
    rig: _Rig,
) -> None:
    """A version recorded under a served id and the posted id lists the base version and the
    files of the record the snapshot door reads, the served id's, and none of the other's."""
    rig.record_version(
        subject_id="spec_a",
        content_version=_cv(2),
        base_content_version=_cv(9),
        renderings=({**_PLAIN_RENDERING, "groupby": _GROUPBY},),
        facts=_dataset_facts("observationAbout"),
    )
    rig.record_version(
        subject_id="spec_served",
        content_version=_cv(2),
        base_content_version=_cv(1),
        renderings=(_FRAME1_RENDERING,),
    )

    response = rig.client(_SERVED_FIRST).get(_VERSIONS_PATH)

    assert response.status_code == 200, response.text
    assert response.json()["versions"] == [
        {
            "content_version": _cv(2),
            "base_content_version": _cv(1),
            "rendering": "not_recorded",
            "groupby": None,
            "enrichment_stamp": get_index().enrichment_digest,
        }
    ]


def test_versions_list_reads_under_the_served_ids_bound_to_a_posted_id(rig: _Rig) -> None:
    """A posted id lists the versions recorded under its served id and under itself, each
    once, newest first. The served id lists only its own."""
    rig.record_version(subject_id="spec_a", content_version=_cv(1))
    rig.record_version(subject_id="spec_served", content_version=_cv(2))
    rig.record_version(subject_id="spec_a", content_version=_cv(3))
    rig.record_version(subject_id="spec_served", content_version=_cv(3))
    reader = _ServingSpecReader(
        spec_ids=["spec_a", "spec_served"], served={"spec_a": ("spec_served", "spec_a")}
    )
    client = rig.client(reader)

    assert _listed(client.get(_VERSIONS_PATH)) == [_cv(3), _cv(2), _cv(1)]
    assert _listed(client.get("/api/datasets/spec_served/versions")) == [_cv(3), _cv(2)]


def test_versions_list_pages_with_a_cursor_until_complete(rig: _Rig) -> None:
    for n in range(1, 6):
        rig.record_version(content_version=_cv(n))
    client = rig.client()

    pages = []
    cursor = None
    while True:
        params = {"limit": 2} | ({"cursor": cursor} if cursor is not None else {})
        response = client.get(_VERSIONS_PATH, params=params)
        assert response.status_code == 200, response.text
        page = response.json()
        pages.append(([v["content_version"] for v in page["versions"]], page["complete"]))
        cursor = page["next_cursor"]
        assert (cursor is None) is page["complete"]
        if cursor is None:
            break

    assert pages == [
        ([_cv(5), _cv(4)], False),
        ([_cv(3), _cv(2)], False),
        ([_cv(1)], True),
    ]


@pytest.mark.parametrize("text", ["\ud800", "\x00"], ids=["lone-surrogate", "zero-character"])
def test_a_cursor_whose_text_cannot_be_stored_does_not_decode(rig: _Rig, text: str) -> None:
    for n in range(1, 4):
        rig.record_version(content_version=_cv(n))
    client = rig.client()
    cursor = client.get(_VERSIONS_PATH, params={"limit": 2}).json()["next_cursor"]
    position = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    unstorable = json.dumps({**position, "v": text}).encode()

    response = client.get(
        _VERSIONS_PATH, params={"cursor": base64.urlsafe_b64encode(unstorable).decode()}
    )

    assert response.status_code == 400
    assert response.json()["pointer"] == "/cursor"


def test_one_subject_pages_the_same_through_the_keyset_and_the_grouped_query(
    rig: _Rig,
) -> None:
    """One subject reads its page with a keyset query and several read it grouped by
    content version. An extra id with no rows sends the same rows through the grouped query,
    and both list the same pages: newest first, `content_version` ordering a tie in
    `recorded_at`, revoked versions and versions on a revoked base left out."""
    for n in range(1, 7):
        if n == 4:
            rig.now -= timedelta(hours=1)  # records cv 4 at cv 3's instant
        rig.record_version(content_version=_cv(n), base_content_version=_cv(2) if n == 6 else None)
    rig.revoke(content_version=_cv(2))
    lister = LiveVersionLister(store=rig.store)

    def pages(subject_ids: list[str]) -> list[list[str]]:
        listed: list[list[str]] = []
        after = None
        while page := lister.list_servable_versions(subject_ids, after=after, limit=2):
            listed.append([version.content_version for version in page])
            after = VersionsPageKey(
                recorded_at=page[-1].recorded_at, content_version=page[-1].content_version
            )
        return listed

    expected = [[_cv(5), _cv(4)], [_cv(3), _cv(1)]]
    assert pages(["spec_a"]) == expected
    assert pages(["spec_a", "spec_unbound"]) == expected


def test_a_page_that_ends_the_list_exactly_is_complete(rig: _Rig) -> None:
    rig.record_version(content_version=_cv(1))
    rig.record_version(content_version=_cv(2))

    page = rig.client().get(_VERSIONS_PATH, params={"limit": 2}).json()

    assert page["complete"] is True
    assert page["next_cursor"] is None


@pytest.mark.parametrize(
    ("params", "pointer"),
    [
        pytest.param({"limit": 0}, "/limit", id="limit-zero"),
        pytest.param({"limit": VERSIONS_PAGE_MAX + 1}, "/limit", id="limit-over-max"),
        pytest.param({"cursor": "not base64 json"}, "/cursor", id="cursor-garbled"),
        pytest.param({"cursor": "other-dataset"}, "/cursor", id="cursor-of-another-id"),
    ],
)
def test_versions_list_refuses_a_bad_page_query(
    rig: _Rig, params: dict[str, object], pointer: str
) -> None:
    for n in range(1, 4):
        rig.record_version(content_version=_cv(n))
        rig.record_version(subject_id="spec_b", content_version=_cv(n))
    client = rig.client()
    if params.get("cursor") == "other-dataset":
        other = client.get("/api/datasets/spec_b/versions", params={"limit": 1}).json()
        params = {"cursor": other["next_cursor"]}

    response = client.get(_VERSIONS_PATH, params=params)

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"
    assert response.json()["pointer"] == pointer


_STAMP = "e" * 64
_KINDS_RENDERING = {
    "format": "parquet",
    "bundle": False,
    "layout": "long",
    "columns": ["donor", "party_kind", "value"],
    "groupby": {"by": ["donor"], "op": "sum"},
}
_INCOMPLETE_RENDERING = {**_KINDS_RENDERING, "metadata": "incomplete"}


def _named(*, content_version: str, rendering: Mapping[str, object], digest: str) -> str:
    """The frame version the link of `digest` under `content_version` is named by, under
    `_STAMP`."""
    name = link_name(
        spec_id="spec_a",
        content_version=content_version,
        rendering=rendering,
        artifact_digest=digest,
        enrichment_stamp=_STAMP,
    )
    assert name is not None
    return name.frame_version


def _age_out(rig: _Rig, digest: str) -> None:
    """Move the digest's working-tier copy past `WORKING_TIER_RETENTION` at every clock."""
    with rig.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
            (datetime(2020, 1, 1, tzinfo=UTC), digest),
        )


@pytest.mark.parametrize(
    "rendering",
    [
        pytest.param(_KINDS_RENDERING, id="complete"),
        pytest.param(_INCOMPLETE_RENDERING, id="incomplete-unpinned-twin"),
    ],
)
def test_a_rendering_name_answers_the_linked_file_s_whole_rendering_for_any_caller(
    rig: _Rig, rendering: dict[str, object]
) -> None:
    """The route answers the row under the posted pair, beside the snapshot door's
    `/{id}/{content_version}/...` routes, with the rendering the version store records for the
    file the row names, as linked: an incomplete twin no snapshot lists unpinned included. The
    first row written under a name stands."""
    (digest,) = rig.record_version(
        content_version=_cv(1), renderings=(rendering,), enrichment_digest=_STAMP
    )
    created = rig.now
    frame_version = _named(content_version=_cv(1), rendering=rendering, digest=digest)
    rig.now += timedelta(hours=1)
    rig.version_writer.record_rendering_names(
        [
            RenderingName(
                spec_id="spec_a",
                frame_version=frame_version,
                content_version=_cv(1),
                rendering={},
                artifact_digest="sha256:later",
                enrichment_stamp=None,
            )
        ]
    )

    response = rig.client().get(f"/api/datasets/spec_a/renderings/{frame_version}")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "spec_id": "spec_a",
        "frame_version": frame_version,
        "content_version": _cv(1),
        "rendering": {
            "columns": ["donor", "party_kind", "value"],
            "groupby": {"by": ["donor"], "op": "sum"},
        },
        "artifact_digest": digest,
        "enrichment_stamp": _STAMP,
        "artifact_rendering": rendering,
        "current": True,
        "created_at": created.isoformat().replace("+00:00", "Z"),
    }


def test_a_rendering_name_answers_the_complete_link_of_bytes_an_incomplete_twin_shares(
    rig: _Rig,
) -> None:
    """An incomplete render and the complete render after it can give the same bytes, linked
    under both renderings. The name answers the complete one."""
    (digest,) = rig.record_version(
        content_version=_cv(1), renderings=(_INCOMPLETE_RENDERING,), enrichment_digest=_STAMP
    )
    rig.version_writer.record_artifact(
        subject_id="spec_a",
        content_version=_cv(1),
        artifact=ArtifactRecord(
            artifact_digest=digest,
            rendering=_KINDS_RENDERING,
            media_type="application/vnd.apache.parquet",
            enrichment_digest=_STAMP,
        ),
    )
    frame_version = _named(content_version=_cv(1), rendering=_KINDS_RENDERING, digest=digest)

    response = rig.client().get(f"/api/datasets/spec_a/renderings/{frame_version}")

    assert response.status_code == 200, response.text
    assert response.json()["artifact_rendering"] == _KINDS_RENDERING


@pytest.mark.parametrize(
    "replaced", [pytest.param(False, id="expired"), pytest.param(True, id="replaced-in-place")]
)
def test_a_rendering_name_whose_file_is_gone_refuses_artifact_expired(
    rig: _Rig, replaced: bool
) -> None:
    """A file that aged out refuses. Once the next render replaced its link under a new digest,
    the row naming the old file still refuses, and the row naming the new one answers it."""
    (old,) = rig.record_version(
        content_version=_cv(1), renderings=(_KINDS_RENDERING,), enrichment_digest=_STAMP
    )
    _age_out(rig, old)
    new: str | None = None
    if replaced:
        new = rig.version_writer.record_artifact(
            subject_id="spec_a",
            content_version=_cv(1),
            artifact=ArtifactRecord(
                artifact_digest=rig.artifact_store.put(b"re-rendered", tier=Tier.working).digest,
                rendering=_KINDS_RENDERING,
                media_type="application/vnd.apache.parquet",
                enrichment_digest=_STAMP,
            ),
        )
        assert new != old
    client = rig.client()

    gone = client.get(
        f"/api/datasets/spec_a/renderings/"
        f"{_named(content_version=_cv(1), rendering=_KINDS_RENDERING, digest=old)}"
    )

    assert gone.status_code == 410, gone.text
    assert gone.json()["code"] == "artifact_expired"
    if new is not None:
        current = client.get(
            f"/api/datasets/spec_a/renderings/"
            f"{_named(content_version=_cv(1), rendering=_KINDS_RENDERING, digest=new)}"
        )
        assert current.status_code == 200, current.text
        assert current.json()["artifact_digest"] == new


def test_a_rendering_name_whose_file_is_linked_only_under_another_name_refuses(
    rig: _Rig,
) -> None:
    """A row's digest linked under a rendering that gives a different name is not the file the
    row names, so the route refuses rather than answer that rendering."""
    (digest,) = rig.record_version(
        content_version=_cv(1), renderings=(_KINDS_RENDERING,), enrichment_digest=_STAMP
    )
    other = {"columns": ["recipient"]}
    frame_version = _named(content_version=_cv(1), rendering=other, digest=digest)
    rig.version_writer.record_rendering_names(
        [
            RenderingName(
                spec_id="spec_a",
                frame_version=frame_version,
                content_version=_cv(1),
                rendering=other,
                artifact_digest=digest,
                enrichment_stamp=None,
            )
        ]
    )

    response = rig.client().get(f"/api/datasets/spec_a/renderings/{frame_version}")

    assert response.status_code == 410, response.text
    assert response.json()["code"] == "artifact_expired"


def test_a_rendering_name_whose_file_is_pinned_stays_current_past_working_retention(
    rig: _Rig,
) -> None:
    (digest,) = rig.record_version(
        content_version=_cv(1), renderings=(_KINDS_RENDERING,), enrichment_digest=_STAMP
    )
    with rig.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) VALUES (%s, %s, %s, %s, %s)",
            (digest, "pinned", "pinned-bucket", digest, datetime(2020, 1, 1, tzinfo=UTC)),
        )
    _age_out(rig, digest)
    frame_version = _named(content_version=_cv(1), rendering=_KINDS_RENDERING, digest=digest)

    response = rig.client().get(f"/api/datasets/spec_a/renderings/{frame_version}")

    assert response.status_code == 200, response.text
    assert response.json()["artifact_rendering"] == _KINDS_RENDERING


def test_a_rendering_name_whose_version_is_not_stored_refuses_snapshot_not_found(
    rig: _Rig,
) -> None:
    rig.version_writer.record_rendering_names(
        [
            RenderingName(
                spec_id="spec_a",
                frame_version=_cv(9),
                content_version=_cv(1),
                rendering={"without_party_totals": True},
                artifact_digest="sha256:a",
                enrichment_stamp=None,
            )
        ]
    )

    response = rig.client().get(f"/api/datasets/spec_a/renderings/{_cv(9)}")

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "snapshot_not_found"
    assert _cv(9) in response.json()["detail"]
    assert _cv(1) in response.json()["detail"]


@pytest.mark.parametrize(
    "renderings",
    [
        pytest.param((_PLAIN_RENDERING,), id="named-by-its-plain-file"),
        pytest.param(({**_PLAIN_RENDERING, "columns": ["donor"]},), id="named-by-no-row"),
    ],
)
def test_a_version_s_own_pair_answers_the_version_with_no_file(
    rig: _Rig, renderings: tuple[dict[str, object], ...]
) -> None:
    """A version's own pair names the version, whose frame no one file holds, so it answers
    while the version is served, whether or not a row names it and whether or not its files
    expired."""
    for digest in rig.record_version(content_version=_cv(1), renderings=renderings):
        _age_out(rig, digest)

    response = rig.client().get(f"/api/datasets/spec_a/renderings/{_cv(1)}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert {key: value for key, value in body.items() if key != "created_at"} == {
        "spec_id": "spec_a",
        "frame_version": _cv(1),
        "content_version": _cv(1),
        "rendering": {},
        "artifact_digest": None,
        "enrichment_stamp": None,
        "artifact_rendering": None,
        "current": True,
    }


def test_a_rendering_name_read_binds_no_delivery(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route is a lookup, so it logs no `datasets.delivery` line."""
    entered: list[bool] = []

    @contextmanager
    def spy():
        entered.append(True)
        with delivering() as delivery:
            yield delivery

    monkeypatch.setattr(timings, "delivering", spy)
    (digest,) = rig.record_version(
        content_version=_cv(1), renderings=(_KINDS_RENDERING,), enrichment_digest=_STAMP
    )
    client = rig.client()
    frame_version = _named(content_version=_cv(1), rendering=_KINDS_RENDERING, digest=digest)

    assert client.get(f"/api/datasets/spec_a/renderings/{frame_version}").status_code == 200
    assert entered == []


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(f"/api/datasets/spec_a/renderings/{_cv(8)}", id="unnamed-pair"),
        pytest.param(f"/api/datasets/spec_b/renderings/{_cv(9)}", id="another-spec"),
    ],
)
def test_a_rendering_name_no_mint_recorded_refuses_snapshot_not_found(rig: _Rig, path: str) -> None:
    rig.version_writer.record_rendering_names(
        [
            RenderingName(
                spec_id="spec_a",
                frame_version=_cv(9),
                content_version=_cv(1),
                rendering={"without_party_totals": True},
                artifact_digest="sha256:a",
                enrichment_stamp=None,
            )
        ]
    )

    response = rig.client().get(path)

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "snapshot_not_found"
    assert response.json()["detail"].startswith("no mint named the frame pair")


@pytest.mark.parametrize(
    ("revoked", "revoked_under", "own_pair"),
    [
        pytest.param(_cv(2), "spec_a", False, id="named-version"),
        pytest.param(_cv(1), "spec_a", False, id="its-base"),
        pytest.param(_cv(2), "spec_served", False, id="under-a-served-id"),
        pytest.param(_cv(2), "spec_a", True, id="own-pair-no-row-names"),
    ],
)
def test_a_rendering_name_of_a_revoked_version_refuses_snapshot_revoked(
    rig: _Rig, revoked: str, revoked_under: str, own_pair: bool
) -> None:
    """The route refuses as the snapshot door does when the dataset version the row names, or
    the version it was derived from, is taken down under the posted id or a served id bound to
    it, and so does a version's own pair no row names."""
    rig.record_version(content_version=_cv(1))
    (digest,) = rig.record_version(
        content_version=_cv(2),
        base_content_version=_cv(1),
        renderings=(_KINDS_RENDERING,),
        enrichment_digest=_STAMP,
    )
    frame_version = (
        _cv(2)
        if own_pair
        else _named(content_version=_cv(2), rendering=_KINDS_RENDERING, digest=digest)
    )
    path = f"/api/datasets/spec_a/renderings/{frame_version}"
    client = rig.client(
        _ServingSpecReader(spec_ids=["spec_a", "spec_served"], served={"spec_a": ("spec_served",)})
    )
    assert client.get(path).status_code == 200
    rig.revoke(content_version=revoked, subject_id=revoked_under)

    response = client.get(path)

    assert response.status_code == 410, response.text
    assert response.json()["code"] == "snapshot_revoked"
