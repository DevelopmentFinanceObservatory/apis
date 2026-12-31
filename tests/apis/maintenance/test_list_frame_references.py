"""`maintenance list-frame-references`: every card head and live share slot drawing a frame,
each with the one disposition its pair takes in the SQLite dataset store double, read from the
Presentation store fake a page at a time."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pg8000.exceptions
import pytest
from google.api_core.exceptions import Forbidden, ServiceUnavailable

from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
from dfo_apis.datasets.analysis.recipes.forms import RecipeRecord, recipe_hashes
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import slot_holder
from dfo_apis.maintenance import descriptions, references, render_ahead, upkeep
from dfo_apis.maintenance.cited_gate import CitingReference
from dfo_apis.maintenance.cli import (
    main,
)
from dfo_apis.maintenance.recipes import restore
from dfo_apis.maintenance.references import (
    REFERENCE_GATE_ACCEPTS,
    REFERENCE_GATE_ACCEPTS_URI,
    FrameReferenceDisposition,
    frame_disposition,
    gcs_object_held,
    reference_gate_accepts,
    run_list_frame_references,
)
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.store import provider as presentation_provider
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from tests.apis.datasets._analysis_doubles import Stores, source
from tests.apis.datasets._verdict_cases import CASES, IDS, VerdictCase, hold, routed
from tests.apis.datasets.analysis.runner.test_normalise_recipes import (
    _analysed,
    _roles_coverage,
    _store_recipe,
    _store_version,
)
from tests.apis.presentation.frames.test_frame_store_composition import NoOpReferenceWriter
from tests.apis.presentation.store.conftest import FakePresentationStore
from tests.apis.stores.artifacts.conftest import FakeGCSBlob, FakeGCSClient

_DATASET = "spec_aid_dataset"
_DATASET_V = "cv_aid_dataset"
_ABSENT = ("ops_absent", "ocv_absent")
# Past the working tier's retention, so the analysed frame's working links age out.
_AGED = timedelta(days=400)

_CARD_KEYS = {"kind", "id", "revision", "spec_id", "content_version", "disposition"}
_SHARE_KEYS = _CARD_KEYS | {"slot"}


def _disposition(
    stores: Stores, pair: tuple[str, str], *, now: datetime
) -> FrameReferenceDisposition:
    return frame_disposition(
        stores.store,
        spec_id=pair[0],
        content_version=pair[1],
        now=now,
        object_held=gcs_object_held(stores.gcs),
    )


def _object_gone(stores: Stores, pair: tuple[str, str]) -> None:
    """Delete from its bucket every object a link of `pair` names, leaving the links, as a
    bucket's lifecycle rule or a hand deletion would."""
    with stores.store.transaction() as tx:
        locations = tx.fetch_all(
            "SELECT al.bucket, al.object_name FROM datasets.version_artifact va "
            "JOIN datasets.artifact_location al ON al.artifact_digest = va.artifact_digest "
            "WHERE va.subject_id = %s AND va.content_version = %s",
            pair,
        )
    assert locations
    for location in locations:
        stores.gcs.bucket(cast(str, location["bucket"])).objects.pop(
            cast(str, location["object_name"]), None
        )


def _derived(stores: Stores) -> tuple[str, str]:
    """The pair of a derived frame the analysis route stored, with its version 2 recipe."""
    row = _analysed(stores)
    return row["subject_id"], row["content_version"]


def _hold_dataset(stores: Stores, derived: tuple[str, str]) -> tuple[str, str]:
    """Record a dataset version linking the derived frame's stored files, so a tier holds its
    frame."""
    _store_version(stores, _DATASET, _DATASET_V, _roles_coverage([]))
    _readable_manifest(stores, (_DATASET, _DATASET_V))
    _copy_links(stores, derived, (_DATASET, _DATASET_V))
    return _DATASET, _DATASET_V


def _readable_manifest(stores: Stores, pair: tuple[str, str]) -> None:
    """Give the dataset version `pair` the definition and citation a mint records, so the
    card load reads its manifest."""
    definition = {
        "schema_version": 1,
        "spec_id": pair[0],
        "identity": {"identity_version": "spec1"},
    }
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET definition = %s, citation = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps(definition), json.dumps({"text": "", "sources": []}), *pair),
        )


def _recipe(stores: Stores, pair: tuple[str, str]) -> dict[str, Any]:
    with stores.store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT recipe FROM datasets.frame_recipe "
            "WHERE subject_id = %s AND content_version = %s",
            pair,
        )
    assert row is not None
    return dict(row["recipe"])


def _drop_recipe(stores: Stores, pair: tuple[str, str]) -> None:
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s",
            pair,
        )


def _at_version_1(stores: Stores, pair: tuple[str, str]) -> None:
    _store_recipe(stores, *pair, {**_recipe(stores, pair), "schema_version": 1})


def _frozen(stores: Stores, pair: tuple[str, str]) -> None:
    recipe = _recipe(stores, pair)
    roots = [{**root, "rendering_shared": True} for root in recipe["roots"]]
    _store_recipe(stores, *pair, {**recipe, "roots": roots})


def _pivot(stores: Stores, pair: tuple[str, str]) -> None:
    """Give each root a mint option the runner does not read."""
    recipe = _recipe(stores, pair)
    roots = [
        {**root, "options": {**root["options"], "pivot": {"by": "time_period"}}}
        for root in recipe["roots"]
    ]
    _store_recipe(stores, *pair, {**recipe, "roots": roots})


def _revoked(stores: Stores, pair: tuple[str, str]) -> None:
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
            "revoked_at) VALUES (%s, %s, 'takedown', %s)",
            (*pair, stores.now),
        )


def _unchanged(stores: Stores, pair: tuple[str, str]) -> None:
    del stores, pair


def _unpublished(stores: Stores, pair: tuple[str, str]) -> None:
    """Drop the pair's version and its links, keeping its recipe row."""
    with stores.store.transaction() as tx:
        for table in ("version_artifact", "version_record"):
            tx.execute(
                f"DELETE FROM datasets.{table} WHERE subject_id = %s AND content_version = %s",
                pair,
            )


_Change = Callable[[Stores, tuple[str, str]], None]


@pytest.mark.parametrize(
    ("changes", "aged", "expected"),
    [
        ([_unchanged], False, "served"),
        # The card load refuses a frame past working retention, and a replay computes it again.
        ([_unchanged], True, "artifact_expired"),
        ([_revoked], False, "artifact_missing"),
        ([_drop_recipe], False, "recipe_missing"),
        ([_at_version_1], False, "recipe_unmigrated"),
        ([_frozen], False, "recipe_frozen"),
        ([_pivot], False, "recipe_frozen"),
        # Several apply: the first in declaration order wins.
        ([_drop_recipe, _revoked], False, "artifact_missing"),
        ([_frozen, _at_version_1, _revoked], False, "artifact_missing"),
        ([_frozen, _at_version_1], False, "recipe_frozen"),
        ([_pivot, _at_version_1], False, "recipe_frozen"),
        # A frozen recipe never restores a frame the load refuses.
        ([_frozen], True, "artifact_missing"),
        ([_at_version_1], True, "recipe_unmigrated"),
        ([_drop_recipe], True, "recipe_missing"),
        # A link whose object the bucket deleted loads nothing, as an aged-out frame.
        ([_object_gone], False, "artifact_expired"),
        ([_frozen, _object_gone], False, "artifact_missing"),
        ([_at_version_1, _object_gone], False, "recipe_unmigrated"),
        # With no version row, the recipe alone decides: a replay computes the frame again.
        ([_unpublished], False, "artifact_expired"),
        ([_unpublished, _at_version_1], False, "recipe_unmigrated"),
        ([_unpublished, _frozen], False, "artifact_missing"),
        ([_unpublished, _drop_recipe], False, "recipe_missing"),
    ],
    ids=[
        "served",
        "aged-out",
        "revoked",
        "no-recipe",
        "version-1",
        "shared-root",
        "unread-option",
        "revoked-over-no-recipe",
        "revoked-over-version-1-and-shared",
        "shared-over-version-1",
        "unread-option-over-version-1",
        "frozen-and-aged-out",
        "version-1-over-aged-out",
        "no-recipe-over-aged-out",
        "object-gone",
        "frozen-and-object-gone",
        "version-1-over-object-gone",
        "unpublished",
        "unpublished-version-1",
        "unpublished-frozen",
        "unpublished-no-recipe",
    ],
)
def test_a_derived_pair_takes_the_first_disposition_that_applies(
    changes: list[_Change], aged: bool, expected: str
):
    stores = Stores()
    pair = _derived(stores)
    for change in changes:
        change(stores, pair)
    now = stores.now + _AGED if aged else stores.now

    disposition = _disposition(stores, pair, now=now)

    assert disposition == FrameReferenceDisposition(expected)


_DISPOSITION_OF_VERDICT = {
    "replayable": "served",
    "settleable": "recipe_unmigrated",
    "frozen": "recipe_frozen",
}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_derived_pair_whose_frame_loads_is_listed_by_its_recipes_verdict(case: VerdictCase):
    stores = Stores()
    frame, body = routed(stores, source(stores))
    hold(stores, frame, case.change(body))

    disposition = _disposition(stores, (frame.spec_id, frame.content_version), now=stores.now)

    assert disposition == FrameReferenceDisposition(_DISPOSITION_OF_VERDICT[case.kind[0]])


def test_the_declaration_order_is_the_documented_precedence():
    assert [disposition.value for disposition in FrameReferenceDisposition] == [
        "artifact_missing",
        "recipe_missing",
        "recipe_frozen",
        "recipe_unmigrated",
        "artifact_expired",
        "served",
    ]


_COLLAPSE_V = "cv_aid_dataset_summed"


def _hold_collapse(stores: Stores, dataset: tuple[str, str]) -> tuple[str, str]:
    """Record a collapse of the dataset version linking the same files."""
    collapse = (_DATASET, _COLLAPSE_V)
    _store_version(stores, *collapse, _roles_coverage([]), base=dataset[1])
    _readable_manifest(stores, collapse)
    _copy_links(stores, dataset, collapse)
    return collapse


def _past_row_bound(stores: Stores, pair: tuple[str, str]) -> None:
    """Record the dataset version `pair` as holding one row more than the card load reads
    (`frame_store.frame_refusal`), as a version whose frame1 document an earlier backfill
    converted holds."""
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET coverage = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps({"rows": PUBLISH_MAX_ROWS + 1, "dimensions": []}), *pair),
        )


def _unlinked(stores: Stores, pair: tuple[str, str]) -> None:
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.version_artifact WHERE subject_id = %s AND content_version = %s",
            pair,
        )


@pytest.mark.parametrize(
    ("change", "aged", "expected"),
    [
        (None, False, "served"),
        # A card's load refuses a frame past working retention, and a refresh renders it again.
        (None, True, "artifact_expired"),
        ("unlinked", False, "artifact_expired"),
        ("revoked", False, "artifact_missing"),
        ("base-revoked", False, "artifact_missing"),
        ("object-gone", False, "artifact_expired"),
        # The card load refuses a frame past its row bound, and a refresh holds the same rows.
        ("past-row-bound", False, "artifact_missing"),
    ],
    ids=[
        "held",
        "aged-out",
        "unlinked",
        "revoked",
        "base-revoked",
        "object-gone",
        "past-row-bound",
    ],
)
def test_a_dataset_pair_needs_no_recipe_only_a_servable_frame(
    change: str | None, aged: bool, expected: str
):
    stores = Stores()
    dataset = _hold_dataset(stores, _derived(stores))
    pair = _hold_collapse(stores, dataset)
    if change == "unlinked":
        _unlinked(stores, pair)
    elif change == "revoked":
        _revoked(stores, pair)
    elif change == "base-revoked":
        _revoked(stores, dataset)
    elif change == "object-gone":
        _object_gone(stores, pair)
    elif change == "past-row-bound":
        _past_row_bound(stores, pair)
    now = stores.now + _AGED if aged else stores.now

    assert _disposition(stores, pair, now=now) == FrameReferenceDisposition(expected)


@pytest.mark.parametrize(
    ("pair", "expected"),
    [
        # A publish from the bucket restores an unpublished derived frame with its recipe.
        (_ABSENT, "recipe_missing"),
        ((_DATASET, _DATASET_V), "artifact_missing"),
    ],
    ids=["derived", "dataset"],
)
def test_a_pair_no_version_row_holds(pair: tuple[str, str], expected: str):
    stores = Stores()

    assert _disposition(stores, pair, now=stores.now) == FrameReferenceDisposition(expected)


def _load_refused(stores: Stores, pair: tuple[str, str], *, now: datetime) -> bool:
    """Whether Presentation's card load, wired as in production, refuses the pair at `now`."""
    frames = LiveFrameStore(
        snapshots=stores.snapshot_reader,
        artifacts=stores.artifact_store,
        graph=None,
        reference_writer=NoOpReferenceWriter(),
        allowances=None,
        spec_reader=LiveSpecReader(store=stores.store),
        recipe_reader=stores.recipe_store,
        now=lambda: now,
    )
    try:
        frames.load(frame_ref=FrameRef(spec_id=pair[0], content_version=pair[1]))
    except FrameUnavailable:
        return True
    return False


_VERDICTS = {case.id: case for case in CASES}


@pytest.mark.parametrize("aged", [False, True], ids=["fresh", "aged-out"])
@pytest.mark.parametrize(
    ("kind", "version", "verdict"),
    [
        *(
            ("derived", version, case.id)
            for version in ("held", "revoked", "object-gone")
            for case in CASES
        ),
        ("derived", "absent", None),
        *(
            ("dataset", version, None)
            for version in (
                "held",
                "revoked",
                "base-revoked",
                "object-gone",
                "past-row-bound",
                "absent",
            )
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "-",
)
def test_the_card_load_refuses_exactly_the_pairs_listed_as_missing_or_expired(
    kind: str, version: str, verdict: str | None, aged: bool
):
    """A reference is listed `artifact_missing` or `artifact_expired` exactly when the card
    load refuses its pair, for both kinds, every version state, frame age and recipe verdict,
    the load running whole. A `Settleable` recipe is listed `recipe_unmigrated` whatever its
    frame's age, since the sweep settles it before a refresh can restore the frame, and an
    unpublished derived pair `recipe_missing`, which a publish restores."""
    stores = Stores()
    frame, body = routed(stores, source(stores))
    derived = (frame.spec_id, frame.content_version)
    if verdict is not None:
        hold(stores, frame, _VERDICTS[verdict].change(body))
    pair = derived
    if kind == "dataset":
        pair = _hold_collapse(stores, _hold_dataset(stores, derived))
    if version == "absent":
        pair = _ABSENT if kind == "derived" else (_DATASET, "cv_absent")
    elif version == "revoked":
        _revoked(stores, pair)
    elif version == "base-revoked":
        _revoked(stores, (_DATASET, _DATASET_V))
    elif version == "object-gone":
        _object_gone(stores, pair)
    elif version == "past-row-bound":
        _past_row_bound(stores, pair)
    now = stores.now + _AGED if aged else stores.now

    disposition = _disposition(stores, pair, now=now)

    refused = _load_refused(stores, pair, now=now)
    if kind == "derived" and version == "absent":
        # The load refuses an unpublished derived frame until a publish restores it.
        assert (disposition, refused) == (FrameReferenceDisposition.RECIPE_MISSING, True)
        return
    settleable = verdict is not None and _VERDICTS[verdict].kind[0] == "settleable"
    if settleable and version in ("held", "object-gone"):
        assert disposition is FrameReferenceDisposition.RECIPE_UNMIGRATED
        assert refused is (aged or version == "object-gone")
        return
    assert refused is (
        disposition
        in {FrameReferenceDisposition.ARTIFACT_MISSING, FrameReferenceDisposition.ARTIFACT_EXPIRED}
    ), disposition


def _revision(revision: int, pair: tuple[str, str] | None) -> dict[str, Any]:
    frame = (
        {}
        if pair is None
        else {"frame_ref": dict(zip(("spec_id", "content_version"), pair, strict=True))}
    )
    return {
        "revision": revision,
        "stored_intent": {"type": "line_chart", **frame},
        "resolved_payload": {},
        "created_at": datetime(2026, 11, 1, tzinfo=UTC),
    }


def _share(
    presentation: FakePresentationStore,
    share_id: str,
    revisions: list[list[tuple[str, int, tuple[str, str]] | None]],
    *,
    mode: str = "live",
    deleted: bool = False,
) -> None:
    """Hold share `share_id` with one revision per list of slots, each slot a card revision
    and the pair it draws, or `None` for an empty slot."""
    state = presentation.state
    state.shares[share_id] = {
        "id": share_id,
        "kind": "canvas",
        "mode": mode,
        "deleted_at": datetime(2026, 11, 2, tzinfo=UTC) if deleted else None,
    }
    state.share_revisions[share_id] = [{"revision": n} for n in range(1, len(revisions) + 1)]
    for revision, slots in enumerate(revisions, start=1):
        state.share_slots[(share_id, revision)] = [
            {
                "slot": slot,
                "component_id": None if card is None else card[0],
                "component_revision": None if card is None else card[1],
                "frame_spec_id": None if card is None else card[2][0],
                "frame_content_version": None if card is None else card[2][1],
            }
            for slot, card in enumerate(slots, start=1)
        ]


def _references(
    stores: Stores, presentation: FakePresentationStore, **options: Any
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    out = io.StringIO()
    code = run_list_frame_references(
        datasets=stores.store,
        presentation=presentation,
        out=out,
        now=lambda: stores.now,
        object_held=gcs_object_held(stores.gcs),
        **{"accept": {}, **options},
    )
    *lines, closing = [json.loads(line) for line in out.getvalue().splitlines()]
    return code, lines, closing


def _rig(
    *, current: bool = False
) -> tuple[Stores, FakePresentationStore, dict[str, tuple[str, str]]]:
    """A served derived pair, a held dataset pair linking its files and an absent pair, the
    files stored now when `current`, for the command line's own clock."""
    stores = Stores()
    if current:
        stores.now = datetime.now(UTC)
    served = _derived(stores)
    pairs = {"served": served, "dataset": _hold_dataset(stores, served), "absent": _ABSENT}
    presentation = FakePresentationStore()
    return stores, presentation, pairs


def test_each_card_head_and_live_share_slot_is_listed_once_with_its_disposition(
    capsys: pytest.CaptureFixture[str],
):
    stores, presentation, pairs = _rig()
    revisions = presentation.state.component_revisions
    # An earlier revision drawing the absent pair is left out; only the head is read.
    revisions["cmp_a"] = [_revision(1, pairs["absent"]), _revision(2, pairs["served"])]
    revisions["cmp_b"] = [_revision(1, pairs["dataset"])]
    revisions["cmp_c"] = [_revision(1, pairs["dataset"]), _revision(2, None)]
    revisions["cmp_d"] = [_revision(1, pairs["absent"])]
    _share(
        presentation,
        "ShareAaa",
        [
            [("cmp_d", 1, pairs["absent"])],
            [("cmp_a", 2, pairs["served"]), None, ("cmp_b", 1, pairs["dataset"])],
        ],
    )
    _share(presentation, "ShareBbb", [[("cmp_d", 1, pairs["absent"])]], mode="snapshot")
    _share(presentation, "ShareCcc", [[("cmp_d", 1, pairs["absent"])]], deleted=True)
    _share(presentation, "ShareDdd", [[None]])

    code, lines, closing = _references(stores, presentation)

    def pair(name: str) -> dict[str, str]:
        return dict(zip(("spec_id", "content_version"), pairs[name], strict=True))

    assert lines == [
        {"kind": "card", "id": "cmp_a", "revision": 2, **pair("served"), "disposition": "served"},
        {"kind": "card", "id": "cmp_b", "revision": 1, **pair("dataset"), "disposition": "served"},
        {
            "kind": "card",
            "id": "cmp_d",
            "revision": 1,
            **pair("absent"),
            "disposition": "recipe_missing",
        },
        {
            "kind": "share",
            "id": "ShareAaa",
            "revision": 2,
            "slot": 1,
            **pair("served"),
            "disposition": "served",
        },
        {
            "kind": "share",
            "id": "ShareAaa",
            "revision": 2,
            "slot": 3,
            **pair("dataset"),
            "disposition": "served",
        },
    ]
    assert closing == {
        "totals": {
            "artifact_missing": 0,
            "recipe_missing": 1,
            "recipe_unmigrated": 0,
            "recipe_frozen": 0,
            "artifact_expired": 0,
            "served": 4,
        },
        "references": 5,
    }
    assert code == 1
    (summary,) = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert summary["event"] == "datasets_frame_references_listed"
    assert (summary["severity"], summary["references"], summary["refused"]) == ("ERROR", 5, 1)


def test_the_cited_frames_inventory_names_each_references_own_holder():
    """A card head is held by its component. A live share slot the slot pass does not keep,
    here with the setting off, names no holder of its own, since a settle ends every hold of
    the slot's holder."""
    stores, presentation, pairs = _rig()
    revisions = presentation.state.component_revisions
    revisions["cmp_a"] = [_revision(1, pairs["served"])]
    revisions["cmp_b"] = [_revision(1, pairs["dataset"])]
    _share(
        presentation,
        "ShareAaa",
        [[("cmp_a", 1, pairs["served"]), None, ("cmp_b", 1, pairs["dataset"])]],
    )

    assert references.reference_citers(presentation, stores.store) == [
        CitingReference(pairs["served"], Holder(kind="component", id="cmp_a")),
        CitingReference(pairs["dataset"], Holder(kind="component", id="cmp_b")),
        CitingReference(pairs["served"], shown_by="cmp_a"),
        CitingReference(pairs["dataset"], shown_by="cmp_b"),
    ]


_REFRESHED = ("ops_refreshed", "ocv_refreshed")


@pytest.mark.parametrize(
    ("setting", "v2_frame", "kept"),
    [("1", True, True), ("0", True, False), ("1", False, False)],
    ids=["slot-pass-keeps", "setting-off", "v1-card-frame"],
)
def test_a_switched_slot_cites_its_served_frame_and_its_cards_frame(
    monkeypatch: pytest.MonkeyPatch, setting: str, v2_frame: bool, kept: bool
):
    """A switched slot cites the frame its check serves under the slot's holder only while the
    slot pass keeps it (`share_holds.slot_pass_keeps`, the settle's predicate): with the
    setting off, or a card frame that is no v2 version, a settle ends every hold of the slot's
    holder, so the pair names no holder. The frame the card revision records, which a read
    draws `stale`, is cited under the card's component, though the card's head has moved on."""
    from dfo_apis.datasets.serving.builds import share_holds

    monkeypatch.setenv("DFO_V2_KEEPING", "1")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", setting)
    monkeypatch.setattr(share_holds, "is_v2_version", lambda store, **frame: v2_frame)
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [
        _revision(1, pairs["served"]),
        _revision(2, pairs["dataset"]),
    ]
    _share(presentation, "ShareAaa", [[("cmp_a", 1, pairs["served"])]])
    presentation.state.slot_checks[("ShareAaa", 1, "cmp_a", 1)] = {
        "frame_spec_id": _REFRESHED[0],
        "frame_content_version": _REFRESHED[1],
        "freshness": "current",
        "checked_at": stores.now,
        "next_check_at": stores.now + timedelta(minutes=15),
    }

    assert references.reference_citers(presentation, stores.store) == [
        CitingReference(pairs["dataset"], Holder(kind="component", id="cmp_a")),
        CitingReference(_REFRESHED, slot_holder("ShareAaa", 1))
        if kept
        else CitingReference(_REFRESHED, shown_by="cmp_a"),
        CitingReference(pairs["served"], Holder(kind="component", id="cmp_a")),
    ]


@pytest.mark.parametrize(
    ("checked", "listed", "code"),
    [
        (None, ["served"], 0),
        ("served", ["served"], 0),
        # Live refresh moved the slot to a newer derived pair apis holds no recipe for.
        ("refreshed", ["refreshed", "served"], 1),
    ],
    ids=["unchecked", "checked-on-its-own-frame", "checked-on-a-refreshed-pair"],
)
def test_a_live_slot_is_listed_on_the_frame_its_check_serves_and_the_frame_it_records(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    checked: str | None,
    listed: list[str],
    code: int,
):
    """A live slot serves the frame its newest-data check holds for its card revision, so the
    gate judges that frame, and the frame the revision records when it differs, which the slot
    falls back to when a check fails. A check held for another card revision is no check."""
    stores, presentation, pairs = _rig(current=True)
    named = {**pairs, "refreshed": _REFRESHED}
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _share(presentation, "ShareAaa", [[("cmp_a", 1, pairs["served"])]])
    for key, pair in [
        (("ShareAaa", 1, "cmp_a", 0), _REFRESHED),
        *([] if checked is None else [(("ShareAaa", 1, "cmp_a", 1), named[checked])]),
    ]:
        presentation.state.slot_checks[key] = {
            "frame_spec_id": pair[0],
            "frame_content_version": pair[1],
            "freshness": "current",
            "checked_at": stores.now,
            "next_check_at": stores.now + timedelta(minutes=15),
        }

    assert _gate(monkeypatch, stores, presentation, None) == code

    out, _ = _gate_lines(capsys)
    *lines, closing = out
    shares = [line for line in lines if line["kind"] == "share"]
    assert [
        (line["id"], line["slot"], line["spec_id"], line["content_version"]) for line in shares
    ] == [("ShareAaa", 1, *named[name]) for name in listed]
    assert [line["disposition"] for line in shares] == [
        "recipe_missing" if name == "refreshed" else "served" for name in listed
    ]
    assert closing["references"] == 1 + len(listed)


def test_every_line_holds_exactly_the_contracts_keys():
    stores, presentation, pairs = _rig()
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _share(presentation, "ShareAaa", [[("cmp_a", 1, pairs["served"])]])

    _, lines, closing = _references(stores, presentation)

    assert [set(line) for line in lines] == [_CARD_KEYS, _SHARE_KEYS]
    assert set(closing) == {"totals", "references"}
    assert set(closing["totals"]) == {
        disposition.value for disposition in FrameReferenceDisposition
    }


def test_reading_crosses_page_boundaries_for_cards_and_shares():
    """Three cards and three shares read two to a page: the second page starts after the last
    of the first, a share with no frame slot included, so nothing repeats or drops."""
    stores, presentation, pairs = _rig()
    for component_id in ("cmp_a", "cmp_b", "cmp_c"):
        presentation.state.component_revisions[component_id] = [_revision(1, pairs["served"])]
    _share(presentation, "ShareAaa", [[("cmp_a", 1, pairs["served"])]])
    _share(presentation, "ShareBbb", [[None]])
    _share(presentation, "ShareCcc", [[("cmp_c", 1, pairs["served"])]])

    _, lines, closing = _references(stores, presentation, page_size=2)

    assert [(line["kind"], line["id"]) for line in lines] == [
        ("card", "cmp_a"),
        ("card", "cmp_b"),
        ("card", "cmp_c"),
        ("share", "ShareAaa"),
        ("share", "ShareCcc"),
    ]
    assert closing["references"] == 5


class _WriterAfterFirstTransaction:
    """A Presentation store on which another writer commits `write` once the first read
    transaction ends, as a request landing while the listing pages would."""

    def __init__(self, inner: FakePresentationStore, write: Callable[[], None]) -> None:
        self._inner = inner
        self._write: Callable[[], None] | None = write

    @contextlib.contextmanager
    def transaction(self, *, deadline: float | None = None) -> Iterator[Any]:
        with self._inner.transaction() as tx:
            yield tx
        if self._write is not None:
            write, self._write = self._write, None
            write()


def test_a_write_landing_mid_scan_cannot_pass_a_reference_broken_at_every_instant():
    """One write moves the broken pair from a card a later page reads to a card the first page
    read. Before it and after it one card draws the broken pair, so a listing read in one
    snapshot holds one broken reference whichever side of the write it reads."""
    stores, presentation, pairs = _rig()
    revisions = presentation.state.component_revisions
    revisions["cmp_a"] = [_revision(1, pairs["served"])]
    revisions["cmp_b"] = [_revision(1, pairs["served"])]
    revisions["cmp_c"] = [_revision(1, pairs["absent"])]

    def move_the_broken_pair() -> None:
        heads = presentation.state.component_revisions
        heads["cmp_a"].append(_revision(2, pairs["absent"]))
        heads["cmp_c"].append(_revision(2, pairs["served"]))

    writer = cast(
        FakePresentationStore, _WriterAfterFirstTransaction(presentation, move_the_broken_pair)
    )

    code, lines, closing = _references(stores, writer, page_size=2)

    assert [line["kind"] for line in lines] == ["card"] * 3
    assert closing["totals"]["recipe_missing"] == 1
    assert code == 1


def test_no_line_is_written_until_the_snapshot_is_closed():
    """The Presentation transaction waits on no judgement: every page is read and the snapshot
    closed before the first line reaches `out`."""
    stores, presentation, pairs = _rig()
    for component_id in ("cmp_a", "cmp_b", "cmp_c"):
        presentation.state.component_revisions[component_id] = [_revision(1, pairs["served"])]
    snapshot_open: list[bool] = []
    at_first_line: list[tuple[bool, int]] = []

    class _Tracked:
        @contextlib.contextmanager
        def transaction(self, *, deadline: float | None = None) -> Iterator[Any]:
            with presentation.transaction() as tx:
                snapshot_open.append(True)
                yield tx
            snapshot_open.append(False)

    class _Out(io.StringIO):
        def write(self, text: str) -> int:
            if not at_first_line:
                at_first_line.append((snapshot_open[-1], len(presentation.statement_log)))
            return super().write(text)

    out = _Out()
    run_list_frame_references(
        datasets=stores.store,
        presentation=cast(FakePresentationStore, _Tracked()),
        accept={},
        object_held=gcs_object_held(stores.gcs),
        out=out,
        now=lambda: stores.now,
        page_size=1,
    )

    # One transaction, closed, after the isolation statement, four card pages and one share page.
    assert snapshot_open == [True, False]
    assert at_first_line == [(False, len(presentation.statement_log))]
    assert len(presentation.statement_log) == 6
    assert len(out.getvalue().splitlines()) == 4


def test_each_distinct_object_is_read_once_with_at_most_object_checks_reads_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
):
    """Six pairs over three objects: three reads, two of them in flight together, never
    three. A bound of one would leave the barrier's second party missing."""
    presentation = FakePresentationStore()
    for n in range(6):
        presentation.state.component_revisions[f"cmp_{n}"] = [
            _revision(1, (f"spec_{n}", f"cv_{n}"))
        ]

    def stored(
        datasets: object, *, spec_id: str, content_version: str, now: datetime
    ) -> references.ObjectCheck:
        return references.ObjectCheck(
            bucket="working",
            object_name=f"frame_{int(spec_id.removeprefix('spec_')) % 3}",
            held=FrameReferenceDisposition.SERVED,
            gone=FrameReferenceDisposition.ARTIFACT_EXPIRED,
        )

    monkeypatch.setattr(references, "stored_disposition", stored)
    lock = threading.Lock()
    together = threading.Barrier(2, timeout=5)
    reads: list[str] = []
    in_flight = [0, 0]

    def object_held(bucket: str, object_name: str) -> bool:
        with lock:
            reads.append(object_name)
            in_flight[0] += 1
            in_flight[1] = max(in_flight)
            first_two = len(reads) <= 2
        if first_two:
            together.wait()
        with lock:
            in_flight[0] -= 1
        return object_name != "frame_2"

    out = io.StringIO()
    code = run_list_frame_references(
        datasets=cast(Any, None),
        presentation=presentation,
        accept={},
        object_held=object_held,
        out=out,
        now=lambda: datetime(2026, 11, 30, tzinfo=UTC),
        object_checks=2,
    )

    assert sorted(reads) == ["frame_0", "frame_1", "frame_2"]
    assert in_flight[1] == 2
    *lines, _ = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [line["disposition"] for line in lines] == ["served", "served", "artifact_expired"] * 2
    assert code == 1


_UNMIGRATED = FrameReferenceDisposition.RECIPE_UNMIGRATED
_MISSING = FrameReferenceDisposition.RECIPE_MISSING
_FROZEN = FrameReferenceDisposition.RECIPE_FROZEN


@pytest.mark.parametrize(
    ("accept", "refused"),
    [
        ({}, ["unmigrated", "missing", "absent"]),
        ({"unmigrated": _UNMIGRATED}, ["missing", "absent"]),
        ({"unmigrated": _UNMIGRATED, "missing": _MISSING, "absent": _MISSING}, []),
        # The pair broke in another way than the owner accepted.
        ({"unmigrated": _FROZEN, "missing": _MISSING, "absent": _MISSING}, ["unmigrated"]),
        # A pair newly broken in a disposition another pair was accepted in.
        ({"unmigrated": _UNMIGRATED, "missing": _MISSING}, ["absent"]),
    ],
    ids=["none", "one-pair", "every-pair", "other-disposition", "new-pair-same-disposition"],
)
def test_the_run_passes_only_when_every_reference_is_served_or_its_pair_accepted_as_it_is(
    capsys: pytest.CaptureFixture[str],
    accept: dict[str, FrameReferenceDisposition],
    refused: list[str],
):
    stores, presentation, pairs = _rig()
    unmigrated = pairs["served"]
    _at_version_1(stores, unmigrated)
    # A derived pair over a held version with no recipe row.
    missing = ("ops_held", "ocv_held")
    _store_version(stores, *missing, _roles_coverage([]))
    _copy_links(stores, unmigrated, missing)
    named = {"unmigrated": unmigrated, "missing": missing, "absent": pairs["absent"]}
    revisions = presentation.state.component_revisions
    revisions["cmp_a"] = [_revision(1, unmigrated)]
    revisions["cmp_b"] = [_revision(1, missing)]
    revisions["cmp_c"] = [_revision(1, pairs["absent"])]

    code, lines, _ = _references(
        stores,
        presentation,
        accept={named[name]: disposition for name, disposition in accept.items()},
    )

    assert [line["disposition"] for line in lines] == [
        "recipe_unmigrated",
        "recipe_missing",
        "recipe_missing",
    ]
    assert code == (1 if refused else 0)
    summary = json.loads(capsys.readouterr().err)
    assert summary["refused"] == len(refused)
    pair_of = {f"{named[name][0]}@{named[name][1]}": name for name in named}
    assert sorted(pair_of[entry.partition("=")[0]] for entry in summary["accepts_unmatched"]) == [
        name for name in sorted(accept) if name in refused
    ]


def _copy_links(stores: Stores, source: tuple[str, str], target: tuple[str, str]) -> None:
    with stores.store.transaction() as tx:
        for link in tx.fetch_all(
            "SELECT artifact_digest, rendering_key, rendering, media_type "
            "FROM datasets.version_artifact WHERE subject_id = %s AND content_version = %s",
            source,
        ):
            tx.execute(
                "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                "artifact_digest, rendering_key, rendering, media_type) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    *target,
                    link["artifact_digest"],
                    link["rendering_key"],
                    link["rendering"],
                    link["media_type"],
                ),
            )


def test_nothing_to_list_passes_with_zero_totals():
    stores, presentation, _ = _rig()

    code, lines, closing = _references(stores, presentation)

    assert (code, lines, closing["references"]) == (0, [], 0)
    assert set(closing["totals"].values()) == {0}


def _accept(pair: tuple[str, str], disposition: str) -> str:
    return f"{pair[0]}@{pair[1]}={disposition}"


def _wired(
    monkeypatch: pytest.MonkeyPatch, stores: Stores, presentation: FakePresentationStore
) -> None:
    """Point the task's pools at the doubles."""
    monkeypatch.setattr(descriptions, "shared_pool", lambda: "datasets")
    monkeypatch.setattr(restore, "shared_pool", lambda: "datasets")
    monkeypatch.setattr(references, "shared_pool", lambda: "datasets")
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: "datasets")
    monkeypatch.setattr(upkeep, "shared_pool", lambda: "datasets")
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: None)
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)
    monkeypatch.setattr(references, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(presentation_provider, "shared_pool", lambda: "presentation")
    monkeypatch.setattr(presentation_provider, "close_shared_pool", lambda: None)
    monkeypatch.setattr(references, "artifact_objects", lambda: gcs_object_held(stores.gcs))
    stores_by_pool = {"datasets": stores.store, "presentation": presentation}
    monkeypatch.setattr(
        descriptions, "LiveDatasetStore", lambda *, connections: stores_by_pool[connections]
    )
    monkeypatch.setattr(
        restore, "LiveDatasetStore", lambda *, connections: stores_by_pool[connections]
    )
    monkeypatch.setattr(
        references, "LiveDatasetStore", lambda *, connections: stores_by_pool[connections]
    )
    monkeypatch.setattr(
        render_ahead, "LiveDatasetStore", lambda *, connections: stores_by_pool[connections]
    )
    monkeypatch.setattr(
        upkeep, "LiveDatasetStore", lambda *, connections: stores_by_pool[connections]
    )


@pytest.mark.parametrize(
    ("accepted", "code"), [(False, 1), (True, 0)], ids=["no-accept", "accepted"]
)
def test_the_cli_writes_the_lines_to_out_and_exits_on_the_accepted_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
    accepted: bool,
    code: int,
):
    stores, presentation, pairs = _rig(current=True)
    _at_version_1(stores, pairs["served"])
    flags = ["--accept", _accept(pairs["served"], "recipe_unmigrated")] if accepted else []
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    out = tmp_path / "references.jsonl"

    assert main(["list-frame-references", *flags, "--out", str(out)]) == code

    *lines, closing = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["disposition"] for line in lines] == ["recipe_unmigrated"]
    assert closing["totals"]["recipe_unmigrated"] == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    (summary,) = [json.loads(line) for line in captured.err.splitlines()]
    assert summary["refused"] == (1 if code else 0)


def test_the_cli_writes_to_stdout_without_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)

    assert main(["list-frame-references"]) == 0

    captured = capsys.readouterr()
    *lines, closing = [json.loads(line) for line in captured.out.splitlines()]
    assert [line["disposition"] for line in lines] == ["served"]
    assert closing["references"] == 1
    assert json.loads(captured.err)["event"] == "datasets_frame_references_listed"


_LIST = "maintenance/frame-references-20261129T120000Z.jsonl"


def test_a_gs_out_writes_the_whole_list_to_a_new_object(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    _at_version_1(stores, pairs["served"])
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    gcs = FakeGCSClient()
    monkeypatch.setattr(references, "storage_client", lambda: gcs)

    code = main(
        [
            "list-frame-references",
            "--accept",
            _accept(pairs["served"], "recipe_unmigrated"),
            "--out",
            f"gs://working-bucket/{_LIST}",
        ]
    )

    assert code == 0
    bucket = gcs.bucket("working-bucket")
    assert bucket.upload_log == [_LIST]
    *lines, closing = [json.loads(line) for line in bucket.objects[_LIST].decode().splitlines()]
    assert [line["disposition"] for line in lines] == ["recipe_unmigrated"]
    assert closing["references"] == 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "failure",
    [Forbidden("no storage.objects.create"), ServiceUnavailable("backend error")],
    ids=["refused", "unavailable"],
)
def test_a_gs_write_that_fails_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Exception,
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    gcs = FakeGCSClient()
    gcs.bucket("working-bucket").raise_on_next_upload = failure
    monkeypatch.setattr(references, "storage_client", lambda: gcs)

    assert main(["list-frame-references", "--out", f"gs://working-bucket/{_LIST}"]) == 2

    assert gcs.bucket("working-bucket").objects == {}
    events = [json.loads(line)["event"] for line in capsys.readouterr().err.splitlines()]
    assert events == ["datasets_frame_references_listed", "datasets_maintenance_failed"]


def test_a_gs_out_never_overwrites_an_earlier_list(monkeypatch: pytest.MonkeyPatch):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    gcs = FakeGCSClient()
    gcs.bucket("working-bucket").objects[_LIST] = b"earlier"
    monkeypatch.setattr(references, "storage_client", lambda: gcs)

    assert main(["list-frame-references", "--out", f"gs://working-bucket/{_LIST}"]) == 2

    assert gcs.bucket("working-bucket").objects[_LIST] == b"earlier"


def test_a_gs_object_holding_the_same_list_stands_as_the_write(
    monkeypatch: pytest.MonkeyPatch,
):
    """An upload retried after its first attempt landed finds that attempt's object, whose
    checksum is the list's, so the run succeeds without overwriting it."""
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    gcs = FakeGCSClient()
    monkeypatch.setattr(references, "storage_client", lambda: gcs)
    uri = f"gs://working-bucket/{_LIST}"
    assert main(["list-frame-references", "--out", uri]) == 0
    landed = gcs.bucket("working-bucket").objects[_LIST]

    assert main(["list-frame-references", "--out", uri]) == 0

    assert gcs.bucket("working-bucket").objects[_LIST] == landed
    assert gcs.bucket("working-bucket").upload_log == [_LIST]


def test_a_defect_exits_2_with_its_class_and_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)

    def defect(*args: object, **kwargs: object) -> None:
        raise ZeroDivisionError("a defect")

    monkeypatch.setattr(references, "stored_disposition", defect)

    assert main(["list-frame-references"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    failure = json.loads(captured.err)
    assert (failure["event"], failure["error_type"]) == (
        "datasets_maintenance_failed",
        "ZeroDivisionError",
    )
    assert failure["traceback"].startswith("Traceback")
    assert failure["traceback"].endswith("\nZeroDivisionError: a defect")


def test_a_store_failure_writes_no_gs_object(monkeypatch: pytest.MonkeyPatch):
    stores, _, _ = _rig()
    _wired(monkeypatch, stores, cast(FakePresentationStore, _UnreachableStore()))
    gcs = FakeGCSClient()
    monkeypatch.setattr(references, "storage_client", lambda: gcs)

    assert main(["list-frame-references", "--out", f"gs://working-bucket/{_LIST}"]) == 2

    assert gcs.bucket("working-bucket").upload_log == []


def _failure(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """The one `datasets_maintenance_failed` line a run wrote to stderr, having written nothing
    to stdout."""
    captured = capsys.readouterr()
    assert captured.out == ""
    *_, failure = [json.loads(line) for line in captured.err.splitlines()]
    assert (failure["event"], failure["task"]) == (
        "datasets_maintenance_failed",
        "list-frame-references",
    )
    return failure


@pytest.mark.parametrize(
    "flags",
    [
        ["--out", "gs://"],
        ["--out", "gs://working-bucket"],
        ["--out", "gs://working-bucket/dir/"],
        ["--accept", "ops_0000aa@ocv_0000aa=served_later"],
        # A disposition with no pair.
        ["--accept", "recipe_unmigrated"],
        ["--accept", "@ocv_0000aa=recipe_frozen"],
        ["--accept", "ops_0000aa@ocv_0000aa=served"],
        [
            "--accept",
            "ops_0000aa@ocv_0000aa=recipe_frozen",
            "--accept",
            "ops_0000aa@ocv_0000aa=artifact_missing",
        ],
    ],
    ids=[
        "no-bucket",
        "no-object",
        "a-directory",
        "unknown-disposition",
        "disposition-alone",
        "no-spec-id",
        "served",
        "pair-twice",
    ],
)
def test_a_bad_flag_exits_2_with_the_failure_line(
    capsys: pytest.CaptureFixture[str], flags: list[str]
):
    assert main(["list-frame-references", *flags]) == 2

    assert _failure(capsys)["error_type"] == "JobRefusal"


def test_a_local_out_never_overwrites_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    out = tmp_path / "references.jsonl"
    out.write_text("earlier")

    assert main(["list-frame-references", "--out", str(out)]) == 2

    assert out.read_text() == "earlier"
    assert _failure(capsys)["error_type"] == "FileExistsError"


def test_an_existing_local_out_fails_before_the_run_reads_a_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
):
    stores, _, _ = _rig()
    _wired(monkeypatch, stores, cast(FakePresentationStore, _UnreachableStore()))
    out = tmp_path / "references.jsonl"
    out.write_text("earlier")

    assert main(["list-frame-references", "--out", str(out)]) == 2

    assert _failure(capsys)["error_type"] == "FileExistsError"


def test_a_local_copy_that_fails_leaves_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)
    out = tmp_path / "references.jsonl"

    def partial(source: Any, target: Any) -> None:
        target.write(source.read(10))
        raise OSError("disk full")

    monkeypatch.setattr(references.shutil, "copyfileobj", partial)

    assert main(["list-frame-references", "--out", str(out)]) == 2

    assert not out.exists()
    assert _failure(capsys)["error_type"] == "OSError"


def test_a_recipe_body_that_is_no_recipe_is_listed_frozen_and_the_run_goes_on():
    stores, presentation, pairs = _rig()
    malformed = pairs["served"]
    _store_recipe(stores, *malformed, {**_recipe(stores, malformed), "roots": ["root"]})
    revisions = presentation.state.component_revisions
    revisions["cmp_a"] = [_revision(1, malformed)]
    revisions["cmp_b"] = [_revision(1, pairs["dataset"])]

    code, lines, closing = _references(stores, presentation)

    assert [line["disposition"] for line in lines] == ["recipe_frozen", "served"]
    assert (code, closing["references"]) == (1, 2)


def test_a_missing_database_setting_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.delenv("DATASET_STORE_RUNTIME_DB_USER", raising=False)

    assert main(["list-frame-references"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    failure = json.loads(captured.err)
    assert (failure["event"], failure["task"]) == (
        "datasets_maintenance_failed",
        "list-frame-references",
    )


class _UnreachableStore:
    """A store whose every transaction fails as the driver does on a lost connection."""

    @contextlib.contextmanager
    def transaction(self, *, deadline: float | None = None) -> Iterator[None]:
        raise pg8000.exceptions.InterfaceError("network error")
        yield


def test_a_store_failure_exits_2_and_writes_no_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, _, _ = _rig()
    _wired(monkeypatch, stores, cast(FakePresentationStore, _UnreachableStore()))

    assert main(["list-frame-references"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["event"] == "datasets_maintenance_failed"


# The exceptions of the reference gate job, as its definition in dfo-infra sets them: the
# `--accept` form, one entry per pair, separated by any whitespace.
_GATE_ACCEPTS = (
    "ops_3f9a1c2e@ocv_77d0b2a1=recipe_frozen\n"
    "  ops_5b21e9f0@ocv_0c4e8d13=artifact_missing ops_9d4c7a6b@ocv_e2f1a5c8=recipe_unmigrated"
)


def test_the_gates_exceptions_read_one_pair_and_disposition_per_entry():
    assert reference_gate_accepts(_GATE_ACCEPTS) == {
        ("ops_3f9a1c2e", "ocv_77d0b2a1"): FrameReferenceDisposition.RECIPE_FROZEN,
        ("ops_5b21e9f0", "ocv_0c4e8d13"): FrameReferenceDisposition.ARTIFACT_MISSING,
        ("ops_9d4c7a6b", "ocv_e2f1a5c8"): FrameReferenceDisposition.RECIPE_UNMIGRATED,
    }
    assert reference_gate_accepts(" \n ") == {}


def _gate(
    monkeypatch: pytest.MonkeyPatch,
    stores: Stores,
    presentation: FakePresentationStore,
    accepts: str | None,
    accepts_uri: str | None = None,
) -> int:
    _wired(monkeypatch, stores, presentation)
    for name, value in (
        (REFERENCE_GATE_ACCEPTS, accepts),
        (REFERENCE_GATE_ACCEPTS_URI, accepts_uri),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    return main(["reference-gate"])


def _gate_lines(
    capsys: pytest.CaptureFixture[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    captured = capsys.readouterr()
    return (
        [json.loads(line) for line in captured.out.splitlines()],
        [json.loads(line) for line in captured.err.splitlines()],
    )


@pytest.mark.parametrize(
    ("accepted", "code"), [(False, 1), (True, 0)], ids=["no-exception", "excepted"]
)
def test_the_gate_reads_its_exceptions_from_the_jobs_environment(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    accepted: bool,
    code: int,
):
    stores, presentation, pairs = _rig(current=True)
    _at_version_1(stores, pairs["served"])
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    accepts = _accept(pairs["served"], "recipe_unmigrated") if accepted else None

    assert _gate(monkeypatch, stores, presentation, accepts) == code

    out, err = _gate_lines(capsys)
    *lines, closing = out
    assert [line["disposition"] for line in lines] == ["recipe_unmigrated"]
    assert closing["references"] == 1
    listed, *unswept, gate = err
    assert listed["event"] == "datasets_frame_references_listed"
    assert [line["event"] for line in unswept] == (
        [] if accepted else ["datasets_reference_gate_unswept"]
    )
    assert (gate["event"], gate["unswept"], gate["unswept_refused"]) == (
        "datasets_reference_gate",
        1,
        0 if accepted else 1,
    )


@pytest.mark.parametrize(
    ("accepts", "code"),
    [
        (None, 1),
        ("ops_00001e@ocv_00001e=recipe_unmigrated", 0),
        ("ops_00001e@ocv_00001e=recipe_frozen", 1),
    ],
    ids=["no-exception", "excepted-unmigrated", "excepted-in-another-disposition"],
)
def test_the_gate_refuses_an_unswept_row_no_card_draws(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    accepts: str | None,
    code: int,
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    # A version 1 row a writer stored after the last sweep, drawn by no card or share.
    _store_recipe(
        stores,
        "ops_00001e",
        "ocv_00001e",
        {**_recipe(stores, pairs["served"]), "schema_version": 1, "replay_key": "loose"},
    )

    assert _gate(monkeypatch, stores, presentation, accepts) == code

    out, err = _gate_lines(capsys)
    assert [line["disposition"] for line in out[:-1]] == ["served"]
    *_, gate = err
    assert (gate["references_passed"], gate["unswept"]) == (True, 1)
    refused = [
        (line["spec_id"], line["content_version"])
        for line in err
        if line["event"] == "datasets_reference_gate_unswept"
    ]
    assert refused == ([] if code == 0 else [("ops_00001e", "ocv_00001e")])


def test_the_gate_refuses_a_version_1_row_the_recipe_store_wrote_as_sent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """A write the sweep's rewrite cannot bring to version 2 (a scoped root it cannot prove) is
    stored at version 1 and logged, and that row is one the gate fails on."""
    stores, presentation, pairs = _rig(current=True)
    pair = pairs["served"]
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pair)]
    recipe = _recipe(stores, pair)
    scoped = [
        {**root, "scope": {"entities": {"observationAbout": ["a"]}}} for root in recipe["roots"]
    ]
    body = {**recipe, "schema_version": 1, "roots": scoped}
    normal_form_hash, replay_key = recipe_hashes(body)
    _drop_recipe(stores, pair)

    written = stores.recipe_store.write_recipe(
        RecipeRecord(
            spec_id=pair[0],
            content_version=pair[1],
            normal_form_hash=normal_form_hash,
            replay_key=replay_key,
            body={**body, "normal_form_hash": normal_form_hash, "replay_key": replay_key},
        )
    )

    assert written.created
    assert _recipe(stores, pair)["schema_version"] == 1
    assert _gate(monkeypatch, stores, presentation, None) == 1
    *_, gate = _gate_lines(capsys)[1]
    assert (gate["unswept"], gate["unswept_refused"]) == (1, 1)


def test_unswept_rows_are_read_a_page_at_a_time_with_none_repeated_or_dropped():
    stores, _, pairs = _rig()
    body = {**_recipe(stores, pairs["served"]), "schema_version": 1}
    loose = [(f"ops_loose_{n}", f"ocv_loose_{n}") for n in range(5)]
    for n, pair in enumerate(loose):
        _store_recipe(stores, *pair, {**body, "replay_key": f"loose-{n}"})
    _at_version_1(stores, pairs["served"])
    whole = references.unswept_recipes(stores.store)

    assert sorted(whole) == sorted([*loose, pairs["served"]])
    assert references.unswept_recipes(stores.store, page_size=2) == whole


def test_the_gate_passes_over_swept_and_frozen_rows(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    frozen = {**_recipe(stores, pairs["served"]), "schema_version": 1, "replay_key": "frozen"}
    _store_recipe(stores, "ops_frozen", "ocv_frozen", {**frozen, "frozen": "basis_undetermined"})

    assert _gate(monkeypatch, stores, presentation, None) == 0

    *_, gate = _gate_lines(capsys)[1]
    assert (gate["unswept"], gate["unswept_refused"]) == (0, 0)


@pytest.mark.parametrize(
    "accepts", ["recipe_frozen", "ops_0000aa@ocv_0000aa=served"], ids=["bare", "served"]
)
def test_a_malformed_gate_exception_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], accepts: str
):
    stores, presentation, _ = _rig(current=True)

    assert _gate(monkeypatch, stores, presentation, accepts) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    *_, failure = [json.loads(line) for line in captured.err.splitlines()]
    assert (failure["task"], failure["error_type"]) == ("reference-gate", "JobRefusal")


_ACCEPTS_OBJECT = "reference-gate/accepts-20261202T120000Z.txt"
_ACCEPTS_UNPINNED = f"gs://pinned-bucket/{_ACCEPTS_OBJECT}"


def _held_accepts(monkeypatch: pytest.MonkeyPatch, held: bytes) -> tuple[FakeGCSClient, str]:
    """Upload `held` as the accepts object of a fake pinned bucket the task reads, and return
    the client and the URI pinning the object's generation."""
    gcs = FakeGCSClient()
    bucket = gcs.bucket("pinned-bucket")
    bucket.blob(_ACCEPTS_OBJECT).upload_from_string(held)
    monkeypatch.setattr(references, "storage_client", lambda: gcs)
    return gcs, f"{_ACCEPTS_UNPINNED}#{bucket.generations[_ACCEPTS_OBJECT]}"


_LOOSE_A_PAIR = ("ops_0000aa", "ocv_0000aa")
_LOOSE_B_PAIR = ("ops_0000bb", "ocv_0000bb")
_LOOSE_A = _accept(_LOOSE_A_PAIR, "recipe_unmigrated")
_LOOSE_B = _accept(_LOOSE_B_PAIR, "recipe_unmigrated")


def _two_unswept_rows(
    stores: Stores, presentation: FakePresentationStore, pairs: dict[str, tuple[str, str]]
) -> None:
    """Version 1 rows `_LOOSE_A_PAIR` and `_LOOSE_B_PAIR`, stored after the last sweep and
    drawn by no card, beside one card on the served pair."""
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    body = {**_recipe(stores, pairs["served"]), "schema_version": 1}
    for pair in (_LOOSE_A_PAIR, _LOOSE_B_PAIR):
        _store_recipe(stores, *pair, {**body, "replay_key": pair[0]})


@pytest.mark.parametrize(
    ("accepts", "held", "code", "counts"),
    [
        (_LOOSE_A, f"{_LOOSE_B}\n", 0, (1, 1)),
        (
            None,
            f"# owner accepted, ticket 41\n{_LOOSE_A}\n\n  # and this one\n{_LOOSE_B}\n",
            0,
            (0, 2),
        ),
        (None, f"# written on Windows\r\n{_LOOSE_A}\r\n{_LOOSE_B}\r\n", 0, (0, 2)),
        (f"{_LOOSE_A} {_LOOSE_B}", f"{_LOOSE_B}\n", 0, (2, 1)),
        (_LOOSE_A, "# nothing accepted yet\n", 1, (1, 0)),
        (_LOOSE_A, None, 1, None),
    ],
    ids=["union", "comments-and-newlines", "crlf", "named-in-both", "comments-alone", "no-uri"],
)
def test_the_gate_accepts_the_union_of_its_environment_and_its_object(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    accepts: str | None,
    held: str | None,
    code: int,
    counts: tuple[int, int] | None,
):
    stores, presentation, pairs = _rig(current=True)
    _two_unswept_rows(stores, presentation, pairs)
    uri = None
    if held is None:

        def no_client() -> object:
            raise AssertionError("an unset URI reads no object")

        monkeypatch.setattr(references, "storage_client", no_client)
    else:
        _, uri = _held_accepts(monkeypatch, held.encode())

    assert _gate(monkeypatch, stores, presentation, accepts, uri) == code

    _, err = _gate_lines(capsys)
    read = [line for line in err if line["event"] == "datasets_reference_gate_accepts"]
    if held is None:
        assert read == []
    else:
        (line,) = read
        assert (line["uri"], line["from_environment"], line["from_object"]) == (uri, *counts)
        assert line["generation"] == int(uri.rpartition("#")[2])
        assert line["sha256"] == hashlib.sha256(held.encode()).hexdigest()
    *_, gate = err
    assert (gate["unswept"], gate["unswept_refused"]) == (2, 0 if code == 0 else 1)


def _refuses_before_judging(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """The one line a gate run that failed before judging anything wrote: no listing on
    stdout and no line but its `datasets_maintenance_failed` on stderr."""
    captured = capsys.readouterr()
    assert captured.out == ""
    (failure,) = [json.loads(line) for line in captured.err.splitlines()]
    assert (failure["event"], failure["task"]) == ("datasets_maintenance_failed", "reference-gate")
    return failure


@pytest.mark.parametrize(
    ("uri", "error_type", "reason"),
    [
        (f"{_ACCEPTS_UNPINNED}#7", "ReferenceGateAcceptsUnreadable", "NotFound"),
        (_ACCEPTS_UNPINNED, "JobRefusal", "pins no generation"),
        (f"{_ACCEPTS_UNPINNED}#", "JobRefusal", "pins no generation"),
        (f"{_ACCEPTS_UNPINNED}#latest", "JobRefusal", "pins no generation"),
        ("gs://pinned-bucket#7", "JobRefusal", "names no gs://bucket/object"),
        ("/tmp/accepts.txt#7", "JobRefusal", "names no gs://bucket/object"),
    ],
    ids=["missing", "unpinned", "empty-generation", "named-generation", "no-object", "not-gs"],
)
def test_an_unreadable_or_unpinned_accepts_object_fails_the_gate_closed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    uri: str,
    error_type: str,
    reason: str,
):
    stores, presentation, _ = _rig(current=True)
    gcs = FakeGCSClient()
    monkeypatch.setattr(references, "storage_client", lambda: gcs)

    assert _gate(monkeypatch, stores, presentation, None, uri) == 2

    failure = _refuses_before_judging(capsys)
    assert uri in failure["error"]
    assert failure["error_type"] == error_type
    assert reason in failure["error"]


def test_an_accepts_object_rewritten_since_the_uri_pinned_it_fails_the_gate_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, _ = _rig(current=True)
    gcs, uri = _held_accepts(monkeypatch, f"{_LOOSE_A}\n".encode())
    gcs.bucket("pinned-bucket").blob(_ACCEPTS_OBJECT).upload_from_string(
        f"{_LOOSE_A}\n{_LOOSE_B}\n".encode()
    )

    assert _gate(monkeypatch, stores, presentation, None, uri) == 2

    failure = _refuses_before_judging(capsys)
    assert uri in failure["error"]
    assert (failure["error_type"], "NotFound" in failure["error"]) == (
        "ReferenceGateAcceptsUnreadable",
        True,
    )


@pytest.mark.parametrize(
    ("held", "error_type", "reason"),
    [
        (b"\xff\xfe not text", "ReferenceGateAcceptsUnreadable", "UnicodeDecodeError"),
        (None, "ReferenceGateAcceptsUnreadable", "Forbidden"),
    ],
    ids=["not-utf-8", "refused"],
)
def test_an_accepts_object_the_gate_cannot_read_fails_it_closed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    held: bytes | None,
    error_type: str,
    reason: str,
):
    stores, presentation, _ = _rig(current=True)
    _, uri = _held_accepts(monkeypatch, held or _LOOSE_A.encode())
    if held is None:

        def refused(self: FakeGCSBlob) -> bytes:
            raise Forbidden("no storage.objects.get")

        monkeypatch.setattr(FakeGCSBlob, "download_as_bytes", refused)

    assert _gate(monkeypatch, stores, presentation, None, uri) == 2

    failure = _refuses_before_judging(capsys)
    assert uri in failure["error"]
    assert reason in failure["error"]
    assert failure["error_type"] == error_type


_SEPARATORS = [
    "\r",
    "\u00a0",
    "\u3000",
    "\u200b",
    "\u202e",
    "\u2066",
    "\u2028",
    "\u2029",
    "\x85",
    "\x0b",
    "\x0c",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x00",
    "\x7f",
]


@pytest.mark.parametrize("source", ["environment", "object"])
@pytest.mark.parametrize(
    ("text", "named"),
    [
        (f"{_LOOSE_A[: -len('recipe_unmigrated')]}served_later", "=served_later'"),
        ("recipe_frozen", "'recipe_frozen'"),
        (f"{_LOOSE_A}\n{_LOOSE_A}", "ops_0000aa@ocv_0000aa twice"),
        (f"{_LOOSE_A} # owner accepted", "'#'"),
        (f"{_LOOSE_A}# owner accepted", f"'{_LOOSE_A}#'"),
        (f"--accept={_LOOSE_A}", f"'--accept={_LOOSE_A}'"),
        (f"{_LOOSE_A},{_LOOSE_B}", f"'{_LOOSE_A},{_LOOSE_B}'"),
        ("ops_0000aa@x@ocv_0000aa=recipe_frozen", "'ops_0000aa@x@ocv_0000aa=recipe_frozen'"),
        ("ops_0000aa@ocv_0000aa=x=recipe_frozen", "'ops_0000aa@ocv_0000aa=x=recipe_frozen'"),
        ("ops_0000aa#1@ocv_0000aa=recipe_frozen", "'ops_0000aa#1@ocv_0000aa=recipe_frozen'"),
        ("-ops_0000aa@ocv_0000aa=recipe_frozen", "'-ops_0000aa@ocv_0000aa=recipe_frozen'"),
        ("ops_0000aa@-ocv_0000aa=recipe_frozen", "'ops_0000aa@-ocv_0000aa=recipe_frozen'"),
        (f"\ufeff{_LOOSE_A}", "U+FEFF at line 1 column 1"),
        (f"{_LOOSE_A} \r{_LOOSE_B}", f"U+000D at line 1 column {len(_LOOSE_A) + 2}"),
        (f"# owner accepted\u202e\n{_LOOSE_A}", "U+202E at line 1 column 17"),
        (
            f"spec_{'0' * 32}@ocv_0000aa=artifact_missing",
            f"'spec_{'0' * 32}@ocv_0000aa=artifact_missing'",
        ),
        (
            f"ops_0000aa@cv_{'0' * 32}=recipe_frozen",
            f"'ops_0000aa@cv_{'0' * 32}=recipe_frozen'",
        ),
        *[
            (
                f"{_LOOSE_A}\n{_LOOSE_B}{separator}",
                f"U+{ord(separator):04X} at line 2 column {len(_LOOSE_B) + 1}",
            )
            for separator in _SEPARATORS
        ],
    ],
    ids=[
        "unknown-disposition",
        "disposition-alone",
        "pair-twice",
        "inline-comment",
        "inline-comment-unspaced",
        "flag-form",
        "comma-joined",
        "at-in-content-version",
        "equals-in-content-version",
        "hash-in-spec-id",
        "dash-before-spec-id",
        "dash-before-content-version",
        "bom",
        "lone-carriage-return",
        "in-a-comment",
        "spec-id-with-ocv",
        "ops-id-with-cv",
        *[f"U+{ord(separator):04X}" for separator in _SEPARATORS],
    ],
)
def test_a_malformed_exception_fails_the_gate_closed_naming_the_entry(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    source: str,
    text: str,
    named: str,
):
    if source == "environment" and "\x00" in text:
        pytest.skip("an environment variable cannot hold U+0000")
    stores, presentation, _ = _rig(current=True)
    if source == "environment":
        accepts, uri, where = text, None, REFERENCE_GATE_ACCEPTS
    else:
        _, uri = _held_accepts(monkeypatch, text.encode())
        accepts, where = None, uri

    assert _gate(monkeypatch, stores, presentation, accepts, uri) == 2

    failure = _refuses_before_judging(capsys)
    assert where in failure["error"]
    assert named in failure["error"]
    assert failure["error_type"] == "JobRefusal"


def test_a_pair_the_two_sources_accept_otherwise_fails_the_gate_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, _ = _rig(current=True)
    _, uri = _held_accepts(monkeypatch, b"ops_0000aa@ocv_0000aa=recipe_frozen\n")

    assert _gate(monkeypatch, stores, presentation, _LOOSE_A, uri) == 2

    failure = _refuses_before_judging(capsys)
    assert uri in failure["error"]
    assert "ops_0000aa@ocv_0000aa" in failure["error"]
    assert failure["error_type"] == "JobRefusal"


def test_the_gate_takes_no_argument():
    with pytest.raises(SystemExit) as exited:
        main(["reference-gate", "--accept", "ops_0000aa@ocv_0000aa=recipe_frozen"])

    assert exited.value.code == 2
