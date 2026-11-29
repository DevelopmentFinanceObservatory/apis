"""`maintenance list-frame-references`: every card head and live share slot drawing a frame,
each with the one disposition its pair takes in the SQLite dataset store double, read from the
Presentation store fake a page at a time."""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pg8000.exceptions
import pytest
from google.api_core.exceptions import Forbidden, ServiceUnavailable

from datasets_api import maintenance
from datasets_api.maintenance import (
    FrameReferenceDisposition,
    RecipeBodyUnreadable,
    frame_disposition,
    main,
    run_list_frame_references,
)
from presentation_store import provider as presentation_provider
from tests.artifact_store.conftest import FakeGCSClient
from tests.presentation_store.conftest import FakePresentationStore

from ._analysis_doubles import Stores
from .test_normalise_recipes import _analysed, _roles_coverage, _store_recipe, _store_version

_DATASET = "spec_aid_dataset"
_DATASET_V = "cv_aid_dataset"
_ABSENT = ("ops_absent", "ocv_absent")
# Past the working tier's retention, so the analysed frame's working links age out.
_AGED = timedelta(days=400)

_CARD_KEYS = {"kind", "id", "revision", "spec_id", "content_version", "disposition"}
_SHARE_KEYS = _CARD_KEYS | {"slot"}


def _derived(stores: Stores) -> tuple[str, str]:
    """The pair of a derived frame the analysis route stored, with its version 2 recipe."""
    row = _analysed(stores)
    return row["subject_id"], row["content_version"]


def _hold_dataset(stores: Stores, derived: tuple[str, str]) -> tuple[str, str]:
    """Record a dataset version linking the derived frame's stored files, so a tier holds its
    frame."""
    _store_version(stores, _DATASET, _DATASET_V, _roles_coverage([]))
    _copy_links(stores, derived, (_DATASET, _DATASET_V))
    return _DATASET, _DATASET_V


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


_Change = Callable[[Stores, tuple[str, str]], None]


@pytest.mark.parametrize(
    ("changes", "aged", "expected"),
    [
        ([_unchanged], False, "served"),
        # A derived refresh computes the recipe again and reads no stored frame of the pair.
        ([_unchanged], True, "served"),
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

    disposition = frame_disposition(stores.store, spec_id=pair[0], content_version=pair[1], now=now)

    assert disposition == FrameReferenceDisposition(expected)


@pytest.mark.parametrize(
    ("roots", "error_type"),
    [(None, "KeyError"), (["root"], "AttributeError"), (7, "TypeError")],
    ids=["no-roots", "root-not-a-mapping", "roots-not-a-list"],
)
def test_a_version_2_body_that_is_no_recipe_names_its_pair_and_error(
    roots: object, error_type: str
):
    stores = Stores()
    pair = _derived(stores)
    recipe = {key: value for key, value in _recipe(stores, pair).items() if key != "roots"}
    _store_recipe(stores, *pair, recipe if roots is None else {**recipe, "roots": roots})

    with pytest.raises(RecipeBodyUnreadable) as unreadable:
        frame_disposition(stores.store, spec_id=pair[0], content_version=pair[1], now=stores.now)

    assert (
        unreadable.value.spec_id,
        unreadable.value.content_version,
        unreadable.value.error_type,
    ) == (*pair, error_type)


def test_the_declaration_order_is_the_documented_precedence():
    assert [disposition.value for disposition in FrameReferenceDisposition] == [
        "artifact_missing",
        "recipe_missing",
        "recipe_frozen",
        "recipe_unmigrated",
        "served",
    ]


_COLLAPSE_V = "cv_aid_dataset_summed"


def _hold_collapse(stores: Stores, dataset: tuple[str, str]) -> tuple[str, str]:
    """Record a collapse of the dataset version linking the same files."""
    collapse = (_DATASET, _COLLAPSE_V)
    _store_version(stores, *collapse, _roles_coverage([]), base=dataset[1])
    _copy_links(stores, dataset, collapse)
    return collapse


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
        # A card's load refuses a frame past working retention as expired.
        (None, True, "artifact_missing"),
        ("unlinked", False, "artifact_missing"),
        ("revoked", False, "artifact_missing"),
        ("base-revoked", False, "artifact_missing"),
    ],
    ids=["held", "aged-out", "unlinked", "revoked", "base-revoked"],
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
    now = stores.now + _AGED if aged else stores.now

    assert frame_disposition(
        stores.store, spec_id=pair[0], content_version=pair[1], now=now
    ) == FrameReferenceDisposition(expected)


def test_a_pair_no_version_row_holds_is_missing():
    stores = Stores()

    assert (
        frame_disposition(
            stores.store, spec_id=_ABSENT[0], content_version=_ABSENT[1], now=stores.now
        )
        is FrameReferenceDisposition.ARTIFACT_MISSING
    )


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
        **{"accept": (), **options},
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
            "disposition": "artifact_missing",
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
            "artifact_missing": 1,
            "recipe_missing": 0,
            "recipe_unmigrated": 0,
            "recipe_frozen": 0,
            "served": 4,
        },
        "references": 5,
    }
    assert code == 1
    (summary,) = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert summary["event"] == "datasets_frame_references_listed"
    assert (summary["severity"], summary["references"], summary["refused"]) == ("ERROR", 5, 1)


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


@pytest.mark.parametrize(
    ("accept", "code"),
    [
        ((), 1),
        ((FrameReferenceDisposition.RECIPE_UNMIGRATED,), 1),
        (
            (FrameReferenceDisposition.RECIPE_UNMIGRATED, FrameReferenceDisposition.RECIPE_MISSING),
            0,
        ),
    ],
    ids=["none", "one-of-two", "both"],
)
def test_the_run_passes_only_when_every_reference_is_served_or_accepted(
    accept: tuple[FrameReferenceDisposition, ...], code: int
):
    stores, presentation, pairs = _rig()
    unmigrated = pairs["served"]
    _at_version_1(stores, unmigrated)
    # A derived pair over a held version with no recipe row.
    missing = ("ops_held", "ocv_held")
    _store_version(stores, *missing, _roles_coverage([]))
    _copy_links(stores, unmigrated, missing)
    revisions = presentation.state.component_revisions
    revisions["cmp_a"] = [_revision(1, unmigrated)]
    revisions["cmp_b"] = [_revision(1, missing)]

    result, lines, _ = _references(stores, presentation, accept=accept)

    assert [line["disposition"] for line in lines] == ["recipe_unmigrated", "recipe_missing"]
    assert result == code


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


def _wired(
    monkeypatch: pytest.MonkeyPatch, stores: Stores, presentation: FakePresentationStore
) -> None:
    """Point the task's pools at the doubles."""
    monkeypatch.setattr(maintenance, "shared_pool", lambda: "datasets")
    monkeypatch.setattr(maintenance, "close_shared_pool", lambda: None)
    monkeypatch.setattr(presentation_provider, "shared_pool", lambda: "presentation")
    monkeypatch.setattr(presentation_provider, "close_shared_pool", lambda: None)
    stores_by_pool = {"datasets": stores.store, "presentation": presentation}
    monkeypatch.setattr(
        maintenance, "LiveDatasetStore", lambda *, connections: stores_by_pool[connections]
    )


@pytest.mark.parametrize(
    ("flags", "code"),
    [([], 1), (["--accept", "recipe_unmigrated"], 0)],
    ids=["no-accept", "accepted"],
)
def test_the_cli_writes_the_lines_to_out_and_exits_on_the_accepted_set(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    code: int,
):
    stores, presentation, pairs = _rig(current=True)
    _at_version_1(stores, pairs["served"])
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
    monkeypatch.setattr(maintenance, "_storage_client", lambda: gcs)

    code = main(
        [
            "list-frame-references",
            "--accept",
            "recipe_unmigrated",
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
    monkeypatch.setattr(maintenance, "_storage_client", lambda: gcs)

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
    monkeypatch.setattr(maintenance, "_storage_client", lambda: gcs)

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
    monkeypatch.setattr(maintenance, "_storage_client", lambda: gcs)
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

    monkeypatch.setattr(maintenance, "frame_disposition", defect)

    assert main(["list-frame-references"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    failure = json.loads(captured.err)
    assert (failure["event"], failure["error_type"]) == (
        "datasets_maintenance_failed",
        "ZeroDivisionError",
    )
    assert "ZeroDivisionError: a defect" in failure["traceback"]


def test_a_store_failure_writes_no_gs_object(monkeypatch: pytest.MonkeyPatch):
    stores, _, _ = _rig()
    _wired(monkeypatch, stores, cast(FakePresentationStore, _UnreachableStore()))
    gcs = FakeGCSClient()
    monkeypatch.setattr(maintenance, "_storage_client", lambda: gcs)

    assert main(["list-frame-references", "--out", f"gs://working-bucket/{_LIST}"]) == 2

    assert gcs.bucket("working-bucket").upload_log == []


@pytest.mark.parametrize("uri", ["gs://", "gs://working-bucket", "gs://working-bucket/dir/"])
def test_a_gs_uri_naming_no_object_is_refused_as_a_setting_error(uri: str):
    with pytest.raises(SystemExit) as refused:
        main(["list-frame-references", "--out", uri])

    assert refused.value.code == 2


def test_an_unreadable_recipe_body_exits_2_naming_its_pair(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    stores, presentation, pairs = _rig(current=True)
    recipe = _recipe(stores, pairs["served"])
    _store_recipe(stores, *pairs["served"], {**recipe, "roots": ["root"]})
    presentation.state.component_revisions["cmp_a"] = [_revision(1, pairs["served"])]
    _wired(monkeypatch, stores, presentation)

    assert main(["list-frame-references"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    failure = json.loads(captured.err)
    assert {
        key: failure[key] for key in ("event", "task", "spec_id", "content_version", "error_type")
    } == {
        "event": "datasets_maintenance_failed",
        "task": "list-frame-references",
        "spec_id": pairs["served"][0],
        "content_version": pairs["served"][1],
        "error_type": "AttributeError",
    }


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
    def transaction(self) -> Iterator[None]:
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


def test_an_unknown_disposition_is_refused_as_a_setting_error():
    with pytest.raises(SystemExit) as refused:
        main(["list-frame-references", "--accept", "served_later"])

    assert refused.value.code == 2
