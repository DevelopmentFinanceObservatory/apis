# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a takedown closes and what it names where a digest settles nothing: an empty frame, a sum,
an analysis, a cut whose record does not say that it is one, and a repeat after the daily delete."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.serving.builds.expiry import delete_unused_definitions
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.database import dataset_blocks, v2_versions
from dfo_apis.stores.dataset_records.snapshot import FrameLineage
from tests.apis.datasets.serving.builds.test_build_live import _built_facts, _sql
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _count_rows,
    _describe,
    _v1_record,
)
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _publish,
    buckets,  # noqa: F401 (fixture)
    command,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_unmapped_takedown_live import (
    _CORRECTED,
    _CUT,
    _CUT_ROWS,
    _NOT_IMPORTED,
    _OPEN,
    _OPEN_TWICE,
    _PINNED,
    _ROWS,
    _V1,
    _api_build,
    _both_totals,
    _cv,
    _ids,
    _line,
    _posted,
    _recorded,
    _v2_dataset,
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

_SUM = "e" * 64
_GROUPING = mint_content_version(frame_sha256=_SUM)
_SOUND = mint_content_version(frame_sha256=_CORRECTED)
_SUMS, _FIRST, _SECOND = "spec_" + "5" * 32, "cv_" + "5" * 32, "cv_" + "6" * 32
_ANALYSIS = "ops_" + "a" * 32


@pytest.fixture
def publish(store, jobs, buckets) -> Callable[..., str]:
    """Publish the version of a v2 dataset with some rows, derived from `of` when given."""

    def run(
        dataset: str, rows: str, *, count: int = 1, version: str = "", of: str | None = None
    ) -> str:
        version = version or _cv(dataset, rows)
        _v2_dataset(dataset)
        facts = _built_facts()
        facts |= {"rows_sha256": rows, "coverage": {**facts["coverage"], "rows": count}}
        _publish(store, jobs, buckets, dataset, version, facts=facts)
        _describe(version)
        if of is not None:
            _sql(
                "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
                json.dumps({"base": of}),
                version,
            )
        return version

    return run


def _record(store, dataset: str, rows: str, **fields: Any) -> str:
    """Record a v1 version of `dataset` with `rows`, and return the name a takedown gives it."""
    version = mint_content_version(frame_sha256=rows)
    base = fields.pop("base", None)
    LiveVersionRecordWriter(store=store).record_version(
        replace(_v1_record(dataset, version, base=base), frame_sha256=rows, **fields)
    )
    _count_rows()
    return f"{dataset}@{version}"


def _analysis(store, version: str, of: tuple[str, str]) -> str:
    """Record a frame of `_ANALYSIS` with the digest `_SUM`, computed from the v1 version `of`."""
    LiveVersionRecordWriter(store=store).record_version(
        replace(
            _v1_record(_ANALYSIS, version),
            frame_sha256=_SUM,
            facts=FrameLineage(input_content_versions=[of[1]]),
            recipe_roots=(of,),
        )
    )
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, 'n', substr(%s, 5, 3), %s::jsonb, now())",
        _ANALYSIS,
        version,
        version,
        json.dumps({"roots": [{"dataset": {"spec_id": of[0], "content_version": of[1]}}]}),
    )
    return f"{_ANALYSIS}@{version}"


def _bind(old: str, new: str, *, kind: str = "spec_v1") -> None:
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) VALUES (%s, %s, %s, 'single')",
        old,
        new,
        kind,
    )


def _pin(old: str, dataset: str, version: str) -> None:
    """Bind the v1 version named `old` to `version` of the v2 `dataset`."""
    _sql(
        "INSERT INTO datasets.pinned_version_map "
        "(old_dataset, old_version, dataset_id, new_version, support) "
        "VALUES (%s, %s, %s, %s, 'single')",
        *old.split("@"),
        dataset,
        version,
    )


def _revoked() -> set[str]:
    return {
        f"{dataset}@{version}"
        for dataset, version in _sql(
            "SELECT subject_id, content_version FROM datasets.version_revocation"
        )
    }


def _withdrawn(version: str) -> bool:
    return bool(_sql("SELECT 1 FROM datasets.withdrawal WHERE version_id = %s", version))


@pytest.mark.parametrize("rows", [0, 1])
def test_an_empty_frame_closes_no_version_of_another_source(
    store,
    buckets,
    command,
    publish,
    rows,
):
    """The v1 definition can have the dataset taken down if it reads another source. Equal rows say
    that it did, and an empty frame says nothing."""
    ids, dataset = _ids(_OPEN), _posted(store, _OPEN)
    other = min(ids.possible - ids.imported)
    _recorded(store, dataset, rows=rows)
    version = publish(other, _ROWS, count=rows)
    name = f"{dataset}@{_V1}"

    status, lines = command(buckets, version)

    taken = _line(lines, "datasets_version_taken_down")
    if rows:
        assert (status, taken["standing_versions"], _revoked()) == (0, {}, {name})
    else:
        assert (status, taken["standing_versions"], _revoked()) == (0, {}, set())
    # A build after the takedown is judged in the same way.
    later = _api_build(store, _posted(store, _OPEN_TWICE), _ROWS)
    assert (later.state.revocation is not None) == bool(rows)


def test_a_derived_dataset_an_analysis_maps_to_is_taken_down(
    store,
    buckets,
    command,
    publish,
):
    datasets = _both_totals(_OPEN)
    root = publish(datasets["kept"], _ROWS)
    sound = publish(datasets["kept"], _CORRECTED)
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    publish(_SUMS, "f" * 64, version=_SECOND, of=sound)
    _bind(_ANALYSIS, _SUMS, kind="ops")

    for dry_run in (True, False):
        status, lines = command(buckets, root, dry_run=dry_run)
        assert status == 0
        assert not [line for line in lines if "other_versions_unread" in line]

    assert (_withdrawn(root), _withdrawn(_FIRST), _withdrawn(_SECOND)) == (True, True, False)


@pytest.mark.parametrize("mapped", [False, True])
def test_a_grouping_mapped_to_a_derived_version_hides_no_other_version(
    store,
    buckets,
    command,
    publish,
    mapped,
):
    """The base of the cut has the withdrawn rows, whether or not a row of the version map binds the
    grouping of the cut to a version derived from the one taken down."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _bind(dataset, datasets["kept"])
    base = _record(store, dataset, _ROWS)
    cut = _record(store, dataset, _CUT_ROWS, base=_V1)
    grouping = _record(store, dataset, _SUM, base=_CUT, frame_summed=True)
    root = publish(datasets["left_out"], _CUT_ROWS)
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    if mapped:
        _pin(grouping, _SUMS, _FIRST)

    for _ in range(2):
        status, lines = command(buckets, root, accept_standing=[dataset])

        taken = _line(lines, "datasets_version_taken_down")
        assert (status, taken["standing_versions"]) == (4, {base: "uncut_base"})
        assert _revoked() == {cut, grouping}
        assert _sql("SELECT 1 FROM datasets.dataset_block WHERE dataset_id = %s", dataset)


@pytest.mark.parametrize("named", ["base", "derived"])
@pytest.mark.parametrize("mapped", [False, True])
def test_an_equal_sum_closes_nothing_and_is_named(
    store,
    buckets,
    command,
    publish,
    named,
    mapped,
):
    """A grouping, a derived version and an analysis of sound rows have the digest of those of the
    rows taken down."""
    datasets = _both_totals(_OPEN)
    bad, good = _posted(store, _OPEN), _posted(store, _OPEN_TWICE)
    root, sound = (publish(datasets["kept"], rows) for rows in (_ROWS, _CORRECTED))
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    publish(_SUMS, _SUM, version=_SECOND, of=sound)
    bad_base, good_base = _record(store, bad, _ROWS), _record(store, good, _CORRECTED)
    bad_sum = _record(store, bad, _SUM, base=_V1, frame_summed=True)
    good_sum = _record(store, good, _SUM, base=_SOUND, frame_summed=True)
    _analysis(store, "ocv_" + "1" * 32, (bad, _V1))
    analysis = _analysis(store, "ocv_" + "2" * 32, (good, _SOUND))
    _bind(_ANALYSIS, _SUMS, kind="ops")
    if mapped:
        for old, dataset, version in (
            (bad_base, datasets["kept"], root),
            (bad_sum, _SUMS, _FIRST),
            (good_base, datasets["kept"], sound),
            (good_sum, _SUMS, _SECOND),
        ):
            _pin(old, dataset, version)
    down = root if named == "base" else _FIRST

    status, lines = command(buckets, down)

    taken = _line(lines, "datasets_version_taken_down")
    closed = {bad_base, bad_sum} if named == "base" else {bad_sum} if mapped else set()
    assert (status, _revoked(), _withdrawn(_SECOND)) == (4, closed, False)
    standing = taken["standing_versions"]
    assert {standing.get(each) for each in (_SECOND, good_sum, analysis)} == {"equal_digest"}
    assert good_base not in standing and sound not in standing
    [step] = [
        step
        for step in _line(lines, "datasets_takedown_unfinished")["next"]
        if step.startswith(analysis)
    ]
    assert "None" not in step
    assert command(buckets, down, accept_standing=sorted(standing))[0] == 0


def test_a_repeat_after_the_daily_delete_names_what_the_first_run_named(
    store,
    buckets,
    command,
    publish,
):
    """The row of a derived version alone has the digest that ties the v1 grouping to it."""
    root = publish(_both_totals(_OPEN)["kept"], _ROWS)
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    grouping = _record(store, _posted(store, _NOT_IMPORTED), _SUM)
    first = command(buckets, root)[0]
    _sql("DELETE FROM datasets.operation")
    _sql("UPDATE datasets.v2_dataset SET last_used_at = now() - interval '14 months'")

    delete_unused_definitions(store)

    status, lines = command(buckets, root)
    taken = _line(lines, "datasets_version_taken_down")
    assert (first, status, taken["standing_versions"]) == (4, 4, {grouping: "equal_digest"})


@pytest.mark.parametrize("summed", [False, None])
def test_a_cut_whose_record_does_not_say_so_ties_the_versions_with_its_rows(
    store,
    buckets,
    command,
    publish,
    summed,
):
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _record(store, dataset, _ROWS)
    _record(store, dataset, _CUT_ROWS, base=_V1, frame_summed=False)
    _sql("UPDATE datasets.version_record SET frame_summed = %s WHERE frame_summed = false", summed)
    other = _record(store, _posted(store, _PINNED), _CUT_ROWS)
    root = publish(datasets["kept"], _ROWS)
    twin = publish(datasets["left_out"], _CUT_ROWS)

    status, lines = command(buckets, root, accept_standing=[twin, other])

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"]) == (4, {twin: "cut", other: "cut"})
    assert taken["standing_accepted"] == []


@pytest.mark.parametrize("known", [True, False])
def test_rows_that_no_record_describes_close_nothing_by_their_digest(
    store, buckets, command, publish, known
):
    """A record keeps the tie between a cut and its base, and equal rows elsewhere can be accepted."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _bind(dataset, datasets["kept"])
    base = _record(store, dataset, _ROWS)
    _record(store, dataset, _CUT_ROWS, base=_V1, frame_summed=False)
    other = _record(store, _posted(store, _PINNED), _CUT_ROWS)
    down = publish(datasets["left_out"], _CUT_ROWS)
    if not known:
        _sql("UPDATE datasets.version_record SET coverage = NULL, trace = NULL")
        _sql("UPDATE datasets.v2_version SET manifest = NULL")

    status, lines = command(buckets, down, accept_standing=[base, other])

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"]) == (
        4,
        {base: "uncut_base", other: "same_rows" if known else "equal_digest"},
    )
    assert taken["standing_accepted"] == ([] if known else [other])


def test_a_closed_version_with_no_digest_says_what_was_not_searched(
    store, buckets, command, publish
):
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _record(store, dataset, _ROWS)
    cut = _record(store, dataset, _CUT_ROWS, base=_V1, frame_summed=False)
    _sql(
        "UPDATE datasets.version_record SET frame_sha256 = NULL WHERE base_content_version = %s",
        _V1,
    )
    hidden = publish("spec_" + "7" * 32, _CUT_ROWS)

    status, lines = command(buckets, publish(datasets["kept"], _ROWS))

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"]) == (4, {cut: "not_searched:digest"})
    assert (cut in _revoked(), _withdrawn(hidden)) == (True, False)


def test_a_grouping_that_selects_one_variable_ties_the_version_it_was_made_of(
    store, buckets, command, publish
):
    """It keeps the rows of its base as they are, which shows once a base version has its digest."""
    wide = _posted(store, _PINNED)
    base = _record(store, wide, _ROWS)
    selected = _record(store, wide, _CUT_ROWS, base=_V1, frame_summed=True)
    down = publish("spec_" + "7" * 32, _CUT_ROWS)

    status, lines = command(buckets, down, accept_standing=[wide])

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"][base]) == (4, "uncut_base")
    assert selected in taken["standing_versions"]
    assert base not in taken["standing_accepted"]


def test_a_pair_that_two_versions_close_is_listed_once(store, buckets, command, publish):
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    base = _record(store, dataset, _ROWS)
    root = publish(datasets["kept"], _ROWS)
    derived = publish(_SUMS, _SUM, version=_FIRST, of=root)
    _pin(base, _SUMS, derived)

    status, lines = command(buckets, root)

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"]) == (0, [base])


def test_a_derived_version_adds_none_of_another_question(
    store,
    buckets,
    command,
    publish,
):
    """A v1 grouping mapped to the derived version is of a dataset with both forms of the party
    totals, and neither is that of the derived version."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _record(store, dataset, _ROWS)
    _record(store, dataset, _CUT_ROWS, base=_V1)
    root = publish(datasets["left_out"], _CUT_ROWS)
    publish(datasets["left_out"], _CORRECTED)
    planned = "datasets_takedown_planned"
    before = _line(command(buckets, root, dry_run=True)[1], planned)["standing_versions"]
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    grouping = _record(store, dataset, _SUM, base=_CUT, frame_summed=True)
    _pin(grouping, _SUMS, _FIRST)

    after = _line(command(buckets, root, dry_run=True)[1], planned)["standing_versions"]

    assert after == before == {f"{dataset}@{_V1}": "uncut_base"}


def test_a_dataset_with_no_definition_is_reported_as_uncovered(store, buckets, command):
    dataset = "spec_" + "8" * 32
    _recorded(store, dataset)

    status, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["uncovered_in_v2"]) == (4, {dataset: "no_definition"})


def test_a_block_written_lifted_is_lifted_when_it_is_written(store, publish):
    """A build that read the source while the takedown waited for its locks began before the lift."""
    version = publish(_SUMS, _ROWS, version=_FIRST)
    with store.transaction() as tx:
        v2_versions.insert_withdrawal(tx, version_id=version, withdrawn_by="ops", reason="licence")
        tx.execute("SELECT pg_sleep(0.05)")
        dataset_blocks.set_blocks(tx, [(_SUMS, version)], set_by="ops", source_corrected=True)
        row = tx.fetch_one("SELECT lifted_at > now() AS later FROM datasets.dataset_block")
    assert row == {"later": True}


def test_old_versions_with_no_digest_need_one_acceptance_for_what_was_not_searched(
    store, buckets, command
):
    dataset, writer = _posted(store, _OPEN), LiveVersionRecordWriter(store=store)
    bases = ["cv_" + each * 32 for each in "12"]
    for base in bases:
        writer.record_version(_v1_record(dataset, base))
        for part in "abcd":
            writer.record_version(_v1_record(dataset, base[:-1] + part, base=base))
    named = f"{dataset}@{bases[0]}"

    status, lines = command(buckets, named)

    taken = _line(lines, "datasets_version_taken_down")
    kinds = Counter(taken["standing_versions"].values())
    assert (status, kinds) == (4, {"not_searched:digest": 1, "not_compared:version": 5})
    assert taken["versions_not_searched"] == {named: 5}
    # The id of the dataset accepts them all.
    assert command(buckets, named, accept_standing=[dataset])[0] == 0
