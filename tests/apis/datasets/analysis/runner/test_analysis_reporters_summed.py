"""An analysis run warns `reporters_summed` when a value it computes adds the rows of two or
more reporting organisations of a dataset declaring `members_report_overlapping_accounts`, the
policy a Datasets groupby sum reads: on its 200 body whatever `include` names, on the run
warning row stored beside its recipe, on the derived manifest of its frame, and on a run
reading that frame as a root.

The roots are rows of `dataset/Ledger`, whose series `provenance/LedgerNorth` and
`provenance/LedgerSouth` file (`tests.data_tools.materialise._ledger`).
"""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import pairwise
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN
from pydantic import MISSING

from dfo_analysis_engine.kernel.columnar import REPORTER_SEPARATOR
from dfo_apis.datasets.analysis.derived import frame_warnings
from dfo_apis.datasets.analysis.recipes import store as recipe_store
from dfo_apis.datasets.analysis.recipes.store import (
    RunWarnings,
    RunWarningsRefused,
    stored_summed_reporters,
)
from dfo_apis.datasets.analysis.roots.rendering import root_reporters_summed
from dfo_apis.datasets.analysis.runner import recording
from dfo_apis.datasets.analysis.runner import requests as analysis
from dfo_apis.datasets.analysis.runner.answers import (
    prepare_analysis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    ResolvedRoot,
    overlap_policy_key,
)
from dfo_apis.datasets.models.manifest import WarningModel
from dfo_apis.datasets.versions.manifests.description_record import served_record
from dfo_apis.datasets.versions.storage.description_store import (
    read_description,
)
from dfo_apis.datasets.wire.warnings import reporters_combined_message, reporters_summed_message
from dfo_data_tools.description.records.facts import CaveatFact
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    FakeRootSource,
    Stores,
    aid_frame,
    dataset,
    source,
    step,
)
from tests.apis.datasets._analysis_runs import run_analysis
from tests.apis.datasets.analysis.runner.test_analysis import _stored_frame_of
from tests.data_tools.materialise._ledger import LEDGER, NORTH, PLAIN, SOUTH, ledger_index

_LEDGER_SPEC = "spec_" + "c" * 32
_LEDGER_V1 = "cv_" + "4" * 32
_THIRD = "provenance/LedgerThird"


_WARNED = [{"code": "reporters_summed", "severity": "warn", "message": reporters_summed_message()}]
# The warning of a run whose top step adds two of the Ledger's reporting organisations.
_COUNTED = [{**_WARNED[0], "reporting_organisation_count": 2}]


def _ledger_frame(
    rows: tuple[tuple[str, str, str, float], ...] = (
        ("country/USA", "2022", NORTH, 100.0),
        ("country/GBR", "2022", SOUTH, 80.0),
    ),
    *,
    stat_var: str = "dcid:Amount_Disbursed",
) -> Frame:
    """Kenya's 2022 receipts as North reports 100 from the USA and South reports 80 from the
    UK, one flow two publishers can each account for, or Kenya's `(origin, year, member,
    value)` receipts of `rows`."""
    table = pa.table(
        {
            "stat_var": [stat_var] * len(rows),
            "financingRecipient": ["country/KEN"] * len(rows),
            "origin": [origin for origin, _, _, _ in rows],
            "time_period": [year for _, year, _, _ in rows],
            "value": [value for _, _, _, value in rows],
            "unit": ["dcid:USDollar"] * len(rows),
            "provenance": [LEDGER] * len(rows),
            REPORTING_ORGANISATION_COLUMN: [member for _, _, member, _ in rows],
        }
    )
    return build_frame_from_arrow(table, role_keys=["financingRecipient", "origin"])


def _ledger_source(stores: Stores, *, reporters: bool = True) -> FakeRootSource:
    return source(
        stores,
        frames={(_LEDGER_SPEC, _LEDGER_V1): _ledger_frame()},
        newest={_LEDGER_SPEC: _LEDGER_V1},
        code_index=ledger_index(reporters=reporters),
    )


_SUMMED = step(
    "aggregate", dataset(_LEDGER_SPEC, _LEDGER_V1), aggregation="sum", group_by=["destination"]
)


def _run(stores: Stores, tree: dict, root_source: Any) -> Any:
    request = AnalysisRequest.model_validate({"tree": tree})
    return run_analysis(request, source=root_source, stores=stores.analysis())


def _values(stores: Stores, result: Any) -> list[float]:
    """The values of the frame `result` stored, which an answer holds no copy of."""
    return _stored_frame_of(stores, result.evaluation.ref).table.column("value").to_pylist()


def _recipe_body(stores: Stores, result: Any) -> dict[str, Any]:
    ref = result.evaluation.ref
    record = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert record is not None
    return dict(record.body)


def _run_warnings(stores: Stores, result: Any) -> list[RunWarnings]:
    ref = result.evaluation.ref
    stored = stores.recipe_store.read_recipe_with_warnings(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert stored is not None
    # The rows-only read every computed frame's load takes gives the same rows.
    assert (
        stores.recipe_store.read_run_warnings(
            spec_id=ref.spec_id, content_version=ref.content_version
        )
        == stored[1]
    )
    return stored[1]


@pytest.mark.parametrize(
    "stored", [["provenance/North"], [[1]], {"sets": []}], ids=["names", "numbers", "object"]
)
def test_a_run_warning_row_whose_summed_reporters_are_no_sets_fails_its_read(stored: Any) -> None:
    stores = Stores()
    result = _run(stores, _SUMMED, _ledger_source(stores))
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_run_warning SET summed_reporters = %s",
            (json.dumps(stored),),
        )

    with pytest.raises(ValueError):
        _run_warnings(stores, result)


def test_an_inner_sum_warns_under_a_top_step_that_adds_nothing() -> None:
    """A filter over the sum adds no value, and the sum beneath it warns."""
    stores = Stores()
    tree = step(
        "filter",
        _SUMMED,
        predicates=[
            {"kind": "category_match", "column": "financingRecipient", "values": ["country/KEN"]}
        ],
    )

    result = _run(stores, tree, _ledger_source(stores))

    assert _values(stores, result) == [180.0]
    assert result.body()["warnings"] == _WARNED


def test_a_sum_over_a_dataset_declaring_no_overlap_does_not_warn() -> None:
    stores = Stores()

    result = _run(stores, _SUMMED, _ledger_source(stores, reporters=False))

    assert _values(stores, result) == [180.0]
    assert result.body()["warnings"] == []
    assert "warnings" not in _recipe_body(stores, result)
    assert _run_warnings(stores, result) == []


@pytest.mark.parametrize("reporters", [True, False], ids=["overlapping", "no-overlap"])
def test_a_published_sum_of_two_publishers_rows_describes_the_caveat_on_its_step(
    reporters: bool,
) -> None:
    """The run publishes its frame with a description whose aggregate step states
    `reporters_summed` and whose caveat points at that step. A sum over a dataset declaring no
    overlap adds the same rows and states neither."""
    stores = Stores()

    result = _run(stores, _SUMMED, _ledger_source(stores, reporters=reporters))

    ref = result.evaluation.ref
    with stores.store.transaction() as tx:
        record = read_description(tx, id=ref.spec_id, content_version=ref.content_version)
    assert record is not None and record.steps is not None
    (aggregate,) = [step for step in record.steps if step.op == "aggregate"]
    assert aggregate.reporters_summed is (True if reporters else MISSING)
    assert [caveat for caveat in record.caveats or [] if caveat.kind == "reporters_summed"] == (
        [CaveatFact(kind="reporters_summed", step=aggregate.id)] if reporters else []
    )


@pytest.mark.parametrize(
    ("spec_id", "content_version", "datasets", "rekeyed"),
    [
        pytest.param(AID, AID_V1, {AID: (PLAIN,)}, False, id="plain-root"),
        pytest.param(_LEDGER_SPEC, _LEDGER_V1, {_LEDGER_SPEC: (LEDGER,)}, True, id="ledger-root"),
        pytest.param(AID, AID_V1, None, True, id="datasets-unknown"),
    ],
)
def test_a_new_ledger_publisher_rekeys_only_a_request_reading_the_ledger(
    spec_id: str,
    content_version: str,
    datasets: dict[str, tuple[str, ...]] | None,
    rekeyed: bool,
) -> None:
    """A release adding a third Ledger publisher keys a request reading the Ledger anew, and
    keeps the key of a request reading only a dataset declaring no overlap, so its stored
    answer still serves. A root that does not name its datasets keys the whole policy."""
    stores = Stores()
    tree = step(
        "aggregate", dataset(spec_id, content_version), aggregation="sum", group_by=["destination"]
    )
    request = AnalysisRequest.model_validate({"tree": tree})

    def key(members: tuple[str, ...]) -> str:
        roots = source(
            stores,
            frames={
                (AID, AID_V1): aid_frame(),
                (_LEDGER_SPEC, _LEDGER_V1): _ledger_frame(),
            },
            newest={AID: AID_V1, _LEDGER_SPEC: _LEDGER_V1},
            code_index=ledger_index(members),
            datasets=datasets,
        )
        return prepare_analysis(request, source=roots).key

    assert (key((NORTH, SOUTH)) != key((NORTH, SOUTH, _THIRD))) is rekeyed


# The USA's subtotal adds North's 2022 receipts to Third's 2023 ones, Third outside the
# Ledger's policy of North and South; the UK's adds South's two years.
_SUBTOTALLED = (
    ("country/USA", "2022", NORTH, 100.0),
    ("country/USA", "2023", _THIRD, 30.0),
    ("country/GBR", "2022", SOUTH, 80.0),
    ("country/GBR", "2023", SOUTH, 20.0),
)
_SUBTOTAL = step(
    "aggregate", dataset(_LEDGER_SPEC, _LEDGER_V1), aggregation="sum", group_by=["origin"]
)


@pytest.mark.parametrize("derived", [False, True], ids=["inline", "derived root"])
def test_a_total_over_subtotals_warns_whether_the_subtotals_come_inline_or_stored(
    derived: bool,
) -> None:
    """Neither subtotal adds North to South, so the subtotal run warns only that its rows set
    the two side by side, `reporters_combined`. The total adds both, whether the request sends the subtotal step inline or names the stored
    subtotal frame as a derived root, which the run expands from its recipe."""
    stores = Stores()
    roots = source(
        stores,
        frames={(_LEDGER_SPEC, _LEDGER_V1): _ledger_frame(_SUBTOTALLED)},
        newest={_LEDGER_SPEC: _LEDGER_V1},
        code_index=ledger_index(),
    )
    subtotals = _run(stores, _SUBTOTAL, roots)
    inner = subtotals.evaluation.ref.model_dump() if derived else _SUBTOTAL

    total = _run(stores, step("aggregate", inner, aggregation="sum", group_by=[]), roots)

    assert subtotals.body()["warnings"] == _combined(2)
    assert _values(stores, total) == [230.0]
    assert total.body()["warnings"] == _COUNTED


class _SummedRootSource(FakeRootSource):
    """A source whose every root's version warns `reporters_summed`, as a groupby sum over
    the Ledger records it."""

    def resolve(self, root: Any, **kwargs: Any) -> ResolvedRoot:
        return replace(super().resolve(root, **kwargs), reporters_summed=True)


def test_a_root_whose_version_summed_several_publishers_warns() -> None:
    """The root's own sum folded several publishers' rows, so its `reporting_organisation`
    cells are gone and the run warns from the root's own warning. The published description
    states it on the root's `retrieve` step."""
    stores = Stores()
    plain = source(stores)
    roots = _SummedRootSource(frames=plain.frames, newest=plain.newest, recipes=stores.recipe_store)
    tree = step(
        "filter",
        dataset(AID, AID_V1),
        predicates=[
            {"kind": "category_match", "column": "financingRecipient", "values": ["country/KEN"]}
        ],
    )

    result = _run(stores, tree, roots)

    assert result.body()["warnings"] == _WARNED
    ref = result.evaluation.ref
    with stores.store.transaction() as tx:
        record = read_description(tx, id=ref.spec_id, content_version=ref.content_version)
    assert record is not None and record.steps is not None
    (retrieve,) = [one for one in record.steps if one.op == "retrieve"]
    assert retrieve.reporters_summed is True
    assert record.caveats == [CaveatFact(kind="reporters_summed", step=retrieve.id)]


def test_a_root_version_warns_by_the_code_whatever_its_message() -> None:
    def warning(message: str, code: str = "reporters_summed") -> WarningModel:
        return WarningModel(code=code, severity="warn", message=message)

    assert root_reporters_summed([warning("An earlier wording counting 4 publishers.")])
    assert not root_reporters_summed([warning("Some detail.", code="stat_vars_summed")])
    assert not root_reporters_summed([])


def _combined(count: int) -> list[dict[str, Any]]:
    return [
        {
            "code": "reporters_combined",
            "severity": "warn",
            "message": reporters_combined_message(count),
            "reporting_organisation_count": count,
        }
    ]


_LEDGER_OTHER_SPEC = "spec_" + "e" * 32


def test_a_join_of_two_frames_of_two_reporters_each_counts_all_four_once() -> None:
    """North and South report one frame, the third and fourth members the other. The joined
    frame sets the four side by side: one warning counts them, and the description a read
    serves from it states one caveat naming no step, its count stated on the join step."""
    stores = Stores()
    members = (NORTH, SOUTH, _THIRD, _D)
    roots = source(
        stores,
        frames={
            (_LEDGER_SPEC, _LEDGER_V1): _ledger_frame(),
            (_LEDGER_OTHER_SPEC, _LEDGER_V1): _ledger_frame(
                (("country/USA", "2022", _THIRD, 60.0), ("country/GBR", "2022", _D, 40.0)),
                stat_var="dcid:Amount_Committed",
            ),
        },
        newest={_LEDGER_SPEC: _LEDGER_V1, _LEDGER_OTHER_SPEC: _LEDGER_V1},
        code_index=ledger_index(members),
    )

    result = _run(
        stores,
        step("join", dataset(_LEDGER_SPEC, _LEDGER_V1), dataset(_LEDGER_OTHER_SPEC, _LEDGER_V1)),
        roots,
    )

    assert result.body()["warnings"] == _combined(4)
    ref = result.evaluation.ref
    with stores.store.transaction() as tx:
        record = read_description(tx, id=ref.spec_id, content_version=ref.content_version)
    assert record is not None and record.steps is not None
    served = served_record(record, warnings=result.body()["warnings"])
    assert [one.reporters_combined for one in served.steps or [] if one.op == "join"] == [4]
    assert served.caveats == [CaveatFact(kind="reporters_combined", count=4)]


@pytest.mark.parametrize(
    ("count", "message", "constraint"),
    [
        pytest.param(17, "Summed.", "frame_run_warning_count", id="seventeen"),
        pytest.param(1, "x" * 20_000, "frame_run_warning_bytes", id="over-16-kib"),
    ],
)
def test_a_run_whose_warnings_pass_a_store_check_fails_and_stores_no_answer(
    monkeypatch: pytest.MonkeyPatch, count: int, message: str, constraint: str
) -> None:
    """A run's warnings past a bound of a stored warning row refuse the run as
    `internal_error` before it stores anything: no version row, frame, recipe, warning row or
    answer."""
    stores = Stores()
    warning = WarningModel.model_construct(
        code="reporters_summed", severity="warn", message=message
    )
    monkeypatch.setattr(analysis, "analysis_warnings", lambda *_args: [warning] * count)
    monkeypatch.setattr(recording, "analysis_warnings", lambda *_args: [warning] * count)

    with pytest.raises(RunWarningsRefused) as refused:
        _run(stores, _SUMMED, _ledger_source(stores))

    assert (refused.value.code, refused.value.constraint) == ("internal_error", constraint)
    assert stores.version_count() == 0
    with stores.store.transaction() as tx:
        assert tx.fetch_all("SELECT artifact_digest FROM datasets.artifact_inventory") == []
        assert tx.fetch_all("SELECT subject_id FROM datasets.version_artifact") == []
        assert tx.fetch_all("SELECT request_key FROM datasets.analysis_answer") == []
        assert tx.fetch_all("SELECT subject_id FROM datasets.frame_recipe") == []
        assert tx.fetch_all("SELECT subject_id FROM datasets.frame_run_warning") == []


_A, _B, _C = "provenance/A", "provenance/B", "provenance/C"


_D = "provenance/D"


@pytest.mark.parametrize(
    ("summed", "serving", "warned"),
    [
        pytest.param([{_A, _B}], frozenset({_A, _B, _C}), True, id="superset"),
        pytest.param([{_A, _B}], frozenset({_A, _B}), True, id="unsummed-reporter-dropped"),
        pytest.param([{_A, _B}], frozenset({_A, _C}), False, id="summed-reporter-dropped"),
        pytest.param([{_A, _B}], frozenset(), False, id="empty"),
        pytest.param([], frozenset(), True, id="root-raised"),
        pytest.param([{_A, _B, _C}], frozenset({_B, _C}), True, id="one-of-three-dropped"),
        pytest.param([{_A, _B, _C}], frozenset({_C, _D}), False, id="two-of-three-dropped"),
        pytest.param([{_A, _B}, {_C, _D}], frozenset({_C, _D}), True, id="second-value-kept"),
    ],
)
def test_a_run_warning_row_warns_under_a_serving_policy_holding_its_summed_reporters(
    summed: list[set[str]], serving: frozenset[str], warned: bool
) -> None:
    """A row stored under a policy of A, B, C and D warns under any policy naming two
    reporters one of its values adds together, and a row a root version's own warning raised
    warns under every policy."""
    row = RunWarnings(
        policy_key=overlap_policy_key({_A, _B, _C, _D}),
        overlapping_reporters=frozenset({_A, _B, _C, _D}),
        summed_reporters=frozenset(frozenset(each) for each in summed),
        warnings=tuple(_WARNED),
    )

    assert frame_warnings([row], serving_policy=serving) == (_WARNED if warned else [])


# A chain of 4,000 reporters, each value adding one to the next: about 160 KiB of sets.
_CHAIN = [f"provenance/Chain{index:04d}" for index in range(4_000)]


@pytest.mark.parametrize(
    ("summed", "stored", "built"),
    [
        pytest.param(
            [{_A, _B}, {_B, _C}, {_C, _D}],
            [{_A, _B}, {_B, _C}, {_C, _D}],
            1,
            id="exact-under-budget",
        ),
        pytest.param(
            [set(pair) for pair in pairwise(_CHAIN)],
            [set(_CHAIN)],
            0,
            id="union-over-budget",
        ),
    ],
)
def test_a_run_warning_row_stores_its_sets_exactly_within_the_budget(
    summed: list[set[str]],
    stored: list[set[str]],
    built: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's sets are stored as they are while their JSON fits the budget, and as their
    union past it, read off the joined sets without building their JSON. Either row still
    warns once the policy drops the first reporter, since the second and third remain in one
    stored set."""
    measured: list[int] = []
    measure = recipe_store.summed_json
    monkeypatch.setattr(
        recipe_store, "summed_json", lambda sets: measured.append(len(sets)) or measure(sets)
    )
    joined = pa.array([REPORTER_SEPARATOR.join(sorted(each)) for each in summed], type=pa.string())

    held = stored_summed_reporters(joined)
    first = min(set().union(*summed))
    row = RunWarnings(
        policy_key=overlap_policy_key(set().union(*summed)),
        overlapping_reporters=frozenset(set().union(*summed)),
        summed_reporters=held,
        warnings=tuple(_WARNED),
    )

    assert held == {frozenset(each) for each in stored}
    assert len(measured) == built
    assert frame_warnings([row], serving_policy=row.overlapping_reporters - {first}) == _WARNED


@pytest.mark.parametrize(
    "own_first", [pytest.param(True, id="own-older"), pytest.param(False, id="own-newer")]
)
def test_a_manifest_lists_a_code_once_from_the_row_of_its_own_policy(own_first: bool) -> None:
    """A row stored under a subset P of the serving policy Q, in an older wording, and Q's own
    row: the manifest under Q lists `reporters_summed` once, as Q's row words it, whichever
    row is newer."""
    older = RunWarnings(
        policy_key=overlap_policy_key({_A, _B}),
        overlapping_reporters=frozenset({_A, _B}),
        summed_reporters=frozenset({frozenset({_A, _B})}),
        warnings=({**_WARNED[0], "message": "An earlier wording."},),
    )
    own = RunWarnings(
        policy_key=overlap_policy_key({_A, _B, _C}),
        overlapping_reporters=frozenset({_A, _B, _C}),
        summed_reporters=frozenset({frozenset({_A, _B})}),
        warnings=tuple(_WARNED),
    )
    rows = [own, older] if own_first else [older, own]

    assert frame_warnings(rows, serving_policy=frozenset({_A, _B, _C})) == _WARNED


@pytest.mark.parametrize(
    "own_first", [pytest.param(True, id="own-older"), pytest.param(False, id="own-newer")]
)
def test_a_stale_combined_row_is_not_served_beside_the_own_policys_sum(own_first: bool) -> None:
    """A row stored under an older policy warns `reporters_combined` over A and B, and
    the serving policy's own row warns `reporters_summed`. The own row decides the reporter
    warning, so the manifest serves `reporters_summed` alone, whichever row is newer."""
    stale = RunWarnings(
        policy_key=overlap_policy_key({_A, _B}),
        overlapping_reporters=frozenset({_A, _B}),
        summed_reporters=frozenset({frozenset({_A, _B})}),
        warnings=tuple(_combined(2)),
    )
    own = RunWarnings(
        policy_key=overlap_policy_key({_A, _B, _C}),
        overlapping_reporters=frozenset({_A, _B, _C}),
        summed_reporters=frozenset({frozenset({_A, _C})}),
        warnings=tuple(_WARNED),
    )
    rows = [own, stale] if own_first else [stale, own]

    assert frame_warnings(rows, serving_policy=frozenset({_A, _B, _C})) == _WARNED


@pytest.mark.parametrize(
    ("serving", "served"),
    [
        pytest.param(frozenset({_A, _B}), _combined(2), id="a-narrower-policy-counts-two"),
        pytest.param(frozenset({_A, _B, _C}), _combined(3), id="the-row-s-own-policy-counts-three"),
        pytest.param(frozenset({_A}), [], id="a-policy-naming-one-warns-nothing"),
    ],
)
def test_a_combined_row_of_another_policy_states_the_count_of_the_serving_one(
    serving: frozenset[str], served: list[dict[str, Any]]
) -> None:
    """A run under a policy of A, B and C set the three side by side and stored a row counting
    3, with those three as its evidence. Under a policy naming two of them the manifest counts
    the two, as a run under it would, and under a policy naming one it warns nothing."""
    row = RunWarnings(
        policy_key=overlap_policy_key({_A, _B, _C}),
        overlapping_reporters=frozenset({_A, _B, _C}),
        summed_reporters=frozenset({frozenset({_A, _B, _C})}),
        warnings=tuple(_combined(3)),
    )

    assert frame_warnings([row], serving_policy=serving) == served


def test_a_manifest_under_no_row_of_its_own_policy_reads_the_newest_qualifying_row() -> None:
    def row(reporters: set[str], message: str) -> RunWarnings:
        return RunWarnings(
            policy_key=overlap_policy_key(reporters),
            overlapping_reporters=frozenset(reporters),
            summed_reporters=frozenset({frozenset(reporters)}),
            warnings=({**_WARNED[0], "message": message},),
        )

    rows = [row({_A, _B}, "Older."), row({_B, _C}, "Newer.")]

    assert frame_warnings(rows, serving_policy=frozenset({_A, _B, _C})) == [
        {**_WARNED[0], "message": "Newer."}
    ]


def test_an_overlap_warning_is_served_where_its_row_s_reporter_warning_is_not() -> None:
    """`places_or_donors_overlap` reads no reporter policy, and a run that raised it alone leaves
    an earlier run's reporter warning standing."""
    overlap = {"code": "places_or_donors_overlap", "severity": "warn", "message": "Both."}

    def row(*warnings: dict[str, Any], policy: set[str], summed: set[str]) -> RunWarnings:
        return RunWarnings(
            policy_key=overlap_policy_key(policy),
            overlapping_reporters=frozenset(policy),
            summed_reporters=frozenset({frozenset(summed)} if summed else ()),
            warnings=warnings,
        )

    both = row(_WARNED[0], overlap, policy={_A, _B}, summed={_A, _B})
    alone = row(overlap, policy={_A, _B, _C}, summed=set())

    assert frame_warnings([both], serving_policy=frozenset({_A})) == [overlap]
    assert frame_warnings([both, alone], serving_policy=frozenset({_A, _B, _C})) == [
        _WARNED[0],
        overlap,
    ]
