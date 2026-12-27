"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import logging

import pytest
from dfo_client_contract.analysis_summary import check_wire_summary

from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.recipes.forms import RecipeFormRefused
from dfo_apis.datasets.analysis.runner import answers
from dfo_apis.datasets.analysis.runner.answers import (
    prepare_analysis,
    run_analysis,
    run_prepared,
    stored_answer,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRecipeInvalid,
    AnalysisRequest,
    AnalysisStoreDiverges,
    AnalysisTooLarge,
    DatasetRoot,
)
from dfo_apis.datasets.doors.computed.analysis import AnalysisReady, classify_analysis_exception
from dfo_apis.datasets.doors.computed.anchor import (
    AnchorRequest,
    run_anchor,
)
from dfo_apis.datasets.models import recipe as publish_models
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    POPULATION,
    POPULATION_V1,
    Stores,
    dataset,
    source,
    step,
)
from tests.apis.datasets.analysis.runner.test_analysis import (
    _ELSEWHERE,
    _EUR_CONSTANT,
    _PER_PERSON,
    _computed_under,
    _converted_frame,
    _long_keyed_totals,
    _pinned,
    _run,
)


def test_a_revoked_output_refuses_its_stored_answer_and_a_run_that_reuses_it() -> None:
    stores = Stores()
    roots = source(stores)
    request = AnalysisRequest.model_validate({"tree": _PER_PERSON})
    first = run_analysis(request, source=roots, stores=stores.analysis())
    ref = first.evaluation.ref
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
            "VALUES (%s, %s, %s)",
            (ref.spec_id, ref.content_version, stores.now.isoformat()),
        )
    prepared = prepare_analysis(request, source=roots)

    with pytest.raises(SnapshotRevoked) as cached:
        stored_answer(prepared, stores=stores.analysis())
    with pytest.raises(SnapshotRevoked) as recomputed:
        run_prepared(prepared, source=roots, stores=stores.analysis())

    for refused in (cached.value, recomputed.value):
        spec = classify_analysis_exception(refused)
        assert spec is not None
        assert (spec.code, spec.status) == ("snapshot_revoked", 410)


def test_a_withdrawn_input_refuses_the_stored_answer_computed_from_it() -> None:
    stores = Stores()
    roots = source(stores)
    request = AnalysisRequest.model_validate({"tree": _PER_PERSON})
    first = run_analysis(request, source=roots, stores=stores.analysis())
    prepared = prepare_analysis(request, source=roots)
    assert stored_answer(prepared, stores=stores.analysis()) == first.body()
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
            "VALUES (%s, 'operator', 'wrong', %s)",
            (AID_V1, stores.now.isoformat()),
        )

    with pytest.raises(SnapshotRevoked) as refused:
        stored_answer(prepared, stores=stores.analysis())

    spec = classify_analysis_exception(refused.value)
    assert spec is not None
    assert (spec.code, spec.status) == ("snapshot_revoked", 410)


def test_a_recipe_the_store_refuses_from_the_runner_answers_500_logged_with_its_faults(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner writes its recipes in the canonical form, so the store refusing one is a
    fault of the runner: a 500 logged with the faults, and no version written."""
    built = answers.evaluation_recipe

    def unhashed(*args, **kwargs) -> publish_models.Recipe:
        return built(*args, **kwargs).model_copy(update={"replay_key": "rpk_" + "0" * 32})

    monkeypatch.setattr(answers, "evaluation_recipe", unhashed)
    stores = Stores()

    with caplog.at_level(logging.ERROR), pytest.raises(AnalysisRecipeInvalid) as raised:
        _run(stores, _PER_PERSON)

    spec = classify_analysis_exception(raised.value)
    assert spec is not None
    assert (spec.status, spec.code) == (500, "internal_error")
    assert isinstance(raised.value.__cause__, RecipeFormRefused)
    (record,) = [
        r for r in caplog.records if r.name == "dfo_apis.datasets.analysis.runner.requests"
    ]
    faults = ",".join(raised.value.__cause__.faults)
    assert faults and f"faults={faults}" in record.getMessage()
    assert stores.version_count() == 0


@pytest.mark.parametrize(
    "pin",
    [_EUR_CONSTANT, {"numerator": _EUR_CONSTANT, "denominator": "dcid:SquareKilometer"}],
    ids=["converted", "composed"],
)
def test_a_constant_price_pin_naming_no_basis_refuses_before_anything_is_stored(
    pin: dict[str, object],
) -> None:
    """A pin naming no deflation basis matches only cells naming none, which no recipe in the
    store's canonical form recomputes, so the run refuses it as a request fault (422) and
    writes no version, where the store would refuse its recipe as a 500."""
    stores = Stores()
    roots = source(stores, frames={(AID, AID_V1): _converted_frame(pin)}, newest={AID: AID_V1})

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, _pinned(pin), root_source=roots)

    assert raised.value.refusal.code is RefusalCode.OP_SPEC_INVALID
    spec = classify_analysis_exception(raised.value)
    assert spec is not None
    assert (spec.status, spec.code) == (422, "op_spec_invalid")
    assert "unit pins" in raised.value.refusal.fix["detail"]
    assert stores.version_count() == 0


@pytest.mark.parametrize("computed", [None, _ELSEWHERE], ids=["own_pair", "replayed_pair"])
def test_a_pair_holding_another_recipe_answers_500_logged_with_both_identities(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, computed: FrameRef | None
) -> None:
    """A run diverging at the pair its replay key names is logged under that pair."""
    stores = Stores()
    ref = _run(stores, _PER_PERSON).evaluation.ref
    if computed is not None:
        _computed_under(monkeypatch, computed)
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET normal_form_hash = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ("rnf_" + "0" * 32, ref.spec_id, ref.content_version),
        )

    with caplog.at_level(logging.ERROR), pytest.raises(AnalysisStoreDiverges) as raised:
        _run(stores, _PER_PERSON)

    spec = classify_analysis_exception(raised.value)
    assert spec is not None
    assert (spec.status, spec.code) == (500, "internal_error")
    (record,) = [
        r for r in caplog.records if r.name == "dfo_apis.datasets.analysis.runner.requests"
    ]
    assert (raised.value.spec_id, raised.value.content_version) == (
        ref.spec_id,
        ref.content_version,
    )
    assert f"spec_id={ref.spec_id} content_version={ref.content_version} " in record.getMessage()
    assert "stored_normal_form_hash=rnf_" + "0" * 32 in record.getMessage()
    assert "run_normal_form_hash=rnf_" in record.getMessage()


def test_the_anchor_reads_its_roots_under_the_root_row_bound() -> None:
    """Each root holds 4 rows, so 7 refuses before either is read."""
    stores = Stores()
    roots = source(stores)
    request = AnchorRequest(
        roots=[
            DatasetRoot(spec_id=AID, content_version=AID_V1),
            DatasetRoot(spec_id=POPULATION, content_version=POPULATION_V1),
        ],
        populations=[{"spec_id": AID, "bindings": {}}],
    )

    with pytest.raises(AnalysisTooLarge) as raised:
        run_anchor(request, source=roots, bounds=AnalysisBounds(max_root_rows=7))

    assert raised.value.ceiling_kind == "analysis_root_rows"
    assert roots.reads == 0


def test_a_summary_cut_to_its_minimal_envelope_answers_fresh_and_stored() -> None:
    """A rank leaving out 21 party totals of 220,000-character dcids states exclusions past
    `SUMMARY_MAX_BYTES`, so its summary is its minimal envelope. The body answers from the
    call's typed shape, states `exclusions` null with `exclusion_counts` in its place, and
    reads alike from the stored answer, with or without its summary."""
    stores = Stores()
    roots = source(stores, frames={(AID, AID_V1): _long_keyed_totals()}, newest={AID: AID_V1})
    request = AnalysisRequest.model_validate(
        {"tree": step("rank", dataset(AID, AID_V1), rank_by=["financingProvider"])}
    )
    prepared = prepare_analysis(request, source=roots)

    fresh = run_prepared(prepared, source=roots, stores=stores.analysis()).body()
    stored = stored_answer(prepared, stores=stores.analysis())
    lean = stored_answer(prepared, stores=stores.analysis(), summary=False)

    assert stored == fresh
    assert lean == {name: value for name, value in fresh.items() if name != "summary"}
    assert check_wire_summary(fresh["summary"]) == "minimal"
    assert (fresh["rows"], fresh["role_keys"], fresh["time"]) == (
        3,
        ["financingProvider", "financingProvider_party_kind"],
        {"kind": "observation"},
    )
    assert fresh["exclusions"] is None
    assert fresh["exclusion_counts"] == fresh["summary"]["exclusion_counts"]
    assert [(entry["side"], entry["rows"]) for entry in fresh["exclusion_counts"]] == [(None, 21)]
    AnalysisReady.model_validate(fresh)
