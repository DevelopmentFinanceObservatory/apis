"""What a calculation stands on is read once, a level at a time (`stored_inputs.StoredInputs`)."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.analysis.builds import stored_inputs
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.tree import InputVersion
from dfo_apis.datasets.analysis.runner.requests import AnalysisTooLarge
from dfo_data_tools.indexes.code_index.model.declarations import (
    COMPOSITES,
    DAC1,
    DAC2A,
    DAC2A_BILATERAL,
)
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_SPLICED = next(each for each in COMPOSITES if each.kind == "spliced")
_CRS = "provenance/OECDCreditorReportingSystem"
_MEAN = {"stat_type": "meanValue"}
_PER_HEAD = {"stat_type": "measuredValue", "measurement_denominator": "dcid:Count_Person"}
_STEP = {"as": "k", "op": "rank", "input": "a", "by": "value"}
_BASE = {
    "identity_version": 2,
    "facets": {"provenance": _SPLICED.provenance},
    "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    "window": {"kind": "all"},
}


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A store of `top`, over `mid` and the base `low`, where `mid` is over `low` and the base
    `gone`, whose definition is not stored. It lists what is read of it."""
    under = {"top": {"a": "mid", "b": "low"}, "mid": {"a": "low", "b": "gone"}}
    trace = {"continuations": [{"method": "Estimated"}]}
    rows = {
        name: version_stand_in(
            version_id=name,
            dataset_id=f"spec_{name}",
            inputs=under.get(name, {}),
            facts=facts_of(),
            manifest=None if name in under else {"trace": trace},
        )
        for name in ("top", "mid", "low", "gone")
    }
    definitions = {
        "spec_low": _BASE,
        **{f"spec_{name}": {"inputs": inputs, "steps": [_STEP]} for name, inputs in under.items()},
    }
    read: list[Any] = []

    def transaction() -> Any:
        read.append("transaction")
        return nullcontext()

    def versions(_tx: Any, ids: list[str]) -> dict[str, Any]:
        read.append(ids)
        return {each: rows[each] for each in ids if each in rows}

    def stored(_tx: Any, ids: list[str]) -> tuple[set[str], dict[str, Any]]:
        read.append(ids)
        found = {each: definitions[each] for each in ids if each in definitions}
        return set(), {
            each: SimpleNamespace(identity_bytes=json.dumps(held)) for each, held in found.items()
        }

    monkeypatch.setattr(stored_inputs.v2_versions, "get_versions", versions)
    monkeypatch.setattr(stored_inputs, "read_stored_definitions", stored)
    return SimpleNamespace(transaction=transaction, read=read)


def test_a_lineage_is_read_once_a_level_at_a_time(store):
    inputs = StoredInputs(store=cast(Any, store), code_index=None)

    inputs.read(["top"])

    datasets = ["spec_gone", "spec_low", "spec_mid", "spec_top"]
    assert store.read == ["transaction", ["top"], ["low", "mid"], ["gone"], datasets]
    store.read.clear()
    top = inputs.version("top")
    assert inputs.below(top)["a"].dataset_id == "spec_mid"
    assert inputs.definition("spec_low") == _BASE
    assert len(inputs.continuations(["top"])) == 1
    for _ in range(2):
        with pytest.raises(InputUnreadable):
            inputs.definition("spec_gone")
        # The definition of a base under it is gone, so what else it reads is not known.
        found = inputs.spliced("top")
        assert found.base_gone
        assert [read.composite for read in found.reads] == [_SPLICED]
        assert not inputs.spliced("low").base_gone
    assert store.read == []


def test_a_version_with_no_row_is_unreadable_and_asked_for_once(store):
    inputs = StoredInputs(store=cast(Any, store), code_index=None)

    for _ in range(2):
        with pytest.raises(InputUnreadable):
            inputs.version("none")

    assert store.read == ["transaction", ["none"]]


def test_every_version_under_one_is_listed_once_and_walked_once(store, monkeypatch):
    inputs = StoredInputs(store=cast(Any, store), code_index=None)
    inputs.read(["top"])
    walked: list[str] = []
    version = StoredInputs.version
    monkeypatch.setattr(
        StoredInputs, "version", lambda self, each: walked.append(each) or version(self, each)
    )

    for _ in range(2):
        assert [each.version_id for each in inputs.under("top")] == ["top", "low", "mid", "gone"]

    assert sorted(walked) == ["gone", "low", "mid", "top"]


def test_a_lineage_budget_refuses_before_reading_the_level(store):
    inputs = StoredInputs(store=cast(Any, store), code_index=None)

    with pytest.raises(AnalysisTooLarge) as refused:
        inputs.read(["top"], max_versions=2)

    assert refused.value.code == "too_many_rows"
    assert refused.value.count == 3
    assert store.read == ["transaction", ["top"]]


@pytest.mark.parametrize(
    ("dataset", "unit", "stated", "recipients", "wholes"),
    [
        (DAC2A, "Percent", {}, 2, {"provider": "country/FRA", "recipient": None}),
        (DAC2A, "Percent", {}, 1, {"provider": "country/FRA"}),
        (DAC2A, "USD", _MEAN, 2, {"provider": "country/FRA", "recipient": None}),
        (_CRS, "USD", _PER_HEAD, 2, {"provider": "country/FRA", "recipient": None}),
        (DAC2A, "USD", _PER_HEAD, 2, {"recipient": None}),
        (DAC2A, "USD", _PER_HEAD, 1, {}),
        (DAC2A_BILATERAL, "USD", _PER_HEAD, 2, {"recipient": None}),
        (DAC1, "USD", _PER_HEAD, 2, {"provider": "country/FRA"}),
        (DAC2A, "USD", {"stat_type": "measuredValue"}, 2, {}),
        (DAC2A, None, {}, 2, {}),
    ],
    ids=[
        "percentage",
        "of-one-recipient",
        "mean",
        "denominator-of-no-declared-side",
        "per-head-of-the-recipient",
        "per-head-of-one-recipient",
        "per-head-through-a-composite",
        "per-head-of-the-provider",
        "amount",
        "unknown",
    ],
)
def test_the_lines_of_a_version_say_by_which_parties_its_ratios_differ(
    store, monkeypatch, dataset, unit, stated, recipients, wholes
):
    definition = {**_BASE, "roles": {"provider": ["country/FRA"]}, "open_roles": ["recipient"]}
    version = version_stand_in(
        version_id="low",
        dataset_id="spec_low",
        inputs={},
        facts=facts_of(),
        manifest={
            "definition": {"identity": {}},
            "trace": {
                "resolved_stat_vars": [{"ref": "dcid:Amount_Unlisted", **stated}],
                "facets": [
                    {"axis": "unit", "ref": unit},
                    {"axis": "provenance", "ref": dataset},
                ],
                "components": [
                    {"role": part.role, "provenance": part.dataset}
                    for composite in COMPOSITES
                    if composite.provenance == dataset
                    for part in composite.components
                ],
            },
            "output_profile": {
                "columns": [
                    {"name": "financingProvider", "distinct": 1},
                    {"name": "financingRecipient", "distinct": recipients},
                    {"name": "time_period", "distinct": 5},
                    {"name": "value", "distinct": None},
                ]
            },
        },
    )
    inputs = StoredInputs(
        store=cast(Any, store),
        code_index=load_index(INDEX_FIXTURE),
        versions=cast(Any, {"low": version}),
    )
    monkeypatch.setattr(StoredInputs, "definition", lambda *_: definition)

    lines = inputs.lines({"a": InputVersion(dataset_id="spec_low", version_id="low")})["a"]

    assert lines.wholes == wholes
