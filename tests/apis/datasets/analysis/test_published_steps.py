"""The step records a published frame carries, and the facts a republish must repeat.

A republish of identical frame bytes whose steps differ in a fact (inputs, operations, policies,
parameters, units or counts) is refused as `publish_conflict` (409), even when the record's
builder fails. A republish that differs only in labels, or in the notes a run adds to explain
itself, is accepted.
"""

from __future__ import annotations

import pytest

from dfo_apis.datasets.models.recipe import MAX_STEPS
from dfo_apis.datasets.versions.manifests import version_descriptions
from tests.apis.datasets._description_doubles import (
    DENOMINATOR,
    NUMERATOR,
    OCV,
    OPS_ID,
    publish,
    publish_body,
    publish_client,
    quotient_steps,
    read_record,
    served_steps,
)
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


def _retrieve(step_id: str, version: tuple[str, str] = NUMERATOR) -> dict[str, object]:
    return {
        "id": step_id,
        "op": "retrieve",
        "input": {"id": version[0], "content_version": version[1]},
        "options": {},
    }


# Retrieves both of `publish_body`'s inputs.
_RETRIEVED = [_retrieve("r1"), _retrieve("r2", DENOMINATOR)]


def _rank(rank_by: str, *, counted: str) -> dict[str, object]:
    """A rank of `r1` by `rank_by` that counts the members of a total left out of `counted`."""
    return {
        "id": "k3",
        "op": "rank",
        "input": "r1",
        "params": {"rank_by": [rank_by]},
        "left_out": [
            {
                "reason": "party_total",
                "count": 1,
                "of": "pooled_entities",
                "role": counted,
                "unranked_members": 0,
                "undeclared_totals": 0,
            }
        ],
    }


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(quotient_steps(), id="control-the-designs-quotient-chain"),
        pytest.param([_retrieve("r1")], id="control-one-retrieve"),
        pytest.param(
            [*_RETRIEVED, {"id": "s2", "op": "deflate_twice", "input": "r1"}],
            id="control-an-operation-no-list-holds",
        ),
        pytest.param(
            [
                _retrieve("r1"),
                {
                    "id": "s2",
                    "op": "continue_series",
                    "params": {"method": "Estimated", "periods": ["2025", "2026"]},
                },
            ],
            id="control-a-continuation-stating-its-method-and-periods",
        ),
    ],
)
def test_well_formed_steps_publish(steps: list[dict[str, object]]) -> None:
    store = FakeVersionRecordDatasetStore()

    response = publish(publish_client(store), publish_body(steps=steps))

    assert response.status_code == 200, response.text
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == steps


def test_a_chained_derivation_publishes_with_its_roots_as_inputs() -> None:
    """`ai` lists the immediate input frames, here a filtered frame by the `cv_` of its
    bytes, while its steps retrieve the root datasets. The record's inputs are the roots."""
    store = FakeVersionRecordDatasetStore()
    filtered = "cv_" + "f0" * 16
    steps = [
        _retrieve("s1"),
        {"id": "s2", "op": "filter", "input": "s1", "params": {}},
        _retrieve("s3", DENOMINATOR),
        {"id": "s4", "op": "quotient", "inputs": {"numerator": "s2", "denominator": "s3"}},
    ]
    body = publish_body(steps=steps) | {"input_content_versions": [filtered, DENOMINATOR[1]]}

    response = publish(publish_client(store), body)

    assert response.status_code == 200, response.text
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert record.computed is not None
    assert [(held.id, held.content_version) for held in record.computed.inputs] == [
        NUMERATOR,
        DENOMINATOR,
    ]


def test_a_step_list_at_its_count_bound_publishes() -> None:
    store = FakeVersionRecordDatasetStore()
    steps = [*_RETRIEVED, *(_retrieve(f"s{index}") for index in range(MAX_STEPS - 2))]

    response = publish(publish_client(store), publish_body(steps=steps))

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("changed", "status", "code"),
    [
        pytest.param(quotient_steps(kept_entities=37), 409, "publish_conflict", id="a-kept-count"),
        pytest.param(
            [*quotient_steps()[:2], {**quotient_steps()[2], "policy": "quotient_of_union"}],
            409,
            "publish_conflict",
            id="a-policy",
        ),
        pytest.param(
            [*quotient_steps()[:2], {**quotient_steps()[2], "op": "share"}],
            409,
            "publish_conflict",
            id="an-operation",
        ),
        pytest.param(quotient_steps()[:2], 409, "publish_conflict", id="a-missing-step"),
        pytest.param(
            quotient_steps(numerator_label="ODA, gross disbursements"),
            200,
            None,
            id="control-a-label-alone",
        ),
    ],
)
def test_a_republish_of_identical_bytes_with_other_step_facts_is_refused(
    changed: list[dict[str, object]], status: int, code: str | None
) -> None:
    store = FakeVersionRecordDatasetStore()
    client = publish_client(store)
    steps = quotient_steps()
    assert publish(client, publish_body(steps=steps)).status_code == 200

    response = publish(client, publish_body(steps=changed))

    assert response.status_code == status, response.text
    if code is not None:
        assert response.json()["code"] == code
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == steps


def _sum(**params: object) -> dict[str, object]:
    asked = {"group_by": ["time_period"], "leave_out": [{"column": "donor", "values": ["A", "B"]}]}
    return {"id": "a3", "op": "aggregate", "input": "r1", "params": {**asked, **params}}


def _counted(unranked: int, undeclared: int) -> dict[str, object]:
    step = _rank("donor", counted="donor")
    (gap,) = step["left_out"]  # ty: ignore[not-iterable]
    counts = {"unranked_members": unranked, "undeclared_totals": undeclared}
    return {**step, "left_out": [{**gap, **counts}]}


@pytest.mark.parametrize(
    ("stored", "repeated", "status"),
    [
        pytest.param(
            _sum(left_out_without_figures=["B"]),
            _sum(left_out_without_figures=[{"column": "donor", "values": ["B"]}]),
            200,
            id="absent-names-in-another-shape",
        ),
        pytest.param(
            _sum(core_contributors=["A"]),
            _sum(core_contributors=["A", "B"]),
            200,
            id="other-core-contributors",
        ),
        pytest.param(_sum(core_contributors=["A"]), _sum(), 200, id="no-core-contributors"),
        pytest.param(_counted(3, 0), _counted(4, 1), 200, id="other-members-of-a-total"),
        pytest.param(
            _sum(core_contributors=["A"]),
            _sum(core_contributors=["A"], group_by=["recipient"]),
            409,
            id="another-group-by",
        ),
        pytest.param(
            _sum(),
            _sum(leave_out=[{"column": "donor", "values": ["A"]}]),
            409,
            id="another-member-left-out",
        ),
    ],
)
def test_a_republish_may_state_other_notes_and_the_stored_ones_stand(
    stored: dict[str, object], repeated: dict[str, object], status: int
) -> None:
    """A run's notes come from the wording and the code index of its day. A frame published again
    under others is the same computation. What the caller asked is compared."""
    store = FakeVersionRecordDatasetStore()
    client = publish_client(store)
    first = publish(client, publish_body(steps=[*_RETRIEVED, stored]))
    assert first.status_code == 200, first.text

    response = publish(client, publish_body(steps=[*_RETRIEVED, repeated]))

    assert response.status_code == status, response.text
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == [*_RETRIEVED, stored]


def test_a_republish_posting_reporters_summed_over_recorded_steps_is_accepted() -> None:
    """A pair whose record holds its steps takes no posted step: a republish's flag is
    compared as wording, as the steps a description serves carry it, and accepted."""
    store = FakeVersionRecordDatasetStore()
    client = publish_client(store)
    steps = quotient_steps()
    assert publish(client, publish_body(steps=steps)).status_code == 200

    flagged = [*steps[:-1], {**steps[-1], "reporters_summed": True}]
    response = publish(client, publish_body(steps=flagged))

    assert response.status_code == 200, response.text
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == steps


def test_a_contradicting_republish_is_refused_when_the_record_builder_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step comparison needs no record built, so a builder defect leaves the version's
    stored record to refuse steps that contradict it."""
    store = FakeVersionRecordDatasetStore()
    client = publish_client(store)
    steps = quotient_steps()
    assert publish(client, publish_body(steps=steps)).status_code == 200

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("builder defect")

    monkeypatch.setattr(version_descriptions, "publish_record_of", broken)
    response = publish(client, publish_body(steps=quotient_steps(kept_entities=37)))

    assert response.status_code == 409, response.text
    assert response.json()["code"] == "publish_conflict"
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == steps
