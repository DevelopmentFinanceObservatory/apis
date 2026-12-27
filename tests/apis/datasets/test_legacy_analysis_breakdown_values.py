"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import pytest
from dfo_client_contract import analysis_summary
from dfo_client_contract.analysis_summary import check_wire_summary, summary_bytes

from dfo_apis.datasets.analysis.runner import planning
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._groupby_index_doubles import _hierarchical_code_index
from tests.apis.datasets.test_analysis_breakdown_values import (
    _keep,
    _sharing,
)
from tests.apis.datasets.test_analysis_summed_roots import _aggregate
from tests.apis.datasets.test_legacy_analysis_summed_roots import _count_work, _post, _rig


@pytest.mark.parametrize("column", ["testAxis", "stat_var_testAxis"])
def test_a_dcid_a_publisher_code_and_a_label_key_one_answer(
    monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    """Each spelling of the code `TestAxisA` reads the rows of that code alone, and the
    spellings after the first answer from the first one's stored answer, evaluating nothing."""
    client, _, root = _rig()

    first = _post(client, _aggregate(_keep(root, column, ["TestAxisA"]), group_by=["recipient"]))
    assert first.status_code == 200, first.text
    work = _count_work(monkeypatch)
    again = [
        _post(client, _aggregate(_keep(root, column, [value]), group_by=["recipient"]))
        for value in ("A", "axis value a", "Axis value A")
    ]

    assert first.json()["rows"] == 1
    assert [one.json() for one in again] == [first.json()] * 3
    assert work["evaluated"] == 0
    everything = _post(client, _aggregate(root, group_by=["recipient"]))
    assert everything.json()["frame_content_version"] != first.json()["frame_content_version"]


def test_an_ambiguous_label_refuses_with_its_candidates() -> None:
    """A text two codes of the axis hold refuses before any frame is read, naming both."""
    client, _, root = _rig(code_index=_sharing(_hierarchical_code_index(), synonym="shared"))

    response = _post(
        client, _aggregate(_keep(root, "testAxis", ["Shared"]), group_by=["recipient"])
    )

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "breakdown_label_ambiguous"
    assert problem["retry_mode"] == "correct_and_retry"
    assert problem["fix"]["column"] == "testAxis"
    assert problem["fix"]["candidates"] == [
        {"dcid": "TestAxisA", "label": "Axis value A"},
        {"dcid": "TestAxisB", "label": "Axis value B"},
    ]


def test_a_verification_records_an_ambiguous_label_as_its_refusal() -> None:
    """A verification whose filter label names two codes answers 200, the refusal recorded."""
    settings = settings_with(DatasetsBuildSettings.from_env(), update={"verify_principal": "probe"})
    client, _, root = _rig(
        code_index=_sharing(_hierarchical_code_index(), synonym="shared"), settings=settings
    )
    tree = _aggregate(_keep(root, "testAxis", ["Shared"]), group_by=["recipient"])

    response = client.post(
        "/api/datasets/analysis",
        json={"tree": tree, "verify": True},
        headers={"x-dfo-principal": "probe"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["outcome"], body["refusal_code"]) == ("not_stored", "breakdown_label_ambiguous")


def test_an_unmatched_breakdown_filter_names_the_codes_its_column_holds() -> None:
    """A value naming no code keeps no row, and the result names the dcids the column holds
    with their labels beside them."""
    client, _, root = _rig()
    summed = {
        **root,
        "rendering": {"columns": [], "groupby": {"by": ["testAxis", "time_period"], "op": "sum"}},
    }

    response = _post(client, _keep(summed, "testAxis", ["Z"]))

    assert response.status_code == 200, response.text
    (unmatched,) = response.json()["summary"]["bounded"]["unmatched_breakdown_values"]
    assert unmatched["labels"] == ["TestAxisA", "TestAxisB"]
    assert unmatched["codes"] == [
        {"dcid": "TestAxisA", "label": "Axis value A"},
        {"dcid": "TestAxisB", "label": "Axis value B"},
    ]


@pytest.mark.parametrize(
    ("stored", "same_frame"),
    [
        # A label stored before the cells held dcids names the code the frame now holds.
        (["Axis value A"], False),
        # Values the frame still holds stay as stored, so the derived root keeps its ids.
        (["TestAxisA", "Axis value A"], True),
    ],
    ids=["label", "resolved"],
)
def test_a_stored_recipe_filter_value_keeps_the_rows_of_its_code(
    monkeypatch: pytest.MonkeyPatch, stored: list[str], same_frame: bool
) -> None:
    """A derived root over a recipe whose filter holds `stored` reads the rows of `TestAxisA`
    from a frame whose `testAxis` cells hold dcids, and names its stored pair while the frame
    holds every stored value's code as stored."""
    client, _, root = _rig()
    summed = {
        **root,
        "rendering": {"columns": [], "groupby": {"by": ["testAxis", "time_period"], "op": "sum"}},
    }
    with monkeypatch.context() as as_stored:
        as_stored.setattr(planning, "resolved_breakdown_values", lambda step, _codes: step)
        first = _post(client, _keep(summed, "testAxis", stored))
    assert first.status_code == 200, first.text
    (member,) = first.json()["ref"]["members"]
    derived = {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}

    alone = _post(client, derived)
    response = _post(client, _keep(derived, "testAxis", ["TestAxisA"]))

    assert alone.status_code == response.status_code == 200, response.text
    assert [alone.json()["rows"], response.json()["rows"]] == [1, 1]
    assert (alone.json()["ref"] == first.json()["ref"]) is same_frame
    assert (first.json()["rows"] == 1) is same_frame


def _unlabelled(summary: dict) -> dict:
    """`summary` as the engine states it, before the codes its unmatched values hold are named."""
    bounded = summary["bounded"]
    return {
        **summary,
        "bounded": {
            **bounded,
            "unmatched_breakdown_values": [
                {name: value for name, value in entry.items() if name != "codes"}
                for entry in bounded["unmatched_breakdown_values"]
            ],
        },
    }


@pytest.mark.parametrize("path", ["fresh", "stored"])
def test_the_byte_ceiling_is_measured_on_the_summary_as_served(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Naming the codes an unmatched value holds (`analysis._with_unmatched_codes`) adds bytes
    after the engine bounds its summary, and a stored answer's move facts are stated again
    when it is read. A ceiling the engine's summary fits and the labelled one passes is
    measured on the summary served, fresh or stored: it is stated by its header."""
    tree = _keep(
        {
            **_rig()[2],
            "rendering": {
                "columns": [],
                "groupby": {"by": ["testAxis", "time_period"], "op": "sum"},
            },
        },
        "testAxis",
        ["Z"],
    )
    client, _, _ = _rig()
    labelled = _post(client, tree).json()["summary"]
    ceiling = summary_bytes(_unlabelled(labelled))
    assert ceiling < summary_bytes(labelled)
    if path == "stored":
        monkeypatch.setattr(analysis_summary, "SUMMARY_MAX_BYTES", ceiling)
        served = _post(client, tree)
    else:
        monkeypatch.setattr(analysis_summary, "SUMMARY_MAX_BYTES", ceiling)
        served = _post(_rig()[0], tree)

    assert served.status_code == 200, served.text
    summary = served.json()["summary"]
    assert check_wire_summary(summary) == "omitted"
    assert summary_bytes(summary) <= ceiling
