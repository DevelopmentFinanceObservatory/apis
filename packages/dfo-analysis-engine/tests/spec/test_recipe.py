"""Tests for `dfo_analysis_engine.spec.recipe`: the normal form and the two hashes.

The tests of `build_recipe`, which reads a materialisation store, stay with that
function.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import pytest

from dfo_analysis_engine.spec.op_spec import ParameterInvalid
from dfo_analysis_engine.spec.recipe import (
    RollingRefInvalid,
    check_rolling_entries,
    left_out_coverage,
    normal_form,
    normal_form_hash,
    replay_key,
    rolling_places,
)

_IDENTITY = "0.3.0|1.0.0|0.2.0"
_OPTIONS: dict[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}


_ROOT_NODE = {
    "frame": {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32},
    "root": 0,
}
_ROOTS = [{"dataset": {"spec_id": "spec_" + "a" * 32}, "options": _OPTIONS}]
_LATEST = {"anchor": "latest", "offset": 0, "rule": "half1"}
_TEN_BACK = {"anchor": "latest", "offset": -10, "rule": "half1"}


def _node(verb: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """A hand-built derived node over one root."""
    frame_ref = _ROOT_NODE["frame"]
    return {
        "frame": {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32},
        "op_spec": {
            "identity_version": "ops1",
            "verb": verb,
            "frame_ref": frame_ref,
            "parameters": parameters,
        },
        "inputs": {"frame_ref": _ROOT_NODE},
    }


def _growth(start: str, end: str, rolling: dict[str, Any] | None) -> dict[str, Any]:
    parameters: dict[str, Any] = {"window_start": start, "window_end": end, "entity_by": ["r"]}
    return _node("growth", parameters if rolling is None else parameters | {"rolling": rolling})


def _threshold(value: str, rolling: dict[str, Any] | None) -> dict[str, Any]:
    predicate = {"kind": "ordered_threshold", "column": "time_period", "op": "gte", "value": value}
    return _node(
        "filter",
        {"predicates": [predicate if rolling is None else predicate | {"rolling": rolling}]},
    )


_ANCHOR_ROOT = {
    "frame": {"spec_id": "spec_" + "b" * 32, "content_version": "cv_" + "2" * 32},
    "root": 1,
}
_ANCHORED_ROOTS = [*_ROOTS, {"dataset": {"spec_id": "spec_" + "b" * 32}, "options": _OPTIONS}]


@pytest.mark.parametrize(
    ("anchors", "expected"),
    [
        pytest.param({}, {}, id="no-anchor-roots"),
        pytest.param(
            {"anchor_roots": [_ROOT_NODE, _ANCHOR_ROOT]},
            {
                "anchor_roots": [
                    {"spec_id": "spec_" + "a" * 32, "rendering": _OPTIONS},
                    {"spec_id": "spec_" + "b" * 32, "rendering": _OPTIONS},
                ]
            },
            id="anchor-roots-as-their-roots",
        ),
    ],
)
def test_the_normal_form_names_no_frame_and_no_root_version(
    anchors: dict[str, Any], expected: dict[str, Any]
) -> None:
    """A node's anchor roots, which its tree's latest period is taken over, stay in the
    normal form as roots do."""
    assert normal_form(_growth("2013", "2023", None) | anchors, _ANCHORED_ROOTS) == {
        "identity_version": "ops1",
        "verb": "growth",
        "parameters": {"window_start": "2013", "window_end": "2023", "entity_by": ["r"]},
        "inputs": {"frame_ref": {"spec_id": "spec_" + "a" * 32, "rendering": _OPTIONS}},
        **expected,
    }


def test_the_normal_form_drops_each_literal_a_rolling_overlay_governs() -> None:
    both = {"window_start": _TEN_BACK, "window_end": _LATEST}

    assert normal_form(_growth("2013", "2023", both), _ROOTS)["parameters"] == {
        "entity_by": ["r"],
        "rolling": both,
    }
    # Only the governed end is dropped, and a fixed window keeps both.
    assert normal_form(_growth("2013", "2023", {"window_end": _LATEST}), _ROOTS)["parameters"] == {
        "window_start": "2013",
        "entity_by": ["r"],
        "rolling": {"window_end": _LATEST},
    }
    assert normal_form(_threshold("2023", _LATEST), _ROOTS)["parameters"] == {
        "predicates": [
            {"kind": "ordered_threshold", "column": "time_period", "op": "gte", "rolling": _LATEST}
        ]
    }


def test_the_normal_form_names_left_out_members_without_what_each_covers() -> None:
    entry = {"column": "reporter", "values": ["g7"]}
    covered = {**entry, "covered": {"g7": {"refs": ["a", "b"], "group": True}}}

    assert normal_form(_node("aggregate", {"leave_out": [covered]}), _ROOTS)["parameters"] == {
        "leave_out": [entry]
    }


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        (
            _growth("2013", "2023", {"window_start": _TEN_BACK, "window_end": _LATEST}),
            _growth("2014", "2024", {"window_start": _TEN_BACK, "window_end": _LATEST}),
            True,
        ),
        (_growth("2013", "2023", None), _growth("2014", "2024", None), False),
        (
            _growth("2013", "2023", {"window_end": _LATEST}),
            _growth("2014", "2024", {"window_end": _LATEST}),
            False,
        ),
        (
            _growth("2013", "2023", {"window_start": _TEN_BACK, "window_end": _LATEST}),
            _growth("2013", "2023", {"window_start": _LATEST, "window_end": _LATEST}),
            False,
        ),
        (_threshold("2023", _LATEST), _threshold("2024", _LATEST), True),
        (_threshold("2023", None), _threshold("2024", None), False),
        (_threshold("2023", _LATEST), _threshold("2023", None), False),
    ],
    ids=[
        "rolling-window-moved",
        "fixed-window-moved",
        "half-rolling-window-moved-at-its-fixed-end",
        "rolling-offset-changed",
        "rolling-threshold-moved",
        "fixed-threshold-moved",
        "rolling-against-fixed-threshold",
    ],
)
def test_only_a_rolling_literal_can_move_without_moving_the_normal_form_hash(
    first: dict[str, Any], second: dict[str, Any], same: bool
) -> None:
    hashes = [normal_form_hash(normal_form(tree, _ROOTS)) for tree in (first, second)]

    assert (hashes[0] == hashes[1]) is same


def test_the_two_hashes_are_sha256_of_their_documented_preimages() -> None:
    """Pinned to bytes written out here: apis indexes both values, so a change to
    either preimage orphans every stored recipe."""
    normal = {"spec_id": "spec_" + "a" * 32, "rendering": {"layout": "frame"}}
    normal_bytes = (
        b'{"identity_version":"rnf1","recipe":{"rendering":{"layout":"frame"},'
        b'"spec_id":"spec_' + b"a" * 32 + b'"}}'
    )
    hashed = normal_form_hash(normal)
    roots = [
        {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32},
        {"spec_id": "spec_" + "b" * 32, "content_version": "cv_" + "2" * 32},
    ]
    replay_bytes = (
        b'{"execution_identities":["0.2.0|1.0.0|0.2.0","0.3.0|1.0.0|0.2.0"],'
        b'"identity_version":"rpk1","normal_form_hash":"' + hashed.encode() + b'","roots":['
        b'{"content_version":"cv_' + b"1" * 32 + b'","spec_id":"spec_' + b"a" * 32 + b'"},'
        b'{"content_version":"cv_' + b"2" * 32 + b'","spec_id":"spec_' + b"b" * 32 + b'"}]}'
    )

    assert hashed == f"rnf_{hashlib.sha256(normal_bytes).hexdigest()[:32]}"
    assert (
        replay_key(
            normal_form_hash=hashed,
            root_datasets=roots,
            execution_identities=[_IDENTITY, "0.2.0|1.0.0|0.2.0", _IDENTITY],
        )
        == f"rpk_{hashlib.sha256(replay_bytes).hexdigest()[:32]}"
    )
    # Root order is part of the key: it says which root has which version.
    assert replay_key(
        normal_form_hash=hashed, root_datasets=roots[::-1], execution_identities=[_IDENTITY]
    ) != replay_key(normal_form_hash=hashed, root_datasets=roots, execution_identities=[_IDENTITY])


def test_the_replay_key_names_what_was_covered_only_where_a_member_is_left_out() -> None:
    named: dict[str, Any] = {
        "normal_form_hash": "rnf_" + "0" * 32,
        "root_datasets": [_ROOT_NODE["frame"]],
        "execution_identities": [_IDENTITY],
    }

    def key(parameters: dict[str, Any]) -> str:
        coverage = left_out_coverage(_node("aggregate", parameters))
        return replay_key(**named, left_out_coverage=coverage)

    def without(*bodies: str) -> dict[str, Any]:
        covered = {"g7": {"refs": list(bodies), "group": True}}
        return {"leave_out": [{"column": "reporter", "values": ["g7"], "covered": covered}]}

    assert key({}) == replay_key(**named)
    assert len({key({}), key(without("a")), key(without("a", "b"))}) == 3


@pytest.mark.parametrize(
    ("node", "at"),
    [
        pytest.param(
            _growth("2013", "2023", {"window_end": {"anchor": "latest", "offset": 0}}),
            "rolling.window_end",
            id="overlay-without-rule",
        ),
        pytest.param(
            _growth("2013", "2023", {"window_end": {"anchor": "latest", "rule": "half1"}}),
            "rolling.window_end",
            id="overlay-without-offset",
        ),
        pytest.param(
            _threshold("2023", {"anchor": "latest", "offset": 1, "rule": "half1"}),
            "predicates.0.rolling",
            id="predicate-ahead-of-the-latest",
        ),
    ],
)
def test_a_stored_rolling_entry_that_is_no_rolling_ref_raises(
    node: dict[str, Any], at: str
) -> None:
    """A stored recipe whose rolling entry does not parse as `RollingRef` is corrupt. The
    walk of its rolling places raises, naming the entry."""
    parameters = node["op_spec"]["parameters"]

    with pytest.raises(RollingRefInvalid) as raised:
        list(rolling_places(parameters))
    assert raised.value.at == at


@pytest.mark.parametrize(
    "rolling",
    [
        pytest.param(_LATEST, id="a-rolling-reference"),
        pytest.param({"anchor": "latest", "offset": 1, "rule": "half1"}, id="unparsed-object"),
        pytest.param("latest", id="not-an-object"),
    ],
)
def test_the_normal_form_drops_the_value_of_a_predicate_whose_rolling_is_set(
    rolling: object,
) -> None:
    (predicate,) = normal_form(_threshold("2023", rolling), _ROOTS)["parameters"]["predicates"]

    assert "value" not in predicate


def test_rolling_places_read_any_sequence_of_predicates_and_refuse_a_string() -> None:
    predicate = {"kind": "ordered_threshold", "column": "time_period", "op": "gte"}
    rolling = {**predicate, "value": "2023", "rolling": _LATEST}

    assert [key for _, key, _ in rolling_places({"predicates": (predicate, rolling)})] == ["value"]
    assert list(rolling_places({"predicates": None})) == []
    with pytest.raises(ParameterInvalid) as raised:
        list(rolling_places({"predicates": "gte"}))
    assert raised.value.at == "predicates"


def _without(node: dict[str, Any], *path: str | int) -> dict[str, Any]:
    """`node` with the member at `path` removed."""
    copied = copy.deepcopy(node)
    holder = copied
    for key in path[:-1]:
        holder = holder[key]
    del holder[path[-1]]
    return copied


_GROWTH = _growth("2014", "2024", {"window_start": _TEN_BACK, "window_end": _LATEST})


@pytest.mark.parametrize(
    ("tree", "at"),
    [
        pytest.param(["a list"], "tree", id="tree-not-an-object"),
        pytest.param(None, "tree", id="no-tree"),
        pytest.param(_without(_GROWTH, "op_spec"), "tree.op_spec", id="no-op-spec"),
        pytest.param(
            _without(_GROWTH, "op_spec", "parameters"),
            "tree.op_spec.parameters",
            id="no-parameters",
        ),
        pytest.param({**_GROWTH, "inputs": [_ROOT_NODE]}, "tree.inputs", id="inputs-a-list"),
        pytest.param(
            {**_GROWTH, "inputs": {"frame_ref": "spec_a"}},
            "tree.inputs.frame_ref",
            id="input-not-an-object",
        ),
        pytest.param(
            _node("filter", {"predicates": ["gte"]}),
            "tree.op_spec.parameters.predicates.0",
            id="predicate-not-an-object",
        ),
        pytest.param(
            _threshold("2023", "latest"),
            "tree.op_spec.parameters.predicates.0.rolling",
            id="predicate-rolling-not-an-object",
        ),
        pytest.param(
            _without(_threshold("2023", _LATEST), "op_spec", "parameters", "predicates", 0, "op"),
            "tree.op_spec.parameters.predicates.0",
            id="rolling-threshold-without-op",
        ),
        pytest.param(
            _growth("2014", "2024", {"window_start": _TEN_BACK, "window_middle": _LATEST}),
            "tree.op_spec.parameters.rolling.window_middle",
            id="overlay-naming-an-unstated-parameter",
        ),
        pytest.param(
            {
                **_GROWTH,
                "inputs": {
                    "frame_ref": _without(
                        _GROWTH, "op_spec", "parameters", "rolling", "window_start", "rule"
                    )
                },
            },
            "tree.inputs.frame_ref.op_spec.parameters.rolling.window_start",
            id="nested-entry-without-rule",
        ),
        pytest.param(
            _growth("2014", "2024", {"rolling": _LATEST}),
            "tree.op_spec.parameters.rolling.rolling",
            id="overlay-naming-the-overlay",
        ),
        pytest.param(
            _node("growth", {"entity_by": ["r"], "unit": "2024", "rolling": {"unit": _LATEST}}),
            "tree.op_spec.parameters.rolling.unit",
            id="overlay-naming-a-parameter-that-holds-no-period",
        ),
        pytest.param(
            {**_GROWTH, "inputs": {"frame_ref": _without(_GROWTH, "op_spec")}},
            "tree.inputs.frame_ref.op_spec",
            id="nested-node-without-op-spec",
        ),
    ],
)
def test_a_stored_tree_without_the_objects_the_walk_reads_raises_naming_the_node(
    tree: object, at: str
) -> None:
    with pytest.raises(ParameterInvalid) as raised:
        check_rolling_entries(tree)

    assert raised.value.at == at


def _rank_left_out() -> dict[str, Any]:
    """A stored anchored rank whose window bounds are left for `latest` to fill."""
    return _node(
        "rank",
        {"rank_by": ["r"], "rolling": {"window_start": _LATEST, "window_end": _LATEST}},
    )


@pytest.mark.parametrize(
    "tree",
    [
        pytest.param(_rank_left_out(), id="window-bounds"),
        pytest.param(
            _without(
                _threshold("2023", _LATEST), "op_spec", "parameters", "predicates", 0, "value"
            ),
            id="threshold-value",
        ),
    ],
)
def test_a_stored_tree_leaving_out_a_literal_latest_fills_passes(tree: dict[str, Any]) -> None:
    """The literals `latest` fills (`op_spec.latest_fills`) are the ones a stored tree may
    leave out, as `evaluate` reads it."""
    check_rolling_entries(tree)
