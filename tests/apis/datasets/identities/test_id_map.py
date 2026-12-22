"""The reduction of a rehearsal's outcomes to bare-id mappings
(`dfo_apis.datasets.identities.id_map.reduce_outcomes`)."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.identities.id_map import MappedId, reduce_outcomes
from dfo_apis.datasets.identities.import_v1 import Reference

_OLD = "spec_" + "a" * 32
_OTHER_OLD = "spec_" + "b" * 32
_NEW = "spec_" + "c" * 32
_OTHER_NEW = "spec_" + "d" * 32


def _ref(key: str, spec_id: str = _OLD, **options: object) -> Reference:
    return Reference(key=key, spec_id=spec_id, definition=None, options=dict(options))


def _publishable(candidate: str = _NEW, support: str = "single") -> dict[str, str]:
    return {"status": "publishable", "support": support, "candidate": candidate}


_HELD = {"status": "held", "reason": "no_family"}


@pytest.mark.parametrize("support", ["single", "bytes_equal", "rows_equal"])
def test_a_publishable_bare_id_maps_to_its_candidate_with_its_support(support):
    reduction = reduce_outcomes(
        [_ref("a"), _ref("b")],
        {"a": _publishable(support=support), "b": _publishable(support=support)},
    )

    assert reduction.mapped == {_OLD: MappedId(new_id=_NEW, support=support)}
    assert (reduction.held, reduction.ambiguous) == ({}, frozenset())


@pytest.mark.parametrize(
    "outcome",
    [_HELD, {"status": "pending", "support": "single", "candidate": _NEW}, {"candidate": _NEW}],
    ids=["held", "other-status", "no-status"],
)
def test_a_reference_not_stated_publishable_drops_its_old_id_and_leaves_the_others(outcome):
    reduction = reduce_outcomes(
        [_ref("a"), _ref("b"), _ref("c", _OTHER_OLD)],
        {"a": _publishable(), "b": outcome, "c": _publishable(_OTHER_NEW)},
    )

    assert reduction.mapped == {_OTHER_OLD: MappedId(new_id=_OTHER_NEW, support="single")}
    # Only a `held` outcome carries a reason to set the old id aside with; any other outcome
    # lists the old id as unpublishable, so no dropped id goes unrecorded.
    held = outcome is _HELD
    assert reduction.held == ({_OLD: "no_family"} if held else {})
    assert reduction.unpublishable == (frozenset() if held else frozenset({_OLD}))
    assert reduction.ambiguous == frozenset()


def test_a_reference_with_unknown_options_leaves_its_ids_other_references_alone():
    unknown = Reference(key="b", spec_id=_OLD, definition=None, options_unknown=True)
    lone = Reference(key="d", spec_id=_NEW, definition=None, options_unknown=True)
    outcomes = {
        "a": _publishable(),
        "b": {"status": "options_unknown"},
        "d": {"status": "options_unknown"},
        "c": _publishable(_OTHER_NEW),
    }

    reduction = reduce_outcomes([_ref("a"), unknown, lone, _ref("c", _OTHER_OLD)], outcomes)

    assert reduction.mapped.keys() == {_OLD, _OTHER_OLD}
    assert (reduction.held, reduction.unpublishable) == ({}, frozenset())
    assert reduction.no_bare_reference == {_NEW}


def test_an_ops_id_held_with_a_proof_reason_is_unpublishable():
    ops = "ops_" + "1" * 32
    reduction = reduce_outcomes(
        [_ref("a", ops)],
        {"a": {"status": "held", "reason": "population"}},
    )

    assert (reduction.held, reduction.unpublishable) == ({}, frozenset({ops}))


def test_an_old_id_both_held_and_unpublishable_is_held():
    reduction = reduce_outcomes(
        [_ref("a"), _ref("b")], {"a": _HELD, "b": {"status": "pending", "candidate": _NEW}}
    )

    assert (reduction.held, reduction.unpublishable) == ({_OLD: "no_family"}, frozenset())


def test_an_old_id_held_for_several_reasons_keeps_the_first_in_alphabetical_order():
    reduction = reduce_outcomes(
        [_ref("a"), _ref("b"), _ref("c")],
        {
            "a": {"status": "held", "reason": "pinned_variable"},
            "b": {"status": "held", "reason": "merge_unverified"},
            "c": _HELD,
        },
    )

    assert reduction.held == {_OLD: "merge_unverified"}


@pytest.mark.parametrize(
    "options",
    [{"party_totals": False}, {"without_party_totals": True}, {"groupby": ["recipient"]}],
    ids=["party-totals", "without-party-totals", "groupby"],
)
def test_a_reference_with_rendering_options_is_skipped(options):
    # The rendered reference has no outcome, and its held or other target would otherwise
    # drop the bare id.
    reduction = reduce_outcomes([_ref("a"), _ref("rendered", **options)], {"a": _publishable()})

    assert reduction.mapped == {_OLD: MappedId(new_id=_NEW, support="single")}


def test_a_reference_whose_party_totals_option_is_the_default_is_bare():
    reduction = reduce_outcomes(
        [_ref("a"), _ref("b", without_party_totals=False)],
        {"a": _publishable(), "b": _publishable(_OTHER_NEW)},
    )

    assert reduction.mapped == {}
    assert reduction.ambiguous == {_OLD}


def test_an_old_id_with_two_targets_maps_to_nothing():
    reduction = reduce_outcomes(
        [_ref("a"), _ref("b")], {"a": _publishable(), "b": _publishable(_OTHER_NEW)}
    )

    assert reduction.mapped == {}
    assert reduction.ambiguous == {_OLD}


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        (_publishable(support="graph_walk"), "unknown support"),
        ({"status": "held", "reason": "graph_walk"}, "unknown reason"),
    ],
    ids=["support", "reason"],
)
def test_an_unknown_support_or_reason_is_refused(outcome, match):
    with pytest.raises(ValueError, match=match):
        reduce_outcomes([_ref("a")], {"a": outcome})


def test_a_bare_reference_without_an_outcome_is_refused():
    with pytest.raises(KeyError):
        reduce_outcomes([_ref("a")], {})
