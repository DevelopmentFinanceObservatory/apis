"""Golden replay of the Jev binder. Each expected output is judged against the item's agreed label
of the evaluation set, so a change to an expectation is a judged change of behaviour.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dfo_apis.search.binding.binders.jev.assemble import JevAnswers, bind_result, frame_stated_form
from dfo_apis.search.binding.binders.jev.menu import jev_menu
from tests.apis.search.support._jev_golden import (
    GOLDEN,
    asked_ids,
    golden_paths,
    load_item,
    replay,
    store_expected,
    stored_ids,
    updating,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PATHS = golden_paths()


def test_the_golden_set_is_present():
    assert len(_PATHS) == 37


@pytest.mark.parametrize("path", _PATHS, ids=lambda p: p.stem)
def test_stored_answers_give_the_stored_output(path: Path):
    item = load_item(path)

    out, _conf = replay(item)

    if updating():
        store_expected(path, out)
        return
    assert out == item.expected


@pytest.mark.parametrize("path", _PATHS, ids=lambda p: p.stem)
def test_the_requests_ask_the_stored_questions(path: Path):
    item = load_item(path)

    bind, spans = asked_ids(item)

    assert sorted(bind + spans) == stored_ids(item)


@pytest.mark.parametrize("path", _PATHS, ids=lambda p: p.stem)
def test_the_house_policies_run_once_on_an_election_and_never_on_an_ask(path: Path):
    item = load_item(path)

    out, _conf = replay(item)

    assert item.policies.calls == (0 if out["bind"]["ask"] else 1)


@pytest.mark.parametrize("path", _PATHS, ids=lambda p: p.stem)
def test_a_redraft_of_the_elected_shape_gives_the_election_s_drafts(path: Path):
    item = load_item(path)
    result, _conf = bind_result(
        jev_menu(item.request), item.answers, stated_form=frame_stated_form(item.request.frame)
    )

    if result.output.ask is None:
        assert result.redraft is not None
        assert list(result.redraft(result.output.chosen_shape_index)) == list(
            result.output.bindings
        )


def test_the_loan_stands_beside_the_pick_on_the_taxonomy_that_states_it():
    """The stored Jev answers are altered so the loan is the one constraint recognised on the CRS
    pick, and DAC2a states it as non-grant finance in its taxonomy.
    """
    item = load_item(GOLDEN / "synthetic-74b382efc5_p0.json")
    stored = item.answers
    electq = {k: p for k, p in stored.choices["electq"].items() if k != "none"}
    answers = JevAnswers(
        nouls={**stored.nouls, "n|how:crsPurpose|8": 0.01},
        choices={**stored.choices, "electq": electq},
    )
    out, _conf = replay(item, answers=answers)
    result, _conf = bind_result(
        jev_menu(item.request), answers, stated_form=frame_stated_form(item.request.frame)
    )

    assert out["bind"]["shape"] == 0
    assert out["rules"] == []
    assert result.policy_pool is not None and result.policy_choice is not None
    assert 1 in set(result.policy_pool.measuring) - result.policy_choice.dropped
    assert result.redraft is not None
    loan = ("how", "dacTypeOfFinance", "value", ["DACTypeOfFinanceNonGrants"], "mentioned")
    assert loan in [
        (d.axis, d.property_dcid, d.kind, d.value_dcids, d.evidence) for d in result.redraft(1)
    ]
