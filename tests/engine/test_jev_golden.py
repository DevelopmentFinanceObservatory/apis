"""Golden replay of the Jev binder: stored Jev answers give each item's expected output.

Each item (`_jev_golden`) holds the answers Jev gave on one dev item and the bind output,
quantity read and election rules the assembler builds from them under the house policies in
`binders/house_policy.py`. Each expected output is the assembler's own, judged against the
item's agreed label of the evaluation set, so a change to an expectation is a judged change
of behaviour. The requests ask exactly the questions those answers answer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from search.engine.binders.house_policy import POLICY_ORDER
from search.engine.binders.jev_assemble import JevAnswers, assemble_quantity, bind_result
from search.engine.binders.jev_menu import jev_menu
from tests.engine._jev_golden import (
    GOLDEN,
    asked_ids,
    golden_paths,
    ground,
    load_item,
    replay,
    store_expected,
    stored_ids,
    updating,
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
    """The bind request, the span round its answers call for, and the quantity request
    together ask every stored question except ``topic`` and ``within|i``, and only the
    quantity request asks the ``q|`` questions."""
    item = load_item(path)

    bind, spans, quantity = asked_ids(item)

    assert sorted(bind + spans + quantity) == stored_ids(item)
    assert not [q for q in bind if q.startswith("q|")]
    assert quantity and all(q.startswith("q|") for q in quantity)


@pytest.mark.parametrize("path", _PATHS, ids=lambda p: p.stem)
def test_the_house_policies_run_once_on_an_election_and_never_on_an_ask(path: Path):
    item = load_item(path)

    out, _conf = replay(item)

    assert item.policies.calls == (0 if out["bind"]["ask"] else 1)


@pytest.mark.parametrize("path", _PATHS, ids=lambda p: p.stem)
def test_a_redraft_of_the_elected_shape_gives_the_election_s_drafts(path: Path):
    """The step after the election drafts the house rule's dataset's shape the menu holds
    from the bind's own answers (`BindResult.redraft`), so drafting the elected shape so
    gives the drafts the election gave it."""
    item = load_item(path)
    shapes = item.request.shapes
    quantity = ground(
        assemble_quantity(item.answers, item.denominators), item.quantity_variable, shapes
    )
    result, _conf = bind_result(
        jev_menu(item.request), item.answers, stated_form=quantity.stated_form
    )

    if result.output.ask is None:
        assert result.redraft is not None
        assert list(result.redraft(result.output.chosen_shape_index)) == list(
            result.output.bindings
        )


def test_a_house_policy_moves_the_loan_to_the_taxonomy_that_states_it():
    """ "World Bank loans" to Tanzania, with Jev's support for the CRS purpose "action
    relating to debt" at 0.01 in place of the stored 0.67, and no ``none`` share in
    ``electq`` in place of the stored 0.95, under which the part asks (the golden item):
    the loan is then the one constraint Jev recognised on its CRS pick, DAC2a, the
    recipient default, states it as non-grant finance in its own taxonomy, and the dataset
    policy, run in the step's order (`POLICY_ORDER`), moves the part there. The bind's own
    step runs no dataset policy (`BIND_POLICIES`): there the move is the step's after the
    election (`phase_rank_bind._house_dataset_seat`)."""
    item = load_item(GOLDEN / "synthetic-74b382efc5_p0.json")
    item.policies.policies = POLICY_ORDER
    stored = item.answers
    electq = {k: p for k, p in stored.choices["electq"].items() if k != "none"}
    answers = JevAnswers(
        nouls={**stored.nouls, "n|how:crsPurpose|8": 0.01},
        choices={**stored.choices, "electq": electq},
    )

    out, _conf = replay(item, answers=answers)

    assert out["bind"]["shape"] == 1
    assert out["rules"] == ["house: default_dataset"]
    assert ["how", "dacTypeOfFinance", "value", ["DACTypeOfFinanceNonGrants"], "mentioned"] in out[
        "bind"
    ]["bindings"]
