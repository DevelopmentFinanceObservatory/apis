"""An answer over a withdrawn dataset at identity version 2, where the identity has fields and a
slot state it lacks at version 1. The tests are those of `tests/apis/search/test_withheld_figures.py`,
and those of the datasets only this version stores."""

import pytest

from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_apis.v2.answer import edits
from dfo_apis.v2.edits import edited_definition
from search.engine import withheld_options
from search.engine.withheld_options import Picks
from tests.apis.search.support._picks import stated_picks
from tests.apis.search.test_withheld_figures import (
    _recorded,
    pytestmark,
    test_a_departure_loses_the_year_of_a_total_whose_dataset_is_withdrawn,
    test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked,
    test_a_repeated_question_follows_a_takedown_of_one_of_its_datasets,
    test_a_stream_states_a_withdrawn_part_without_figures_in_every_event,
    test_a_switch_that_moves_a_default_of_another_axis_reads_the_moved_dataset,
    test_a_withheld_composite_states_no_year_its_tables_serve,
    test_a_withheld_group_answer_holds_no_digit_the_question_lacks,
    test_an_option_loses_its_rows_and_years_while_the_dataset_a_pick_of_it_reads_is_withdrawn,
    test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling,
    test_every_number_says_which_dataset_it_was_read_from,
)

__all__ = [
    "pytestmark",
    "test_a_departure_loses_the_year_of_a_total_whose_dataset_is_withdrawn",
    "test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked",
    "test_a_repeated_question_follows_a_takedown_of_one_of_its_datasets",
    "test_a_stream_states_a_withdrawn_part_without_figures_in_every_event",
    "test_a_switch_that_moves_a_default_of_another_axis_reads_the_moved_dataset",
    "test_a_withheld_composite_states_no_year_its_tables_serve",
    "test_a_withheld_group_answer_holds_no_digit_the_question_lacks",
    "test_an_option_loses_its_rows_and_years_while_the_dataset_a_pick_of_it_reads_is_withdrawn",
    "test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling",
    "test_every_number_says_which_dataset_it_was_read_from",
]


_UNRELATED = frozenset({"spec_" + "f" * 32})


@pytest.mark.parametrize("case", ["answer-definite-fetch", "crs-001"])
def test_an_option_beside_a_version_1_dataset_is_known_by_the_dataset_its_edit_stores(
    case: str,
) -> None:
    """The set holds the version 2 id `/v2/datasets` gives the edit of the imported dataset."""
    (part,) = _recorded(case).parts
    assert isinstance(part, DefinitePart)
    spec = part.spec
    assert spec.definition.identity.identity_version == "spec1"
    base = edits.public_of(spec.definition.identity.model_dump(mode="json", exclude_none=True))
    assert base is not None
    stated = stated_picks(spec)
    slots = [pick for pick in stated if pick[0] != "scope"]
    assert slots
    picks = Picks()
    for prop, code in slots:
        stored, _ = edited_definition(
            base,
            {"set": {"slots": {prop: code}}},
            base_id=spec.spec_id,
            rules=runtime.runtime_rules(),
        )
        left = {pick: held for pick, held in stated.items() if pick != (prop, code)}
        assert stated_picks(picks.shown(spec, frozenset({stored}))) == left


def test_an_option_no_family_holds_loses_its_figures_without_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (part,) = _recorded("answer-definite-fetch").parts
    assert isinstance(part, DefinitePart)
    assert stated_picks(part.spec)

    def unplaced(_: BaseIdentity) -> str:
        raise FamilyUnplaced("Ambiguous family")

    monkeypatch.setattr(withheld_options, "unrecorded_spec_id", unplaced)
    picks = Picks()
    assert stated_picks(picks.shown(part.spec, _UNRELATED)) == {}
    assert not picks.faulted()
