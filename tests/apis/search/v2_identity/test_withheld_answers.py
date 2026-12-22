"""An answer over a withdrawn dataset at identity version 2, where the identity has fields and a
slot state it lacks at version 1. The tests are those of `tests/apis/search/test_withheld_figures.py`."""

from tests.apis.search.test_withheld_figures import (
    pytestmark,
    test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked,
    test_a_repeated_question_follows_a_takedown_of_one_of_its_datasets,
    test_a_stream_states_a_withdrawn_part_without_figures_in_every_event,
    test_a_withheld_composite_states_no_year_its_tables_serve,
    test_a_withheld_group_answer_holds_no_digit_the_question_lacks,
    test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling,
    test_every_number_says_which_dataset_it_was_read_from,
)

__all__ = [
    "pytestmark",
    "test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked",
    "test_a_repeated_question_follows_a_takedown_of_one_of_its_datasets",
    "test_a_stream_states_a_withdrawn_part_without_figures_in_every_event",
    "test_a_withheld_composite_states_no_year_its_tables_serve",
    "test_a_withheld_group_answer_holds_no_digit_the_question_lacks",
    "test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling",
    "test_every_number_says_which_dataset_it_was_read_from",
]
