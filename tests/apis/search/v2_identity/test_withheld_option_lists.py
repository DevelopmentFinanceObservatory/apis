"""The two options routes over a withdrawn dataset at identity version 2. The tests are those of
`tests/apis/search/test_withheld_option_lists.py`, and those of the ids only this version has."""

import pytest

from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.stores.specs import runtime
from dfo_apis.v2.answer import edits
from dfo_apis.v2.edits import edited_definition
from tests.apis.search.test_withheld_option_lists import (
    _KENYA,
    _PURPOSE,
    _UGANDA,
    Doors,
    _place,
    converting,
    doors,
    pytestmark,
    test_a_list_that_states_no_figure_asks_for_no_withdrawal,
    test_a_withdrawal_changes_the_etag_of_the_page_it_changes,
    test_an_option_states_no_figure_while_the_dataset_a_pick_of_it_reads_is_withdrawn,
    test_an_option_whose_dataset_cannot_be_worked_out_states_no_figure,
    test_no_option_of_a_withdrawn_dataset_states_a_figure,
    test_the_currencies_of_a_withdrawn_dataset_are_not_listed,
)

__all__ = [
    "converting",
    "doors",
    "pytestmark",
    "test_a_list_that_states_no_figure_asks_for_no_withdrawal",
    "test_a_withdrawal_changes_the_etag_of_the_page_it_changes",
    "test_an_option_states_no_figure_while_the_dataset_a_pick_of_it_reads_is_withdrawn",
    "test_an_option_whose_dataset_cannot_be_worked_out_states_no_figure",
    "test_no_option_of_a_withdrawn_dataset_states_a_figure",
    "test_the_currencies_of_a_withdrawn_dataset_are_not_listed",
]


def _public(spec: Spec) -> dict:
    return edits.public_of(spec.definition.identity.model_dump(mode="json", exclude_none=True))


@pytest.mark.parametrize("axis", ["provider", _PURPOSE])
def test_the_dataset_looked_up_for_an_item_is_the_one_its_edit_stores(
    doors: Doors, axis: str
) -> None:
    """For every item but that of the dataset itself."""
    before = doors.page(axis)
    seen = 0
    for ref, item in before.rest.items():
        dataset, _ = edited_definition(
            _public(doors.spec),
            item["edit"],
            base_id=doors.spec.spec_id,
            rules=runtime.runtime_rules(),
        )
        if dataset == doors.spec.spec_id:
            continue
        doors.reader.ids = frozenset({dataset})
        assert doors.page(axis).figures == before.figures | {ref: {}}
        seen += 1
    assert seen


def test_a_version_1_identity_is_looked_up_as_the_dataset_it_is_answered_as(doors: Doors) -> None:
    """The set holds the version 2 id of the answer to a posted version 1 identity."""
    spec_id, kenya = _place(_KENYA)
    posted = kenya.model_dump(
        mode="json", exclude_none=True, exclude={"family", "party_totals"}
    ) | {"identity_version": "spec1"}
    posted["slots"] = [s for s in posted["slots"] if s["binding"]["state"] != "absent"]
    before = doors.api(identity=posted)
    doors.reader.ids = frozenset({_place(_UGANDA)[0]})
    assert doors.api(identity=posted).figures == before.figures | {_UGANDA: {}}
    doors.reader.ids = frozenset({spec_id})
    assert not any(doors.api(identity=posted).figures.values())
