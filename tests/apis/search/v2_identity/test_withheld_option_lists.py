"""Route 7 over a withdrawn dataset: the dataset each option is looked up as is the one its
edit stores."""

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from typing import Any

import pytest

from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.v2.answer import edits
from dfo_apis.v2.edits import edited_definition
from search.engine.dataset_forms import dataset_forms
from tests.apis.search.test_v2_dataset_options import OPEN_DONOR_TO_GUATEMALA, Rig, _options, rig
from tests.apis.search.test_withheld_figures import _Reader
from tests.apis.search.test_withheld_option_lists import (
    _KENYA,
    _PURPOSE,
    _UGANDA,
    Doors,
    Listed,
    _place,
    converting,
    doors,
    listed_page,
    pytestmark,
)

__all__ = [
    "converting",
    "doors",
    "pytestmark",
    "rig",
]


def _public(spec: Spec) -> dict:
    return edits.public_of(spec.definition.identity.model_dump(mode="json", exclude_none=True))


def _each_edit_withdrawn(
    page: Callable[[], Listed], reader: _Reader, base: Mapping[str, Any], base_id: str
) -> int:
    """Withdraw the dataset each item's edit stores, one at a time. That item alone loses its
    figures. The number of items checked."""
    before = page()
    seen = 0
    for ref, item in before.rest.items():
        if "edit" not in item or not before.figures[ref]:
            continue
        dataset, _ = edited_definition(
            base, item["edit"], base_id=base_id, rules=runtime.runtime_rules()
        )
        if dataset == base_id:
            continue
        reader.ids = frozenset({dataset})
        assert page().figures == before.figures | {ref: {}}
        seen += 1
    return seen


@pytest.mark.parametrize("axis", ["provider", _PURPOSE])
def test_the_dataset_looked_up_for_an_item_is_the_one_its_edit_stores(
    doors: Doors, axis: str
) -> None:
    """For every item but that of the dataset itself."""
    page = partial(doors.page, axis)
    assert _each_edit_withdrawn(page, doors.reader, _public(doors.spec), doors.spec.spec_id)


def test_api_places_are_withdrawn_under_the_version_2_ids_too(doors: Doors) -> None:
    """`/api` lists the places beside Kenya, and Uganda's figures go with the dataset a pick of it
    reads."""
    before = doors.api()
    for place, left in ((_UGANDA, before.figures | {_UGANDA: {}}), (_KENYA, None)):
        _, identity = _place(place)
        version_2 = [i for i, f in dataset_forms(identity).items() if f.identity_version == 2]
        assert version_2
        for spec_id in version_2:
            doors.reader.ids = frozenset({spec_id})
            figures = doors.api().figures
            assert figures == left if left else not any(figures.values())


@pytest.mark.parametrize("axis", ["provider", "recipient", _PURPOSE, "crsCooperationModality"])
def test_a_stored_version_1_dataset_with_an_open_side_is_withdrawn_under_each_id_it_has(
    rig: Rig, axis: str
) -> None:
    """Its import keeps the totals on the open side, and a fresh question leaves them out. A
    withdrawal under either id, or of either's edit, holds here."""
    stored = OPEN_DONOR_TO_GUATEMALA
    reader = _Reader(())
    rig.cell.set(replace(rig.cell.get(), withdrawn_datasets=reader), request_scope=nullcontext)
    client = rig.v2()

    def page() -> Listed:
        return listed_page(_options(client, stored, axis))

    kept = edits.public_of(stored.identity)
    assert kept is not None and kept["party_totals"] == "kept"
    left_out = kept | {"party_totals": "left_out"}
    before = page()
    assert any(before.figures.values())
    for base in (kept, left_out):
        reader.ids = frozenset()
        assert _each_edit_withdrawn(page, reader, base, stored.spec_id)
        own = BaseIdentity.model_validate(runtime.registry_projection(dict(base), "2"))
        reader.ids = frozenset({unrecorded_spec_id(own)})
        assert not any(page().figures.values())
