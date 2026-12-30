"""Legacy place options with withdrawal controls."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from dfo_apis.stores.database.withheld_rows import WithheldRows
from search.engine.deps import SEARCH_DEPS_SLOT
from tests.apis.search import test_withheld_option_lists as shared
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_withheld_option_lists import _KENYA, _UGANDA, Listed, _place

doors = shared.doors
_version_2 = shared._version_2
pytestmark = shared.pytestmark


def api(self, *, include_coverage: bool = True, identity: Any = None) -> Listed:
    """The places `/api` lists beside Kenya."""
    if getattr(self, "_v1", None) is None:
        graph, reader = self._places
        app = search_app(graph=graph)
        SEARCH_DEPS_SLOT.set(app, self._deps(graph, reader))
        self._v1 = TestClient(app)
    identity = identity or _place(_KENYA)[1].model_dump(mode="json", exclude_none=True)
    served = self._v1.post(
        "/api/search/options",
        json={
            "identity": identity,
            "for": {"role": "observationAbout"},
            "include_coverage": include_coverage,
        },
    )
    assert served.status_code == 200, served.text
    body = served.json()
    items = {item["value"]["ref"]["ref"]: item for item in body["options"]["items"]}
    figures = {}
    for ref, item in items.items():
        covered = item.pop("coverage", {})
        covered.pop("kind", None)
        item["has_data"] = covered.pop("has_data", None)
        figures[ref] = covered
    return Listed(figures, items, body["diagnostics"]["warnings"], served.headers)


def test_legacy_place_option_withholds_the_picked_dataset(doors):
    shared.test_an_option_states_no_figure_while_the_dataset_a_pick_of_it_reads_is_withdrawn(
        doors, api, shared._UGANDA, lambda _: shared._place(shared._UGANDA)[0]
    )


@pytest.mark.parametrize("place", [_UGANDA, _KENYA], ids=["another-place", "the-listed-place"])
def test_legacy_place_option_that_can_have_a_named_row_states_no_figure(doors, place):
    """The variables of the listed dataset are not known, so a row of its own place takes the
    figures of that place alone."""
    before = api(doors)
    assert before.figures[_UGANDA]
    doors.reader._rows = frozenset(
        {WithheldRows("cv_other", "sv/unlisted", nodes=frozenset({place}))}
    )
    after = api(doors)
    assert after.figures == {
        ref: {} if ref == place else figures for ref, figures in before.figures.items()
    }
    assert (after.rest, after.warnings) == (before.rest, before.warnings)


@pytest.mark.parametrize("checked", [True, False], ids=["withdrawn", "unchecked"])
def test_legacy_place_options_withhold_a_missing_dataset(doors, checked):
    shared.test_no_option_of_a_withdrawn_dataset_states_a_figure(
        doors, api, checked, own_dataset=shared._place(shared._KENYA)[0], cacheable_page=False
    )


def test_legacy_place_list_without_figures_asks_for_no_withdrawal(doors):
    doors.reader.ids = None
    assert api(doors, include_coverage=False).warnings == []
    assert (doors.reader.begun, doors.reader.looked_up) == (0, 0)


@pytest.mark.parametrize("own", [True, False], ids=["dataset", "option"])
def test_legacy_place_option_withholds_when_identity_cannot_be_worked_out(
    doors, own, monkeypatch, caplog
):
    shared.test_an_option_whose_dataset_cannot_be_worked_out_states_no_figure(
        doors, api, own, monkeypatch, caplog
    )
