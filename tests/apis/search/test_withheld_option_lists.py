"""The two routes that list the options of a dataset with no answer beside them,
`POST /api/search/options` and `GET /v2/datasets/{id}/options`, while a dataset is withdrawn.

Route 7 lists the options of `test_provider`'s health aid from the United States to Kenya, over
coverage that also has the United Kingdom's. `/api` states years on places alone, so it lists the
places of Kenya's life expectancy, which Uganda has too. `/api` issues identity version 1 and
`/v2` version 2, in one process.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest
from fastapi.testclient import TestClient

from dfo_apis import contract
from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer import described
from dfo_apis.v2.answer.described import PARTS
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from search.engine.app import search_documents
from search.engine.deps import SearchDeps, SearchDepsCell, search_deps
from search.engine.options.options_response_cache import OptionsResponseCache
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope.test_described_scope import _stored
from tests.apis.search.support import _options_fixtures as place_fixtures
from tests.apis.search.support._base_identity import make_base, subject_entity
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._picks import named_rows
from tests.apis.search.test_v2_dataset_options import converting
from tests.apis.search.test_withheld_figures import (
    _UNRELATED,
    _failing_at,
    _pick,
    _Reader,
)
from tests.apis.v2.answer.test_route import _SKILLS, Definitions, Ledger, _services
from tests.apis.v2.options_support import FailingLLM, StoredDatasets
from tests.apis.v2.support import fake_graph_checks
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver
from tests.version_2 import version_2

__all__ = ["converting"]

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_PURPOSE = "crsPurpose"
_HEALTH = "CRSPurposeCode120"
_KENYA = place_fixtures.KENYA_DCID
_UGANDA = place_fixtures._UGANDA_DCID
_PLACES = (_KENYA, _UGANDA)
_FIGURES = {"rows", "rows_exact", "coverage"}
_OPTION_PAGE = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/OptionPage", "components": contract.document()["components"]}
)


@pytest.fixture(scope="module", autouse=True)
def _version_2() -> Generator[None]:
    with version_2():
        yield


def _place(ref: str) -> tuple[str, BaseIdentity]:
    """The life expectancy of the place `ref`, as `/api` states it, with its id."""
    shape = identity_shape_for(
        pop_type_dcid="Person",
        meas_prop_dcid="lifeExpectancy",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
    )
    with admitting("spec1"):
        return make_base(shape, [], entities=[subject_entity(ref)])


def graph_of_two_donors() -> FakeGraph:
    members = provider._CRS_MEMBERS
    names = {
        provider._USA: "United States",
        provider._GBR: "United Kingdom",
        provider._KEN: "Kenya",
    }
    return FakeGraph(
        nodes={
            **{ref: {"label": name, "type": "Country"} for ref, name in names.items()},
            **{dcid: basis._member_node(dcid) for dcid in members},
        },
        detect={"health aid": {"svs": list(members), "cosine_scores": [0.9] * len(members)}},
        resolve={name: ref for ref, name in names.items()},
    )


@dataclass
class Listed:
    """One list of options as a route serves it: what each states of its data, by id, everything
    else it states, the warnings and the headers."""

    figures: dict[str, dict[str, Any]]
    rest: dict[str, dict[str, Any]]
    warnings: list[dict[str, Any]]
    headers: Any
    partial: bool = False


def listed_page(served: Any) -> Listed:
    """The page route 7 answered with."""
    assert served.status_code == 200, served.text
    body = served.json()
    assert list(_OPTION_PAGE.iter_errors(body)) == []
    items = {item["id"]: item for item in body["items"]}
    figures = {
        ref: {name: item.pop(name) for name in _FIGURES & item.keys()}
        for ref, item in items.items()
    }
    return Listed(figures, items, body.get("warnings", []), served.headers, body["partial"])


@dataclass
class Doors:
    """`/api` over places and route 7 over `spec`, stored, with one reader of the withdrawn
    datasets."""

    spec: Spec
    reader: _Reader = field(default_factory=lambda: _Reader(()))

    def __post_init__(self) -> None:
        (years,) = place_fixtures._PLACE_OBS.values()
        variable = {
            "label": "Life expectancy",
            "type": "StatisticalVariable",
            "arcs": {
                name: {"nodes": [{"dcid": each} for each in values]}
                for name, values in place_fixtures.LIFE_EXPECTANCY_ARCS[
                    place_fixtures.LIFE_EXPECTANCY_SV
                ].items()
            },
        }
        places = FakeGraph(
            nodes=place_fixtures._PLACE_NODES | {place_fixtures.LIFE_EXPECTANCY_SV: variable},
            obs={f"{place_fixtures.LIFE_EXPECTANCY_SV}|{ref}": years for ref in _PLACES},
            children=place_fixtures._PLACE_CHILDREN,
        )
        (kenya,) = place_fixtures._PLACE_FACETS.values()
        facets = {(place_fixtures.LIFE_EXPECTANCY_SV, ref): kenya for ref in _PLACES}
        reader = FakeGraphReader(
            arcs=place_fixtures.LIFE_EXPECTANCY_ARCS,
            subjects=place_fixtures.LIFE_EXPECTANCY_SUBJECTS,
            facets=facets,
        )
        self._places = (places, reader)
        graph = graph_of_two_donors()
        self.v2 = self._over(_stored(self.spec), graph, member_walk_reader(graph))

    def _over(self, stored: StoredDefinition, graph: FakeGraph, reader: Any) -> TestClient:
        """`/v2` over the one dataset `stored`."""
        cell = SearchDepsCell()
        cell.set(self._deps(graph, reader), request_scope=nullcontext)
        return TestClient(
            build_v2_app(
                [RouteGroup.SEARCH],
                datasets=StoredDatasets({stored.spec_id: stored}).runtime(graph=graph),
                search_deps=cell,
                search_answers=_services(Definitions(), Ledger()),
                edit_checks=fake_graph_checks(reader),
            )
        )

    def _deps(self, graph: FakeGraph, materialise_graph: Any) -> SearchDeps:
        return search_deps(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FailingLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            documents=search_documents(),
            materialise_graph=materialise_graph,
            skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
            options_response_cache=OptionsResponseCache(enabled=True, max_entries=8),
            withdrawn_datasets=self.reader,
        )

    def places(self, stored: StoredDefinition) -> Listed:
        """The places route 7 lists beside that of `stored`."""
        served = self._over(stored, *self._places).get(
            f"/v2/datasets/{stored.spec_id}/options", params={"axis": "place"}
        )
        return listed_page(served)

    def page(self, axis: str, *, headers: Any = None, **params: str) -> Listed:
        """The page of `axis` route 7 serves."""
        served = self.v2.get(
            f"/v2/datasets/{self.spec.spec_id}/options",
            params={"axis": axis, **params},
            headers=headers,
        )
        return listed_page(served)


@pytest.fixture
def doors(monkeypatch: pytest.MonkeyPatch) -> Doors:
    return option_doors(monkeypatch, identity_version="spec1")


def option_doors(monkeypatch: pytest.MonkeyPatch, *, identity_version: IdentityVersion) -> Doors:
    rows, extra = provider._coverage_rows(provider._ALL_YEARS)
    patch_coverage(monkeypatch, [*rows, *provider._rows_for((provider._GBR,), imputed=())], **extra)
    monkeypatch.setattr(provider, "_graph", lambda *_: graph_of_two_donors())
    # The graph has two of the family's series, and a page over a part that lacks series is
    # partial for that alone.
    monkeypatch.setattr(described, "_cut", lambda _resolution: False)
    PARTS.clear()
    return Doors(
        provider._ask(
            "health aid from the United States to Kenya",
            time="2015-2020",
            identity_version=identity_version,
        )
    )


def _from_the_uk(spec: Spec) -> str:
    """The dataset the search door answers with when the United Kingdom is posted as provider."""
    identity = spec.definition.identity
    entities = {**identity.entities, "origin": [provider._GBR]}
    return provider._resubmit(identity.model_copy(update={"entities": entities}), None).spec_id


_LISTS = {
    "v2-provider": (lambda d: d.page("provider"), provider._GBR, _from_the_uk),
    "v2-slot": (
        lambda d: d.page(_PURPOSE),
        _HEALTH,
        lambda spec: _pick(spec, (_PURPOSE, _HEALTH)).spec_id,
    ),
}
"""Each list, one of its options, and the dataset a pick of that option reads."""


@pytest.mark.parametrize(("listing", "ref", "picked"), _LISTS.values(), ids=_LISTS)
def test_an_option_states_no_figure_while_the_dataset_a_pick_of_it_reads_is_withdrawn(
    doors: Doors, listing: Callable[[Doors], Listed], ref: str, picked: Callable[[Spec], str]
) -> None:
    """The option keeps its name and its edit, every other one its figures, and no warning is
    given, as beside an answer. The routes' caches keep what they had, so a lifted block
    brings the figures back."""
    before = listing(doors)
    assert before.figures[ref]
    assert len(before.figures) > 1
    dataset = picked(doors.spec)

    doors.reader.ids = frozenset({dataset})
    doors.reader.looked_up = 0
    after = listing(doors)
    assert doors.reader.looked_up == 1
    assert after.figures == before.figures | {ref: {}}
    assert (after.rest, after.warnings, after.partial) == (before.rest, before.warnings, False)

    doors.reader.ids = frozenset()
    assert listing(doors).figures == before.figures


def test_an_option_whose_pick_can_have_a_named_row_states_no_figure(doors: Doors) -> None:
    """Of the providers of aid to Kenya, only the one the row names loses its figures. A row of the
    listed dataset's own provider takes those of its other purposes, whose variables are not known.
    One of a variable it serves takes the figures of every list of it."""
    served = doors.spec.resolved.served_variables
    assert served
    usa, gbr, ken = provider._USA, provider._GBR, provider._KEN
    before = {axis: doors.page(axis) for axis in ("provider", _PURPOSE)}

    def left(axis: str) -> dict[str, dict[str, Any]]:
        after = doors.page(axis)
        assert (after.rest, after.warnings) == (before[axis].rest, before[axis].warnings)
        return after.figures

    doors.reader._rows = named_rows(gbr, ken, served=served)
    assert left("provider") == before["provider"].figures | {gbr: {}}
    assert left(_PURPOSE) == before[_PURPOSE].figures
    doors.reader._rows = named_rows(usa, ken, served=served)
    assert left("provider") == before["provider"].figures
    assert left(_PURPOSE)[_HEALTH] == {} != before[_PURPOSE].figures[_HEALTH]

    own = WithheldRows("cv_other", min(served), nodes=frozenset({usa, ken}))
    doors.reader._rows = frozenset({own})
    for axis, held in before.items():
        after = doors.page(axis)
        assert not any(after.figures.values())
        (warning,) = [w for w in after.warnings if w not in held.warnings]
        assert (warning["code"], after.partial) == ("observations_withdrawn", False)
        assert warning["dataset"]["id"] == doors.spec.spec_id


@pytest.mark.parametrize("checked", [True, False], ids=["withdrawn", "unchecked"])
@pytest.mark.parametrize("listing", [row[0] for row in _LISTS.values()], ids=_LISTS)
def test_no_option_of_a_withdrawn_dataset_states_a_figure(
    doors: Doors,
    listing: Callable[[Doors], Listed],
    checked: bool,
    *,
    own_dataset: str | None = None,
    cacheable_page: bool = True,
) -> None:
    """The same holds of every dataset while the withdrawals cannot be read. The page of that
    read is one no cache keeps."""
    before = listing(doors)
    own = own_dataset or doors.spec.spec_id
    doors.reader.ids = frozenset({own}) if checked else None
    after = listing(doors)
    assert not any(after.figures.values())
    assert after.rest == before.rest
    (warning,) = [w for w in after.warnings if w not in before.warnings]
    assert "answer" not in warning.get("detail", warning.get("message"))
    assert warning["code"] == ("observations_withdrawn" if checked else "withdrawal_check_failed")
    about = warning["dataset"]["id"] if "dataset" in warning else warning["spec_id"]
    assert about == own
    if cacheable_page:
        assert after.partial is not checked
        assert (after.headers["cache-control"] == "no-store") is not checked
    else:
        assert after.headers["cache-control"] == "no-store"


def test_a_withdrawal_changes_the_etag_of_the_page_it_changes(doors: Doors) -> None:
    held = doors.page("provider").headers["etag"]
    doors.reader.ids = _UNRELATED
    assert doors.page("provider").headers["etag"] == held
    doors.reader.ids = frozenset({_from_the_uk(doors.spec)})
    # `page` asserts a 200, so the validator of the figures is not confirmed.
    after = doors.page("provider", headers={"If-None-Match": held})
    assert after.headers["etag"] != held


@pytest.mark.usefixtures("converting")
@pytest.mark.parametrize("params", [{"axis": "currency"}, {"axis": "base_year", "currency": "EUR"}])
def test_the_currencies_of_a_withdrawn_dataset_are_not_listed(
    doors: Doors, params: dict[str, str]
) -> None:
    """The years a currency converts are those the dataset serves."""
    listed = doors.page(**params).rest
    assert listed
    doors.reader.ids = _UNRELATED
    assert doors.page(**params).rest == listed
    variable = min(doors.spec.resolved.served_variables or ())
    row = WithheldRows("cv_other", variable, nodes=frozenset({provider._USA}))
    for ids, rows, code in (
        (frozenset({doors.spec.spec_id}), (), "observations_withdrawn"),
        ((), (row,), "observations_withdrawn"),
        (None, (), "withdrawal_check_failed"),
    ):
        doors.reader.ids = None if ids is None else frozenset(ids)
        doors.reader._rows = frozenset(rows)
        after = doors.page(**params)
        assert (after.rest, [w["code"] for w in after.warnings]) == ({}, [code])


def test_a_list_that_states_no_figure_asks_for_no_withdrawal(doors: Doors) -> None:
    doors.reader.ids = None
    page = doors.page("source")
    assert page.rest
    assert (page.warnings, page.partial) == ([], False)
    assert (doors.reader.begun, doors.reader.looked_up) == (0, 0)


@pytest.mark.parametrize("own", [True, False], ids=["dataset", "option"])
@pytest.mark.parametrize("listing", [row[0] for row in _LISTS.values()], ids=_LISTS)
def test_an_option_whose_dataset_cannot_be_worked_out_states_no_figure(
    doors: Doors,
    listing: Callable[[Doors], Listed],
    own: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The other options keep their figures, unless it is the listed dataset that cannot be told
    from a withdrawn one: then no figure of the list can."""
    before = listing(doors)
    stated = [ref for ref, figures in before.figures.items() if figures]
    assert len(stated) > 1
    doors.reader.ids = _UNRELATED
    # The listed dataset is worked out first, then each option.
    _failing_at(monkeypatch, 0 if own else 1)
    with caplog.at_level(logging.ERROR):
        after = listing(doors)
    lost = [ref for ref in before.figures if after.figures[ref] != before.figures[ref]]
    assert lost == stated if own else len(lost) == 1
    assert not any(after.figures[ref] for ref in lost)
    (warning,) = [w for w in after.warnings if w not in before.warnings]
    assert "answer" not in warning.get("detail", warning.get("message"))
    assert warning["code"] == "withdrawal_check_failed"
    assert not {"spec_id", "dataset"} & warning.keys()
    assert sum("withholding_failed" in r.getMessage() for r in caplog.records) == 1
