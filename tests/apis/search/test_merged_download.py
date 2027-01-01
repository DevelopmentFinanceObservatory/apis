"""A same-shape merged answer states the download that a resubmit of its merged identity states.

It elects as one answer (one facet group, one `latest` year across places), so its rows are not its
members' rows summed.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from dfo_apis.search.models.parts.warning_codes import DATE_COVERAGE_PARTIAL, DEFLATOR_PROJECTED
from dfo_apis.search.models.request import (
    ResolveOptions,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.resolved_facts import ResolvedFacet
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import BindingValue
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.statvar import DateRange
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from search.engine import same_shape
from search.engine.region import composite_answer
from tests.apis.search import test_dataset_election_grid as grid
from tests.apis.search import test_dataset_resubmit as resubmit
from tests.apis.search.support._fake_coverage import CoverageRow, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    ObsFacetFixture,
    build_materialise_double,
    materialise_double_from_obs,
    member_walk_reader,
)
from tests.apis.search.support._merged import answered_together
from tests.apis.search.test_dataset_election_grid import index  # noqa: F401  (fixture)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, fixture_provenance_names

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DEU, _KEN, _UGA = "country/DEU", "country/KEN", "country/UGA"
_FLOW = RoleNames(donor="financingProvider", recipient="financingRecipient")


def _parts(
    identities: Sequence[BaseIdentity],
    *,
    graph: FakeGraph,
    identity_version: IdentityVersion = "spec1",
    materialise_graph: FakeGraphReader | None = None,
    sdmx: FakeSdmxClient | None = None,
) -> list[Spec]:
    response = answered_together(
        identities,
        identity_version=identity_version,
        graph=graph,
        materialise_graph=materialise_graph,
        sdmx=sdmx,
    )
    assert isinstance(response, Resolution)
    specs = []
    for part in response.parts:
        assert isinstance(part, DefinitePart), part
        specs.append(part.spec)
    return specs


def _merged_and_resubmitted(
    identities: Sequence[BaseIdentity],
    *,
    graph: FakeGraph,
    identity_version: IdentityVersion = "spec1",
    materialise_graph: FakeGraphReader | None = None,
    sdmx: FakeSdmxClient | None = None,
) -> tuple[Spec, Spec]:
    clients = {"materialise_graph": materialise_graph, "sdmx": sdmx}
    first, *rest = _parts(identities, graph=graph, identity_version=identity_version, **clients)
    assert all(spec.spec_id == first.spec_id for spec in rest), "the parts did not merge"
    (alone,) = _parts(
        [first.definition.identity],
        graph=graph,
        identity_version=identity_version,
        **clients,
    )
    assert alone.spec_id == first.spec_id
    return first, alone


def _flow_graph() -> FakeGraph:
    nodes: dict[str, dict] = {
        place: {"label": place, "type": "Country"} for place in (_DEU, _KEN, _UGA)
    }
    for row in grid.ROWS:
        nodes[row.dcid] = {
            "label": row.dcid,
            "type": "StatisticalVariable",
            "arcs": {
                **grid.recall_arcs(row),
                "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                "observationProperties": {
                    "nodes": [{"dcid": prop} for prop in row.observation_properties]
                },
            },
        }
    return FakeGraph(nodes=nodes, obs={})


def _flow_reader() -> FakeGraphReader:
    return FakeGraphReader(
        arcs={
            row.dcid: {
                "populationType": (row.population_type,),
                "measuredProperty": (row.measured_property,),
                "statType": (row.stat_type,),
                "constraintProperties": tuple(row.constraint_properties),
                **{prop: (value,) for prop, value in row.constraint_properties.items()},
            }
            for row in grid.ROWS
        }
    )


def _flow_identity(
    sector: str,
    recipient: str,
    *,
    latest: bool = False,
    include: list[str] | None = None,
) -> BaseIdentity:
    identity = grid.first_resolve(grid.SOLE, None, "donor-recipient", {"sector": sector}).identity
    assert identity is not None
    return identity.model_validate(
        {
            **identity.model_dump(mode="json"),
            "entities": {"origin": [_DEU], "destination": [recipient]},
            **({"requested_window": {"kind": "latest"}} if latest else {}),
            **(
                {
                    "requested_window": {
                        "kind": "range",
                        "start_year": 2019,
                        "end_year": 2021,
                        "include": include,
                    }
                }
                if include is not None
                else {}
            ),
        }
    )


def _rows(spec: Spec) -> int | None:
    download = spec.resolved.download
    return download.rows if download is not None else None


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "index",
)
@pytest.mark.parametrize(
    "includes",
    [
        pytest.param((None, None), id="no-window"),
        pytest.param(([], ["partial"]), id="members-opting-in-differently"),
    ],
)
def test_a_merge_whose_parts_elect_different_facets_counts_the_one_group_it_elects(
    monkeypatch, includes
):
    patch_coverage(
        monkeypatch,
        [
            ("sole_a", "usd", _DEU, _KEN, [2019, 2020, 2021]),
            ("sole_b", "eur", _DEU, _KEN, [2020, 2021]),
        ],
        role_names={"sole_a": _FLOW, "sole_b": _FLOW},
        facet_metadata={
            "usd": FacetMetadata(provenance_id=grid.BROAD, unit="USD", observation_period="P1Y"),
            "eur": FacetMetadata(provenance_id=grid.BROAD, unit="EUR", observation_period="P1Y"),
        },
    )

    merged, alone = _merged_and_resubmitted(
        [
            _flow_identity(sector, _KEN, include=include)
            for sector, include in zip("AB", includes, strict=True)
        ],
        graph=_flow_graph(),
        materialise_graph=_flow_reader(),
    )

    assert _rows(merged) == _rows(alone) == 3
    assert merged.resolved.download == alone.resolved.download
    assert merged.resolved.coverage == alone.resolved.coverage
    assert [ref.ref for ref in merged.resolved.unserved_members] == ["sole_b"]
    assert merged.resolved.unserved_members == alone.resolved.unserved_members
    assert merged.resolved.data_years == alone.resolved.data_years == (2019, 2021)


def test_a_posted_code_and_its_child_answer_and_count_apart(monkeypatch):
    grid.use_index(monkeypatch, grid.fixture_index(parents={"B": "A"}, disjoint=False))
    patch_coverage(
        monkeypatch,
        [
            ("sole_a", "usd", _DEU, _KEN, [2019, 2020, 2021]),
            ("sole_b", "usd", _DEU, _KEN, [2020, 2021]),
        ],
        role_names={"sole_a": _FLOW, "sole_b": _FLOW},
        facet_metadata={
            "usd": FacetMetadata(provenance_id=grid.BROAD, unit="USD", observation_period="P1Y")
        },
    )
    identities = [_flow_identity("A", _KEN), _flow_identity("B", _KEN)]
    clients = {"materialise_graph": _flow_reader(), "sdmx": None}

    parent, child = _parts(identities, graph=_flow_graph(), **clients)
    alone = [
        _parts([spec.definition.identity], graph=_flow_graph(), **clients)[0]
        for spec in (parent, child)
    ]

    assert parent.spec_id != child.spec_id
    assert [spec.spec_id for spec in alone] == [parent.spec_id, child.spec_id]
    assert (_rows(parent), _rows(child)) == (3, 2)
    assert [parent.resolved.download, child.resolved.download] == [
        spec.resolved.download for spec in alone
    ]


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "index",
)
def test_a_latest_merge_across_places_counts_the_year_each_variable_elects_over_both(monkeypatch):
    patch_coverage(
        monkeypatch,
        [
            ("sole_a", "usd", _DEU, _KEN, [2020, 2021]),
            ("sole_a", "usd", _DEU, _UGA, [2019, 2020]),
        ],
        role_names={"sole_a": _FLOW},
        facet_metadata={
            "usd": FacetMetadata(provenance_id=grid.BROAD, unit="USD", observation_period="P1Y")
        },
    )

    merged, alone = _merged_and_resubmitted(
        [_flow_identity("A", _KEN, latest=True), _flow_identity("A", _UGA, latest=True)],
        graph=_flow_graph(),
        materialise_graph=_flow_reader(),
    )

    assert _rows(merged) == _rows(alone) == 1
    assert merged.resolved.download == alone.resolved.download
    assert merged.resolved.coverage == alone.resolved.coverage
    assert merged.resolved.headline == alone.resolved.headline


def _time_slot(spec: Spec) -> list[tuple[int | None, int | None]]:
    bindings = [slot.binding for slot in spec.resolved.slots if slot.key.axis == "when"]
    windows = [b.value.time_window for b in bindings if isinstance(b, BindingValue)]
    return [(w.start_year, w.end_year) for w in windows if w is not None]


@pytest.mark.usefixtures("index")
@pytest.mark.parametrize(
    ("window", "years"),
    [({"latest": True}, (2021, 2021)), ({"include": []}, (2019, 2021))],
    ids=["latest", "stated"],
)
def test_a_merge_states_the_years_its_plan_serves_in_its_time_slot(monkeypatch, window, years):
    patch_coverage(
        monkeypatch,
        [
            ("sole_a", "usd", _DEU, _UGA, [2019, 2020]),
            ("sole_a", "usd", _DEU, _KEN, [2020, 2021]),
        ],
        role_names={"sole_a": _FLOW},
        facet_metadata={"usd": _USD},
    )

    merged, alone = _merged_and_resubmitted(
        [_flow_identity("A", place, **window) for place in (_UGA, _KEN)],
        graph=_flow_graph(),
        materialise_graph=_flow_reader(),
    )

    assert _time_slot(merged) == _time_slot(alone) == [years]


def test_a_standard_merge_at_one_place_counts_both_variables():
    merged, alone = _merged_and_resubmitted(
        [
            resubmit.gender_identity("Female", window=None),
            resubmit.gender_identity("Male", window=None),
        ],
        graph=resubmit.gender_fold_graph(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert _rows(merged) is not None
    assert merged.resolved.download == alone.resolved.download
    assert merged.resolved.download is not None and merged.resolved.download.series == 2
    assert merged.resolved.coverage == alone.resolved.coverage


@pytest.mark.parametrize(
    ("parts", "year"),
    [
        ([("Female", ["country/IND"]), ("Female", [_KEN])], 2020),
        ([("Female", ["country/IND", _KEN]), ("Male", ["country/IND", _KEN])], 2020),
    ],
    ids=["one-place-each", "two-places-each"],
)
def test_a_merge_across_places_says_once_who_lacks_the_newer_year(
    bind_catalogue, serve_catalogue, parts, year
):
    catalogue = listing(fixture_provenance_names(_WDI))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)
    variables = {"Female": resubmit.FEMALE_SV, "Male": resubmit.MALE_SV}
    graph = resubmit.gender_fold_graph()
    for gender, last in (("Female", 2020), ("Male", 2019)):
        for place, end in (("country/IND", 2021), (_KEN, last)):
            years = map(str, range(2015, end + 1))
            graph._obs[f"{variables[gender]}|{place}"] = _served(_WDI, *years)
    identities = [
        resubmit.gender_identity(gender, window="latest", places=places) for gender, places in parts
    ]
    with admitting(2):
        response = answered_together(
            identities,
            identity_version=2,
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )
    assert isinstance(response, Resolution)
    assert len({part.spec.spec_id for part in response.parts}) == 1
    (said,) = {
        w.message for p in response.parts for w in p.warnings if w.code == DATE_COVERAGE_PARTIAL
    }
    assert all(words in said for words in ("Kenya", str(year), "2021"))
    assert _time_slot(response.parts[0].spec) == [(year, year)]


_CENSUS, _WDI = "dc/base/IndiaCensus", "dc/base/WorldDevelopmentIndicators"


def _cited(spec: Spec) -> tuple[list[str], ResolvedFacet | None, DateRange | None]:
    resolved = spec.resolved
    return (
        [source.ref for source in resolved.trace.resolved_sources],
        (resolved.facets or {}).get("provenance"),
        resolved.stat_vars.data_date_range,
    )


def _served(source: str, *years: str) -> list[dict[str, object]]:
    return [
        {
            "facetId": source,
            "provenanceId": source,
            "earliestDate": years[0],
            "latestDate": years[-1],
            "obsCount": len(years),
            "dates": list(years),
            "values": [float(year) for year in years],
        }
    ]


def test_a_merge_of_two_sources_cites_the_one_its_rows_come_from(bind_catalogue, serve_catalogue):
    catalogue = listing(fixture_provenance_names(_CENSUS, _WDI))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)
    served = {
        f"{resubmit.FEMALE_SV}|country/IND": _served(_CENSUS, "2001", "2011", "2021"),
        f"{resubmit.MALE_SV}|country/IND": _served(_WDI, "1960", "1990"),
    }
    graph = resubmit.gender_fold_graph()
    graph._obs.update(served)
    identities = [
        resubmit.gender_identity("Female", window=None),
        resubmit.gender_identity("Male", window=None),
    ]

    merged, alone = _merged_and_resubmitted(
        identities,
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    _graph, materialise_sdmx = materialise_double_from_obs(served)
    observations, _codes = _merged_preview(
        identities,
        graph=graph,
        materialise_graph=member_walk_reader(graph),
        materialise_sdmx=materialise_sdmx,
    )

    sources, provenance, dates = _cited(merged)
    assert (sources, provenance, dates) == _cited(alone)
    assert sources == [_CENSUS]
    assert provenance is not None and provenance.ref == _CENSUS
    assert dates == DateRange(start="2001", end="2021")
    # The rows themselves, read through the clients a download uses.
    rows = [(s.facet["provenance"].ref, p.date) for s in observations.series for p in s.points]
    assert {source for source, _date in rows} == set(sources)
    years = sorted(date for _source, date in rows)
    assert DateRange(start=years[0], end=years[-1]) == dates


@pytest.mark.usefixtures("index")
@pytest.mark.parametrize("pinned", [False, True], ids=["elected-source", "bound-source"])
def test_a_merge_of_one_source_states_the_dates_of_the_group_it_elects(monkeypatch, pinned):
    patch_coverage(
        monkeypatch,
        [
            ("sole_a", "usd", _DEU, _KEN, [2019, 2020, 2021]),
            ("sole_b", "eur", _DEU, _KEN, [2023, 2024]),
        ],
        role_names={"sole_a": _FLOW, "sole_b": _FLOW},
        facet_metadata={"usd": _USD, "eur": _EUR},
    )
    identities = [_flow_identity(sector, _KEN) for sector in "AB"]
    if pinned:
        facets = {"provenance": {"state": "value", "ref": grid.BROAD}}
        identities = [
            BaseIdentity.model_validate({**i.model_dump(exclude_none=True), "facets": facets})
            for i in identities
        ]

    merged, alone = _merged_and_resubmitted(
        identities, graph=_flow_graph(), materialise_graph=_flow_reader()
    )

    sources, provenance, dates = _cited(merged)
    assert (sources, provenance, dates) == _cited(alone)
    assert dates == DateRange(start="2019", end="2021")
    assert provenance is not None
    assert (provenance.ref, provenance.basis == "bound") == (grid.BROAD, pinned)
    assert merged.resolved.facets == alone.resolved.facets
    assert merged.resolved.facets["unit"].ref == "USD"


_USD = FacetMetadata(provenance_id=grid.BROAD, unit="USD", observation_period="P1Y")
_EUR = FacetMetadata(provenance_id=grid.BROAD, unit="EUR", observation_period="P1Y")


def _flow_sdmx(rows: Sequence[CoverageRow], metadata: dict[str, FacetMetadata]):
    pairs: dict = {}
    for sv, facet_id, donor, recipient, years in rows:
        key = (sv, (("financingProvider", donor), ("financingRecipient", recipient)))
        pairs.setdefault(key, []).append(
            ObsFacetFixture(
                facet_id=facet_id,
                points=tuple((str(year), float(year)) for year in years),
                provenance_id=metadata[facet_id].provenance_id,
                unit=metadata[facet_id].unit,
                observation_period="P1Y",
            )
        )
    _reader, sdmx, _requests = build_materialise_double(pairs)
    return sdmx


_PREVIEW_CODES = composite_answer.PREVIEW_WARNING_CODES | {DEFLATOR_PROJECTED}


def _merged_preview(
    identities: Sequence[BaseIdentity], **clients
) -> tuple[SpecObservations, list[str]]:
    response = answered_together(identities, ResolveOptions(include_observations=True), **clients)
    assert isinstance(response, Resolution)
    warnings = response.diagnostics.warnings
    first, *rest = response.parts
    assert isinstance(first, DefinitePart)
    spec_id = first.spec.spec_id
    assert all(isinstance(p, DefinitePart) and p.spec.spec_id == spec_id for p in rest)
    observations = first.spec.resolved.observations
    assert observations is not None
    codes = [w.code for w in warnings if w.spec_id == spec_id and w.code in _PREVIEW_CODES]
    return observations, codes


def _flow_case(monkeypatch, case: str):
    if case == "different-facets":
        rows: list[CoverageRow] = [
            ("sole_a", "usd", _DEU, _KEN, [2019, 2020, 2021]),
            ("sole_b", "eur", _DEU, _KEN, [2020, 2021]),
        ]
        metadata = {"usd": _USD, "eur": _EUR}
        identities = [_flow_identity("A", _KEN), _flow_identity("B", _KEN)]
    elif case == "shared-facet":
        rows = [
            ("sole_a", "usd", _DEU, _KEN, [2019, 2020, 2021]),
            ("sole_b", "usd", _DEU, _KEN, [2020, 2021]),
        ]
        metadata = {"usd": _USD}
        identities = [_flow_identity("A", _KEN), _flow_identity("B", _KEN)]
    else:
        rows = [
            ("sole_a", "usd", _DEU, _KEN, [2020, 2021]),
            ("sole_a", "usd", _DEU, _UGA, [2019, 2020]),
        ]
        metadata = {"usd": _USD}
        identities = [
            _flow_identity("A", _KEN, latest=True),
            _flow_identity("A", _UGA, latest=True),
        ]
    patch_coverage(
        monkeypatch,
        rows,
        role_names={sv: _FLOW for sv, *_ in rows},
        facet_metadata=metadata,
    )
    clients = {
        "graph": _flow_graph(),
        "materialise_graph": _flow_reader(),
        "materialise_sdmx": _flow_sdmx(rows, metadata),
    }
    return identities, clients


def _refuse_resubmits(monkeypatch) -> None:
    def refuse(**_kwargs):
        raise AssertionError("the merged preview resolved its identity")

    monkeypatch.setattr(composite_answer, "resolve_definition", refuse)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "index",
)
@pytest.mark.parametrize("case", ["different-facets", "shared-facet", "latest-across-places"])
def test_a_merged_answer_previews_its_plan_as_a_resubmit_of_its_identity_does(monkeypatch, case):
    identities, clients = _flow_case(monkeypatch, case)
    with monkeypatch.context() as patched:
        patched.setattr(same_shape, "_merged_preview_read", lambda _group, _plan: None)
        resubmitted = _merged_preview(identities, **clients)

    _refuse_resubmits(monkeypatch)
    observations, codes = _merged_preview(identities, **clients)

    assert observations.series, "the preview read no series"
    assert (observations, codes) == resubmitted


def test_a_standard_merged_answer_previews_its_plan_as_a_resubmit_of_its_identity_does(monkeypatch):
    identities = [
        resubmit.gender_identity("Female", window=None),
        resubmit.gender_identity("Male", window=None),
    ]
    clients = {
        "graph": resubmit.gender_fold_graph(),
        "sdmx": FakeSdmxClient(observations={}, availability={}),
    }
    with monkeypatch.context() as patched:
        patched.setattr(same_shape, "_merged_preview_read", lambda _group, _plan: None)
        resubmitted = _merged_preview(identities, **clients)

    _refuse_resubmits(monkeypatch)

    assert _merged_preview(identities, **clients) == resubmitted


def test_a_merged_answer_of_many_series_leaves_its_preview_out(monkeypatch):
    _refuse_resubmits(monkeypatch)
    monkeypatch.setattr(composite_answer, "PreviewReader", None)
    identities = [
        resubmit.gender_identity("Female", window=None),
        resubmit.gender_identity("Male", window=None),
    ]
    with answering(AnswerProfile(unshown_left_out=True)):
        response = answered_together(
            identities,
            ResolveOptions(include_observations=True),
            graph=resubmit.gender_fold_graph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )

    assert isinstance(response, Resolution)
    (spec,) = {part.spec.spec_id: part.spec for part in response.parts}.values()
    assert spec.resolved.download is not None and spec.resolved.download.series == 2
    assert spec.resolved.observations is None
