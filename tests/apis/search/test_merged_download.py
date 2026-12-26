"""A same-shape merged answer states the download a resubmit of its merged identity states.

The merged answer elects as one answer: one facet group across every StatVar it reads, and
under `latest` one year for each StatVar across every place it names. So its rows are not
its members' rows summed. The merge rebuilds its read plan from the members' plans
(`merged_plan.merged_read_plan`) and states the download, coverage and headline from it, in
the response a buffered request answers and the one a streamed request sends first. It
previews by reading that plan (`composite_answer.PlanPreview`), with no resolve, and the
preview is the one a resubmit of its merged identity reads (`composite_answer.IdentityPreview`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pytest

from dfo_apis.search.models.parts.warning_codes import DATE_COVERAGE_PARTIAL, DEFLATOR_PROJECTED
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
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
from search.engine.events import DoneEvent, ObservationsEvent, ResponseEvent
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
    offline_events,
    offline_resolve,
)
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


type Mode = Literal["buffered", "streamed"]

_DEU, _KEN, _UGA = "country/DEU", "country/KEN", "country/UGA"
_FLOW = RoleNames(donor="financingProvider", recipient="financingRecipient")


def _parts(
    identities: Sequence[BaseIdentity],
    *,
    graph: FakeGraph,
    mode: Mode,
    identity_version: IdentityVersion = "spec1",
    materialise_graph: FakeGraphReader | None = None,
    sdmx: FakeSdmxClient | None = None,
) -> list[Spec]:
    """The Specs a resubmit of `identities` answers, from the buffered response or the first
    response event of a streamed one."""
    request = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[ResubmitIdentityEntry(variable_text="aid", identity=i) for i in identities]
        )
    )
    if mode == "buffered":
        response = offline_resolve(
            request,
            identity_version=identity_version,
            graph=graph,
            materialise_graph=materialise_graph,
            sdmx=sdmx,
        )
    else:
        events = offline_events(
            request,
            identity_version=identity_version,
            graph=graph,
            materialise_graph=materialise_graph,
            sdmx=sdmx,
            stream_slot_options=True,
        )
        (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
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
    mode: Mode,
    identity_version: IdentityVersion = "spec1",
    materialise_graph: FakeGraphReader | None = None,
    sdmx: FakeSdmxClient | None = None,
) -> tuple[Spec, Spec]:
    """The merged answer of `identities`, and the answer a resubmit of its identity alone
    states."""
    clients = {"materialise_graph": materialise_graph, "sdmx": sdmx}
    first, *rest = _parts(
        identities, graph=graph, mode=mode, identity_version=identity_version, **clients
    )
    assert all(spec.spec_id == first.spec_id for spec in rest), "the parts did not merge"
    (alone,) = _parts(
        [first.definition.identity],
        graph=graph,
        mode="buffered",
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
    """Germany's grant amount to `recipient` for `sector` on the fixture index's `_SOLE`
    five-tuple, which `_BROAD` alone publishes. `include` posts the opt-in of a range over
    2019 to 2021."""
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
@pytest.mark.parametrize("mode", ["buffered", "streamed"])
@pytest.mark.parametrize(
    "includes",
    [
        pytest.param((None, None), id="no-window"),
        pytest.param(([], ["partial"]), id="members-opting-in-differently"),
    ],
)
def test_a_merge_whose_parts_elect_different_facets_counts_the_one_group_it_elects(
    monkeypatch, mode, includes
):
    """Sector A's grants sit in a USD facet over three years, sector B's in a EUR facet over
    two. Each part serves its own facet, five rows between them. The merged answer elects
    one group, the USD facet holding more points, serves sector A's three rows alone, and
    names sector B's variable as one it serves nothing of."""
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
        mode=mode,
        materialise_graph=_flow_reader(),
    )

    assert _rows(merged) == _rows(alone) == 3
    assert merged.resolved.download == alone.resolved.download
    assert merged.resolved.coverage == alone.resolved.coverage
    # The group leaves sector B's variable out, and the merged answer names it as unserved.
    assert [ref.ref for ref in merged.resolved.unserved_members] == ["sole_b"]
    assert merged.resolved.unserved_members == alone.resolved.unserved_members
    assert merged.resolved.data_years == alone.resolved.data_years == (2019, 2021)


@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_a_posted_code_and_its_child_answer_and_count_apart(monkeypatch, mode):
    """Sector B sits under sector A, whose rows include B's. Each resubmitted identity is a
    posted Spec answering the figure it names, so the two answer apart, each counting its
    own rows as a resubmit of it alone does: A's three and B's two."""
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

    parent, child = _parts(identities, graph=_flow_graph(), mode=mode, **clients)
    alone = [
        _parts([spec.definition.identity], graph=_flow_graph(), mode="buffered", **clients)[0]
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
@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_a_latest_merge_across_places_counts_the_year_each_variable_elects_over_both(
    monkeypatch, mode
):
    """Kenya's latest grant year is 2021 and Uganda's 2020, one row each. The merged answer
    elects 2021 for the variable over both places, which Uganda does not hold, so it serves
    Kenya's row alone."""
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
        mode=mode,
        materialise_graph=_flow_reader(),
    )

    assert _rows(merged) == _rows(alone) == 1
    assert merged.resolved.download == alone.resolved.download
    assert merged.resolved.coverage == alone.resolved.coverage
    assert merged.resolved.headline == alone.resolved.headline


def _time_slot(spec: Spec) -> list[tuple[int | None, int | None]]:
    """The years each time window slot of `spec` states."""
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
    """Uganda's part comes first and its grants end in 2020, a year before Kenya's."""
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
        mode="buffered",
        materialise_graph=_flow_reader(),
    )

    assert _time_slot(merged) == _time_slot(alone) == [years]


@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_a_standard_merge_at_one_place_counts_both_variables(mode):
    """India's female and male population, a standard answer at one place, merge into one
    answer reading both variables, whose download counts both series."""
    merged, alone = _merged_and_resubmitted(
        [
            resubmit.gender_entry("Female", resubmit.FEMALE_SV, window=None).identity,
            resubmit.gender_entry("Male", resubmit.MALE_SV, window=None).identity,
        ],
        graph=resubmit.gender_fold_graph(),
        mode=mode,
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
        # The part on men alone serves 2019, and says so.
        ([("Female", ["country/IND", _KEN]), ("Male", ["country/IND", _KEN])], 2020),
    ],
    ids=["one-place-each", "two-places-each"],
)
def test_a_merge_across_places_says_once_who_lacks_the_newer_year(
    bind_catalogue, serve_catalogue, parts, year
):
    """India is counted to 2021, and Kenya's women to 2020 and its men to 2019. The merged answer
    serves the latest year both places have a figure for, and says once that Kenya has no figure for 2021."""
    catalogue = listing(fixture_provenance_names(_WDI))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)
    variables = {"Female": resubmit.FEMALE_SV, "Male": resubmit.MALE_SV}
    graph = resubmit.gender_fold_graph()
    for gender, last in (("Female", 2020), ("Male", 2019)):
        for place, end in (("country/IND", 2021), (_KEN, last)):
            years = map(str, range(2015, end + 1))
            graph._obs[f"{variables[gender]}|{place}"] = _served(_WDI, *years)
    entries = [
        resubmit.gender_entry(gender, variables[gender], window="latest", places=places)
        for gender, places in parts
    ]
    with admitting(2):
        response = offline_resolve(
            ResolveRequest(input=DatasetResubmitInput(entries=entries)),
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
    """The sources, provenance facet and dates `spec` states."""
    resolved = spec.resolved
    return (
        [source.ref for source in resolved.trace.resolved_sources],
        (resolved.facets or {}).get("provenance"),
        resolved.stat_vars.data_date_range,
    )


def _served(source: str, *years: str) -> list[dict[str, object]]:
    """One observation group of `source` with a point in each of `years`."""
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


@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_a_merge_of_two_sources_cites_the_one_its_rows_come_from(
    mode, bind_catalogue, serve_catalogue
):
    """The census counts India's women over 2001 to 2021 and the World Bank its men over 1960
    to 1990. The merged answer elects the census alone."""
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
        resubmit.gender_entry("Female", resubmit.FEMALE_SV, window=None).identity,
        resubmit.gender_entry("Male", resubmit.MALE_SV, window=None).identity,
    ]

    merged, alone = _merged_and_resubmitted(
        identities,
        graph=graph,
        mode=mode,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    _graph, materialise_sdmx = materialise_double_from_obs(served)
    observations, _codes = _merged_preview(
        identities,
        mode=mode,
        graph=graph,
        materialise_graph=member_walk_reader(graph),
        materialise_sdmx=materialise_sdmx,
    )

    sources, provenance, dates = _cited(merged)
    assert (sources, provenance, dates) == _cited(alone)
    assert sources == [_CENSUS]
    assert provenance is not None and provenance.ref == _CENSUS
    assert dates == DateRange(start="2001", end="2021")
    # The rows themselves, read through the same clients a download reads them through.
    rows = [(s.facet["provenance"].ref, p.date) for s in observations.series for p in s.points]
    assert {source for source, _date in rows} == set(sources)
    years = sorted(date for _source, date in rows)
    assert DateRange(start=years[0], end=years[-1]) == dates


@pytest.mark.usefixtures("index")
@pytest.mark.parametrize("mode", ["buffered", "streamed"])
@pytest.mark.parametrize("pinned", [False, True], ids=["elected-source", "bound-source"])
def test_a_merge_of_one_source_states_the_dates_of_the_group_it_elects(monkeypatch, mode, pinned):
    """Sector A's USD grants run over 2019 to 2021 and sector B's EUR grants over 2023 and
    2024, both from one source. The merged answer elects the USD group alone and states its unit,
    and a source the caller bound stays stated as bound."""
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
        identities, graph=_flow_graph(), mode=mode, materialise_graph=_flow_reader()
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
    """The materialise SDMX client serving each coverage row's points, one per year valued
    at the year, under its facet's provenance and unit."""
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
    identities: Sequence[BaseIdentity], *, mode: Mode, **clients
) -> tuple[SpecObservations, list[str]]:
    """The preview of the merged answer of `identities` and the codes of its preview
    warnings: buffered, the embedded preview and the response's warnings; streamed, the
    trailing observations event and the `done` event's warnings."""
    request = ResolveRequest(
        input=DatasetResubmitInput(
            entries=[ResubmitIdentityEntry(variable_text="aid", identity=i) for i in identities]
        ),
        response_options=ResolveOptions(include_observations=True),
    )
    if mode == "buffered":
        response = offline_resolve(request, **clients)
        assert isinstance(response, Resolution)
        warnings = response.diagnostics.warnings
    else:
        events = offline_events(request, stream_slot_options=True, **clients)
        (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
        assert isinstance(response, Resolution)
        (done,) = [e for e in events if isinstance(e, DoneEvent)]
        warnings = done.warnings
    first, *rest = response.parts
    assert isinstance(first, DefinitePart)
    spec_id = first.spec.spec_id
    assert all(isinstance(p, DefinitePart) and p.spec.spec_id == spec_id for p in rest)
    if mode == "buffered":
        observations = first.spec.resolved.observations
    else:
        (observations,) = [
            e.observations
            for e in events
            if isinstance(e, ObservationsEvent) and e.spec_id == spec_id
        ]
    assert observations is not None
    codes = [w.code for w in warnings if w.spec_id == spec_id and w.code in _PREVIEW_CODES]
    return observations, codes


def _flow_case(monkeypatch, case: str):
    """The identities, rows and graph clients of one of the flow merges above."""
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
    """Make any resubmit a merged preview starts raise."""

    def refuse(**_kwargs):
        raise AssertionError("the merged preview resolved its identity")

    monkeypatch.setattr(composite_answer, "resolve_spec_resubmit", refuse)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "index",
)
@pytest.mark.parametrize("mode", ["buffered", "streamed"])
@pytest.mark.parametrize("case", ["different-facets", "shared-facet", "latest-across-places"])
def test_a_merged_answer_previews_its_plan_as_a_resubmit_of_its_identity_does(
    monkeypatch, mode, case
):
    """The merged answer's preview, read from the plan the merge rebuilt with no resolve,
    shows the series and preview warnings a resubmit of its merged identity reads: sector A's
    USD grants alone where the parts elect different facets, both sectors' where they share
    one, and Kenya's 2021 grant alone where the latest year is elected over both places."""
    identities, clients = _flow_case(monkeypatch, case)
    with monkeypatch.context() as patched:
        patched.setattr(same_shape, "_merged_preview_read", lambda _group, _plan: None)
        resubmitted = _merged_preview(identities, mode=mode, **clients)

    _refuse_resubmits(monkeypatch)
    observations, codes = _merged_preview(identities, mode=mode, **clients)

    assert observations.series, "the preview read no series"
    assert (observations, codes) == resubmitted


@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_a_standard_merged_answer_previews_its_plan_as_a_resubmit_of_its_identity_does(
    monkeypatch, mode
):
    """India's female and male population merge, and the merged answer previews its plan with
    no resolve, as a resubmit of its identity previews it."""
    identities = [
        resubmit.gender_entry("Female", resubmit.FEMALE_SV, window=None).identity,
        resubmit.gender_entry("Male", resubmit.MALE_SV, window=None).identity,
    ]
    clients = {
        "graph": resubmit.gender_fold_graph(),
        "sdmx": FakeSdmxClient(observations={}, availability={}),
    }
    with monkeypatch.context() as patched:
        patched.setattr(same_shape, "_merged_preview_read", lambda _group, _plan: None)
        resubmitted = _merged_preview(identities, mode=mode, **clients)

    _refuse_resubmits(monkeypatch)

    assert _merged_preview(identities, mode=mode, **clients) == resubmitted


def test_a_merged_answer_of_many_series_leaves_its_preview_out(monkeypatch):
    """Each part shows the preview of its one series. The merged answer of both shows none,
    and reads none by its plan or by a resubmit."""
    _refuse_resubmits(monkeypatch)
    monkeypatch.setattr(composite_answer, "PreviewReader", None)
    entries = [
        resubmit.gender_entry("Female", resubmit.FEMALE_SV, window=None),
        resubmit.gender_entry("Male", resubmit.MALE_SV, window=None),
    ]
    with answering(AnswerProfile(unshown_left_out=True)):
        response = offline_resolve(
            ResolveRequest(
                input=DatasetResubmitInput(entries=entries),
                response_options=ResolveOptions(include_observations=True),
            ),
            graph=resubmit.gender_fold_graph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
        )

    assert isinstance(response, Resolution)
    (spec,) = {part.spec.spec_id: part.spec for part in response.parts}.values()
    assert spec.resolved.download is not None and spec.resolved.download.series == 2
    assert spec.resolved.observations is None
