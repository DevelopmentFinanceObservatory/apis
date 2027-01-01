"""A preview whose definition leaves party totals out shows only cells a built version of the
definition keeps (`search.engine.region.observations.party_totals`): the cut runs on the groups
the read reads, before the bulk read ranks or samples them, and its counts describe what the
cut keeps."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames import party_totals as frames
from dfo_apis.datasets.frames.party_totals import cut_frame, cut_party_totals
from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_SERIES_TRUNCATED
from dfo_apis.search.models.spec.resolved_facts import DownloadFacts
from dfo_apis.search.render.observations import SeriesRead
from dfo_apis.search.retrieval.download import download_facts
from dfo_apis.search.retrieval.materialise.role_scope import _role_index_from_coverage
from dfo_apis.search.retrieval.plans.facet_election import merge_role_candidates
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan
from dfo_apis.search.retrieval.plans.plan_series import PlanRoles
from dfo_apis.search.retrieval.units.conversion import CountedConversion
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering, current
from dfo_apis.stores.specs.definition_plan import DefinitionPlan
from dfo_data_tools.datacommons.sdmx.results import VARIABLE_COLUMN as SDMX_VARIABLE_COLUMN
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.types import PartyRow, WholeMarker
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    FacetMetadata,
    RoleNames,
)
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.frames.columnar import dataset_cells
from dfo_data_tools.materialise.frames.stated_unit import fill_stated_units
from search.engine import response_cache_keys
from search.engine.region.observations import party_totals
from search.engine.region.observations.bulk_role_series import (
    _assemble_role_bulk_series,
    _coverage_kept,
    _plan_role_bulk_fetch,
    _RoleBulkFetchPlan,
)
from search.engine.region.observations.fetch import _pair_kept
from search.engine.region.observations.party_totals import (
    LeftOutTotals,
    TotalsCut,
    plan_party_totals,
    without_party_totals,
)
from search.engine.region.option_coverage import RoleServedFilter
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    dev_provenance_nodes,
    documenting,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures("_label_reads_inline")

_DAC2A = "provenance/OECDDAC2A"
_DAC_TOTAL = "DACTotal"
_G7 = "G7Countries"
_FRANCE = "country/FRA"
_KENYA = "country/KEN"
_GHANA = "country/GHA"
_SV = "dcid:ODA"
_PARTIES = {
    party.dcid: party
    for party in (
        PartyRow(dcid=_DAC_TOTAL, kind="total", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_G7, kind="total", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_FRANCE, kind="party", published=((_DAC2A, "origin"),)),
        PartyRow(dcid=_KENYA, kind="party", published=((_DAC2A, "destination"),)),
        PartyRow(dcid=_GHANA, kind="party", published=((_DAC2A, "destination"),)),
    )
}
_FACETS = {"provenance": _DAC2A, "unit": "USDollar", "measurementMethod": "OECD_Disbursement"}
# Aid to Kenya with the provider open, as a `party_totals: left_out` definition reads it.
_OPEN_PROVIDER = LeftOutTotals.of_identity({"entities": {"destination": [_KENYA]}})


def _plain(provenance: str) -> str:
    return provenance


def _index(parties, members: dict[str, str] | None = None) -> SimpleNamespace:
    """A code index stand-in with `parties`, each provenance of `members` a member of the
    declared dataset it maps to, and every other provenance a plain table."""
    found = dict(members or {})
    return SimpleNamespace(parties=parties, dataset_of=lambda p: found.get(p, p))


@pytest.fixture(autouse=True)
def _parties(monkeypatch: pytest.MonkeyPatch) -> None:
    _bind(monkeypatch, _PARTIES)


def _pair(provider: str, recipient: str = _KENYA) -> tuple[str, tuple[tuple[str, str], ...]]:
    return _SV, (("provider", provider), ("recipient", recipient))


def _points(value: float) -> list[tuple[str, float | None]]:
    return [("2021", value - 1), ("2022", value)]


def _fetch_plan(pairs: list, *, order: str) -> _RoleBulkFetchPlan:
    return _RoleBulkFetchPlan(
        to_fetch=pairs,
        facet_svs=[_SV],
        entities_for_series={"recipient": [_KENYA]},
        total_population=len(pairs),
        population_n_obs=2 * len(pairs),
        preview_n_obs=2 * len(pairs),
        order=order,
    )


def _bulk(pair_points: dict, *, order: str, whole: bool, left_out=_OPEN_PROVIDER):
    return _assemble_role_bulk_series(
        dict.fromkeys(pair_points, _FACETS),
        _fetch_plan(list(pair_points), order=order),
        pair_points,
        member_constraints={},
        stated_units={},
        graph=FakeGraph(),
        left_out=left_out,
        whole=whole,
    )


def _providers(observations) -> list[str]:
    return [
        next(e.ref for e in series.entities if e.role == "origin") for series in observations.series
    ]


def _built_cells(pair_points: dict) -> set[tuple[str, str]]:
    """The (provider, period) cells a build of the same rows keeps
    (`build.leave_party_totals_out`, which reads `cut_party_totals`)."""
    rows = [
        {
            "stat_var": sv,
            **dict(role_tuple),
            "time_period": date,
            "value": value,
            **_FACETS,
        }
        for (sv, role_tuple), points in pair_points.items()
        for date, value in points
    ]
    frame = Frame.build(role_keys=("provider", "recipient"), rows=rows)

    def chunks():
        return iter((frame,))

    cut = cut_party_totals(chunks, roles=("provider",), parties=_PARTIES)
    at = {name: frame.columns.index(name) for name in ("provider", "time_period")}
    return {
        (row[at["provider"]], row[at["time_period"]])
        for chunk in cut.chunks(chunks)()
        for row in chunk.rows
    }


def test_a_ranked_preview_shows_the_member_a_build_keeps_where_the_total_ranks_first(
    search_settings,
):
    """The ranked bulk read shows its largest group, the DAC total, when it can show one.
    The build of the same rows keeps France alone, so the preview cuts before it ranks: it
    shows France, and counts one group of one, so no truncation is reported."""
    search_settings(role_bulk_series_max=1)
    pair_points = {_pair(_DAC_TOTAL): _points(100.0), _pair(_FRANCE): _points(7.0)}

    uncut, uncut_warning = _bulk(pair_points, order="ranked", whole=True, left_out=None)
    assert _providers(uncut) == [_DAC_TOTAL]
    assert uncut_warning is not None and uncut_warning.code == OBSERVATIONS_SERIES_TRUNCATED

    observations, warning = _bulk(pair_points, order="ranked", whole=True)

    assert _providers(observations) == [_FRANCE]
    assert {(_FRANCE, p.date) for p in observations.series[0].points} <= _built_cells(pair_points)
    assert warning is None
    assert (observations.total_obs, observations.order) == (2, None)


def test_a_sampled_preview_drops_a_total_its_sample_cannot_decide(search_settings):
    """A `fixed` read holds the DAC total alone, which a whole-frame cut would keep as the only
    party of its group; the build reads France beside it and cuts it, so the sample drops every
    declared total."""
    search_settings(role_bulk_series_max=20)
    observations, _warning = _bulk({_pair(_DAC_TOTAL): _points(100.0)}, order="fixed", whole=False)
    assert observations.series == []


@pytest.mark.parametrize(
    ("total", "total_facets", "member"),
    [
        # The G7's flows to Kenya beside France's to Ghana: Kenya's group has only totals.
        pytest.param(_pair(_G7), _FACETS, _pair(_FRANCE, _GHANA), id="no-member-recipient"),
        # The DAC total in euros beside France in dollars: the frame keys cells on unit, so
        # the total is a group of its own that no member shares.
        pytest.param(
            _pair(_DAC_TOTAL), {**_FACETS, "unit": "EUR"}, _pair(_FRANCE), id="no-member-unit"
        ),
    ],
)
def test_a_whole_read_keeps_the_totals_of_a_group_with_no_member(total, total_facets, member):
    """A group with only totals keeps them in a build, so the whole-frame cut keeps them too;
    a sampled read cannot tell and drops them."""
    reads = {
        total: SeriesRead(points=_points(50.0), total_rows=2, facets=total_facets),
        member: SeriesRead(points=_points(5.0), total_rows=2, facets=_FACETS),
    }
    cut = TotalsCut(roles=("provider",), parties=_PARTIES, dataset_of=_plain)
    assert without_party_totals(reads, cut, whole=True) == reads
    assert list(without_party_totals(reads, cut, whole=False)) == [member]


def test_a_whole_read_that_forms_no_frame_drops_every_declared_total():
    """Two reads of one cell, keyed with their roles in either order, form no frame
    (`FrameError`), so the read drops every declared total, as a sampled read does."""
    sv, roles = _pair(_DAC_TOTAL)
    reads = {
        (sv, roles): SeriesRead(points=_points(100.0), total_rows=2, facets=_FACETS),
        (sv, roles[::-1]): SeriesRead(points=_points(100.0), total_rows=2, facets=_FACETS),
        _pair(_FRANCE): SeriesRead(points=_points(7.0), total_rows=2, facets=_FACETS),
    }
    cut = TotalsCut(roles=("provider",), parties=_PARTIES, dataset_of=_plain)
    assert list(without_party_totals(reads, cut, whole=True)) == [_pair(_FRANCE)]


@pytest.mark.parametrize(
    ("roles", "points"),
    [
        pytest.param(_pair(_FRANCE)[1], [("2021", 1.0), ("2021", 2.0)], id="repeated-date"),
        pytest.param(_pair(_FRANCE)[1], [("2021", float("nan"))], id="not-a-number"),
        pytest.param(_pair(_FRANCE)[1], [("2021-Q1", 1.0)], id="quarter"),
        pytest.param((("provider", _FRANCE),), [("2021", 1.0)], id="no-recipient"),
    ],
)
def test_one_read_no_frame_takes_drops_every_declared_total(roles, points):
    """The DAC total's flows to Ghana stay in a build, since Ghana has no other provider. A read
    beside it with a point or a role no frame takes drops the total all the same."""
    total = _pair(_DAC_TOTAL, _GHANA)
    reads = {total: SeriesRead(points=_points(100.0), total_rows=2, facets=_FACETS)}
    cut = TotalsCut(roles=("provider",), parties=_PARTIES, dataset_of=_plain)
    assert list(without_party_totals(reads, cut, whole=True)) == [total]

    reads[_SV, roles] = SeriesRead(points=points, total_rows=len(points), facets=_FACETS)

    assert list(without_party_totals(reads, cut, whole=True)) == [(_SV, roles)]


def test_a_whole_monthly_read_past_one_mask_word_keeps_the_months_a_build_keeps():
    """The total of official donors covers France, an official donor, and stays in the months
    France has no figure for, the last ones past bit 64."""
    published = ((_DAC2A, "origin"),)
    parties = {
        _DAC_TOTAL: PartyRow(
            dcid=_DAC_TOTAL,
            kind="total",
            party_class="official",
            published=published,
            whole=(WholeMarker(dataset=_DAC2A, covers=("official",)),),
        ),
        _FRANCE: PartyRow(dcid=_FRANCE, kind="party", party_class="official", published=published),
    }
    months = [f"{year}-{month:02d}" for year in range(2015, 2025) for month in range(1, 13)]
    reported = {_DAC_TOTAL: months, _FRANCE: [*months[10:62], *months[70:118]]}
    reads = {
        _pair(party): SeriesRead(
            points=[(month, 1.0) for month in held], total_rows=len(held), facets=_FACETS
        )
        for party, held in reported.items()
    }
    cut = TotalsCut(roles=("provider",), parties=parties, dataset_of=_plain)

    kept = without_party_totals(reads, cut, whole=True)

    assert {key: [month for month, _value in read.points] for key, read in kept.items()} == {
        _pair(_FRANCE): reported[_FRANCE],
        _pair(_DAC_TOTAL): [*months[:10], *months[62:70], *months[118:]],
    }


@pytest.mark.parametrize(
    ("left_out", "expected"),
    [
        pytest.param(True, _OPEN_PROVIDER, id="left-out"),
        pytest.param(False, None, id="kept"),
    ],
)
def test_a_resubmit_cuts_as_its_definition_plan_states(left_out, expected):
    """A resubmitted version 2 definition cuts on the axes its member query binds no entity
    on where its plan leaves party totals out, and keeps the totals where it keeps them."""
    plan = DefinitionPlan(
        query=MemberQuery({"entities": {"destination": [_KENYA]}, "open_roles": ["origin"]}),
        family=None,
        composite_datasets=frozenset(),
        party_totals_left_out=left_out,
    )
    assert plan_party_totals(plan) == expected


def test_a_bound_provider_keeps_its_total():
    bound = LeftOutTotals.of_identity({"entities": {"destination": [_KENYA], "origin": [_G7]}})
    assert bound.cut([_pair(_G7)[1]]) is None
    cut = _OPEN_PROVIDER.cut([_pair(_G7)[1]])
    assert cut is not None
    assert (cut.roles, cut.parties) == (("provider",), _PARTIES)


_MEMBER_A = "provenance/A"
_DECLARED_D = "provenance/D"


def test_a_member_provenance_holds_the_totals_its_dataset_declares():
    """A facet of member provenance A of declared dataset D holds the totals the code index
    declares for D, as a build reads A's rows as D's (`columnar.dataset_cells`), so the
    fallback that drops every declared total drops them."""
    parties = {
        _DAC_TOTAL: PartyRow(dcid=_DAC_TOTAL, kind="total", published=((_DECLARED_D, "origin"),))
    }
    cut = TotalsCut(
        roles=("provider",),
        parties=parties,
        dataset_of=_index(parties, {_MEMBER_A: _DECLARED_D}).dataset_of,
    )

    assert party_totals.holds_declared_total(_pair(_DAC_TOTAL)[1], cut, provenances={_MEMBER_A})


def test_a_cut_group_counts_only_the_rows_it_keeps():
    reads = {
        _pair(_DAC_TOTAL): SeriesRead(points=_points(100.0), total_rows=2, facets=_FACETS),
        _pair(_FRANCE): SeriesRead(points=[("2022", 7.0)], total_rows=2, facets=_FACETS),
    }
    cut = TotalsCut(roles=("provider",), parties=_PARTIES, dataset_of=_plain)
    assert without_party_totals(reads, cut, whole=False) == {_pair(_FRANCE): reads[_pair(_FRANCE)]}


def test_route_4_fresh_answers_key_apart_from_version_1_answers():
    """A route 4 run previews without totals (`AnswerProfile.party_totals_left_out`), so its cached
    answers and part-memo entries never serve a version 1 request, whose keys are unchanged."""

    def scope() -> dict:
        return response_cache_keys.scope_document(
            schema_version=1,
            options=None,
            max_candidates=5,
            seam_default=False,
            qualifier_coverage="log",
            stated_word_bar=0.5,
            build_commit="c",
            binder="b",
            model="m",
            engine_model="e",
            move_decision_model="d",
            seed=None,
            today="2026-12-16",
            graph_generation="g",
            coverage_stamp="s",
            conversion_catalogue=None,
            origin_catalogue="o",
            un_system_enabled=False,
            definition_rows=False,
            profile=current(),
            identity_version="spec1",
        )

    v1 = scope()
    assert "party_totals_left_out" not in v1
    with answering(AnswerProfile(party_totals_left_out=True)):
        v2 = scope()
    assert v2 == {**v1, "party_totals_left_out": True}
    assert not current().party_totals_left_out


@pytest.mark.parametrize(
    ("left_out", "recipient", "rows", "counted"),
    [
        # Aid to Kenya by provider: the DAC total beside France.
        pytest.param(
            _OPEN_PROVIDER,
            _KENYA,
            [(_DAC_TOTAL, [2021, 2022]), (_FRANCE, [2022])],
            {_FRANCE: (1, True)},
            id="left-out",
        ),
        pytest.param(
            None,
            _KENYA,
            [(_DAC_TOTAL, [2021, 2022]), (_FRANCE, [2022])],
            {_DAC_TOTAL: (2, True), _FRANCE: (1, True)},
            id="kept",
        ),
        # Aid to Ghana from the G7 alone: a group whose only party is a total, which a build
        # keeps.
        pytest.param(
            LeftOutTotals.of_identity({"entities": {"destination": [_GHANA]}}),
            _GHANA,
            [(_G7, [2021])],
            {_G7: (1, True)},
            id="totals-only",
        ),
    ],
)
def test_a_count_states_the_rows_a_build_keeps(left_out, recipient, rows, counted):
    """A count read from the coverage index cuts the party totals a build cuts
    (`party_totals.coverage_cut`): the DAC total's flows to Kenya beside France's leave it,
    and the G7's flows to Ghana, the only party of their group, stay, so the pick keeps its
    option. A definition that keeps the totals counts every row."""
    coverage = build_coverage_index(
        [(_SV, "dac2a", provider, recipient, years) for provider, years in rows],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata={"dac2a": FacetMetadata(provenance_id=_DAC2A, observation_period="P1Y")},
    )
    served_filter = RoleServedFilter(
        probe_entities={"recipient": [recipient]},
        open_axes=frozenset({"origin"}),
        years=None,
        coverage=coverage,
        party_totals=left_out,
    )

    ((series, _elected),) = served_filter.served_picks(
        {_SV: cast(Any, SimpleNamespace(read_dataset=lambda: None))}, [[_SV]]
    )

    assert {
        key.split("|")[1]: (found.rows, found.exact) for (_sv, key), found in series.items()
    } == counted


_P = "provenance/P"
_Q = "provenance/Q"
_OFFICIAL = "DACOfficialDonors"
_DEVELOPING = "DevelopingCountries"
_A = "provenance/A"
_B = "provenance/B"
_D = "provenance/D"
_MEMBERS = {_A: _D, _B: _D}
_EU = "DACEUMembers"
_MIXED = "EUInstitutions"
_RESIDUAL = "UnallocatedProviders"
_SV_UNSTATED = "dcid:GrantEquivalent"
_SV_MONTHLY = "dcid:MonthlyFlows"
_CRS = "provenance/OECDCreditorReportingSystem"
"""A dataset the dev graph marks partial for 2025 (`dev_provenance_nodes`)."""
_PUBLISHED = tuple(
    (dataset, axis) for dataset in (_P, _Q, _D, _CRS) for axis in ("origin", "destination")
)
_PIN_PARTIES = {
    party.dcid: party
    for party in (
        PartyRow(dcid=_DAC_TOTAL, kind="total", published=_PUBLISHED),
        PartyRow(dcid=_G7, kind="total", published=_PUBLISHED),
        PartyRow(
            dcid=_OFFICIAL,
            kind="total",
            party_class="official",
            published=_PUBLISHED,
            whole=(
                WholeMarker(dataset=_P, covers=("official",)),
                WholeMarker(dataset=_D, covers=("official",)),
            ),
        ),
        PartyRow(dcid=_DEVELOPING, kind="total", published=_PUBLISHED),
        # A total the code index declares for the declared dataset D alone.
        PartyRow(dcid=_EU, kind="total", published=((_D, "origin"), (_D, "destination"))),
        # A total in D and a party in the plain table Q.
        PartyRow(dcid=_MIXED, kind="party", published=_PUBLISHED, dataset_kinds=((_D, "total"),)),
        PartyRow(dcid=_FRANCE, kind="party", published=_PUBLISHED),
        PartyRow(dcid=_KENYA, kind="party", published=_PUBLISHED),
        PartyRow(dcid=_GHANA, kind="party", published=_PUBLISHED),
    )
}


def _facet(
    provenance: str,
    *,
    unit: str | None = "USDollar",
    period: str = "P1Y",
    method: str = "OECD_Disbursement",
):
    return FacetMetadata(
        provenance_id=provenance,
        unit=unit,
        measurement_method=method,
        observation_period=period,
    )


_PIN_FACETS = {
    "p": _facet(_P),
    "q": _facet(_Q),
    "a": _facet(_A),
    "b": _facet(_B),
    "n": _facet(_Q, unit=None),
    "m": _facet(_Q, period="P1M"),
    "p2": _facet(_P),
    "pc": _facet(_P, method="OECD_Estimate"),
    "crs": _facet(_CRS),
}
# The variable each facet's rows measure: the null-unit facet and the monthly facet each
# serve a variable of their own.
_PIN_VARIABLES = {"n": _SV_UNSTATED, "m": _SV_MONTHLY}
_PIN_ROLE_NAMES = {
    sv: RoleNames(donor="provider", recipient="recipient")
    for sv in (_SV, _SV_UNSTATED, _SV_MONTHLY)
}

type _PinRow = tuple[str, str, str, list[int]]
"""One series of a pin: its provider, recipient, facet and years."""


def _bind(monkeypatch: pytest.MonkeyPatch, parties, members=None) -> None:
    """Bind a code index stand-in with `parties` and `members` for the read's cut and for the
    build's row forming (`columnar.dataset_cells`)."""
    index = _index(parties, members)
    monkeypatch.setattr(party_totals, "get_index", lambda: index)
    monkeypatch.setattr(columnar, "dataset_of", index.dataset_of)


def _sdmx_rows(rows: list[_PinRow]) -> pa.RecordBatch:
    """`rows` as one SDMX observation batch, each row under its facet's member provenance."""
    records = [
        {
            SDMX_VARIABLE_COLUMN: _PIN_VARIABLES.get(facet, _SV),
            "provider": provider,
            "recipient": recipient,
            "unit": _PIN_FACETS[facet].unit,
            "measurementMethod": _PIN_FACETS[facet].measurement_method,
            "provenance": _PIN_FACETS[facet].provenance_id,
            "TIME_PERIOD": str(year)
            if _PIN_FACETS[facet].observation_period == "P1Y"
            else f"{year}-01",
            "facet": facet,
        }
        for provider, recipient, facet, years in rows
        for year in years
    ]
    return pa.RecordBatch.from_pylist(records)


def _built_years(rows: list[_PinRow], *, roles: tuple[str, ...]) -> dict[tuple, set[int]]:
    """The years a build keeps of each series of `rows`, keyed by variable, facet, provider
    and recipient: each row read as a build reads it (`columnar.dataset_cells`,
    `fill_stated_units`), formed into a frame, and cut (`cut_party_totals`, `cut_frame`)."""
    batch = fill_stated_units(dataset_cells(_sdmx_rows(rows)), {})
    records = batch.to_pylist()
    origin: dict[tuple, tuple] = {}
    frame_rows = []
    for record in records:
        row = {
            "stat_var": record[SDMX_VARIABLE_COLUMN],
            "provider": record["provider"],
            "recipient": record["recipient"],
            "unit": record["unit"],
            "measurementMethod": record["measurementMethod"],
            "provenance": record["provenance"],
            "time_period": record["TIME_PERIOD"],
            "value": 1.0,
        }
        origin[tuple(row[name] for name in _PIN_KEY)] = (
            record[SDMX_VARIABLE_COLUMN],
            record["facet"],
            record["provider"],
            record["recipient"],
        )
        frame_rows.append(row)
    frame = Frame.build(role_keys=("provider", "recipient"), rows=frame_rows)

    def chunks():
        return iter((frame,))

    built = cut_frame(
        chunks,
        cut_party_totals(chunks, roles=roles, parties=_PIN_PARTIES),
        role_columns=("provider", "recipient"),
    )
    at = [frame.columns.index(name) for name in _PIN_KEY]
    kept: dict[tuple, set[int]] = {}
    for chunk in built.frame_chunks():
        for row in chunk.rows:
            cells = tuple(row[index] for index in at)
            unit = cells[3]
            cells = (*cells[:3], getattr(unit, "ref", unit), *cells[4:])
            kept.setdefault(origin[cells], set()).add(int(str(cells[-1])[:4]))
    return kept


_PIN_KEY = (
    "stat_var",
    "provider",
    "recipient",
    "unit",
    "measurementMethod",
    "provenance",
    "time_period",
)


def _pin_coverage(rows: list[_PinRow]):
    return build_coverage_index(
        [
            (_PIN_VARIABLES.get(facet, _SV), facet, provider, recipient, years)
            for provider, recipient, facet, years in rows
        ],
        role_names=_PIN_ROLE_NAMES,
        facet_metadata=_PIN_FACETS,
    )


def _counted(rows: list[_PinRow], bound: list[str], variables) -> dict[tuple, tuple[int, bool]]:
    """Each (variable, recipient, provider) count `RoleServedFilter.served_picks` states over
    the coverage of `rows`, with whether it is exact."""
    left_out = LeftOutTotals.of_identity({"entities": {"destination": bound}})
    ((series, _elected),) = RoleServedFilter(
        probe_entities={"recipient": bound} if bound else {},
        open_axes=left_out.open_axes,
        years=None,
        coverage=_pin_coverage(rows),
        party_totals=left_out,
    ).served_picks(
        {sv: cast(Any, SimpleNamespace(read_dataset=lambda: None)) for sv in variables},
        [list(variables)],
    )
    return {(sv, *key.split("|")): (found.rows, found.exact) for (sv, key), found in series.items()}


def _download(rows: list[_PinRow], bound: list[str], variables) -> DownloadFacts:
    """The download facts of a read of every facet of `variables` over the coverage of
    `rows`, for a definition leaving party totals out (`party_totals.retained_rows`)."""
    left_out = LeftOutTotals.of_identity({"entities": {"destination": bound}})
    plan = cast(
        "Any",
        SimpleNamespace(
            roles=PlanRoles(
                bound={"recipient": frozenset(bound)} if bound else {},
                role_names={"donor": "provider", "recipient": "recipient"},
            ),
            members=tuple(variables),
            served=[
                SimpleNamespace(
                    stat_var=sv,
                    group_ids=frozenset(f for f in _PIN_FACETS if _PIN_VARIABLES.get(f, _SV) == sv),
                    rows=None,
                )
                for sv in variables
            ],
            omitted=(),
            years=None,
            elected_years=None,
        ),
    )
    coverage = _pin_coverage(rows)
    return download_facts(
        plan,
        coverage,
        requested_window=None,
        conversion=None,
        provenance=None,
        retained=party_totals.retained_rows(
            plan, coverage, totals=left_out, years=None, conversion=None
        ),
    )


def _assert_counts_match(rows: list[_PinRow], bound: list[str], *, exact: bool | None) -> None:
    """Each count equals the years the build keeps of its (variable, recipient, provider)
    key where it is exact and is at least those years where not, and each key the build keeps
    rows of counts above zero. `exact` states whether every count is exact, None leaving it
    open. The download states the rows of the built frame where its count is exact, and at
    least the build's (variable, recipient, provider) years where not."""
    roles = ("provider",) if bound else ("provider", "recipient")
    built: dict[tuple, set[int]] = {}
    for (sv, _facet, provider, recipient), years in _built_years(rows, roles=roles).items():
        built.setdefault((sv, recipient, provider), set()).update(years)
    variables = sorted({_PIN_VARIABLES.get(facet, _SV) for _p, _r, facet, _y in rows})
    counted = _counted(rows, bound, variables)
    for key in built:
        assert counted.get(key, (0, True))[0] > 0, key
    for key, (count, is_exact) in counted.items():
        held = len(built.get(key, ()))
        assert count == held if is_exact else count >= held, (key, count, held)
    if exact is not None:
        assert all(is_exact for _count, is_exact in counted.values()) is exact
    download = _download(rows, bound, variables)
    assert download.rows is not None
    if download.rows_exact:
        frame_rows = sum(len(years) for years in _built_years(rows, roles=roles).values())
        assert download.rows == frame_rows
    else:
        assert download.rows >= sum(len(years) for years in built.values())


@pytest.mark.parametrize(
    ("rows", "bound", "exact"),
    [
        pytest.param(
            [(_DAC_TOTAL, _KENYA, "p", [2021, 2022]), (_FRANCE, _KENYA, "p", [2022])],
            [_KENYA],
            True,
            id="members-beside-totals",
        ),
        pytest.param(
            [
                (_OFFICIAL, _KENYA, "p", [2020, 2021]),
                (_G7, _KENYA, "p", [2020]),
                (_FRANCE, _KENYA, "p", [2021]),
            ],
            [_KENYA],
            True,
            id="totals-only-year-keeps-its-whole-total",
        ),
        pytest.param(
            [(_G7, _GHANA, "p", [2021]), (_DAC_TOTAL, _GHANA, "p", [2021, 2022])],
            [_GHANA],
            True,
            id="totals-only-group",
        ),
        pytest.param(
            [(_DAC_TOTAL, _KENYA, "q", [2021]), (_FRANCE, _KENYA, "q", [2021, 2022])],
            [_KENYA],
            True,
            id="another-provenance",
        ),
        pytest.param(
            [
                (_DAC_TOTAL, _KENYA, "p", [2021]),
                (_FRANCE, _KENYA, "p", [2021]),
                (_FRANCE, _DEVELOPING, "p", [2021, 2022]),
                (_G7, _DEVELOPING, "p", [2022]),
                (_G7, _GHANA, "p", [2023]),
            ],
            [],
            True,
            id="two-open-roles",
        ),
        pytest.param(
            [
                (_OFFICIAL, _KENYA, "p", [2019, 2020]),
                (_G7, _KENYA, "p", [2019]),
                (_FRANCE, _KENYA, "p", [2020]),
            ],
            [_KENYA],
            True,
            id="whole-total-kept-in-one-year-lost-in-another",
        ),
        pytest.param(
            [
                (_DAC_TOTAL, _KENYA, "p", [2020, 2021]),
                (_FRANCE, _KENYA, "p", [2021]),
                (_FRANCE, _DEVELOPING, "p", [2020]),
                (_G7, _DEVELOPING, "p", [2020, 2021]),
                (_G7, _GHANA, "p", [2019, 2020]),
            ],
            [],
            True,
            id="two-open-roles-year-by-year",
        ),
        # A member provenance's rows are read as their declared dataset's: the EU total that D
        # declares leaves A's 2022 cell beside France and its 2021 cell, whose group lists
        # France in another year.
        pytest.param(
            [(_EU, _KENYA, "a", [2021, 2022]), (_FRANCE, _KENYA, "a", [2022])],
            [_KENYA],
            True,
            id="member-provenance-reads-its-dataset",
        ),
        # D's whole marker holds for its member A's rows.
        pytest.param(
            [
                (_OFFICIAL, _KENYA, "a", [2020, 2021]),
                (_G7, _KENYA, "a", [2020]),
                (_FRANCE, _KENYA, "a", [2021]),
            ],
            [_KENYA],
            True,
            id="member-provenance-reads-its-dataset-whole-total",
        ),
        # A total in member A beside a member in member B in one year: one cell of D, which
        # loses the total. Two member provenances are two facet groups, so the count is an
        # upper bound.
        pytest.param(
            [(_EU, _KENYA, "a", [2021]), (_FRANCE, _KENYA, "b", [2021])],
            [_KENYA],
            False,
            id="total-in-one-member-beside-a-party-in-another",
        ),
        # A party that is a total in D and a party in Q under one key: Q's rows stay.
        pytest.param(
            [
                (_MIXED, _KENYA, "a", [2021, 2022]),
                (_FRANCE, _KENYA, "a", [2021]),
                (_MIXED, _KENYA, "q", [2021, 2022]),
            ],
            [_KENYA],
            None,
            id="kind-differs-by-dataset",
        ),
        pytest.param(
            [(_DAC_TOTAL, _KENYA, "n", [2021]), (_FRANCE, _KENYA, "n", [2021, 2022])],
            [_KENYA],
            True,
            id="null-unit-facet",
        ),
        # One group in two datasets in one year: two rows of the built frame, one year of
        # the group.
        pytest.param(
            [(_FRANCE, _KENYA, "p", [2021]), (_FRANCE, _KENYA, "q", [2021])],
            [_KENYA],
            False,
            id="one-group-in-two-datasets-in-a-year",
        ),
    ],
)
def test_a_count_and_a_build_cut_alike(monkeypatch, rows, bound, exact):
    """One SDMX-shaped row list read and cut as a build cuts its frame and counted from the
    coverage index (`RoleServedFilter.served_picks` through `coverage_cut`) agree per (variable,
    recipient, provider) key, each count exact where its variable sits in one facet group."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    _assert_counts_match(rows, bound, exact=exact)


def test_a_monthly_facet_of_another_variable_leaves_a_count_exact(monkeypatch):
    """The facets a count reads decide whether coverage can cut it, not every facet of the
    index: a monthly facet of another variable leaves the count exact."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    rows = [
        (_DAC_TOTAL, _KENYA, "p", [2021, 2022]),
        (_FRANCE, _KENYA, "p", [2022]),
        (_FRANCE, _KENYA, "m", [2022]),
    ]
    assert _counted(rows, [_KENYA], [_SV]) == {(_SV, _KENYA, _FRANCE): (1, True)}


def test_a_monthly_facet_of_a_counted_variable_counts_an_upper_bound(monkeypatch, caplog):
    """A count over a monthly facet is not cut from coverage, which is logged: it states the
    uncut years, an upper bound where the group holds a declared total."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    rows = [(_DAC_TOTAL, _KENYA, "m", [2021, 2022]), (_FRANCE, _KENYA, "m", [2022])]
    with caplog.at_level("INFO", logger=party_totals.__name__):
        counted = _counted(rows, [_KENYA], [_SV_MONTHLY])
    assert counted[_SV_MONTHLY, _KENYA, _DAC_TOTAL] == (2, False)
    assert [r.name for r in caplog.records if r.name == party_totals.__name__] == [
        party_totals.__name__
    ]
    _assert_counts_match(rows, [_KENYA], exact=None)


def test_a_count_past_the_coverage_row_cap_counts_an_upper_bound(monkeypatch):
    """A count lists no coverage rows past `party_totals.SAMPLED_CUT_ROWS`, so it does not cut:
    it states the uncut years, an upper bound where the group holds a declared total."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    monkeypatch.setattr(party_totals, "SAMPLED_CUT_ROWS", 1)
    rows = [(_DAC_TOTAL, _KENYA, "p", [2021, 2022]), (_FRANCE, _KENYA, "p", [2022])]
    assert _counted(rows, [_KENYA], [_SV]) == {
        (_SV, _KENYA, _DAC_TOTAL): (2, False),
        (_SV, _KENYA, _FRANCE): (1, True),
    }


_RETAINED_ROWS = [
    # Facet group p alone: coverage cuts this variable.
    ("dcid:Decided", "p", _DAC_TOTAL, _KENYA, [2020, 2021]),
    ("dcid:Decided", "p", _FRANCE, _KENYA, [2021]),
    # A monthly facet: undecided, with a total on either side or on neither.
    ("dcid:Monthly", "m", _DAC_TOTAL, _KENYA, [2020]),
    ("dcid:Monthly", "m", _FRANCE, _DEVELOPING, [2020, 2021]),
    ("dcid:Monthly", "m", _FRANCE, _KENYA, [2021]),
    ("dcid:Monthly", "m", _RESIDUAL, _KENYA, [2021]),
    ("dcid:Monthly", "m", _MIXED, _KENYA, [2021]),
    # The mixed party is a total in the dataset of this monthly facet.
    ("dcid:MonthlyMember", "am", _MIXED, _KENYA, [2021]),
    ("dcid:MonthlyMember", "am", _FRANCE, _GHANA, [2021]),
    # No metadata, so the provenance is None and any dataset's total counts.
    ("dcid:Unknown", "unknown", _EU, _KENYA, [2019]),
    ("dcid:Unknown", "unknown", _FRANCE, _KENYA, [2019]),
    # Two facet groups, which no group of the variable counts exactly.
    ("dcid:Grouped", "p", _DAC_TOTAL, _GHANA, [2020]),
    ("dcid:Grouped", "q", _FRANCE, _GHANA, [2020, 2021]),
]


def _retained_cases(monkeypatch: pytest.MonkeyPatch, rows, *, names, converted: bool = False):
    """`retain` over the coverage of `rows` with every party role open, beside the read, the
    facet metadata and the cut it takes."""
    residual = PartyRow(dcid=_RESIDUAL, kind="residual", published=_PUBLISHED)
    _bind(monkeypatch, {**_PIN_PARTIES, _RESIDUAL: residual}, _MEMBERS)
    metadata = {**_PIN_FACETS, "am": _facet(_A, period="P1M")}
    coverage = build_coverage_index(
        rows,
        role_names={row[0]: RoleNames(names.get("donor"), names.get("recipient")) for row in rows},
        facet_metadata=metadata,
    )
    found = coverage.series_years(
        variables=sorted({row[0] for row in rows}), bound={}, with_facets=True
    )
    assert found is not None
    held = {f: m for f, m in coverage.facet_metadata.items() if f != "unknown"}
    totals = LeftOutTotals.of_identity({"entities": {}})
    cut = totals.cut([tuple((name, "") for name in names.values())])
    assert cut is not None

    def retained():
        return party_totals.retain(
            found,
            role_names=names,
            totals=totals,
            facet_metadata=held,
            horizon=coverage.horizon,
            converted=converted,
        )

    return retained, found, held, coverage.horizon, cut


@pytest.mark.parametrize("converted", [False, True])
@pytest.mark.parametrize(
    "names",
    [
        pytest.param({"donor": "provider", "recipient": "recipient"}, id="two-roles"),
        pytest.param({"recipient": "recipient"}, id="recipient-only"),
    ],
)
def test_retain_decides_each_group_as_the_rule_does(monkeypatch, names, converted):
    """`retain` states for every group what `holds_declared_total` says of the group's own
    parties and provenances, and an undecided group keeps its uncut years."""
    rows = _RETAINED_ROWS
    if "donor" not in names:
        years: dict[tuple, set[int]] = {}
        for sv, facet, _donor, recipient, held in rows:
            years.setdefault((sv, facet, recipient), set()).update(held)
        rows = [
            (sv, facet, ABSENT_ENTITY, recipient, sorted(held))
            for (sv, facet, recipient), held in years.items()
        ]
    retained, found, metadata, horizon, cut = _retained_cases(
        monkeypatch, rows, names=names, converted=converted
    )
    result = retained()
    decided = party_totals.cut_groups(
        found,
        role_names=cast(Any, names),
        cut=cut,
        facet_metadata=metadata,
        horizon=horizon,
        converted=converted,
    )
    masks, undecided = decided or (found.masks, frozenset(found.variables))
    assert result.undecided == undecided
    assert ("dcid:Decided" in undecided) is converted

    exact, expected = [], []
    for at, (sv, recipient, donor) in enumerate(found.keys()):
        parties = {"recipient": recipient, "donor": donor}
        total = party_totals.holds_declared_total(
            tuple((name, parties[role]) for role, name in names.items()),
            cut,
            provenances={
                m.provenance_id if (m := metadata.get(facet)) else None
                for facet in found.variables[sv].facet_ids
            },
        )
        exact.append(found.variables[sv].groups == 1 and not (sv in undecided and total))
        expected.append((found.masks if sv in undecided else masks)[at].tolist())
    assert result.group_exact.tolist() == exact
    assert result.masks.tolist() == expected
    assert {True, False} == set(exact)


def test_retain_asks_the_rule_once_per_party(monkeypatch):
    """Two variables of one dataset over 5 providers and 40 recipients form 400 groups, and
    `retain` asks the rule for the 45 parties alone."""
    recipients = [f"country/R{at}" for at in range(40)]
    providers = [_DAC_TOTAL, *(f"country/P{at}" for at in range(4))]
    rows = [
        (sv, "m", provider, recipient, [2021])
        for sv in ("dcid:MonthlyA", "dcid:MonthlyB")
        for provider in providers
        for recipient in recipients
    ]
    retained, found, _metadata, _horizon, _cut = _retained_cases(
        monkeypatch, rows, names={"donor": "provider", "recipient": "recipient"}
    )
    asked: list[tuple] = []
    rule = party_totals.holds_declared_total

    def counting(role_tuple, cut, *, provenances):
        asked.append(role_tuple)
        return rule(role_tuple, cut, provenances=provenances)

    monkeypatch.setattr(party_totals, "holds_declared_total", counting)
    result = retained()

    assert found.series == 400
    assert int((~result.group_exact).sum()) == 80
    assert sorted(asked) == sorted(
        [(("provider", dcid),) for dcid in providers]
        + [(("recipient", dcid),) for dcid in recipients]
    )


_RANDOM_PARTIES = (_DAC_TOTAL, _G7, _OFFICIAL, _EU, _MIXED, _FRANCE, _GHANA)
_RANDOM_RECIPIENTS = (_KENYA, _GHANA, _DEVELOPING)


def _random_rows(rng: random.Random) -> list[_PinRow]:
    """Series drawn from the pin's parties, its annual facets and years, no two of which give
    one dataset two rows of one cell."""
    series: dict[tuple[str, str, str], list[int]] = {}
    seen: set[tuple] = set()
    for _ in range(rng.randint(1, 12)):
        provider = rng.choice(_RANDOM_PARTIES)
        recipient = rng.choice(_RANDOM_RECIPIENTS)
        facet = rng.choice(("p", "q", "a", "b", "n"))
        provenance = _PIN_FACETS[facet].provenance_id
        dataset = _MEMBERS.get(provenance, provenance)
        variable = _PIN_VARIABLES.get(facet, _SV)
        for year in rng.sample(range(2015, 2022), rng.randint(1, 3)):
            if (cell := (variable, provider, recipient, dataset, year)) not in seen:
                seen.add(cell)
                series.setdefault((provider, recipient, facet), []).append(year)
    return [(*key, sorted(years)) for key, years in series.items()]


@pytest.mark.parametrize("seed", range(100))
def test_coverage_cuts_each_row_as_the_build(monkeypatch, seed):
    """On seeded random row lists, each coverage row keeps the years the build keeps of its
    series (`coverage_cut` against `cut_party_totals`), and the counts agree with the build
    per key (`_assert_counts_match`)."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    rng = random.Random(seed)
    rows = _random_rows(rng)
    bound = rng.choice(([], [_KENYA]))
    if bound:
        rows = [row for row in rows if row[1] == _KENYA] or [(_FRANCE, _KENYA, "p", [2020])]
    roles = ("provider",) if bound else ("provider", "recipient")
    left_out = LeftOutTotals.of_identity({"entities": {"destination": bound}})
    coverage = _pin_coverage(rows)
    names = {"donor": "provider", "recipient": "recipient"}
    cut = left_out.cut([tuple((name, "") for name in names.values())])
    assert cut is not None
    found = coverage.series_years(
        variables=sorted({_PIN_VARIABLES.get(facet, _SV) for _p, _r, facet, _y in rows}),
        bound={"recipient": frozenset(bound)} if bound else {},
        with_facets=True,
    )
    assert found is not None and found.facets is not None
    kept, refused = party_totals.coverage_cut(
        found.facets,
        role_columns=cast(Any, names),
        cut=cut,
        facet_metadata=coverage.facet_metadata,
        horizon=coverage.horizon,
    )
    assert not refused
    columns = [
        pc.cast(found.facets.rows.column(name), pa.string()).to_pylist()
        for name in (VARIABLE_COLUMN, FACET_COLUMN, DONOR_COLUMN, RECIPIENT_COLUMN)
    ]
    kept_by_row = {
        key: {coverage.horizon.epoch_year + b for b in range(bits.bit_length()) if bits >> b & 1}
        for key, mask in zip(zip(*columns, strict=True), kept.tolist(), strict=True)
        if (bits := party_totals.mask_bits(mask))
    }
    assert kept_by_row == _built_years(rows, roles=roles)
    _assert_counts_match(rows, bound, exact=None)


def test_a_converted_count_states_an_upper_bound_where_it_holds_a_total(monkeypatch):
    """A build converts its frame's units before it cuts the party totals, so a unit request's
    count is not cut: it states the uncut rows, and a group holding a declared total states an
    upper bound of what the converted build keeps, while a group of members stays exact."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    conversion = CountedConversion(
        tables=cast(Any, None),
        recipe=cast(Any, None),
        natives=frozenset({"USD"}),
        base_year=None,
        deflator_role=None,
        target_role=None,
        named=(),
    )
    coverage = build_coverage_index(
        [
            (_SV, "p", _DAC_TOTAL, _KENYA, [2021, 2022]),
            (_SV, "p", _FRANCE, _KENYA, [2022]),
        ],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata=_PIN_FACETS,
    )
    ((series, _elected),) = RoleServedFilter(
        probe_entities={"recipient": [_KENYA]},
        open_axes=frozenset({"origin"}),
        years=None,
        coverage=coverage,
        conversion=conversion,
        party_totals=_OPEN_PROVIDER,
    ).served_picks({_SV: cast(Any, SimpleNamespace(read_dataset=lambda: None))}, [[_SV]])

    assert {
        key.split("|")[1]: (found.rows, found.exact) for (_sv, key), found in series.items()
    } == {_DAC_TOTAL: (2, False), _FRANCE: (1, True)}


_SAMPLED_ROWS = [(_OFFICIAL, [2020, 2021]), (_G7, [2020]), (_DAC_TOTAL, [2019]), (_FRANCE, [2021])]
_SAMPLED_ROLES = PlanRoles(
    bound={"recipient": frozenset({_KENYA})},
    role_names={"donor": "provider", "recipient": "recipient"},
)
_SAMPLED_FACETS = {"provenance": _P, "unit": "USDollar", "measurementMethod": "OECD_Disbursement"}


def _sampled_coverage():
    return build_coverage_index(
        [(_SV, "p", provider, _KENYA, years) for provider, years in _SAMPLED_ROWS],
        role_names={_SV: RoleNames(donor="provider", recipient="recipient")},
        facet_metadata=_PIN_FACETS,
    )


def _sampled_points() -> dict:
    return {_pair(provider): [(str(y), 1.0) for y in years] for provider, years in _SAMPLED_ROWS}


def _built(every: dict) -> set[tuple[str, str]]:
    """The (provider, year) points a build of every pair in `every` keeps."""
    frame = Frame.build(
        role_keys=("provider", "recipient"),
        rows=[
            {"stat_var": sv, **dict(roles), "time_period": date, "value": value, **_SAMPLED_FACETS}
            for (sv, roles), points in every.items()
            for date, value in points
        ],
    )

    def chunks():
        return iter((frame,))

    cut = cut_party_totals(chunks, roles=("provider",), parties=_PIN_PARTIES)
    at = {name: frame.columns.index(name) for name in ("provider", "time_period")}
    return {
        (row[at["provider"]], row[at["time_period"]])
        for chunk in cut.chunks(chunks)()
        for row in chunk.rows
    }


@pytest.mark.parametrize("over_cap", [False, True], ids=["decided", "over-cap"])
def test_a_sampled_preview_keeps_the_totals_the_build_keeps(
    monkeypatch, search_settings, caplog, over_cap
):
    """A `fixed` read of aid to Kenya over coverage-backed pairs decides the build's cut from
    the plan's coverage rows (`bulk_role_series._coverage_kept`, `CoverageIndex.series_years`): it
    passes over the G7 and DAC totals, which the build empties, keeps the official donors'
    2020 point, a whole total alone in its year, drops their 2021 point beside France, and
    counts the groups and rows the build keeps. Over `party_totals.SAMPLED_CUT_ROWS` coverage rows the cut is not decided, which
    is logged, and the sample drops every declared total, a subset of what the build keeps."""
    search_settings(role_bulk_series_max=2, role_bulk_rank_max_rows=0)
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    if over_cap:
        monkeypatch.setattr(party_totals, "SAMPLED_CUT_ROWS", 3)
    coverage = _sampled_coverage()
    rows = coverage.pair_rows(variables=[_SV], bound=_SAMPLED_ROLES.bound)
    candidates = _role_index_from_coverage(
        [_SV],
        rows,
        facet_metadata=coverage.facet_metadata,
        role_name="provider",
        opposite_role_name="recipient",
        member_is_donor=True,
    )
    plan = BulkPlan(
        members=(_SV,),
        years=None,
        facet_id="p",
        selected={_SV: ("p",)},
        candidates=merge_role_candidates(candidates, [_SV]),
        declared=NO_DECLARED_POLICIES,
        roles=_SAMPLED_ROLES,
    )
    every = _sampled_points()
    with caplog.at_level("INFO", logger=party_totals.__name__):
        fetch_plan = _plan_role_bulk_fetch(plan, left_out=_OPEN_PROVIDER, coverage=coverage)
    sampled = {pair: every[pair] for pair in fetch_plan.to_fetch}
    observations, _warning = _assemble_role_bulk_series(
        dict.fromkeys(sampled, _SAMPLED_FACETS),
        fetch_plan,
        sampled,
        member_constraints={},
        stated_units={},
        graph=FakeGraph(),
        left_out=_OPEN_PROVIDER,
        whole=False,
    )

    shown = {
        (next(e.ref for e in series.entities if e.role == "origin"), point.date)
        for series in observations.series
        for point in series.points
    }
    built = _built(every)
    assert fetch_plan.order == "fixed"
    assert built == {(_OFFICIAL, "2020"), (_FRANCE, "2021")}
    logged = [r.name for r in caplog.records if r.name == party_totals.__name__]
    assert logged == ([party_totals.__name__] if over_cap else [])
    assert shown == ({(_FRANCE, "2021")} if over_cap else built)
    # The decided cut counts the groups and rows the build keeps; the fallback's are the uncut
    # population's, an upper bound.
    counts = (fetch_plan.total_population, fetch_plan.population_n_obs)
    assert counts == ((4, 5) if over_cap else (2, 2))
    if not over_cap:
        assert observations.total_obs == len(built)


def test_a_pair_preview_cut_by_a_row_limit_keeps_the_years_the_build_keeps():
    """A per-pair preview whose row limit cut a group decides the build's cut from coverage
    over the facets its groups elect (`fetch._pair_kept`), so each read keeps the points a
    build of every pair keeps."""
    coverage = _sampled_coverage()
    plan = SimpleNamespace(
        roles=_SAMPLED_ROLES,
        years=None,
        series=[SimpleNamespace(stat_var=_SV, group_ids=frozenset({"p"}))],
    )
    with pytest.MonkeyPatch.context() as patch:
        _bind(patch, _PIN_PARTIES, _MEMBERS)
        kept = _pair_kept(cast("Any", plan), coverage, _OPEN_PROVIDER)
    assert kept is not None
    every = _sampled_points()
    shown = {
        (dict(roles)["provider"], date)
        for (sv, roles), points in every.items()
        for date, _value in kept.points(sv, roles, points) or ()
    }
    assert shown == _built(every)
    # A read's row count loses the years the cut leaves out of its group.
    assert {provider: kept.lost(*_pair(provider)) for provider, _years in _SAMPLED_ROWS} == {
        _OFFICIAL: 1,
        _G7: 1,
        _DAC_TOTAL: 1,
        _FRANCE: 0,
    }


def _pair_plan(facets: frozenset[str]):
    return SimpleNamespace(
        roles=_SAMPLED_ROLES,
        years=None,
        series=[SimpleNamespace(stat_var=_SV, group_ids=facets)],
    )


def _kept_points(kept, rows: list[_PinRow]) -> dict[str, set[str]]:
    """The years each provider's points keep through `kept`, over every year of `rows`."""
    every: dict = {}
    for provider, recipient, _facet_id, years in rows:
        every.setdefault(_pair(provider, recipient), set()).update(years)
    return {
        dict(roles)["provider"]: {date for date, _value in found}
        for (sv, roles), years in every.items()
        if (found := kept.points(sv, roles, [(str(y), 1.0) for y in sorted(years)]))
    }


def test_a_sampled_preview_leaves_held_back_years_out_of_its_cut(monkeypatch):
    """A sampled preview reads its population as a count does, under the held-back cut: France's
    flows to Kenya in CRS's partial 2025 are not served, so the DAC total's 2020 and 2021
    flows are its group's only party and stay, as a build keeps them."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    rows = [(_DAC_TOTAL, _KENYA, "crs", [2020, 2021]), (_FRANCE, _KENYA, "crs", [2025])]
    coverage = _pin_coverage(rows)
    with bound_catalogue(documenting({_CRS: dev_provenance_nodes()[_CRS]})):
        kept = _pair_kept(cast("Any", _pair_plan(frozenset({"crs"}))), coverage, _OPEN_PROVIDER)
    assert kept is not None
    assert _kept_points(kept, rows)[_DAC_TOTAL] == {"2020", "2021"}


def test_a_bulk_preview_cuts_a_continuing_facet_past_its_cutover(monkeypatch):
    """The served method runs to 2020 for France and the DAC total. A continuing method holds
    France to 2018 and the DAC total to 2023, of which a build keeps only the years past
    each group's last served year: the DAC total's 2021 to 2023, alone in their group, stay,
    and its served years beside France go."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    served = list(range(2015, 2021))
    rows = [
        (_DAC_TOTAL, _KENYA, "p", served),
        (_FRANCE, _KENYA, "p", served),
        (_DAC_TOTAL, _KENYA, "pc", list(range(2015, 2024))),
        (_FRANCE, _KENYA, "pc", list(range(2015, 2019))),
    ]
    coverage = _pin_coverage(rows)
    candidates = _role_index_from_coverage(
        [_SV],
        coverage.pair_rows(variables=[_SV], bound=_SAMPLED_ROLES.bound),
        facet_metadata=coverage.facet_metadata,
        role_name="provider",
        opposite_role_name="recipient",
        member_is_donor=True,
    )
    plan = BulkPlan(
        members=(_SV,),
        years=None,
        facet_id="p",
        selected={_SV: ("p",)},
        continuing=("pc",),
        candidates=merge_role_candidates(candidates, [_SV]),
        declared=NO_DECLARED_POLICIES,
        roles=_SAMPLED_ROLES,
    )

    kept = _coverage_kept(plan, _OPEN_PROVIDER, coverage)

    assert kept is not None
    assert _kept_points(kept, rows) == {
        _DAC_TOTAL: {"2021", "2022", "2023"},
        _FRANCE: {str(y) for y in served},
    }


def test_a_sampled_cut_counts_each_lost_year_once():
    """A year a group holds in two facets of its elected group and loses counts once, as the
    population's observation count counts it."""
    rows = [
        (_DAC_TOTAL, _KENYA, "p", [2021]),
        (_DAC_TOTAL, _KENYA, "p2", [2021]),
        (_FRANCE, _KENYA, "p", [2021]),
    ]
    with pytest.MonkeyPatch.context() as patch:
        _bind(patch, _PIN_PARTIES, _MEMBERS)
        kept = _pair_kept(
            cast("Any", _pair_plan(frozenset({"p", "p2"}))), _pin_coverage(rows), _OPEN_PROVIDER
        )
    assert kept is not None
    assert (kept.lost(*_pair(_DAC_TOTAL)), kept.lost_rows()) == (1, 1)


def test_a_sampled_cut_reads_and_cuts_its_variables_together(monkeypatch):
    """A sampled preview of many variables costs one coverage read and one cut pass, and
    keeps the years a cut of each variable alone keeps. `pc` continues `p` for the even
    variables and is the facet the odd ones serve."""
    variables = [f"dcid:Purpose{n}" for n in range(12)]
    years = list(range(2015, 2021))
    coverage = build_coverage_index(
        [
            (sv, facet, provider, _KENYA, held)
            for sv in variables
            for facet, provider, held in (
                ("p", _DAC_TOTAL, years),
                ("p", _FRANCE, years),
                ("pc", _DAC_TOTAL, list(range(2015, 2024))),
                ("pc", _FRANCE, list(range(2015, 2019))),
            )
        ],
        role_names=dict.fromkeys(variables, RoleNames(donor="provider", recipient="recipient")),
        facet_metadata=_PIN_FACETS,
    )
    reads = {
        sv: party_totals.CoverageRead(
            facets=frozenset({"pc"} if at % 2 else {"p", "pc"}),
            continuing=frozenset() if at % 2 else frozenset({"pc"}),
            first_year=None,
            last_year=None,
        )
        for at, sv in enumerate(variables)
    }
    counts = {"reads": 0, "cuts": 0}
    series_years, series_kept_masks = type(coverage).series_years, frames.series_kept_masks

    def counted_read(self, **kwargs):
        counts["reads"] += 1
        return series_years(self, **kwargs)

    def counted_cut(*args, **kwargs):
        counts["cuts"] += 1
        return series_kept_masks(*args, **kwargs)

    def cut(found):
        kept = party_totals.sampled_cut(
            coverage,
            found,
            bound=_SAMPLED_ROLES.bound,
            role_names=_SAMPLED_ROLES.role_names,
            left_out=_OPEN_PROVIDER,
            include=frozenset(),
        )
        assert kept is not None
        return kept

    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    alone = {sv: cut({sv: read}) for sv, read in reads.items()}
    with monkeypatch.context() as patch:
        patch.setattr(type(coverage), "series_years", counted_read)
        patch.setattr(frames, "series_kept_masks", counted_cut)
        together = cut(reads)

    assert counts == {"reads": 1, "cuts": 1}
    points = [(str(year), 1.0) for year in range(2015, 2024)]
    kept = {
        (sv, provider): together.points(sv, _pair(provider)[1], points)
        for sv in variables
        for provider in (_DAC_TOTAL, _FRANCE)
    }
    assert kept == {
        (sv, provider): alone[sv].points(sv, _pair(provider)[1], points) for sv, provider in kept
    }
    lone_total = {
        at: [date for date, _value in kept[variables[at], _DAC_TOTAL] or ()] for at in (0, 1)
    }
    # An even variable's `pc` rows past the cutover hold the total alone, so it stays. An odd
    # variable serves `pc` whole, where the total sits beside France.
    assert lone_total == {0: ["2021", "2022", "2023"], 1: []}


def test_one_refused_variable_leaves_the_others_cut(monkeypatch):
    """A monthly variable that coverage cannot cut leaves the counts of another variable under
    the same role names exact."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    rows = [
        (_DAC_TOTAL, _KENYA, "p", [2021, 2022]),
        (_FRANCE, _KENYA, "p", [2022]),
        (_DAC_TOTAL, _KENYA, "m", [2021, 2022]),
    ]
    counted = _counted(rows, [_KENYA], [_SV, _SV_MONTHLY])
    assert counted[_SV, _KENYA, _FRANCE] == (1, True)
    assert (_SV, _KENYA, _DAC_TOTAL) not in counted
    assert counted[_SV_MONTHLY, _KENYA, _DAC_TOTAL] == (2, False)


def test_a_sampled_cut_reads_each_variable_in_its_own_years_and_facets(monkeypatch):
    """Variables cut together keep what each keeps alone when their years, facets and
    continuing facets differ."""
    _bind(monkeypatch, _PIN_PARTIES, _MEMBERS)
    read = party_totals.CoverageRead
    both = frozenset({"p", "p2"})
    reads = {
        "dcid:Early": read(facets=frozenset({"p"}), first_year=2015, last_year=2017),
        "dcid:Late": read(facets=frozenset({"p"}), first_year=2018, last_year=2020),
        "dcid:Served": read(facets=both, first_year=2015, last_year=2017),
        "dcid:Continued": read(
            facets=both, continuing=frozenset({"p2"}), first_year=2015, last_year=2017
        ),
    }
    coverage = build_coverage_index(
        [
            (sv, facet, provider, _KENYA, list(years))
            for sv in reads
            for facet, provider, years in (
                ("p", _DAC_TOTAL, range(2015, 2021)),
                ("p", _FRANCE, range(2015, 2017)),
                ("p2", _FRANCE, range(2015, 2021)),
            )
        ],
        role_names=dict.fromkeys(reads, RoleNames(donor="provider", recipient="recipient")),
        facet_metadata=_PIN_FACETS,
    )

    def cut(found):
        kept = party_totals.sampled_cut(
            coverage,
            found,
            bound=_SAMPLED_ROLES.bound,
            role_names=_SAMPLED_ROLES.role_names,
            left_out=_OPEN_PROVIDER,
            include=frozenset(),
        )
        assert kept is not None
        return kept

    alone = {sv: cut({sv: one}) for sv, one in reads.items()}
    together = cut(reads)
    points = [(str(year), 1.0) for year in range(2015, 2021)]
    for sv in reads:
        for provider in (_DAC_TOTAL, _FRANCE):
            roles = _pair(provider)[1]
            assert together.points(sv, roles, points) == alone[sv].points(sv, roles, points)
            assert together.lost(sv, roles) == alone[sv].lost(sv, roles)
    assert together.lost_rows() == sum(kept.lost_rows() for kept in alone.values())
    assert int(together.held.sum()) == sum(int(kept.held.sum()) for kept in alone.values())
