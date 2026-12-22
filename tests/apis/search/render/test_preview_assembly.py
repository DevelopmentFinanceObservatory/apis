"""Tests the preview-mode rule and the assembly from series in hand to `SpecObservations`."""

from __future__ import annotations

from functools import partial

import pytest

from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.render.observations import (
    PreviewMode,
    SeriesRead,
    assemble_per_series,
    assemble_role_bulk,
    assemble_scope_bulk,
    observations_too_large,
    preview_mode,
)
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, PartyRow, StatVarRow
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.region.observations import fetch
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row

_POP = "Count_Person"
_AID = "DFO/ODA"
_KEN = (("observationAbout", "country/KEN"),)
_GHA = (("observationAbout", "country/GHA"),)
_NOR = (("observationAbout", "country/NOR"),)
_PROV = "dc/base/WorldBank"
_LABELS = {
    _POP: "Population",
    "country/KEN": "Kenya",
    "country/GHA": "Ghana",
    "country/NOR": "Norway",
    "country/USA": "United States",
    "CurrencyEUR": "Euro",
    "USDollar": "US dollar",
    "gender-value/Female": "Female",
}
_BOTH_SIDES: tuple[tuple[str, RoleAxis], ...] = (("p1", "origin"), ("p1", "destination"))
"""A publication on both flow axes, so a fixture party reads its kind on either."""
_INDEX = CodeIndex(
    stamp=IndexStamp(
        graph_endpoint="test",
        code_counts={},
        statvar_shape_counts={},
        content_hash="test",
    ),
    declarations=(),
    codes=(),
    statvars=(),
    parties=(
        PartyRow(dcid="DACGroup/Africa", kind="total", published=_BOTH_SIDES),
        PartyRow(dcid="country/USA", kind="party", published=_BOTH_SIDES),
        PartyRow(dcid="country/GHA", kind="party", published=_BOTH_SIDES),
        PartyRow(dcid="country/KEN", kind="party", published=_BOTH_SIDES),
        PartyRow(dcid="country/NOR", kind="party", published=_BOTH_SIDES),
    ),
)


@pytest.fixture(autouse=True)
def _listed_provenance(bind_catalogue) -> None:
    """The catalogue lists `_PROV`, as production lists every provenance it admits."""
    bind_catalogue(
        FakeCatalogue(provenances={_PROV: provenance_row(_PROV, BASE, name="World Bank")})
    )


class _Labels:
    """A label source answering from `_LABELS` and recording each batch."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        self.batches.append(list(dcids))
        return {dcid: _LABELS[dcid] for dcid in dcids if dcid in _LABELS}

    def node_arc_targets_many(self, dcids, *, properties, deadline=None):
        raise AssertionError(f"the catalogue lists every provenance served, not {dcids}")


def _names_read(_exc: Exception) -> None:
    raise AssertionError("the catalogue lists every provenance this world serves")


def _read(*values: float | None, total: int | None = None, **kwargs) -> SeriesRead:
    points = [(str(2000 + i), value) for i, value in enumerate(values)]
    return SeriesRead(points=points, total_rows=len(points) if total is None else total, **kwargs)


def _conversion() -> SeriesConversion:
    return SeriesConversion(
        recipe_id="usd-to-eur",
        table_provenance_id=_PROV,
        exchange_rate_table_version="v1",
        deflator_table_version=None,
        fallback_count=1,
        fallback_examples=(("country/KEN", "Earth"),),
        projected_count=0,
        projected_examples=(),
    )


# ---------------------------------------------------------------------------
# preview_mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role_bearing", "places_defaulted", "bound_pairs", "series", "expected", "counted"),
    [
        # A defaulted standard scope reads in bulk at any size.
        (False, True, 1, 999, PreviewMode.SCOPE_BULK, False),
        (False, False, 999, 2, PreviewMode.PER_SERIES, True),
        (False, False, 1, 3, PreviewMode.TOO_LARGE, True),
        # Defaulted places say nothing about a role-bearing answer.
        (True, True, 1, 1, PreviewMode.PER_SERIES, True),
        (True, False, 2, 2, PreviewMode.PER_SERIES, True),
        # Bound pairs over the cap decide without a count.
        (True, False, 3, 1, PreviewMode.ROLE_BULK, False),
        (True, False, 2, 3, PreviewMode.ROLE_BULK, True),
    ],
)
def test_preview_mode_precedence(
    search_settings,
    role_bearing: bool,
    places_defaulted: bool,
    bound_pairs: int,
    series: int,
    expected: PreviewMode,
    counted: bool,
) -> None:
    search_settings(obs_preview_max_pairs=2)
    counts: list[int] = []

    def series_count() -> int:
        counts.append(series)
        return series

    mode = preview_mode(
        role_bearing=role_bearing,
        places_defaulted=places_defaulted,
        bound_pairs=bound_pairs,
        series_count=series_count,
    )
    assert (mode, bool(counts)) == (expected, counted)


def test_too_large_names_the_count_and_the_cap(search_settings) -> None:
    search_settings(obs_preview_max_pairs=4)
    omitted = observations_too_large(9).omitted
    assert omitted is not None
    assert (omitted.reason, omitted.pairs, omitted.cap) == ("observations_preview_too_large", 9, 4)


# ---------------------------------------------------------------------------
# assemble_per_series
# ---------------------------------------------------------------------------


def test_per_series_ranks_by_latest_value_and_labels_from_one_batch() -> None:
    labels = _Labels()
    observations = assemble_per_series(
        {
            (_POP, _KEN): _read(5.0, 1.0, facets={"provenance": _PROV, "unit": "USDollar"}),
            (_POP, _GHA): _read(1.0, 9.0, facets={"unit": "USDollar"}),
            (_POP, _NOR): _read(3.0, None, facets={"unit": "USDollar"}),
        },
        label_source=labels,
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )
    assert [s.entities[0].label for s in observations.series] == ["Ghana", "Kenya", "Norway"]
    kenya = observations.series[1]
    assert kenya.stat_var.label == "Population"
    assert {axis: ref.label for axis, ref in kenya.facet.items()} == {
        "provenance": "World Bank",
        "unit": "US dollar",
    }
    assert [ref.label for ref in kenya.source_refs] == ["World Bank"]
    assert (observations.total_obs, observations.truncated) == (6, False)
    assert len(labels.batches) == 1
    assert [s.entities[0].party_kind for s in observations.series] == [None, None, None]


def test_per_series_ranks_within_unit_groups_ordered_by_their_best_series() -> None:
    observations = assemble_per_series(
        {
            (_POP, _KEN): _read(5.0, 1.0, facets={"unit": "USDollar"}),
            (_POP, _GHA): _read(1.0, 9.0, facets={"unit": "Percent"}),
            (_POP, _NOR): _read(3.0, 20.0, facets={"unit": "USDollar"}),
            (_POP, (("observationAbout", "country/USA"),)): _read(2.0, facets={"unit": "Percent"}),
        },
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )
    # Norway's 20 leads its US dollar group, so the group outranks Ghana's percent group,
    # and the United States' older year sorts last within percent.
    assert [(s.entities[0].label, s.facet["unit"].ref) for s in observations.series] == [
        ("Norway", "USDollar"),
        ("Kenya", "USDollar"),
        ("Ghana", "Percent"),
        ("United States", "Percent"),
    ]


_ASSEMBLERS = [
    assemble_per_series,
    partial(assemble_role_bulk, order="ranked", stated_units={}),
    partial(assemble_scope_bulk, stated_units={}),
]
# The bulk assemblers, which take the unit each member's rows with none are in.
_BULK_ASSEMBLERS = [partial(assemble_role_bulk, order="ranked"), assemble_scope_bulk]


@pytest.mark.parametrize("assemble", _ASSEMBLERS)
def test_a_series_carries_its_member_constraints_as_axes_from_the_one_batch(assemble) -> None:
    labels = _Labels()
    observations = assemble(
        {(_POP, _KEN): _read(1.0)},
        label_source=labels,
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={_POP: {"gender": "gender-value/Female", "age": "Years15Onwards"}},
        target_currency_ref=None,
    )
    (series,) = observations.series
    assert [(a.property, a.ref, a.label) for a in series.axes] == [
        ("age", "Years15Onwards", "years 15 onwards"),
        ("gender", "gender-value/Female", "Female"),
    ]
    assert series.stat_var.label == "years 15 onwards and Female"
    assert len(labels.batches) == 1


def test_a_series_whose_stat_var_declares_no_constraints_has_no_axes() -> None:
    observations = assemble_per_series(
        {(_POP, _KEN): _read(1.0)},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )
    assert observations.series[0].axes == []
    assert observations.series[0].stat_var.label == "Population"


@pytest.mark.parametrize("assemble", _ASSEMBLERS)
@pytest.mark.parametrize(
    ("target", "unit"), [("CurrencyEUR", ("CurrencyEUR", "Euro")), (None, None)]
)
def test_a_converted_series_shows_the_target_unit_and_its_conversion(
    assemble, target: str | None, unit: tuple[str, str] | None
) -> None:
    observations = assemble(
        {(_POP, _KEN): _read(1.0, facets={"unit": "USDollar"}, conversion=_conversion())},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=target,
    )
    (series,) = observations.series
    shown = series.facet.get("unit")
    assert ((shown.ref, shown.label) if shown is not None else None) == unit
    assert series.conversion is not None
    assert series.conversion.table_provenance.label == "World Bank"
    assert [(e.entity, e.fallback_entity) for e in series.conversion.fallback_examples] == [
        ("country/KEN", "Earth")
    ]


def test_per_series_over_the_inline_cap_keeps_each_series_latest_points(search_settings) -> None:
    search_settings(obs_inline_max=3, obs_preview_points=2)
    observations = assemble_per_series(
        {(_POP, _KEN): _read(1.0, 2.0, 3.0), (_POP, _GHA): _read(4.0)},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )
    assert [[p.value for p in s.points] for s in observations.series] == [[2.0, 3.0], [4.0]]
    assert [s.total_obs for s in observations.series] == [3, 1]
    assert (observations.total_obs, observations.truncated) == (4, True)


def test_a_row_limited_read_marks_the_preview_truncated() -> None:
    observations = assemble_per_series(
        {(_POP, _KEN): _read(1.0, total=5)},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )
    assert (len(observations.series[0].points), observations.total_obs) == (1, 5)
    assert observations.truncated


def test_a_label_source_error_propagates() -> None:
    class _Failing(_Labels):
        def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
            raise RuntimeError("graph down")

    with pytest.raises(RuntimeError, match="graph down"):
        assemble_per_series(
            {(_POP, _KEN): _read(1.0)},
            label_source=_Failing(),
            on_names_unread=_names_read,
            index=_INDEX,
            member_constraints={},
            target_currency_ref=None,
        )


@pytest.mark.parametrize("assemble", _ASSEMBLERS)
def test_a_lost_label_read_keeps_the_figures_and_calls_on_names_unread(assemble) -> None:
    class _Failing(_Labels):
        def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
            raise error

    error = GraphDeadlineExceededError("cut")
    unread: list[Exception] = []

    observations = assemble(
        {(_POP, _KEN): _read(1.0)},
        label_source=_Failing(),
        on_names_unread=unread.append,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )

    (series,) = observations.series
    assert unread == [error]
    assert ([e.label for e in series.entities], [p.value for p in series.points]) == ([None], [1.0])


def test_a_caller_that_refuses_a_lost_label_read_reads_no_provenance_name():
    """The Datasets observations door refuses, so it waits for one lost read alone."""

    class _Failing(_Labels):
        def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
            raise GraphReadError("graph down")

        def node_arc_targets_many(self, dcids, *, properties, deadline=None):
            raise AssertionError("the label read was lost already")

    class _Refused(Exception):
        pass

    def refuse(exc: Exception) -> None:
        raise _Refused from exc

    with pytest.raises(_Refused):
        assemble_per_series(
            {(_POP, _KEN): _read(1.0, facets={"provenance": "dc/base/Unlisted"})},
            label_source=_Failing(),
            on_names_unread=refuse,
            index=_INDEX,
            member_constraints={},
            target_currency_ref=None,
        )


def test_a_failed_provenance_name_read_calls_on_names_unread_and_leaves_the_source_unnamed():
    class _Failing(_Labels):
        def node_arc_targets_many(self, dcids, *, properties, deadline=None):
            raise error

    error = GraphReadError("graph down")
    unread: list[Exception] = []
    unlisted = "dc/base/Unlisted"

    observations = assemble_per_series(
        {(_POP, _KEN): _read(1.0, facets={"provenance": unlisted})},
        label_source=_Failing(),
        on_names_unread=unread.append,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )

    assert unread == [error]
    assert observations.series[0].facet["provenance"].label is None


# ---------------------------------------------------------------------------
# assemble_role_bulk
# ---------------------------------------------------------------------------


def _flow(recipient: str) -> tuple[tuple[str, str], ...]:
    return (("provider", "country/USA"), ("recipient", recipient))


def test_role_bulk_ranked_shows_the_most_recent_and_largest_and_counts_every_row(
    search_settings,
) -> None:
    search_settings(role_bulk_series_max=2)
    labels = _Labels()
    observations = assemble_role_bulk(
        {
            (_AID, _flow("country/NOR")): _read(1.0, 2.0),
            (_AID, _flow("country/GHA")): _read(1.0, 5.0),
            (_AID, _flow("country/KEN")): _read(99.0),
        },
        label_source=labels,
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        stated_units={},
        order="ranked",
        unread_obs=10,
    )
    # Kenya's 99 is a year older than Ghana's and Norway's points, so it is left out.
    assert [[e.label for e in s.entities] for s in observations.series] == [
        ["United States", "Ghana"],
        ["United States", "Norway"],
    ]
    assert [e.role for e in observations.series[0].entities] == ["origin", "destination"]
    assert "country/KEN" not in labels.batches[0]
    assert (observations.total_obs, observations.truncated) == (15, False)


@pytest.mark.parametrize("assemble", _ASSEMBLERS)
def test_each_flow_entity_carries_the_party_kind_the_index_lists(assemble) -> None:
    """A party the index does not list carries no kind. The label source holds no arc read,
    so the kinds cost no request."""
    labels = _Labels()
    observations = assemble(
        {
            (_AID, _flow("country/GHA")): _read(1.0),
            (_AID, _flow("DACGroup/Africa")): _read(2.0),
            (_AID, _flow("Org/Unkinded")): _read(3.0),
        },
        label_source=labels,
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        target_currency_ref=None,
    )
    assert sorted(
        (s.entities[1].ref, s.entities[0].party_kind, s.entities[1].party_kind)
        for s in observations.series
    ) == [
        ("DACGroup/Africa", "party", "total"),
        ("Org/Unkinded", "party", None),
        ("country/GHA", "party", "party"),
    ]


def test_role_bulk_fixed_takes_stat_vars_newest_year_first_round_robin(search_settings) -> None:
    search_settings(role_bulk_series_max=3)
    old, new = "DFO/ODA_Old", "DFO/ODA_New"
    reads = {
        (old, _flow("country/GHA")): _read(500.0),
        (old, _flow("country/KEN")): _read(400.0),
        (new, _flow("country/GHA")): _read(1.0, 1.0),
        (new, _flow("country/KEN")): _read(1.0, 3.0),
        (new, _flow("country/NOR")): _read(1.0, 2.0),
    }
    observations = assemble_role_bulk(
        reads,
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        stated_units={},
        order="fixed",
    )
    # The newer StatVar gives its first series by identity, then the older its first, then
    # the newer its second. The three show in rank order, newest year first.
    assert [(s.stat_var.ref, s.entities[1].ref) for s in observations.series] == [
        (new, "country/KEN"),
        (new, "country/GHA"),
        (old, "country/GHA"),
    ]


def test_role_bulk_over_the_inline_cap_keeps_each_series_latest_points(search_settings) -> None:
    search_settings(obs_inline_max=2, obs_preview_points=1)
    observations = assemble_role_bulk(
        {(_AID, _flow("country/KEN")): _read(1.0, 2.0, 3.0)},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        stated_units={},
        order="ranked",
    )
    assert [p.value for p in observations.series[0].points] == [3.0]
    assert observations.truncated


# ---------------------------------------------------------------------------
# assemble_scope_bulk
# ---------------------------------------------------------------------------


def test_scope_bulk_shows_each_place_latest_point_ranked_by_value() -> None:
    observations = assemble_scope_bulk(
        {
            (_POP, _KEN): _read(50.0, 2.0, total=7),
            (_POP, _GHA): _read(1.0, 8.0, total=3),
        },
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        stated_units={},
    )
    assert [(s.entities[0].label, [p.value for p in s.points]) for s in observations.series] == [
        ("Ghana", [8.0]),
        ("Kenya", [2.0]),
    ]
    assert (observations.total_obs, observations.truncated) == (10, True)


def test_scope_bulk_is_not_truncated_when_every_place_holds_one_row() -> None:
    observations = assemble_scope_bulk(
        {(_POP, _KEN): _read(2.0), (_POP, _GHA): _read(8.0)},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_INDEX,
        member_constraints={},
        stated_units={},
    )
    assert (observations.total_obs, observations.truncated) == (2, False)


_GROWTH = "GrowthRate_Amount_EconomicActivity_GrossDomesticProduction"


def _growth_index(stat_type: str | None) -> CodeIndex:
    """An index whose one `StatVar` row is the growth rate's, stating `stat_type`."""
    row = StatVarRow(
        dcid=_GROWTH,
        population_type="EconomicActivity",
        measured_property="amount",
        stat_type=stat_type,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=("observationAbout",),
        constraint_properties={},
    )
    return CodeIndex(stamp=_INDEX.stamp, declarations=(), codes=(), statvars=(row,), parties=())


@pytest.mark.parametrize("assemble", _BULK_ASSEMBLERS)
@pytest.mark.parametrize(
    ("facets", "stated_units", "unit"),
    [
        pytest.param({}, {_GROWTH: "Percent"}, "Percent", id="stated"),
        pytest.param({}, {}, None, id="none-stated"),
        pytest.param(
            {"unit": "IndexPointBasePeriod1982_1984Equals100"},
            {_GROWTH: "Percent"},
            "IndexPointBasePeriod1982_1984Equals100",
            id="source-states-a-unit",
        ),
    ],
)
def test_a_series_whose_source_states_no_unit_shows_the_stated_unit(
    assemble, facets: dict[str, str], stated_units: dict[str, str], unit: str | None
) -> None:
    """A bulk series whose source states no unit shows the unit the caller's `stated_units`
    names for its `StatVar`, and only that: the assembly reads no `statType` of its own, so a
    stored version's read, which passes none, shows its stored cell. A unit its source
    states is kept."""
    observations = assemble(
        {(_GROWTH, _KEN): _read(5.6, facets=facets)},
        label_source=_Labels(),
        on_names_unread=_names_read,
        index=_growth_index("growthRate"),
        member_constraints={},
        stated_units=stated_units,
        target_currency_ref=None,
    )

    (series,) = observations.series
    shown = series.facet.get("unit")
    assert (None if shown is None else shown.ref) == unit


@pytest.mark.parametrize(
    ("graph_stat_type", "stated"),
    [
        pytest.param("growthRate", {_GROWTH: "Percent"}, id="growth-rate"),
        pytest.param("measuredValue", {}, id="measured-value"),
        pytest.param(None, {}, id="no-stat-type"),
    ],
)
def test_a_live_preview_states_the_unit_a_mint_of_its_member_states(
    graph_stat_type: str | None, stated: dict[str, str]
) -> None:
    """A live preview resolves the unit each member's rows with none are in as the mint
    does: from the `statType` its facts read from the graph."""
    facts = (
        {}
        if graph_stat_type is None
        else {_GROWTH: ArcsMemberFacts(arcs={"statType": {"nodes": [{"dcid": graph_stat_type}]}})}
    )

    assert fetch._stated_units([f"dcid:{_GROWTH}"], facts) == stated
