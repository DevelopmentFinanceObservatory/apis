"""A mint of a definition whose window names no end year reads to the current year and is
judged against what the definition asked: data that ends before the current year falls
short of nothing, so the manifest's window has origin `query` and carries no
`coverage_below_scope`. A stated bound the data falls short of is still a clamp.
"""

from __future__ import annotations

import pytest

from dfo_apis.datasets.identities.shape import StatVarShape
from dfo_apis.datasets.serving.heads.kinds.spec_id import WindowOverCap, check_window_span
from dfo_data_tools.indexes.series_coverage.schema import (
    YearHorizon,
)
from dfo_data_tools.materialise.vocabulary import window as window_module

_HORIZON = YearHorizon(epoch_year=1960, mask_words=1)


def _shape(*roles: str) -> StatVarShape:
    return StatVarShape(
        stat_var="dcid:Exemplar",
        declared_roles=roles,
        slots=(),
        measured_property=None,
        population_type=None,
        stat_type=None,
        measurement_denominator=None,
    )


@pytest.mark.parametrize(
    ("window", "roles", "refused"),
    [
        ({"kind": "range", "start_year": 1900, "end_year": 2100}, ("recipient",), True),
        ({"kind": "range", "end_year": 2100}, ("donor", "recipient"), True),
        ({"kind": "range", "start_year": 1900, "end_year": 2100}, ("observationAbout",), False),
        ({"kind": "range", "start_year": 1950, "end_year": 1964}, ("recipient",), False),
        ({"kind": "range", "start_year": 2030, "end_year": 2100}, ("recipient",), False),
        ({"kind": "all"}, ("recipient",), False),
    ],
    ids=[
        "role_window_over_the_cap",
        "open_start_floors_at_1960",
        "subject_only_reads_every_year",
        "floored_window_within_the_cap",
        "window_past_the_horizon_holds_no_year",
        "all_years",
    ],
)
def test_check_window_span_counts_the_years_a_role_read_lists(
    search_settings, window: dict[str, object], roles: tuple[str, ...], refused: bool
) -> None:
    """Only a role-bearing range is counted, over the floored and horizon-capped years.
    A range left with no year is no window-length refusal: Search reads it as no data."""
    search_settings(scope_max_window_years=10)

    def check() -> None:
        check_window_span(
            window, shapes=(_shape(*roles),), horizon=_HORIZON, pointer="/input/scope/window"
        )

    if refused:
        with pytest.raises(WindowOverCap):
            check()
    else:
        check()


@pytest.mark.parametrize(
    ("window", "message"),
    [
        (
            {"kind": "range", "start_year": 1960, "end_year": 2010},
            "A window reads at most 10 years of data; 1960 to 2010 is 51 years.",
        ),
        (
            {"kind": "range", "start_year": 0, "end_year": 3000},
            "A window reads at most 10 years of data; 0 to 3000 reads 1960 to 2023, which is "
            "64 years.",
        ),
        (
            {"kind": "range", "end_year": 2000},
            "A window reads at most 10 years of data; up to 2000 reads 1960 to 2000, which is "
            "41 years.",
        ),
        (
            {"kind": "range", "start_year": 1990},
            "A window reads at most 10 years of data; from 1990 reads 1990 to 2015, which is "
            "26 years.",
        ),
    ],
    ids=["within_floor_and_horizon", "past_both", "open_start", "open_end_at_the_clock"],
)
def test_a_window_refusal_names_the_years_it_reads_beside_the_years_asked_when_they_differ(
    monkeypatch: pytest.MonkeyPatch, search_settings, window: dict[str, object], message: str
) -> None:
    """The refusal states the cap and the years the read lists, floored at 1960 and capped at
    the 2023 horizon, and names the years asked beside them only where a bound moved. Under a
    2015 clock an open end reads to 2015."""
    monkeypatch.setattr(window_module, "current_year", lambda: 2015)
    search_settings(scope_max_window_years=10)
    with pytest.raises(WindowOverCap) as refused:
        check_window_span(
            window, shapes=(_shape("recipient"),), horizon=_HORIZON, pointer="/input/scope/window"
        )
    assert str(refused.value) == message
