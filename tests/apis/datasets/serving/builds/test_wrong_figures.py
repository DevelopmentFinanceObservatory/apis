"""The figures of a version that are known to differ from their publisher's (`wrong_figures`)."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.serving.builds.wrong_figures import wrong_years
from tests.apis.datasets._frame_chunks import frame_of_rows

_LISTED = "worldBank/NV_IND_MANF_KD"


@pytest.mark.parametrize(
    ("variable", "found", "passes"),
    [(_LISTED, {"country/VUT": {2016}}, 1), ("worldBank/SP_POP_TOTL", {}, 0)],
)
def test_the_rows_are_read_for_wrong_figures_only_where_their_series_is_listed(
    variable, found, passes
):
    frame = frame_of_rows(
        ("stat_var", "observationAbout", "time_period", "value"),
        [(f"dcid:{variable}", "country/VUT", year, 1.0) for year in ("2014", "2016")],
    )
    read = []

    def chunks():
        read.append(frame)
        yield frame

    assert wrong_years(chunks, "refuse", variables=[f"dcid:{variable}"]) == found
    assert len(read) == passes
