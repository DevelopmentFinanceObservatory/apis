"""Server and journey timings both wait for the first usable observation."""

import pytest

from search.engine.app import _has_preview_data
from search.engine.events import ObservationsEvent
from search.models.observations import ObservationPoint, ObservationSeries, SpecObservations


@pytest.mark.parametrize(("values", "usable"), [([], False), ([None], False), ([None, 0], True)])
def test_preview_needs_a_non_null_value(values, usable):
    points = [ObservationPoint(date="2025", value=v) for v in values]
    series = ObservationSeries.model_construct(points=points)
    preview = SpecObservations.model_construct(series=[series], omitted=None)
    assert _has_preview_data(ObservationsEvent.model_construct(observations=preview)) is usable
