"""Test definite-part sentence rendering."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.coverage import Headline, HeadlineYear
from dfo_apis.search.render.plan import render_sentence_plan
from dfo_apis.search.render.tokens import sentence_from_plan
from dfo_apis.search.resolve.parts.assemble import build_definite_part
from tests.apis.search.support._assemble_fixtures import make_spec

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_build_definite_part_renders_sentence_when_requested():
    spec_health = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
    )

    part = build_definite_part(
        spec_health,
        variable_text="test variable",
        warnings=[],
    )

    assert part.spec.resolved.rendered_sentence is not None
    assert part.spec.resolved.rendered_sentence == sentence_from_plan(
        part.spec.resolved.sentence_plan
    )


def test_a_definite_spec_sentence_is_its_heading_and_byline_alone():
    """The departures belong to the part, so the spec's own plan is the rendered plan with
    no note after it. The coverage headline stays on `resolved.headline`."""
    spec_health = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
    )
    headline = Headline(
        year=2024,
        year_named=False,
        observations=3,
        series=3,
        role_counts={},
        recent_years=[HeadlineYear(year=2024, observations=3, series=3, role_counts={})],
    )
    spec_health = spec_health.model_copy(
        update={"resolved": spec_health.resolved.model_copy(update={"headline": headline})}
    )

    part = build_definite_part(
        spec_health,
        variable_text="test variable",
        warnings=[],
    )

    assert part.spec.resolved.sentence_plan == render_sentence_plan(spec_health)
    assert "observation" not in (part.spec.resolved.rendered_sentence or "")
