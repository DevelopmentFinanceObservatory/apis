"""A question for the latest year of DAC2a's total ODA on `/v2`: the bilateral composite reads one
line, so its definition keeps the `latest` window and each build elects the year. The inclusive one
reads two, which can end in different years, so its definition holds the year both have."""

from __future__ import annotations

import pytest

from dfo_apis.search.render.heading import LATEST_YEAR_LABEL
from dfo_apis.search.render.plan import render_sentence_plan
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


@pytest.mark.parametrize(
    ("scenario", "unit_text", "follows"),
    [
        pytest.param("H1-latest", None, True, id="one-line"),
        pytest.param("H1-latest", "euros", True, id="one-line-in-euros"),
        pytest.param("H2-latest", None, False, id="two-lines"),
    ],
)
def test_a_latest_question_is_stored_as_latest_where_its_composite_reads_one_line(
    scenario: str, unit_text: str | None, follows: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer and its resubmit agree on every figure of the elected year. The euro has no rate
    for 2019, which a `latest` answer does not serve."""
    if unit_text is None:
        dac2a.patched_coverage(monkeypatch, dac2a.HELD)
        fresh = dac2a.definite_part(
            offline_resolve(
                dac2a.SCENARIOS[scenario](),
                identity_version=2,
                graph=dac2a.graph_with_parties(),
                llm=ScriptedLLM(dac2a.VARIABLE),
                sdmx=dac2a.fake_sdmx(),
            )
        )
        again = dac2a.resolve_resubmit(fresh.spec.definition.identity, identity_version=2)
    else:
        rated = set(dac2a.YEARS)
        fresh, again = dac2a._converted(
            monkeypatch,
            scenario,
            identity_version=2,
            unit_text=unit_text,
            rate_years={"USD": rated, "EUR": rated - {2019}},
            deflator_years=rated,
        )

    window = fresh.spec.definition.identity.requested_window
    year = dac2a.YEARS[-1]
    if follows:
        assert window.kind == "latest"
        assert dac2a.shared_fields(again) == dac2a.shared_fields(fresh)
    else:
        assert (window.kind, window.start_year, window.end_year) == ("range", year, year)
    for part in (fresh, again):
        assert part.spec.resolved.headline.year == year
        assert part.spec.resolved.data_years == (year, year)
        assert part.spec.resolved.download is not None
        labelled = any(token.text == LATEST_YEAR_LABEL for token in render_sentence_plan(part.spec))
        assert labelled == (follows or part is fresh)
