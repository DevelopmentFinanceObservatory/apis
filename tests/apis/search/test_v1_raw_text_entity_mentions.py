"""Legacy HTTP assertions retained for rollback."""

import pytest

import tests.apis.search.test_raw_text_entity_mentions as shared
from tests.apis.search.test_choice_options import FERTILITY
from tests.apis.search.test_raw_text_entity_mentions import (
    _MeasuresFromKenia,
)
from tests.apis.search.test_v1_choice_options import fertility_client

pytestmark = shared.pytestmark


@pytest.mark.xfail(
    strict=True,
    reason="a reader's entity carries no span, so the warning quotes the read name, Kenya, "
    "where the query wrote Kenia; the name-correction notice will disclose the change",
)
@pytest.mark.parametrize(
    "variables", [[FERTILITY], [FERTILITY, "population"]], ids=["one measure", "two measures"]
)
def test_a_dropped_direction_quotes_the_query_s_words(variables: list[str]) -> None:
    """A subject-only shape drops the direction the query states for a place. Every
    measure's warning and departure quote the query's words for it, which differ from the
    extracted name."""
    client = fertility_client(_MeasuresFromKenia(variables))

    response = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": f"{' and '.join(variables)} from Kenia"}},
    )

    assert response.status_code == 200, response.text
    parts = response.json()["parts"]
    assert len(parts) == len(variables)
    for part in parts:
        assert [w["message"] for w in part["warnings"] if w["code"] == "direction_discarded"] == [
            "Kenia was named as the provider; this shape reports the place as its own subject, "
            "so the direction was dropped."
        ]
        assert [d["asked"] for d in part["departures"]] == ["Kenia"]
