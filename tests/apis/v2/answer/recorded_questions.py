"""Raw-text questions the v2 answer tests ask, each with a recorded model reading."""

from typing import Any

RECORDED_QUESTIONS = {
    "agricultural-land-kenya": "agricultural land area in Kenya",
    "oos-temperature-guatemala-city": "What's the temperature in Guatemala City right now?",
    "dq-ids-007": "Zambia debt owed to bondholders",
}


def recorded_request(name: str) -> dict[str, Any]:
    """The resolve request of a recorded question, with the options every eval case sends."""
    return {
        "input": {"kind": "raw_text", "query": RECORDED_QUESTIONS[name]},
        "response_options": {"include_skills": True},
    }
