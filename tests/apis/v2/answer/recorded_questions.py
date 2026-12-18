"""Raw-text questions the v2 answer tests ask, each with a scripted reading the bank of
recorded model answers does not hold."""

from typing import Any

from tests.apis.search.support._reading import date, query_of, target
from tests.fixtures import FakeLLM

RECORDED_QUESTIONS = {
    "agricultural-land-kenya": "agricultural land area in Kenya",
    "oos-temperature-guatemala-city": "What's the temperature in Guatemala City right now?",
}

READINGS = {
    RECORDED_QUESTIONS["agricultural-land-kenya"]: target(
        measures=["agricultural land area"], entities=["Kenya"]
    ),
    RECORDED_QUESTIONS["oos-temperature-guatemala-city"]: target(
        "out_of_scope", entities=["Guatemala City"]
    ),
    # Parts of the six-part contract example (`scripts/contract_examples.py`).
    "GDP of Kenya in 2020": target(
        measures=["GDP"], entities=["Kenya"], dates=[date("point", "2020", "2020")]
    ),
    "life expectancy in Kenya": target(measures=["life expectancy"], entities=["Kenya"]),
    "fertility rate in Kenya": target(measures=["fertility rate"], entities=["Kenya"]),
}


class QuestionLLM(FakeLLM):
    """The recorded bank, with the reading `READINGS` scripts for each of its questions."""

    async def generate_structured(self, *, prompt: str, system: str, schema: Any) -> Any:
        if schema.__name__ == "Target" and (query := query_of(prompt)) in READINGS:
            return schema.model_validate(READINGS[query]), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def recorded_request(name: str) -> dict[str, Any]:
    """The resolve request of a recorded question, with the options every eval case sends."""
    return {
        "input": {"kind": "raw_text", "query": RECORDED_QUESTIONS[name]},
        "response_options": {"include_skills": True},
    }
