from typing import Any

from tests.apis.search.support._reading import query_of, target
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
    "fertility rate in Kenya": target(measures=["fertility rate"], entities=["Kenya"]),
}


class QuestionLLM(FakeLLM):
    async def generate_structured(self, *, prompt: str, system: str, schema: Any) -> Any:
        if schema.__name__ == "Target" and (query := query_of(prompt)) in READINGS:
            return schema.model_validate(READINGS[query]), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def recorded_request(name: str) -> dict[str, Any]:
    return {
        "input": {"kind": "raw_text", "query": RECORDED_QUESTIONS[name]},
        "response_options": {"include_skills": True},
    }
