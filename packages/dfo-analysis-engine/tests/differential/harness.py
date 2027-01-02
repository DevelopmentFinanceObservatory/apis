"""Runs a generated case through a verb engine and serialises the whole outcome.

Record the fixture again, from `packages/dfo-analysis-engine/tests`, with `uv run python -m
differential.harness`, only when an engine change is meant to move an outcome.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dfo_frame_grammar import Frame, FrameError, canonical_frame_bytes, frame_sha256
from dfo_frame_grammar.grammar import UnitRequest
from differential.cases import Case, frame_from_spec, generate_cases
from pydantic import TypeAdapter

from dfo_analysis_engine.kernel.common import FACT_WHEN_KNOWN, FACT_WHEN_SET, NOT_A_FACT
from dfo_analysis_engine.paired_verbs.share_of import run_share_of
from dfo_analysis_engine.run.engine_refusals import refusal_for_engine_error
from dfo_analysis_engine.spec.op_spec import Predicate
from dfo_analysis_engine.verbs.aggregate import run_aggregate
from dfo_analysis_engine.verbs.compare import run_compare
from dfo_analysis_engine.verbs.filter import run_filter
from dfo_analysis_engine.verbs.growth import run_growth
from dfo_analysis_engine.verbs.join import MatchedKeys, run_join
from dfo_analysis_engine.verbs.rank import Ranking, run_rank

FIXTURE_PATH = Path(__file__).with_name("engine_cases.jsonl")

type Engine = Callable[..., object]

IMPLEMENTATIONS: dict[str, tuple[Engine, ...]] = {
    "aggregate": (run_aggregate,),
    "compare": (run_compare,),
    "growth": (run_growth,),
    "rank": (run_rank,),
    "share_of": (run_share_of,),
    "join": (run_join,),
    "filter": (run_filter,),
}

# A two-input case with one frame spec passes that frame as both sides.
_ARITY = {
    "aggregate": 1,
    "compare": 2,
    "growth": 1,
    "rank": 1,
    "share_of": 2,
    "join": 2,
    "filter": 1,
}

_PREDICATES = TypeAdapter(list[Predicate])


def implementation_label(engine: Engine) -> str:
    return f"{engine.__module__}.{engine.__qualname__}"


def input_frames(case: Case) -> list[Frame]:
    frames = [frame_from_spec(spec) for spec in case["frames"]]
    if _ARITY[case["verb"]] == 2:
        return [frames[0], frames[-1]]
    return frames


def _engine_kwargs(case: Case) -> dict[str, Any]:
    params = dict(case["params"])
    if case["verb"] == "filter":
        params["predicates"] = _PREDICATES.validate_python(params["predicates"])
    return params


def to_json(value: object) -> object:
    if isinstance(value, MatchedKeys):
        value = value.rows()
    if isinstance(value, Ranking):
        value = tuple(value)
    if isinstance(value, Frame):
        document = json.loads(canonical_frame_bytes(value))
        return {
            "frame_sha256": frame_sha256(value),
            "columns": document["columns"],
            "rows": document["rows"],
        }
    if isinstance(value, UnitRequest):
        return {"unit_request": value.as_json()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_json(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if not field.metadata.get(NOT_A_FACT)
            and not (field.metadata.get(FACT_WHEN_SET) and not getattr(value, field.name))
            and not (field.metadata.get(FACT_WHEN_KNOWN) and getattr(value, field.name) is None)
        }
    if isinstance(value, Mapping):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"no JSON form for {type(value)!r}")


def outcome_of_exception(case: Case, exc: Exception) -> dict[str, object]:
    """The refusal mapping is tried before the `FrameError` check, so an exception the verb refuses
    is a refusal whatever its type. A crash keeps only the type, since message order can follow
    set order.
    """
    try:
        refusal = refusal_for_engine_error(case["verb"], exc)
        emitted = None if refusal is None else json.loads(json.dumps(refusal.as_json()))
    except Exception as mapping_exc:
        return {"crash": {"stage": "refusal", "type": type(mapping_exc).__name__}}
    if emitted is not None:
        return {"refusal": {key: emitted[key] for key in ("code", "message", "fix")}}
    if isinstance(exc, FrameError):
        return {"frame_error": exc.category}
    return {"crash": {"stage": "engine", "type": type(exc).__name__}}


def run_case(case: Case, engine: Engine) -> dict[str, object]:
    frames = input_frames(case)
    try:
        result = engine(*frames, **_engine_kwargs(case))
    except Exception as exc:
        return outcome_of_exception(case, exc)
    return {"result": to_json(result)}


def record_case(case: Case) -> dict[str, object]:
    """Records the outcome of the first engine listed for the case's verb."""
    engine = IMPLEMENTATIONS[case["verb"]][0]
    return {
        **case,
        "input_frame_sha256": [frame_sha256(frame_from_spec(spec)) for spec in case["frames"]],
        "outcome": run_case(case, engine),
    }


def dumps(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def load_fixture(path: Path = FIXTURE_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_fixture(records: Sequence[Mapping[str, object]], path: Path = FIXTURE_PATH) -> None:
    path.write_text("".join(f"{dumps(record)}\n" for record in records))


def main() -> None:
    records = [record_case(case) for case in generate_cases()]
    write_fixture(records)
    print(f"wrote {len(records)} cases to {FIXTURE_PATH}")


if __name__ == "__main__":
    main()
