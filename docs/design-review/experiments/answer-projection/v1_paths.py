"""List every field path of today's resolve response (v1) and of its stream events.

Walks the JSON Schema pydantic serves for `ResolveResponse` and for each SSE event model, and
writes one row per field path. A path names arrays with `[]` and dict values with `{}`. A
schema that recurses is cut at its second appearance on one path.

Run from the repo root:
    .venv/bin/python docs/design-review/experiments/answer-projection/v1_paths.py

Writes `v1_paths.csv` (surface, path, model, depth) to the scratchpad (it is 670 KB) and
prints counts.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packages/dfo-data-tools/src")]

from pydantic import TypeAdapter  # noqa: E402

from search.engine import events as ev  # noqa: E402
from search.models import ResolveResponse  # noqa: E402

OUT = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection/v1_paths.csv")


def walk(
    schema: dict, defs: dict, path: str, model: str, stack: tuple[str, ...], rows: list
) -> None:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        if stack.count(name) >= 1:
            return
        walk(defs[name], defs, path, name, (*stack, name), rows)
        return
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in schema.get(key, []):
            walk(sub, defs, path, model, stack, rows)
    if schema.get("type") == "array" and "items" in schema:
        walk(schema["items"], defs, path + "[]", model, stack, rows)
    if isinstance(schema.get("additionalProperties"), dict):
        walk(schema["additionalProperties"], defs, path + "{}", model, stack, rows)
    for name, sub in (schema.get("properties") or {}).items():
        child = f"{path}.{name}" if path else name
        rows.append((child, model, len(stack)))
        walk(sub, defs, child, model, stack, rows)


def collect(adapter_type: object, surface: str) -> list[tuple[str, str, str, int]]:
    schema = TypeAdapter(adapter_type).json_schema(mode="serialization")
    defs = schema.get("$defs", {})
    rows: list = []
    walk(schema, defs, "", "root", (), rows)
    seen: dict[str, tuple[str, int]] = {}
    for path, model, depth in rows:
        seen.setdefault(path, (model, depth))
    return [(surface, p, m, d) for p, (m, d) in seen.items()]


EVENTS = {
    "interpretation": ev.InterpretationEvent,
    "frame": ev.FrameEvent,
    "shape": ev.ShapeEvent,
    "sentence": ev.SentenceEvent,
    "step": ev.StepEvent,
    "route": ev.RouteEvent,
    "slot_options": ev.SlotOptionsEvent,
    "entity_options": ev.EntityOptionsEvent,
    "facet_options": ev.FacetOptionsEvent,
    "place_options": ev.PlaceOptionsEvent,
    "observations": ev.ObservationsEvent,
    "done": ev.DoneEvent,
    "error": ev.ErrorEvent,
}


def main() -> None:
    rows = collect(ResolveResponse, "response")
    for name, model in EVENTS.items():
        rows += collect(model, f"event:{name}")
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["surface", "path", "model", "depth"])
        w.writerows(rows)
    resp = [r for r in rows if r[0] == "response"]
    leaf_names = {r[1].rsplit(".", 1)[-1] for r in resp}
    print(f"response paths: {len(resp)}; distinct field names: {len(leaf_names)}")
    print(f"max model depth: {max(r[3] for r in resp)}")
    print(f"distinct (model, field) pairs: {len({(r[2], r[1].rsplit('.', 1)[-1]) for r in resp})}")
    for name in EVENTS:
        print(name, sum(1 for r in rows if r[0] == f"event:{name}"))


if __name__ == "__main__":
    main()
