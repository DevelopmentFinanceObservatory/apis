"""The years and source window of a certified version, including retained calculations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.definition.periods import bound_offset, stated_period
from dfo_apis.stores.database.saved_frames import SavedFrame, recorded_inputs
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.v2.problems import ProblemError


def _offsets(steps: list[dict[str, Any]]) -> set[int]:
    """Collect the relative bounds, ignoring names such as a column called latest."""
    offsets: set[int] = set()
    for step in steps:
        period = stated_period(step)
        if isinstance(period, Mapping) and "last" in period:
            offsets.update((0, 1 - period["last"]))
            continue
        if isinstance(period, Mapping) and "latest" not in period:
            bounds = [period.get(key) for key in ("from", "to", "value")]
        else:
            bounds = [period]
        for bound in bounds:
            if (offset := bound_offset(bound)) is not None:
                offsets.update((0, offset))
    return offsets


def frame_timing(tx: Transaction, saved: SavedFrame) -> dict[str, object]:
    """Use recorded input versions, never current heads. Each ancestor counts once."""
    inputs = recorded_inputs(tx, saved)
    if inputs.keys() != saved.chain:
        raise ProblemError("version_unknown")
    datasets = sorted({row.dataset for row in inputs.values()})
    blocked, stored = read_stored_definitions(tx, datasets)
    if blocked or len(stored) != len(datasets):
        raise ProblemError("version_unknown")
    if any(value.identity_version not in {"spec1", "2"} for value in stored.values()):
        raise ProblemError("version_unknown")
    definitions = {
        dataset: public_definition(dict(value.identity))
        if value.identity_version == "spec1"
        else json.loads(value.identity_bytes)
        for dataset, value in stored.items()
    }
    periods: set[int] = set()
    sources: set[str] = set()
    single = True
    for row in inputs.values():
        definition = definitions.get(row.dataset)
        if definition is None:
            raise ProblemError("version_unknown")
        if "steps" not in definition:
            sources.add(row.dataset)
            continue
        declared = definition["inputs"]
        if declared.keys() != row.inputs.keys():
            raise ProblemError("version_unknown")
        for name, version in row.inputs.items():
            source = declared[name]
            if version not in inputs or (isinstance(source, dict) and source["version"] != version):
                raise ProblemError("version_unknown")
        if len({inputs[version].dataset for version in row.inputs.values()}) > 1:
            single = False
        # A rank over a span ignores its default latest bound. Only a recorded
        # anchor makes the relative bounds of this version effective.
        if row.period is not None:
            if not row.period.isdecimal():
                raise ProblemError("service_unavailable")
            periods.update(int(row.period) + offset for offset in _offsets(definition["steps"]))
        for step in definition["steps"]:
            if step["op"] == "growth" and (start := row.growth_from.get(step["as"])) is not None:
                if not isinstance(start, str) or not start.isdecimal():
                    raise ProblemError("service_unavailable")
                periods.add(int(start))
    window = None
    if single and len(sources) == 1:
        window = definitions[sources.pop()].get("window", {"kind": "all"})
    return {"periods": [str(year) for year in sorted(periods)], "window": window}
