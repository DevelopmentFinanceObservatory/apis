"""Register the local fixture readings through the native v2 definition route."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import httpx
from upstream import Reading, load_fixture

from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.runtime import enabled_rules, import_search_query
from dfo_apis.stores.specs.v2 import prepare_definition

_ROLE_NAMES = {
    "financingProvider": "provider",
    "financingRecipient": "recipient",
    "observationAbout": "place",
}


def definition_for(reading: Reading) -> dict:
    """The native definition of a fixture reading, preserving its exact bindings."""
    if reading.identity is not None:
        return public_definition(import_search_query(dict(reading.identity), sources=[]))
    if len(reading.stat_vars) != 1 or set(reading.scope) != {"entities"}:
        raise ValueError(f"{reading.name}: unsupported fixture definition")
    entities = reading.scope["entities"]
    if not isinstance(entities, dict) or set(entities) - _ROLE_NAMES.keys():
        raise ValueError(f"{reading.name}: unsupported fixture roles")
    return {
        "identity_version": 2,
        "shape": {"variable": reading.stat_vars[0]},
        "roles": {_ROLE_NAMES[role]: values for role, values in entities.items()},
        "window": {"kind": "all"},
    }


def seed(client: httpx.Client, readings: Sequence[Reading]) -> list[dict[str, object]]:
    """Register each fixture definition without building or substituting a version."""
    seeded = []
    for reading in readings:
        definition = definition_for(reading)
        expected, _ = prepare_definition(definition, rules=enabled_rules())
        response = client.post("/v2/datasets", json={"definition": definition})
        if response.status_code not in (200, 201):
            raise RuntimeError(
                f"registering {reading.name} answered {response.status_code}: {response.text}"
            )
        actual = response.json().get("id")
        if actual != expected:
            raise RuntimeError(f"registering {reading.name} returned {actual}, expected {expected}")
        seeded.append(
            {
                "name": reading.name,
                "spec_id": actual,
                "series": len(reading.series),
                "rows": sum(len(series.points) for series in reading.series),
            }
        )
    return seeded


def main() -> None:
    readings = load_fixture().readings
    with httpx.Client(base_url=os.environ["LOCAL_STACK_BASE_URL"], timeout=120) as client:
        seeded = seed(client, readings)
    if len(seeded) != len(readings):
        raise RuntimeError(f"registered {len(seeded)} of {len(readings)} readings")
    Path(os.environ["LOCAL_STACK_SEEDED"]).write_text(json.dumps(seeded, indent=1) + "\n")
    for entry in seeded:
        print(f"{entry['name']}: {entry['spec_id']}")
    print(f"registered {len(seeded)} readings")


if __name__ == "__main__":
    main()
