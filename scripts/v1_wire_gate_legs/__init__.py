"""Replay legs of the v1 wire gate.

`scripts/v1_wire_gate_probe.py` answers each `scripts/v1_wire_gate_data/corpus/<leg>.json`
other than `probes.json` through the module `v1_wire_gate_legs.<leg>`, in an app of its
own with its lifespan entered. A leg module declares:

- `SURFACES`: the v1 surfaces besides Search the leg's app mounts, a frozenset of
  `"DATASETS"`, `"GRAPH"`, `"PRESENTATION"` and `"SKILLS"`.
- `inputs(data, work, *, recording)`, optional: a context manager entered before the
  app is built and left after its lifespan closes. `data` is `scripts/v1_wire_gate_data`,
  `work` a scratch directory of this tree's own, named `base` or `head`, for inputs each
  tree builds for itself, such as its migrated database. Inputs both trees share, such
  as recordings and seeds, live under `data`. It sets the environment the leg's
  surfaces read. With `recording` true the network is open and the leg records what it
  later replays.
- `seed(work, name, fields)`, optional: writes the state a corpus step
  `{"seed": name, "fields": {...}}` names into this tree's own stores, for state no v1
  request writes, such as a takedown.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

SURFACE_NAMES = frozenset({"DATASETS", "GRAPH", "PRESENTATION", "SKILLS"})


def leg_module(leg: str) -> ModuleType:
    """The module of `leg`, checked for a valid `SURFACES`."""
    module = importlib.import_module(f"{__name__}.{leg}")
    surfaces = getattr(module, "SURFACES", None)
    if not isinstance(surfaces, frozenset) or not surfaces <= SURFACE_NAMES:
        raise ValueError(f"leg {leg} declares no valid SURFACES")
    return module


def leg_inputs(
    module: ModuleType, data: Path, work: Path, *, recording: bool
) -> contextlib.AbstractContextManager[Any]:
    inputs: Callable[..., contextlib.AbstractContextManager[Any]] | None = getattr(
        module, "inputs", None
    )
    if inputs is None:
        return contextlib.nullcontext()
    return inputs(data, work, recording=recording)
