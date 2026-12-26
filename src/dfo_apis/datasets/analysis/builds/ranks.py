"""Whether the values of a version are positions in a ranking, 1 being first.

Nothing in a row says it: a position has no unit, and neither has a ratio. The steps that made the
version say it, so it is read from them, through the definitions of the calculations under it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from dfo_apis.datasets.serving.builds.price_basis import DERIVE_DEPTH
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.stored_facts import build_facts
from dfo_apis.stores.database.v2_versions import Version, get_namings
from dfo_apis.stores.specs.reader import read_stored_definitions

__all__ = ["holds_ranks"]


def holds_ranks(version: Version, *, datasets: DatasetStore, deadline: float | None = None) -> bool:
    """Whether every value of `version` is a position in a ranking. A `rank` with the output
    `position` gives positions, a `filter` and an `aggregate` of positions keep them, and a `join`
    has them where both its sides do. The change in a position, and a `join` of positions and
    amounts, are none.

    `datasets` is not read for a version that is no calculation, nor for one whose steps all keep
    amounts (`BuildFacts.keeps_amounts`).

    Raises:
        DatasetStoreError: the store did not answer.
        SpecRegistryError, IdentityError: a definition cannot be read.
    """
    if not version.inputs or build_facts(version.facts).keeps_amounts:
        return False
    with datasets.transaction(deadline=deadline) as tx:
        return _ranks(tx, version.dataset_id, version.inputs, levels=DERIVE_DEPTH)


def _ranks(tx: Transaction, dataset_id: str, inputs: Mapping[str, str], *, levels: int) -> bool:
    _, stored = read_stored_definitions(tx, [dataset_id])
    if (found := stored.get(dataset_id)) is None:
        return False
    made = json.loads(found.identity_bytes).get("steps")
    if not made:
        return False
    steps = {step["as"]: step for step in made}

    def of_version(version_id: str | None) -> bool:
        if version_id is None or levels == 0:
            return False
        under = get_namings(tx, [version_id]).get(version_id)
        return (
            under is not None
            and bool(under.inputs)
            and _ranks(tx, under.dataset_id, under.inputs, levels=levels - 1)
        )

    def ranks(name: str) -> bool:
        if (step := steps.get(name)) is None:
            return of_version(inputs.get(name))
        match step["op"]:
            case "rank":
                return step.get("output") == "position"
            case "filter" | "aggregate":
                return ranks(step["input"])
            case "join":
                return ranks(step["input"]) and ranks(step["of"])
        return False

    return ranks(made[-1]["as"])
