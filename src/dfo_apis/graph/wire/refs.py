"""The `{ref, label}` reference of a graph node and the arc readers every door shares."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import ConfigDict

from dfo_data_tools.platform.wire.response_model import ResponseModel

DOCUMENTATION_PATH = "/api/graph/documentation/{ref}"


class NodeRef(ResponseModel):
    """A graph reference. `label` is `null` when the target is not held, carries no `name`, or
    carries only a `name` equal to its own dcid."""

    model_config = ConfigDict(title="GraphNodeRef")

    ref: str
    label: str | None


def first_value(arcs: Mapping[str, tuple[str, ...]], prop: str) -> str | None:
    values = arcs.get(prop, ())
    return values[0] if values else None
