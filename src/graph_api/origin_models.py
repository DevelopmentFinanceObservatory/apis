"""Wire models naming where a fact comes from, shared by the node and sources doors.

`data_commons` is the wire name for an origin, because the Search contract already uses
`origin` as a donor role key. `origin_catalogue.origins` holds the ids and labels.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from dfo_platform.wire import ResponseModel
from origin_catalogue import DataCommons, SourceRef


class DataCommonsRef(ResponseModel):
    """The Data Commons that serves a fact. `id` is the wire enum; `label` its display name."""

    model_config = ConfigDict(title="GraphDataCommonsRef")

    id: Literal["dfo", "base", "un_system"] = Field(
        description="`dfo` for DFO's own graph, `base` for base Data Commons, `un_system` for the UN System Data Commons"
    )
    label: str = Field(description="the Data Commons' display name")

    @classmethod
    def of(cls, origin: DataCommons) -> DataCommonsRef:
        return cls(id=origin.id, label=origin.label)


class SourceNodeRef(ResponseModel):
    """A Data Commons source node (`dc/s/*`).

    On the UN System Data Commons, where every agency sits under one source, it is the agency provenance (`undata/p/*`).
    """

    model_config = ConfigDict(title="GraphSourceNodeRef")

    ref: str = Field(description="the source node's dcid")
    label: str = Field(description="the source's name")

    @classmethod
    def of(cls, source: SourceRef) -> SourceNodeRef:
        return cls(ref=source.ref, label=source.label)
