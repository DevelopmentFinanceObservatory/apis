"""Wire models naming where a fact comes from, shared by the node and sources doors.

`data_commons` is the wire name for an origin, because the Search contract already uses
`origin` as a provider role key. `dfo_data_tools.indexes.origin_catalogue.tables.origins` has the ids and labels.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict

from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import SourceRef
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DataCommons
from dfo_data_tools.platform.wire.response_model import ResponseModel


class GraphDataCommonsRef(ResponseModel):
    """The Data Commons that serves a fact. `id` is the wire enum; `label` its display name."""

    model_config = ConfigDict(title="GraphDataCommonsRef")

    id: Literal["dfo", "base", "un_system"]
    label: str

    @classmethod
    def of(cls, origin: DataCommons) -> GraphDataCommonsRef:
        return cls(id=origin.id, label=origin.label)


class SourceNodeRef(ResponseModel):
    """A Data Commons `Source` node (`dc/s/*`). On the UN System Data Commons, where every
    agency sits under one source, it is the agency provenance (`undata/p/*`)."""

    model_config = ConfigDict(title="GraphSourceNodeRef")

    ref: str
    label: str

    @classmethod
    def of(cls, source: SourceRef) -> SourceNodeRef:
        return cls(ref=source.ref, label=source.label)
