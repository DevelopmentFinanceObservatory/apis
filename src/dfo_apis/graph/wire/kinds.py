"""The rule that gives a node its kind, shared so that a node has one kind whichever route serves
it.
"""

from __future__ import annotations

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeSystemDeclaration

__all__ = ["code_system_of"]


def code_system_of(index: CodeIndex, dcid: str) -> CodeSystemDeclaration | None:
    return next((d for d in index.declarations.values() if d.enum_dcid == dcid), None)
