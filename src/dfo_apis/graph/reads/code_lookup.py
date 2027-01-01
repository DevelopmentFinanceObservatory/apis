"""The `code` kind's lookup over the code index, which the resolver reads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.five_tuples import fold_text
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.entity_resolution.types import CodeHit, Entity


@dataclass(frozen=True, slots=True)
class CodeIndexCodes:
    """The `code` kind's lookup over the code index. A code whose system declares no graph id is
    left out. `index` is read on each lookup, since it can change between requests.
    """

    index: Callable[[], CodeIndex]

    def codes_by_text(self, text: str, *, code_system: str | None) -> list[CodeHit]:
        folded = fold_text(text)
        index = self.index()
        hits: list[CodeHit] = []
        for row in index.codes_by_text(text):
            enum_dcid = index.system_of_code(row.dcid)
            if enum_dcid is None or (code_system is not None and enum_dcid != code_system):
                continue
            entity = Entity(dcid=row.dcid, name=row.label, kind="code", graph_types=(enum_dcid,))
            listed = next(t for t in (row.label, *row.synonyms) if fold_text(t) == folded)
            matched_as = "name" if listed == row.label else "alias"
            hits.append(CodeHit(entity=entity, text=listed, matched_as=matched_as))
        return hits
