"""Read-only in-memory catalogue of classification codes and constrained statistical variables.

`parse_index` parses a code index document. CRS behaviour comes from its declarations."""

from __future__ import annotations

from code_index.loader import IndexFormatError, parse_index
from code_index.members import (
    DatasetFamily,
    FamilyQuery,
    SourceNotInFamily,
    absent_readings,
    antichain_minimal_rows,
    elect_dataset,
    identity_family_query,
    index_covers_slot_keys,
)
from code_index.query import (
    CodeIndex,
    CrossSystemParent,
    CyclicParent,
    DuplicateDcid,
    IndexFamily,
    InvalidDeclaredDefault,
    UnknownPartyParent,
    dedupe_first_seen,
    fold_text,
)
from code_index.types import (
    AbsentObservation,
    AbsentReading,
    Bound,
    BoundSet,
    CodeRow,
    CodeSystemDeclaration,
    ConstraintQuery,
    DatasetDeclaration,
    DeclaredDefault,
    IndexStamp,
    LevelOption,
    Open,
    PropertyBinding,
    SourceCodeRow,
    StatVarRow,
    summable_axes,
)

__all__ = [
    "AbsentObservation",
    "AbsentReading",
    "Bound",
    "BoundSet",
    "CodeIndex",
    "CodeRow",
    "CodeSystemDeclaration",
    "ConstraintQuery",
    "CrossSystemParent",
    "CyclicParent",
    "DatasetDeclaration",
    "DatasetFamily",
    "DeclaredDefault",
    "DuplicateDcid",
    "FamilyQuery",
    "IndexFamily",
    "IndexFormatError",
    "IndexStamp",
    "InvalidDeclaredDefault",
    "LevelOption",
    "Open",
    "PropertyBinding",
    "SourceCodeRow",
    "SourceNotInFamily",
    "StatVarRow",
    "UnknownPartyParent",
    "absent_readings",
    "antichain_minimal_rows",
    "dedupe_first_seen",
    "elect_dataset",
    "fold_text",
    "identity_family_query",
    "index_covers_slot_keys",
    "parse_index",
    "summable_axes",
]
