"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

from tests.data_tools.indexes.code_index.aid_identity import (
    AID_TYPE,
    IMPUTED_PROVENANCE,
    imputed_education_aid_identity,
)

_PINS = ("crsTypeOfFlow", AID_TYPE)


def _identity(*, pins_bound: bool, named: bool = True) -> dict:
    identity = imputed_education_aid_identity(source=IMPUTED_PROVENANCE if named else None)
    if not pins_bound:
        for slot in identity["slots"]:
            if slot["property"] in _PINS:
                slot["binding"] = {"state": "unbound"}
    return identity
