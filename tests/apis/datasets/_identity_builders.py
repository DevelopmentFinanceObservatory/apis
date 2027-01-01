from __future__ import annotations


def register_body(*, definition: dict) -> dict:
    return {"schema_version": 1, "definition": definition}


def pinned_identity(*, stat_var: str = "TestStatVar", **overrides: object) -> dict:
    doc: dict = {
        "identity_version": "spec1",
        "shape": {"kind": "stat_var", "id": stat_var},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    doc.update(overrides)
    return doc


def described_identity(**overrides: object) -> dict:
    """It resolves as `spec_not_exportable`: enumeration needs a measured property that is in the
    graph.
    """
    doc: dict = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", "population_type": "Person"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    doc.update(overrides)
    return doc
