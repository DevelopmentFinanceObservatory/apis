"""Read a Search answer's dataset ids and the slots of a stored public definition."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.runtime import member_query
from search.eval.checks.base import (
    PASS,
    MembersRefused,
    PartView,
    Result,
    ScoreContext,
    fail,
    unverifiable,
)

type Bindings = Mapping[str, frozenset[str] | None]
"""None marks an unbound slot."""


def slot_bindings(definition: Mapping[str, Any]) -> Bindings:
    """Slots left unbound or fixed by the source are read from the family.

    Raises:
        dfo_spec_kit.identity.IdentityError: the definition is invalid or names an unknown family.
    """
    stated = {
        key: definition[key]
        for key in ("identity_version", "shape", "family", "facets")
        if key in definition
    }
    document = engine_definition({"identity_version": 2, **stated})
    bound: dict[str, frozenset[str] | None] = {}
    for slot in member_query(document).slots:
        binding = slot["binding"]
        match binding["state"]:
            case "unbound":
                bound[slot["property"]] = None
            case "set":
                bound[slot["property"]] = frozenset(binding["refs"])
            case "value" | "exact":
                bound[slot["property"]] = frozenset([binding["ref"]])
    return bound


def dataset_ids(part: PartView) -> list[str] | None:
    """None unless the candidate projection is complete."""
    if part.status == "candidates":
        candidates = part.body.get("candidates")
        if not isinstance(candidates, list) or part.body.get("candidates_total") != len(candidates):
            return None
        if not all(isinstance(candidate, Mapping) for candidate in candidates):
            return None
        refs = [candidate.get("dataset") for candidate in candidates]
    else:
        refs = [part.body.get("dataset")]
    if not refs:
        return None
    ids = []
    for ref in refs:
        if not isinstance(ref, Mapping):
            return None
        dataset_id = ref.get("id")
        if not isinstance(dataset_id, str) or not dataset_id:
            return None
        ids.append(dataset_id)
    return ids if len(ids) == len(set(ids)) else None


def base_definitions(part: PartView, ctx: ScoreContext) -> list[Mapping[str, Any]] | Result:
    """A failed read raises one of `base.READ_ERRORS`."""
    ids = dataset_ids(part)
    if ctx.datasets is None or ids is None:
        return unverifiable("dataset definitions are unavailable or incomplete")
    found = []
    for dataset_id in ids:
        dataset = ctx.datasets(dataset_id)
        definition = dataset.get("definition")
        if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
            return unverifiable("base definition is unavailable")
        found.append(definition)
    return found


def open_slot(slot: str, definition: Mapping[str, Any], bindings: Bindings) -> Result:
    """A definition naming no family cannot say that a slot it does not state is open."""
    if slot not in bindings:
        if "family" in definition:
            return fail(f"slot {slot} absent, expected open")
        return unverifiable(f"slot {slot}: the definition names no family to state it")
    refs = bindings[slot]
    return PASS if refs is None else fail(f"slot {slot}: got {sorted(refs)}, expected unbound")


def refused_members(exc: MembersRefused) -> Result:
    """A stored dataset whose members do not resolve cannot be served, so naming it fails. Other
    refusals only mean this reader cannot list them.
    """
    if exc.code == "member_not_resolvable":
        return fail(f"the dataset cannot be served: {exc}")
    return unverifiable(f"membership unsupported: {exc.code}")
