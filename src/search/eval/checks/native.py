"""Read a native Search answer's dataset ids and the slots of a stored public definition."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.runtime import legacy_member_document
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
"""The dcids each slot binds, by property, None for an unbound slot."""


def slot_bindings(definition: Mapping[str, Any]) -> Bindings:
    """Every slot of `definition`, a stored public base definition.

    A stored definition leaves out the slots its family leaves unbound and those its source
    fixes. Both are read from the family, as a build of the dataset reads them. A definition
    that names no family has only the slots it states. A slot marked absent has no entry.

    Raises:
        dfo_spec_kit.identity.IdentityError: the definition is invalid, or names a family
            the taxonomy lacks.
    """
    stated = {
        key: definition[key]
        for key in ("identity_version", "shape", "family", "facets")
        if key in definition
    }
    document = engine_definition({"identity_version": 2, **stated})
    bound: dict[str, frozenset[str] | None] = {}
    for slot in legacy_member_document(document)["slots"]:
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
    """Return every named dataset only when the candidate projection is complete."""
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
    """The stored definition of every dataset `part` names, or an unverifiable result when one
    cannot be had. A failed read raises one of ``base.READ_ERRORS``."""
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
    """Whether `definition`, whose slots are `bindings`, leaves `slot` unbound. One naming no
    family cannot say so of a slot it does not state."""
    if slot not in bindings:
        if "family" in definition:
            return fail(f"slot {slot} absent, expected open")
        return unverifiable(f"slot {slot}: the definition names no family to state it")
    refs = bindings[slot]
    return PASS if refs is None else fail(f"slot {slot}: got {sorted(refs)}, expected unbound")


def refused_members(exc: MembersRefused) -> Result:
    """The verdict on a dataset whose members the app refuses to name. A stored dataset whose
    members do not resolve cannot be served, so naming it is a failure. Any other refusal says
    only that this reader cannot list them."""
    if exc.code == "member_not_resolvable":
        return fail(f"the dataset cannot be served: {exc}")
    return unverifiable(f"membership unsupported: {exc.code}")
