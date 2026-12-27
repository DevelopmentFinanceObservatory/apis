"""``groundedness``: every graph reference the response makes names a node in the graph.

Walks every spec (``specs.response_specs``) and reads, under ``resolved``:

- ``shape.{population_type, measured_property, stat_type, measurement_qualifier,
  measurement_denominator}.ref``.
- ``slots[].binding.value.ref.ref`` and ``slots[].binding.values[].ref.ref``.
- ``entities[].ref`` and ``entities[].entity_type``.
- ``scope.members[].ref`` and ``scope.members[].entity_type``.

A slot bound to a parent code DFO declares in the slot's code system
(``dfo_data_tools.indexes.code_index.model.declarations.CodeSystemConfig.declared_parents``) names a code the code index
writes while the graph has no node of it, so the check takes that value as grounded by its
declaration and leaves it out of the graph read. The same dcid bound under another property
is read like any other.

One ``ctx.graph.exists_batch`` call checks them all. A failed read (``base.READ_ERRORS``)
is an infrastructure result (``base.infra_error``). Any other error propagates. A response
naming no reference is n/a.

For v2, the check grounds the nodes in public names and tokens, the base definitions of
named datasets, and the complete members returned by the protected records read. It does
not assert the v1-only resolved entity types or hidden scope members that v2 does not
state. Incomplete candidates, unsupported synthetic groups, missing membership evidence,
and sets beyond the read bounds are unverifiable.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from dfo_data_tools.indexes.code_index.model.declarations import CODE_SYSTEMS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from search.eval.cases import Case
from search.eval.checks import answer_view
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    MembersRefused,
    Result,
    ScoreContext,
    fail,
    infra_error,
    read_path,
    register,
    response_parts,
    unverifiable,
)
from search.eval.checks.native import refused_members
from search.eval.checks.specs import SpecView, response_specs
from search.eval.v2_datasets import DatasetUnknown

_SHAPE_FIELDS = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
_NATIVE_DATASET_LIMIT = 64
_NATIVE_REFERENCE_LIMIT = 4096
_NATIVE_REFERENCE_BATCH = 256

# Each code system's declared parent codes, keyed by the system's property dcid.
_DECLARED_PARENTS = {
    config.code_system: frozenset(parent.dcid for parent in config.declared_parents)
    for config in CODE_SYSTEMS
    if config.declared_parents
}


def _entity_refs(
    entities: list[Mapping[str, Any]] | None, at: str, pointer: str, ctx: ScoreContext
) -> Iterator[tuple[str | None, str]]:
    for i, entity in enumerate(entities or []):
        for name in ("ref", "entity_type"):
            yield read_path(entity, name, ctx, at=at), f"{pointer}/{i}/{name}"


def _spec_refs(spec: SpecView, ctx: ScoreContext) -> Iterator[tuple[str | None, str]]:
    """Each graph reference in ``spec`` with its JSON pointer. Absent ones read None."""
    resolved_at, resolved = f"{spec.at}.resolved", f"{spec.pointer}/resolved"
    for name in _SHAPE_FIELDS:
        yield spec.read(f"resolved.shape.{name}.ref", ctx), f"{resolved}/shape/{name}/ref"

    slot_at = f"{resolved_at}.slots[]"
    for i, slot in enumerate(spec.read("resolved.slots", ctx) or []):
        binding = f"{resolved}/slots/{i}/binding"
        declared = _DECLARED_PARENTS.get(answer_view.key_property_ref(slot, ctx, at=slot_at))
        values = answer_view.binding_values(slot, ctx, at=slot_at) or []
        bound = [
            (answer_view.binding_value_ref_ref(slot, ctx, at=slot_at), f"{binding}/value/ref/ref"),
            *(
                (
                    answer_view.ref_ref(value, ctx, at=f"{slot_at}.binding.values[]"),
                    f"{binding}/values/{j}/ref/ref",
                )
                for j, value in enumerate(values)
            ),
        ]
        yield from (ref for ref in bound if not declared or ref[0] not in declared)

    yield from _entity_refs(
        spec.read("resolved.entities", ctx),
        f"{resolved_at}.entities[]",
        f"{resolved}/entities",
        ctx,
    )
    yield from _entity_refs(
        spec.read("resolved.scope.members", ctx),
        f"{resolved_at}.scope.members[]",
        f"{resolved}/scope/members",
        ctx,
    )


@register("groundedness")
def groundedness(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """Every graph reference in every spec exists in ``ctx.graph``."""
    if ctx.api_version == 2:
        return _native_groundedness(response, ctx)
    references = [
        (dcid, pointer)
        for spec in response_specs(response, ctx)
        for dcid, pointer in _spec_refs(spec, ctx)
        if dcid is not None
    ]
    if not references:
        return NA
    if ctx.graph is None:
        return infra_error("groundedness needs a graph client")
    try:
        known = ctx.graph.exists_batch(list(dict.fromkeys(dcid for dcid, _ in references)))
    except READ_ERRORS as exc:
        return infra_error(f"graph exists_batch: {type(exc).__name__}: {exc}")
    fabricated = [f"{pointer}={dcid}" for dcid, pointer in references if dcid not in known]
    if fabricated:
        return fail(
            f"{len(fabricated)} of {len(references)} references not in the graph: {fabricated}"
        )
    return PASS


def _native_groundedness(response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """Ground the native answer's public nodes, definitions and complete members.

    The v2 wire does not state v1's resolved entity types or hidden scope members. This
    checks the references v2 actually exposes, rather than inventing those fields.
    """
    if not all(
        ctx.schema.has(path)
        for path in (
            "parts[].names[].node",
            "parts[].tokens[].node",
            "parts[].dataset",
            "parts[].candidates",
            "parts[].alternatives",
        )
    ):
        return unverifiable("native answer schema does not declare its reference fields")
    references: set[str] = set()
    datasets: set[str] = set()
    expanded: set[str] = set()
    claimed_members: dict[str, set[str]] = {}
    claimed_counts: dict[str, set[int]] = {}
    incomplete = False
    parent_values = frozenset().union(*_DECLARED_PARENTS.values())

    def named_ref(value: Any, *, about: Any = None) -> bool:
        nonlocal incomplete
        if value is None:
            return True
        if not isinstance(value, str) or not value:
            return False
        value = value.removeprefix("dcid:")
        if not value:
            return False
        property_id = (
            about.removeprefix("how:")
            if isinstance(about, str) and about.startswith("how:")
            else None
        )
        if property_id and value in _DECLARED_PARENTS.get(property_id, ()):
            return True
        if value in parent_values and property_id is None:
            incomplete = True
            return True
        references.add(value)
        return True

    def dataset_ref(value: Any, *, full: bool = False) -> bool:
        if (
            not isinstance(value, Mapping)
            or not isinstance(value.get("id"), str)
            or not value["id"]
        ):
            return False
        datasets.add(value["id"])
        if full:
            expanded.add(value["id"])
        return True

    def membership_claim(holder: Mapping[str, Any]) -> bool:
        if "members" not in holder:
            return True
        claim = holder["members"]
        dataset = holder.get("dataset")
        if not isinstance(claim, Mapping) or not isinstance(dataset, Mapping):
            return False
        dataset_id = dataset.get("id")
        items = claim.get("items", [])
        if not isinstance(dataset_id, str) or not isinstance(items, list):
            return False
        if "served" in claim:
            served = claim["served"]
            if type(served) is not int or served < 0:
                return False
            claimed_counts.setdefault(dataset_id, set()).add(served)
        for item in items:
            if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
                return False
            ref = item["id"].removeprefix("dcid:")
            if not ref or not named_ref(ref):
                return False
            claimed_members.setdefault(dataset_id, set()).add(ref)
        return True

    for part in response_parts(response, ctx):
        for field in ("names", "tokens"):
            items = part.body.get(field, [])
            if not isinstance(items, list):
                return unverifiable(f"native {field} are invalid")
            for item in items:
                if not isinstance(item, Mapping):
                    return unverifiable(f"native {field} are invalid")
                fields = ("node", "member_of", "total_of") if field == "names" else ("node",)
                if any(not named_ref(item.get(key), about=item.get("about")) for key in fields):
                    return unverifiable(f"native {field} contain an invalid node")
        if not membership_claim(part.body):
            return unverifiable("native membership claim is invalid")
        if (held := part.body.get("dataset")) is not None:
            claim = part.body.get("members", {})
            asserted_members = isinstance(claim, Mapping) and (
                "served" in claim or bool(claim.get("items")) or claim.get("exact") is True
            )
            if not dataset_ref(held, full=part.status != "no_data" or asserted_members):
                return unverifiable("native dataset reference is invalid")
        elif part.status == "definite":
            return unverifiable("native definite part has no dataset")
        if part.status == "candidates":
            candidates = part.body.get("candidates")
            total = part.body.get("candidates_total")
            if (
                not isinstance(candidates, list)
                or not candidates
                or type(total) is not int
                or total < len(candidates)
            ):
                return unverifiable("native candidates are invalid")
            incomplete |= total != len(candidates)
            for candidate in candidates:
                if not isinstance(candidate, Mapping) or not membership_claim(candidate):
                    return unverifiable("native candidate membership is invalid")
                if not dataset_ref(candidate.get("dataset"), full="members" in candidate):
                    return unverifiable("native candidate reference is invalid")
        alternatives = part.body.get("alternatives", [])
        if not isinstance(alternatives, list):
            return unverifiable("native alternatives are invalid")
        for alternative in alternatives:
            if not isinstance(alternative, Mapping):
                return unverifiable("native alternatives are invalid")
            if not membership_claim(alternative):
                return unverifiable("native alternative membership is invalid")
            if (
                alternative.get("relation") in {"measure", "related", "nearest", "alternate"}
                and "dataset" not in alternative
            ):
                return unverifiable("native alternative dataset is missing")
            if "dataset" in alternative and not dataset_ref(
                alternative["dataset"], full="members" in alternative
            ):
                return unverifiable("native alternative reference is invalid")
            if not named_ref(alternative.get("node"), about=alternative.get("axis")):
                return unverifiable("native alternative node is invalid")
            params = alternative.get("params", {})
            if not isinstance(params, Mapping):
                return unverifiable("native alternative parameters are invalid")
            explicit_members = params.get("members", [])
            if not isinstance(explicit_members, list):
                return unverifiable("native alternative members are invalid")
            for member in explicit_members:
                if not isinstance(member, Mapping) or not named_ref(member.get("id")):
                    return unverifiable("native alternative member is invalid")

    if len(datasets) > _NATIVE_DATASET_LIMIT or len(references) > _NATIVE_REFERENCE_LIMIT:
        return unverifiable("native groundedness exceeds its read limit")
    if (datasets and ctx.datasets is None) or (expanded and ctx.members is None):
        return unverifiable("native definitions or complete members are unavailable")
    try:
        for dataset_id in sorted(datasets):
            assert ctx.datasets is not None
            dataset = ctx.datasets(dataset_id)
            if dataset_id not in expanded:
                continue
            assert ctx.members is not None
            definition = dataset.get("definition")
            if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
                return unverifiable("native base definition is unavailable")
            shape = definition.get("shape")
            if not isinstance(shape, Mapping):
                return unverifiable("native shape is invalid")
            for field in (
                "variable",
                "measure",
                "population_type",
                "stat_type",
                "measurement_qualifier",
            ):
                if not named_ref(shape.get(field)):
                    return unverifiable("native shape contains an invalid node")
            denominator = shape.get("measurement_denominator")
            if denominator is not None:
                if not isinstance(denominator, Mapping):
                    return unverifiable("native denominator is invalid")
                if "ref" not in denominator and denominator != {"unresolved": True}:
                    return unverifiable("native denominator is invalid")
                if not named_ref(denominator.get("ref")):
                    return unverifiable("native denominator contains an invalid node")
            slots = shape.get("slots", {})
            if not isinstance(slots, Mapping):
                return unverifiable("native slots are invalid")
            for property_id, value in slots.items():
                if not isinstance(property_id, str):
                    return unverifiable("native slot property is invalid")
                if value is None or value == {"absent": True}:
                    continue
                if isinstance(value, str):
                    values = [value]
                elif isinstance(value, Mapping) and isinstance(value.get("exact"), str):
                    values = [value["exact"]]
                elif isinstance(value, Mapping) and isinstance(value.get("set"), list):
                    values = value["set"]
                else:
                    return unverifiable("native slot binding is invalid")
                for value in values:
                    if not named_ref(value, about=f"how:{property_id}"):
                        return unverifiable("native slot contains an invalid node")
            roles = definition.get("roles", {})
            if not isinstance(roles, Mapping):
                return unverifiable("native roles are invalid")
            for values in roles.values():
                if not isinstance(values, list) or any(not named_ref(value) for value in values):
                    return unverifiable("native roles contain an invalid node")
            members = ctx.members(dataset_id, definition)
            if not isinstance(members, list):
                return unverifiable("native membership is invalid")
            if any(count != len(members) for count in claimed_counts.get(dataset_id, ())):
                return fail("native answer states a different served member count")
            if not claimed_members.get(dataset_id, set()).issubset(
                member.removeprefix("dcid:") for member in members if isinstance(member, str)
            ):
                return fail("native answer names a member the dataset does not serve")
            if len(members) > _NATIVE_REFERENCE_LIMIT:
                return unverifiable("native groundedness exceeds its read limit")
            for member in members:
                if not named_ref(member):
                    return unverifiable("native membership contains an invalid node")
            if len(references) > _NATIVE_REFERENCE_LIMIT:
                return unverifiable("native groundedness exceeds its read limit")
    except DatasetUnknown:
        return fail("native answer names an unknown dataset")
    except MembersRefused as exc:
        return refused_members(exc).at("native membership")
    except READ_ERRORS as exc:
        return infra_error(f"native definition or membership read failed: {type(exc).__name__}")

    if not references:
        return unverifiable("native candidates or nodes are incomplete") if incomplete else NA
    if ctx.graph is None:
        return infra_error("native groundedness needs a graph client")
    try:
        ordered = sorted(references)
        known: set[str] = set()
        for start in range(0, len(ordered), _NATIVE_REFERENCE_BATCH):
            known.update(ctx.graph.exists_batch(ordered[start : start + _NATIVE_REFERENCE_BATCH]))
    except READ_ERRORS as exc:
        return infra_error(f"graph exists_batch: {type(exc).__name__}")
    missing = references - known
    index = get_index()
    declared = {
        ref
        for ref in missing
        if ref.startswith("provenance/")
        and (
            ref in index.datasets
            or index.dataset_of(ref) != ref
            or index.composite(ref) is not None
        )
    }
    missing -= declared
    groups = {ref for ref in missing if ref.startswith("groups/")}
    if groups:
        policy = shared_membership_policy()
        missing -= {ref for ref in groups if policy.kind_of(ref) is not None}
    contradicted = sorted(ref for ref in missing if not ref.startswith("groups/"))
    if contradicted:
        return fail(f"native references not in the graph: {contradicted}")
    if missing or incomplete:
        return unverifiable("native group, parent or candidate references are incomplete")
    return PASS
