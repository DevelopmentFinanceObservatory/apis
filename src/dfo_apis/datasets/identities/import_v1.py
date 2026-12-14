"""Import legacy references using the cutover taxonomy alone for placement."""

from dfo_spec_kit import identity
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dfo_apis.datasets.identities.definition import public_definition
from dfo_apis.datasets.identities.v2 import (
    Family,
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    project_v1,
    provenance_refs,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(min_length=1)
    source: str | None = None
    spec_id: str
    definition: dict | None
    options: dict = Field(default_factory=dict)
    graph_walk: bool = True
    rows_release: str | None = None
    rows_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class Held(Exception):
    """A reference cannot be safely placed."""


def place(doc: dict, families: tuple[Family, ...]) -> Family:
    if len(families) == 1:
        return families[0]
    pinned = [f for f in families if provenance_refs(doc) & f.datasets]
    if len(pinned) == 1:
        return pinned[0]
    declared = set().union(*(f.properties for f in families))
    keys = {
        s["property"]
        for s in doc["slots"]
        if s["binding"]["state"] != "unbound" or s["property"] in declared
    }
    covered = [f for f in families if any(key_set <= keys for key_set in f.key_sets)]
    if len(covered) == 1:
        return covered[0]
    holding = [f for f in covered or families if keys <= f.properties]
    smallest = [f for f in holding if not any(other.properties < f.properties for other in holding)]
    if len(smallest) != 1:
        raise Held("placement_error")
    return smallest[0]


def import_v1(ref: Reference, frozen: Taxonomy, rules: IdentityRules) -> dict:
    """Only import infers absent properties and elects a family."""
    if ref.definition is None or identity.spec_id_from_value(ref.definition) != ref.spec_id:
        raise Held("placement_error")
    doc = project_v1(ref.definition, rules)
    if not isinstance(ref.options.get("without_party_totals", False), bool):
        raise Held("placement_error")
    doc["identity_version"] = 2
    if doc.get("open_roles"):
        doc["party_totals"] = "left_out" if ref.options.get("without_party_totals") else "kept"
    families = frozen.families_for(doc["shape"])
    if families:
        family = place(doc, families)
        doc["family"] = family.id
        missing = family.properties - {slot["property"] for slot in doc["slots"]}
        doc["slots"].extend({"property": prop, "binding": {"state": "absent"}} for prop in missing)
    return doc


def import_base(
    ref: Reference, frozen: Taxonomy, working: Taxonomy, aliases: dict[str, str]
) -> bytes:
    """Return canonical bytes, including for diagnostic vectors outside registry coverage."""
    rules = IdentityRules(baseline=frozen, working=working, aliases=aliases)
    draft = import_v1(ref, frozen, rules)
    projection = canonical_projection(draft, rules=rules)
    doc = public_definition(projection)
    return canonicalize(doc, rules=rules)


def grouped_definition(base_id: str, options: dict) -> dict:
    """Translate a legacy sum and its code selection into ordered derive steps."""
    try:
        group = GroupbyOptions.model_validate(options)
    except ValidationError as error:
        raise Held("placement_error") from error
    levels = group.levels or {}
    by = [{"role": role, "level": levels[role]} if role in levels else role for role in group.by]
    # v1 selects codes at the requested level, after rolling up each axis.
    steps = [{"as": "total", "input": "base", "op": "aggregate", "by": by, "operation": "sum"}]
    source = "total"
    for role, codes in sorted((group.codes or {}).items()):
        name = f"filtered{len(steps)}"
        steps.append(
            {
                "as": name,
                "input": source,
                "op": "filter",
                "where": {"column": role, "in": sorted(set(codes))},
            }
        )
        source = name
    if len(steps) > 20:
        raise Held("placement_error")
    return {"identity_version": 2, "inputs": {"base": base_id}, "steps": steps}
