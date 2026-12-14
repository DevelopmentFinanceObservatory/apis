"""Import legacy references using the cutover taxonomy alone for placement."""

from dfo_spec_kit import identity
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dfo_apis.datasets.wire.models.mint import GroupbyOptions
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.v2 import (
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    project_v1,
    select_family,
)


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


def import_v1(ref: Reference, frozen: Taxonomy, rules: IdentityRules) -> dict:
    """Infer absent properties once, using the frozen family."""
    if ref.definition is None or identity.spec_id_from_value(ref.definition) != ref.spec_id:
        raise Held("placement_error")
    doc = project_v1(ref.definition, rules)
    if not isinstance(ref.options.get("without_party_totals", False), bool):
        raise Held("placement_error")
    if ref.options.get("without_party_totals") and not doc.get("open_roles"):
        # Older renderers also cut totals based on unbound frame columns.
        # Without the axes we cannot prove which rows the option excluded.
        raise Held("placement_error")
    doc["identity_version"] = 2
    if doc.get("open_roles"):
        doc["party_totals"] = "left_out" if ref.options.get("without_party_totals") else "kept"
    families = frozen.families_for(doc["shape"])
    if families:
        try:
            family = select_family(doc, families)
        except identity.IdentityError as error:
            raise Held("placement_error") from error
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
    """Translate a legacy sum when a single aggregate preserves its checks."""
    try:
        group = GroupbyOptions.model_validate(options)
    except ValidationError as error:
        raise Held("placement_error") from error
    if group.codes:
        # v1 filters after level rollup but before checking the sums. A
        # filter on the aggregate output would check discarded groups too.
        raise Held("placement_error")
    levels = group.levels or {}
    by = [
        {"role": role, "level": levels[role]} if role in levels else role
        for role in sorted(group.by)
    ]
    steps = [{"as": "total", "input": "base", "op": "aggregate", "by": by, "operation": "sum"}]
    return {"identity_version": 2, "inputs": {"base": base_id}, "steps": steps}
