"""Import legacy references using the cutover taxonomy alone for placement."""

from collections.abc import Mapping

from dfo_spec_kit import identity
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dfo_apis.datasets.identities.definition import ENGINE_ROLES, ROLES, public_definition
from dfo_apis.datasets.identities.derived import column_name
from dfo_apis.datasets.identities.v2 import (
    Family,
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    project_v1,
    provenance_refs,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, fold_party_totals
from dfo_data_tools.platform.vocabulary.roles import role_key_axis


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(min_length=1)
    source: str | None = None
    spec_id: str
    definition: dict | None
    options: dict = Field(default_factory=dict)
    graph_walk: bool = True
    rows_release: str | None = None
    derived_id: str | None = Field(default=None, pattern=r"^spec_[a-f0-9]{32}$")
    derived_rows_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    rows_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class Held(Exception):
    """A reference cannot be safely placed."""


def place(doc: dict, families: tuple[Family, ...]) -> Family:
    if refs := provenance_refs(doc):
        pinned = [
            family
            for family in families
            if all(family.members.get(ref, ref) in family.datasets for ref in refs)
        ]
        if len(pinned) != 1:
            raise Held("placement_error")
        return pinned[0]
    if len(families) == 1:
        return families[0]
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
    options = fold_party_totals(ref.options)
    if "party_totals" in options or not isinstance(
        options.get("without_party_totals", False), bool
    ):
        raise Held("placement_error")
    for role in doc["entities"]:
        if role in ROLES:
            continue
        # A graph role and a public axis cannot share a wire key.
        target = rules.aliases.get(role, role)
        if role in ENGINE_ROLES or target in ENGINE_ROLES or target in ROLES:
            raise Held("placement_error")
    if options.get("without_party_totals"):
        # A legacy cut also acts on implicit open axes of the built frame.
        known = set(doc.get("open_roles", [])) | {role_key_axis(role) for role in doc["entities"]}
        if not {"origin", "destination"} <= known:
            raise Held("placement_error")
    doc["identity_version"] = 2
    if doc.get("open_roles"):
        doc["party_totals"] = "left_out" if options.get("without_party_totals") else "kept"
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


def grouped_definition(
    base_id: str, options: dict, *, aliases: Mapping[str, str] | None = None
) -> dict:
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
    roles = {column_name(role, aliases or {}): role for role in group.by}
    if len(roles) != len(group.by):
        raise Held("placement_error")
    by = [
        {"role": name, "level": levels[role]} if role in levels else name
        for name, role in sorted(roles.items())
    ]
    steps = [{"as": "total", "input": "base", "op": "aggregate", "by": by, "operation": "sum"}]
    return {"identity_version": 2, "inputs": {"base": base_id}, "steps": steps}
