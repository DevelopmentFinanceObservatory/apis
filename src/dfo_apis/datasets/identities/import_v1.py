"""Imports legacy references, placing them by the cutover taxonomy alone."""

import json
from collections.abc import Mapping
from typing import Final

from dfo_spec_kit import identity
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from dfo_apis.datasets.models.options import GroupbyOptions, fold_party_totals
from dfo_apis.stores.specs.definition import ENGINE_ROLES, ROLES, public_definition
from dfo_apis.stores.specs.derived import column_name
from dfo_apis.stores.specs.v2 import (
    Family,
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    import_v1_slots,
    project_v1,
    select_family,
)
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from dfo_data_tools.platform.vocabulary.roles import role_key_axis


class Reference(BaseModel):
    """One stored version 1 reference. `options_unknown` says it names a version whose rendering
    options no store states, so it may be a groupby or a party-totals cut."""

    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(min_length=1)
    source: str | None = None
    spec_id: str
    definition: dict | None
    options: dict = Field(default_factory=dict)
    options_unknown: bool = False
    graph_walk: bool = True
    rows_release: str | None = None
    derived_id: str | None = Field(default=None, pattern=r"^spec_[a-f0-9]{32}$")
    derived_rows_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    rows_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class Held(Exception):
    """A reference cannot be safely placed."""


def import_v1(ref: Reference, frozen: Taxonomy, rules: IdentityRules) -> dict:
    """The version 2 draft of a legacy definition, placed in one family of the frozen taxonomy.

    A slot only one admitting family's schema has names that family, following a version 1 source
    row, which states every property of its dataset. A definition no single family has is set aside
    as `placement_error`, never given a default family.
    """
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
        try:
            # A composite with a recorded anchor places as a fresh read of it does.
            family = select_family(doc, families, allow_composite=True)
        except identity.IdentityError as error:
            raise Held("placement_error") from error
        import_v1_slots(doc, family)
    return doc


_RULES: Final[LruMemo[tuple[int, int, frozenset[tuple[str, str]]], IdentityRules]] = LruMemo(1)
"""Keyed on object ids, which the cached rules keep alive. One entry, since a process imports under
one snapshot.
"""


def _import_rules(frozen: Taxonomy, working: Taxonomy, aliases: Mapping[str, str]) -> IdentityRules:
    key = (id(frozen), id(working), frozenset(aliases.items()))
    if (rules := _RULES.get(key)) is None:
        rules = IdentityRules(baseline=frozen, working=working, aliases=aliases)
        _RULES.put(key, rules)
    return rules


def import_base(
    ref: Reference, frozen: Taxonomy, working: Taxonomy, aliases: dict[str, str]
) -> bytes:
    """Return canonical bytes, including for diagnostic vectors outside registry coverage."""
    return import_under(ref, _import_rules(frozen, working, aliases))


def import_under(ref: Reference, rules: IdentityRules) -> bytes:
    draft = import_v1(ref, rules.baseline, rules)
    projection = canonical_projection(draft, rules=rules)
    doc = public_definition(projection)
    return canonicalize(doc, rules=rules)


# `canonical_projection` drops the member where the definition has no party it speaks of.
_PARTY_TOTALS = ("kept", "left_out")


def v2_ids(spec_id: str, definition: Mapping[str, object], rules: IdentityRules) -> frozenset[str]:
    """The version 2 ids of a version 1 definition, with party totals kept and, where possible, left
    out. An unpublishable definition has ids too, since a definition post accepts it.

    Raises:
        `Held`: The definition cannot be imported.
    """
    ref = Reference(key=spec_id, spec_id=spec_id, definition=dict(definition))
    try:
        base = import_base(ref, rules.baseline, rules.baseline, dict(rules.aliases))
    except identity.IdentityError as error:
        raise Held("placement_error") from error
    query = project_v1(definition, rules)

    def minted(family: Family | None, party_totals: str) -> str:
        doc = project_v1(definition, rules)
        doc["identity_version"] = 2
        doc["party_totals"] = party_totals
        if family is not None:
            import_v1_slots(doc, family)
        projection = canonical_projection(doc, rules=rules)
        return identity.mint_spec_id(canonicalize(public_definition(projection), rules=rules))

    families = {
        family.id: family
        for taxonomy in (rules.baseline, rules.working)
        for family in taxonomy.families_for(query["shape"])
    }
    chosen = families.get(json.loads(base).get("family"))
    return frozenset(
        {identity.mint_spec_id(base), *(minted(chosen, each) for each in _PARTY_TOTALS)}
    )


def import_publishable(ref: Reference, frozen: Taxonomy, aliases: dict[str, str]) -> bytes:
    """Raises:
    `Held`: `pinned_variable`, `no_family` or `placement_error`.
    """
    data = import_base(ref, frozen, frozen, aliases)
    stored = json.loads(data)
    if "variable" in stored["shape"]:
        raise Held("pinned_variable")
    if "family" not in stored:
        raise Held("no_family")
    return data


def grouped_definition(
    base_id: str, options: dict, *, aliases: Mapping[str, str] | None = None
) -> dict:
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
