"""Pure dataset identity over a taxonomy and node aliases."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Set
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Annotated, Any, Self, cast
from unicodedata import category, normalize

from dfo_spec_kit import identity
from pydantic import (
    BaseModel,
    Field,
    SkipValidation,
    field_serializer,
    field_validator,
    model_validator,
)

from dfo_apis.stores.database.version_id import leaves_party_unstated
from dfo_apis.stores.specs.definition import (
    PARTIES,
    ROLES,
    engine_definition,
    public_definition,
)
from dfo_apis.stores.specs.derived import canonical_derived
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

IDENTITY_VERSION = 2
PARTY_TOTALS_DEFAULT = "left_out"
FIVE_TUPLE_FIELDS = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
UNRESOLVED_MEMBER = "<unresolved>"
"""How a five-tuple key writes a member the shape states as unresolved, such as a
`measurementDenominator` whose target the graph types only `ProvisionalNode`."""


def _refuse_bound_open_axes(projection: dict[str, object]) -> None:
    """Refuse a projection that binds a role in `entities` on the axis of one of its
    `open_roles`. The kit compares the two by key, and `entities` keys keep the caller's
    spelling, so `{"creditor": [...]}` beside an open `origin` passes it. A role is bound
    or open, and never both."""
    entities = cast("dict[str, object]", projection.get("entities", {}))
    open_roles = cast("list[str]", projection.get("open_roles", []))
    bound_axes = {role_key_axis(role) for role in entities}
    both = [axis for axis in open_roles if axis in bound_axes]
    if both:
        raise identity.IdentityError(
            "schema_violation",
            f"open_roles names {both[0]!r}, an axis entities binds a role on",
        )


class Family(BaseModel, frozen=True):
    id: str
    five_tuple: str
    properties: frozenset[str]
    datasets: frozenset[str]
    composite_sources: frozenset[str] = frozenset()
    members: Mapping[str, str] = Field(default_factory=dict, validate_default=True)
    invariants: Mapping[str, str] = Field(default_factory=dict, validate_default=True)
    dataset_invariants: Mapping[str, Mapping[str, str]] = Field(
        default_factory=dict, validate_default=True
    )
    key_sets: tuple[frozenset[str], ...] = ()
    opt_in: bool = False
    """Whether every dataset of the family is opt-in (`DatasetDeclaration.opt_in`): read
    only for a query naming it, or on a five-tuple no other family serves."""
    # The packaged taxonomy records tens of thousands of variables. Their maps are built
    # once (`Taxonomy.share_records`) and skip per-item validation.
    variables: Annotated[tuple[Mapping[str, str], ...], SkipValidation] = ()
    """The constraint values of each of the family's variables, by property, recorded where
    its five-tuple has several families. An election between those families reads them
    (`admitting_families`)."""
    expansions: Annotated[Mapping[str, tuple[str, ...]], SkipValidation] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    """The codes of `variables` a `value` or `set` binding of a broader code reads, by that
    code, from the code hierarchy of the release the taxonomy was built from."""

    def fixed_bindings(self, document: Mapping[str, Any]) -> Mapping[str, str]:
        """Only one known dataset can supply implicit bindings."""
        sources = {self.members.get(ref, ref) for ref in provenance_refs(document)}
        if len(sources) == 1 and sources <= self.datasets:
            return self.dataset_invariants.get(next(iter(sources)), self.invariants)
        return {}

    @field_validator("dataset_invariants")
    @classmethod
    def immutable_dataset_rules(
        cls, values: Mapping[str, Mapping[str, str]]
    ) -> Mapping[str, Mapping[str, str]]:
        return MappingProxyType(
            {key: MappingProxyType(dict(value)) for key, value in values.items()}
        )

    @field_serializer("dataset_invariants")
    def dump_dataset_rules(
        self, values: Mapping[str, Mapping[str, str]]
    ) -> dict[str, dict[str, str]]:
        return {key: dict(value) for key, value in values.items()}

    @field_validator("invariants", "members")
    @classmethod
    def immutable_rules(cls, values: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(values))

    @field_serializer("invariants", "members")
    def dump_invariants(self, values: Mapping[str, str]) -> dict[str, str]:
        return dict(values)

    @field_validator("variables", mode="before")
    @classmethod
    def immutable_variables(cls, values: Any) -> tuple[Mapping[str, str], ...]:
        return tuple(
            value if isinstance(value, MappingProxyType) else MappingProxyType(dict(value))
            for value in values
        )

    @field_validator("expansions", mode="before")
    @classmethod
    def immutable_expansions(cls, values: Any) -> Mapping[str, tuple[str, ...]]:
        if isinstance(values, MappingProxyType):
            return values
        return MappingProxyType({code: tuple(read) for code, read in values.items()})

    @field_serializer("expansions")
    def dump_expansions(self, values: Mapping[str, tuple[str, ...]]) -> dict[str, list[str]]:
        return {code: sorted(read) for code, read in values.items()}

    @field_serializer("variables")
    def dump_variables(self, values: tuple[Mapping[str, str], ...]) -> list[dict[str, str]]:
        return [dict(value) for value in values]


class Taxonomy(BaseModel, frozen=True):
    release: str | None = None
    content_hash: str | None = None
    catalogue_build: str | None = None
    """The origin catalogue build whose variables joined the release's code index."""
    families: tuple[Family, ...]

    @model_validator(mode="before")
    @classmethod
    def share_records(cls, data: Any) -> Any:
        """Read the stored form, which lists every variable's constraint map once
        (`variables`) and every broader code's reading once (`expansions`), with every
        family naming its variables by position in that list."""
        if not isinstance(data, dict) or "variables" not in data:
            return data
        table = [MappingProxyType(values) for values in data["variables"]]
        expansions = MappingProxyType(
            {code: tuple(read) for code, read in data.get("expansions", {}).items()}
        )
        families = [
            {**family, "variables": tuple(table[i] for i in family["variables"])}
            | {"expansions": expansions}
            if "variables" in family
            else family
            for family in data["families"]
        ]
        rest = {key: value for key, value in data.items() if key not in ("variables", "expansions")}
        return {**rest, "families": families}

    @model_validator(mode="after")
    def validate_families(self) -> Self:
        if len({family.id for family in self.families}) != len(self.families):
            raise ValueError("Family ids must be unique")
        for family in self.families:
            if not family.id or family.five_tuple.count("|") != 4:
                raise ValueError("Expected a family id and five-tuple")
            if not set(family.members.values()) <= family.datasets:
                raise ValueError("A provenance must belong to a declared dataset")
            if family.dataset_invariants and (
                family.invariants
                or family.dataset_invariants.keys() != family.datasets
                or any(
                    not values.keys() <= family.properties
                    for values in family.dataset_invariants.values()
                )
            ):
                raise ValueError("Invalid dataset-specific invariants")
            if (
                not family.invariants.keys() <= family.properties
                or any(not keys <= family.properties for keys in family.key_sets)
                or any(not values.keys() <= family.properties for values in family.variables)
            ):
                raise ValueError("Family rules refer to undeclared properties")
        return self

    def check_extension(self, frozen: Taxonomy) -> None:
        """Confirm that additions preserve existing placements and invariants. A family may gain
        members and datasets and keeps all it has."""
        by_id = {family.id: family for family in self.families}
        for old in frozen.families:
            current = by_id.get(old.id)
            if (
                current is None
                or current.five_tuple != old.five_tuple
                or not old.members.items() <= current.members.items()
                # A new member could omit an explicit binding from a stored id, including
                # when several provenances now resolve to the same dataset.
                or (
                    current.members != old.members
                    and (
                        old.invariants
                        or old.dataset_invariants
                        or (current.members.keys() - old.members.keys()) & old.datasets
                    )
                )
                or current.dataset_invariants != old.dataset_invariants
                or current.invariants != old.invariants
                or current.composite_sources != old.composite_sources
                or not old.datasets <= current.datasets
                # A dataset joins only a family no stored id takes a fixed binding from, such
                # as the family of undeclared rows a later release's base provenance joins.
                or (
                    current.datasets != old.datasets
                    and (
                        old.invariants
                        or old.dataset_invariants
                        or current.opt_in != old.opt_in
                        or (current.datasets - old.datasets) & old.members.keys()
                    )
                )
                or not old.properties <= current.properties
                or not set(old.key_sets) <= set(current.key_sets)
                or (
                    old.variables != current.variables
                    and not _variable_keys(old) <= _variable_keys(current)
                )
            ):
                raise ValueError(f"Taxonomy rewrites family {old.id}")

    def families_for(self, shape: Mapping[str, Any]) -> tuple[Family, ...]:
        """Find the families of a normalised shape."""
        if shape["kind"] == "stat_var":
            return ()
        values = []
        for field in FIVE_TUPLE_FIELDS:
            value = shape.get(field)
            if isinstance(value, dict):
                value = value.get("ref", UNRESOLVED_MEMBER)
            if value and "|" in value:
                raise _invalid("Ambiguous five-tuple member")
            values.append(value or "")
        key = "|".join(values)
        grouped, by_five_tuple = self._by_five_tuple
        if grouped is not self.families:
            # `model_copy` keeps the cached value of the taxonomy it copies.
            by_five_tuple = _by_five_tuple(self.families)
        return by_five_tuple.get(key, ())

    @cached_property
    def _by_five_tuple(self) -> tuple[tuple[Family, ...], Mapping[str, tuple[Family, ...]]]:
        """The families, and the same by their five-tuple."""
        return self.families, _by_five_tuple(self.families)


def _by_five_tuple(families: tuple[Family, ...]) -> Mapping[str, tuple[Family, ...]]:
    found: dict[str, tuple[Family, ...]] = {}
    for family in families:
        found[family.five_tuple] = (*found.get(family.five_tuple, ()), family)
    return found


def _publishes(family: Family, ref: str) -> bool:
    return family.members.get(ref, ref) in family.datasets


def _serves(family: Family, sources: Collection[str], near_family: Collection[str]) -> bool:
    """Whether `family` publishes every one of `sources` and any of `near_family`."""
    return all(_publishes(family, ref) for ref in sources) and (
        not near_family or any(_publishes(family, ref) for ref in near_family)
    )


def unpublished_sources(families: Collection[Family], sources: Iterable[str]) -> frozenset[str]:
    """The `sources` none of `families` publishes."""
    return frozenset(ref for ref in sources if not any(_publishes(f, ref) for f in families))


def _variable_keys(family: Family) -> set[tuple[tuple[str, str], ...]]:
    return {tuple(sorted(values.items())) for values in family.variables}


def _invalid(message: str) -> identity.IdentityError:
    return identity.IdentityError("schema_violation", message)


class FamilyUnplaced(identity.IdentityError):
    """A definition's five-tuple has families, and no single one holds what it reads.

    A question's part answers no_data `facet_not_available`. Any other search request answers
    that code as a 422, with `detail`, or naming the pin where it pins a source."""

    detail = "No one dataset holds all this answer reads. Name one source and ask again."

    def __init__(self, message: str) -> None:
        super().__init__("schema_violation", message)


@dataclass(frozen=True, kw_only=True)
class IdentityRules:
    """Bind the working taxonomy to the last accepted release before any id is minted."""

    baseline: Taxonomy
    working: Taxonomy
    aliases: Mapping[str, str]
    import_digest: str = ""
    """The SHA-256 of what an import reads beside the definition: the parsed cutover taxonomy
    and the role aliases (`runtime.import_digest`), so two imports with one digest place every
    definition alike. Empty for rules built from objects rather than packaged files."""

    @cached_property
    def recorded_codes(self) -> Mapping[str, frozenset[str]]:
        """The codes of the variables that the working taxonomy records, by property."""
        found: dict[str, set[str]] = {}
        for variable in {
            id(each): each for one in self.working.families for each in one.variables
        }.values():
            for prop, code in variable.items():
                found.setdefault(prop, set()).add(code)
        return MappingProxyType({prop: frozenset(codes) for prop, codes in found.items()})

    def mint_families(
        self,
        document: Mapping[str, Any],
        *,
        sources: Collection[str] = (),
        near_family: Collection[str] = (),
    ) -> tuple[Family, ...]:
        """Keep cutover elections, including ambiguous ones, for a family that serves the read.

        `sources` are the datasets an engine read the variables of `document` from, where
        the caller knows them. A family serves them when it publishes every one.
        `near_family` are the datasets of a base or sibling family the document derives
        from: a family serves them when it publishes any. A document binding no provenance
        that no cutover family serves reads a source unknown at cutover, as one binding it
        does."""
        shape = document["shape"]
        frozen = self.baseline.families_for(shape)
        if refs := provenance_refs(document):
            known = any(
                refs <= family.composite_sources
                or all(family.members.get(ref, ref) in family.datasets for ref in refs)
                for family in frozen
            )
        else:
            known = not (sources or near_family) or any(
                _serves(family, sources, near_family) for family in frozen
            )
        if frozen and known:
            return frozen
        # A new tuple or a source unknown at cutover has no prior placement.
        return self.working.families_for(shape)

    def __post_init__(self) -> None:
        self.working.check_extension(self.baseline)
        aliases = dict(self.aliases)
        if any(
            not isinstance(value, str) or not value or normalize("NFC", value) != value
            for value in (*aliases, *aliases.values())
        ):
            raise _invalid("Node names must be nonempty NFC strings")
        if aliases.keys() & set(aliases.values()):
            raise _invalid("Aliases must point directly to first names")
        # Lookup follows aliases, so the taxonomy must use first names too.
        if aliases:
            for family in self.working.families:
                names = {
                    *family.five_tuple.split("|"),
                    *family.properties,
                    *family.datasets,
                    *family.composite_sources,
                    *family.members,
                    *family.invariants.values(),
                    *(
                        ref
                        for fixed in family.dataset_invariants.values()
                        for ref in fixed.values()
                    ),
                }
                if names & aliases.keys():
                    raise _invalid(f"Taxonomy family {family.id!r} contains a later node name")
        object.__setattr__(self, "aliases", MappingProxyType(aliases))


def _alias_ref_fields(binding: dict, aliases: Mapping[str, str]) -> None:
    if isinstance(ref := binding.get("ref"), str):
        binding["ref"] = aliases.get(ref, ref)
    if "refs" in binding:
        binding["refs"] = [aliases.get(ref, ref) for ref in binding["refs"]]


def project_v1(definition: object, rules: IdentityRules) -> dict:
    """Validate the structure and normalise node refs against their first names."""
    aliases = rules.aliases
    projection = identity.build_projection(definition)
    if aliases:
        shape = projection["shape"]
        for field in (*FIVE_TUPLE_FIELDS, "id"):
            value = shape.get(field)
            if isinstance(value, str):
                shape[field] = aliases.get(value, value)
            elif isinstance(value, dict):
                _alias_ref_fields(value, aliases)
        for slot in projection["slots"]:
            prop = slot["property"]
            slot["property"] = aliases.get(prop, prop)
            _alias_ref_fields(slot["binding"], aliases)
        for binding in projection.get("facets", {}).values():
            _alias_ref_fields(binding, aliases)
        for role, refs in projection["entities"].items():
            projection["entities"][role] = [aliases.get(ref, ref) for ref in refs]
        projection = identity.build_projection(projection)
    _refuse_bound_open_axes(projection)
    return projection


def provenance_refs(definition: Mapping[str, Any]) -> frozenset[str]:
    binding = definition.get("facets", {}).get("provenance", {})
    if isinstance(ref := binding.get("ref"), str):
        return frozenset({ref})
    return frozenset(binding.get("refs", ()))


def _admits(
    doc: Mapping[str, Any], expansions: Mapping[str, Collection[str]]
) -> Callable[[Mapping[str, str]], bool]:
    """Whether the legacy query `doc` admits a variable, asked by its constraint map."""
    keys = {slot["property"] for slot in doc["slots"]}
    allowed: dict[str, set[str]] = {}
    for slot in doc["slots"]:
        binding = slot["binding"]
        match binding["state"]:
            case "exact":
                allowed[slot["property"]] = {binding["ref"]}
            case "value" | "set":
                refs = binding.get("refs") or [binding["ref"]]
                allowed[slot["property"]] = {
                    code for ref in refs for code in (ref, *expansions.get(ref, ()))
                }

    def admits(values: Mapping[str, str]) -> bool:
        return values.keys() <= keys and all(
            values.get(prop) in codes for prop, codes in allowed.items()
        )

    return admits


def admitted_variables(
    doc: Mapping[str, Any],
    variables: Iterable[Mapping[str, str]],
    expansions: Mapping[str, Collection[str]],
) -> tuple[Mapping[str, str], ...]:
    """The constraint maps of `variables` the legacy query `doc` admits.

    A legacy query admits a variable whose constraint properties are all among its slots,
    bound or unbound, and whose value on every bound slot is one the slot reads. That is the code
    itself for an `exact` binding, and the code and the codes beneath it (`expansions`, as
    `Family.expansions` records them) for a `value` or `set` binding. A property the query
    omits excludes every variable that has it."""
    return tuple(filter(_admits(doc, expansions), variables))


def admitting_families(doc: Mapping[str, Any], families: tuple[Family, ...]) -> tuple[Family, ...]:
    """The families of `families` publishing a variable the legacy query `doc` admits
    (`admitted_variables`)."""
    return tuple(
        family for family in families if any(map(_admits(doc, family.expansions), family.variables))
    )


def _pinned(families: tuple[Family, ...], refs: frozenset[str]) -> tuple[Family, ...]:
    return tuple(
        family
        for family in families
        if all(family.members.get(ref, ref) in family.datasets for ref in refs)
    )


def select_family(
    doc: dict,
    families: tuple[Family, ...],
    *,
    allow_composite: bool = False,
    sources: frozenset[str] = frozenset(),
    near_family: frozenset[str] = frozenset(),
) -> Family:
    """The family of the variables the legacy query `doc` reads among its five-tuple's
    `families`.

    A provenance the query binds keeps the families publishing it, and one no family
    publishes, such as a composite outside `allow_composite`, places nothing. Otherwise
    `sources`, the datasets an engine read the query's variables from, keep the families
    publishing every one of them, and none doing so is an error. `near_family`, the datasets
    of the family the query derives from, keep the families publishing any of them, when
    some do. Among several, the family publishing every variable
    the query admits (`admitting_families`) is elected. Where several admit it, a slot of the
    query, bound or unbound, that only one admitting family's schema has names that family
    (`_named_by_slots`). That follows a version 1 source row, which states every property of the dataset it
    reads. Slots naming several families place nothing. With no such slot, an opt-in family
    (`Family.opt_in`) a query naming no provenance admits beside another is left out. Raises
    `FamilyUnplaced` when the admitted variables fall in several families or in none."""
    if refs := provenance_refs(doc):
        # A composite chooses its anchor family without inheriting the table's invariants.
        # One with no single anchor, an unverified composite, places nothing.
        if allow_composite and len(refs) == 1:
            anchors = [family for family in families if refs <= family.composite_sources]
            if len(anchors) == 1:
                return anchors[0]
        families = _pinned(families, refs)
        if not families:
            raise FamilyUnplaced("Ambiguous family")
    elif sources or near_family:
        read = tuple(family for family in families if _serves(family, sources, near_family))
        if sources and not read:
            raise FamilyUnplaced("No family serves every source of the read")
        families = read or families
    if len(families) == 1:
        return families[0]
    if any(family.variables for family in families):
        admitted = admitting_families(doc, families)
        if len(admitted) > 1 and (named := _named_by_slots(doc, admitted)):
            if len(named) != 1:
                raise FamilyUnplaced("Ambiguous family")
            return named[0]
        if not refs:
            # Version 1 reads an opt-in dataset only when named, or where no other serves.
            admitted = tuple(family for family in admitted if not family.opt_in) or admitted
        if len(admitted) != 1:
            raise FamilyUnplaced("Ambiguous family")
        return admitted[0]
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
        raise FamilyUnplaced("Ambiguous family")
    return smallest[0]


def _named_by_slots(doc: Mapping[str, Any], families: tuple[Family, ...]) -> tuple[Family, ...]:
    """The families of `families` whose schema alone, among them, has a property the
    query `doc` states a slot for, bound or unbound."""
    stated = {slot["property"] for slot in doc["slots"]}
    return tuple(
        family
        for family in families
        if any(
            prop in family.properties
            and not any(prop in other.properties for other in families if other is not family)
            for prop in stated
        )
    )


def import_v1_slots(doc: dict, family: Family) -> None:
    """Translate a legacy member query once, before applying sparse v2 rules."""
    doc["family"] = family.id
    missing = family.properties - {slot["property"] for slot in doc["slots"]}
    doc["slots"].extend(
        {"property": prop, "binding": {"state": "absent"}} for prop in sorted(missing)
    )


def _v1_input(definition: Mapping[str, Any]) -> tuple[dict, list[str]]:
    """Encode absent as temporary unbound entries so validation sees every slot."""
    v1 = dict(definition, identity_version=identity.IDENTITY_VERSION)
    v1.pop("family", None)
    v1.pop("party_totals", None)
    absent = []
    slots = v1.get("slots")
    if isinstance(slots, list):
        v1["slots"] = []
        for slot in slots:
            if (
                isinstance(slot, dict)
                and isinstance(binding := slot.get("binding"), dict)
                and binding.get("state") == "absent"
            ):
                if binding.keys() != {"state"} or not isinstance(prop := slot.get("property"), str):
                    raise _invalid("An absent slot must name a property and have only state")
                absent.append(prop)
                slot = {**slot, "binding": {"state": "unbound"}}
            v1["slots"].append(slot)
    return v1, absent


def canonical_projection(
    definition: Mapping[str, Any], *, rules: IdentityRules, choose_family: bool = False
) -> dict:
    """Validate and serialise a v2 base definition. Omitted family properties are unbound."""
    if (
        type(definition.get("identity_version")) is not int
        or definition["identity_version"] != IDENTITY_VERSION
    ):
        raise identity.IdentityError("unsupported_identity_version", "Expected identity version 2")
    taxonomy, aliases = rules.working, rules.aliases
    v1, absent_input = _v1_input(definition)
    projection = project_v1(v1, rules)
    projection["identity_version"] = IDENTITY_VERSION
    # Fresh requests still have the unbound slot keys needed to distinguish families.
    if choose_family and "family" not in definition:
        families = rules.mint_families(projection)
        if families:
            definition = dict(
                definition, family=select_family(projection, families, allow_composite=True).id
            )
    # The v1 projection validates and NFC-normalises every property. Match on those
    # normalised names after its duplicate check, including alias-induced duplicates.
    nfc_absent = [normalize("NFC", prop) for prop in absent_input]
    absent = {aliases.get(prop, prop) for prop in nfc_absent}
    slots: list[dict[str, Any]] = []
    for slot in projection["slots"]:
        if slot["property"] in absent:
            slots.append({"property": slot["property"], "binding": {"state": "absent"}})
        elif slot["binding"]["state"] != "unbound":
            slots.append(slot)

    if "family" in definition:
        family_id = definition["family"]
        families = taxonomy.families_for(projection["shape"])
        family = next((candidate for candidate in families if candidate.id == family_id), None)
        if family is None:
            raise _invalid(f"Unknown family {family_id!r} for this shape")
        _refuse_outside({slot["property"] for slot in slots}, family)
        projection["family"] = family.id
        if fixed := family.fixed_bindings(projection):
            slots = [
                slot
                for slot in slots
                if not (
                    slot["binding"]["state"] in {"value", "exact"}
                    and fixed.get(slot["property"]) == slot["binding"]["ref"]
                )
            ]
    projection["slots"] = slots

    totals = definition.get("party_totals", PARTY_TOTALS_DEFAULT)
    if totals not in ("kept", "left_out"):
        raise _invalid("party_totals must be kept or left_out")
    if projection.get("open_roles"):
        projection["party_totals"] = totals
    elif definition.get("party_totals") == "left_out" and leaves_party_unstated(
        public_definition(projection)
    ):
        # Stated only where it changes the rows, so a definition that omits it keeps its id.
        projection["party_totals"] = totals
    return projection


def _refuse_outside(properties: Set[str], family: Family) -> None:
    if outside := properties - family.properties:
        # A posted identity's property names are the caller's text, and logs hold this message.
        raise _invalid(f"Slot properties outside family {family.id!r}: {len(outside)}")


def check_posted_slots(definition: Mapping[str, Any], *, rules: IdentityRules) -> None:
    """Refuse a slot the posted `definition` states outside its family, an unbound one
    included. `canonical_projection`, which must accept `definition` first, leaves unbound
    slots out, since an omitted family property is unbound.

    A definition naming no family is refused for an unbound slot on a property no family of
    its shape declares, or no family at all where its shape has none. No stored definition
    is, since its canonical form holds no unbound slot. Its other slots are left to the read,
    which a stored definition may state."""
    family_id = definition.get("family")
    stated = {
        normalize("NFC", slot["property"])
        for slot in definition["slots"]
        if family_id is not None or slot["binding"]["state"] == "unbound"
    }
    properties = {rules.aliases.get(prop, prop) for prop in stated}
    if family_id is not None:
        family = next(family for family in rules.working.families if family.id == family_id)
        _refuse_outside(properties, family)
    elif properties:
        families = rules.working.families_for(definition["shape"]) or rules.working.families
        if outside := properties.difference(*(family.properties for family in families)):
            raise _invalid(f"Unbound slot properties outside every family: {len(outside)}")


def _role_dcid(value: str) -> str:
    """Apply the identity core's bare DCID grammar before and after alias resolution."""
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise _invalid("Invalid role name")
    name = normalize("NFC", value)
    if len(name) > 1024 or any(
        char == ":" or char.isspace() or category(char) in {"Cc", "Cf", "Cs"} for char in name
    ):
        raise _invalid("Invalid role name")
    return name


def _role_names(document: dict, rules: IdentityRules) -> dict:
    """Resolve aliases before separating graph properties from party axes."""

    def resolve(name: str, *, opened: bool) -> str:
        name = _role_dcid(name)
        if name in ROLES:
            raise _invalid("Use public role names")
        # Public axis names are grammar tokens. A bound graph role, unlike
        # an open direction, selects that exact declared role.
        if name in ROLES.values():
            return name
        name = _role_dcid(rules.aliases.get(name, name))
        if name in ROLES:
            return ROLES[name]
        axis = role_key_axis(name) if opened else None
        return ROLES[axis] if axis else name

    result = dict(document)
    if isinstance(opened := document.get("open_roles"), list):
        if len(opened) > 16:
            raise _invalid("At most 16 open roles are allowed")
        result["open_roles"] = sorted({resolve(role, opened=True) for role in opened})
    if isinstance(bound := document.get("roles"), dict):
        result["roles"] = {resolve(role, opened=False): refs for role, refs in bound.items()}
        if len(result["roles"]) != len(bound):
            raise _invalid("Several bindings name the same role")
    return result


def canonicalize(definition: Mapping[str, Any], *, rules: IdentityRules) -> bytes:
    """Return RFC 8785 bytes for a public definition."""
    if (
        not isinstance(definition, dict)
        or type(definition.get("identity_version")) is not int
        or definition["identity_version"] != 2
    ):
        raise _invalid("Expected identity version 2")
    if any(not isinstance(key, str) for key in definition):
        raise _invalid("Invalid key")
    if "inputs" in definition or "steps" in definition:
        return canonical_derived(definition, aliases=rules.aliases)
    unbound_provenance = definition.get("facets")
    null_provenance = (
        isinstance(unbound_provenance, dict) and unbound_provenance.get("provenance", False) is None
    )
    definition = _role_names(definition, rules)
    internal = engine_definition(definition)
    if internal["shape"]["kind"] == "stat_var" and definition.get("open_roles"):
        raise _invalid("Pinned variables cannot have open roles")
    if null_provenance:
        # The v1 validator only accepts null for measurement method and unit.
        del internal["facets"]["provenance"]
    # Check before family invariants remove fixed slots. A null slot stays unbound.
    opened = set(definition.get("open_roles", []))
    for slot in internal["slots"]:
        if slot["binding"]["state"] == "unbound":
            continue
        if not isinstance(slot["property"], str):
            raise _invalid("A slot must name a property")
        prop = normalize("NFC", slot["property"])
        prop = rules.aliases.get(prop, prop)
        axis = role_key_axis(prop)
        if prop in opened or ROLES.get(prop) in opened or (axis and ROLES[axis] in opened):
            raise _invalid("An open role cannot also be constrained by a slot")
    projection = canonical_projection(internal, rules=rules)
    result = public_definition(projection)
    if null_provenance:
        result.setdefault("facets", {})["provenance"] = None
    extra = opened - PARTIES
    if extra:
        if extra & result.get("roles", {}).keys():
            raise _invalid("Invalid or bound open role")
        result["open_roles"] = sorted(extra | set(result.get("open_roles", [])))
    try:
        return identity.canonicalize(result)
    except (ValueError, UnicodeError) as error:
        raise _invalid("Invalid JSON in definition") from error


def prepare_definition(
    definition: Mapping[str, Any],
    *,
    rules: IdentityRules,
    supplied_id: str | None = None,
) -> tuple[str, bytes]:
    """Apply the family requirement for new definitions, or verify a restored id."""
    canonical = canonicalize(definition, rules=rules)
    dataset_id = identity.mint_spec_id(canonical)
    if supplied_id is not None:
        if supplied_id != dataset_id:
            raise _invalid("The stated id does not match the definition")
    elif "shape" in definition and "family" not in definition:
        document = json.loads(canonical)
        families = rules.working.families_for(engine_definition(document)["shape"])
        if families:
            raise _invalid(f"Choose a family: {sorted(family.id for family in families)!r}")
    return dataset_id, canonical
