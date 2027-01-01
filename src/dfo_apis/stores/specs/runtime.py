"""Select the identity domain for new mints. Existing documents keep their version."""

import gzip
import hashlib
import json
import logging
from collections.abc import Callable, Collection, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import rfc8785
from dfo_spec_kit import identity
from pydantic import TypeAdapter
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.stores.specs.definition import (
    ENGINE_ROLES,
    PARTIES,
    ROLES,
    SHAPE_FIELDS,
    engine_definition,
    public_definition,
)
from dfo_apis.stores.specs.v2 import (
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    check_posted_slots,
    import_v1_slots,
    project_v1,
    select_family,
    unpublished_sources,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CODE_SYSTEMS,
    COMPOSITES,
    DATASETS,
    IDS,
)
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

logger = logging.getLogger(__name__)

_PARTY_DATASETS = frozenset({*(dataset.id for dataset in DATASETS), IDS})
"""The datasets whose every variable is observed between parties and none at a place."""
_CODE_SYSTEMS = {system.code_system: system for system in CODE_SYSTEMS}
_COMPOSED_OF = {
    composite.provenance: frozenset(component.dataset for component in composite.components)
    for composite in COMPOSITES
}
"""The datasets each composite provenance reads, which its family does not all name."""


class IdentitySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")
    v2_identity: bool = False


@cache
def opens_new_definitions() -> bool:
    """Whether `DFO_V2_IDENTITY` is on, which is fixed for the lifetime of the process. It opens
    the two doors that store new version 2 definitions: route 5
    (`dfo_apis.v2.mount.build_v2_app`), and route 4 for a question or parts
    (`dfo_apis.v2.answer.route`). A stored one is read, built and refreshed whatever it says, and
    `/api` takes version 1 alone (`identity.posted_identity`). The version an answer issues is
    stated by its surface."""
    return IdentitySettings().v2_identity


@cache
def runtime_rules() -> IdentityRules:
    """Load only release artefacts packaged with the service. Never fall back to fixtures."""
    return load_rules(Path(__file__).with_name("taxonomy"))


TAXONOMY_FILES = ("cutover.json.gz", "working.json.gz")
"""The files of the gzipped cutover snapshot and the working taxonomy."""


def import_digest(taxonomy: Taxonomy, aliases: Mapping[str, str]) -> str:
    """The import digest of a cutover `taxonomy` and role `aliases`. It is the SHA-256 over the
    SHA-256 of the RFC 8785 encoding of the parsed taxonomy, with every set in it as a list sorted
    by its members' encodings. The same is taken of the aliases. It reads the parsed models, so the
    fields the taxonomy model drops, such as the exporting commit, leave it, and so do a gzip
    header's timestamp and the process's hash seed."""
    taxonomy_bytes = rfc8785.dumps(_sorted_sets(taxonomy.model_dump()))
    digest = hashlib.sha256(hashlib.sha256(taxonomy_bytes).digest())
    digest.update(hashlib.sha256(rfc8785.dumps(dict(aliases))).digest())
    return digest.hexdigest()


def _sorted_sets(value: Any) -> Any:
    """`value` with every set a list in the order of its members' RFC 8785 encodings."""
    if isinstance(value, Mapping):
        return {key: _sorted_sets(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_sorted_sets(item) for item in value), key=rfc8785.dumps)
    if isinstance(value, (list, tuple)):
        return [_sorted_sets(item) for item in value]
    return value


def load_rules(directory: Path) -> IdentityRules:
    """The identity rules of the taxonomy files in `directory`, with the `import_digest` of the
    cutover taxonomy and the aliases."""
    cutover, current = (gzip.decompress((directory / name).read_bytes()) for name in TAXONOMY_FILES)
    baseline = Taxonomy.model_validate_json(cutover)
    # Until the working taxonomy first grows, both files contain the same bytes.
    working = baseline if current == cutover else Taxonomy.model_validate_json(current)
    aliases = TypeAdapter(dict[str, str]).validate_json((directory / "aliases.json").read_bytes())
    return IdentityRules(
        baseline=baseline,
        working=working,
        aliases=aliases,
        import_digest=import_digest(baseline, aliases),
    )


def enabled_rules() -> IdentityRules:
    """The identity rules in force, the packaged ones (`runtime_rules`)."""
    return runtime_rules()


def unread_members(document: Mapping[str, Any]) -> tuple[str, ...]:
    """The members of the public base definition `document` that the engine projection cannot
    hold, so no version of it builds: `open_roles` for an open role other than provider and
    recipient, `roles/<role>` for a bound role that is neither public nor a graph role of a
    flow, and `facets/provenance` for a null provenance."""
    unread = [
        f"roles/{role}"
        for role in document.get("roles", ())
        if role not in ENGINE_ROLES and role_key_axis(role) is None
    ]
    if set(document.get("open_roles", ())) - PARTIES:
        unread.append("open_roles")
    if document.get("facets", {}).get("provenance", False) is None:
        unread.append("facets/provenance")
    return tuple(unread)


def holds_every_place(
    document: Mapping[str, Any], *, between_parties: Callable[[str], bool]
) -> bool:
    """Whether the public base definition `document` reads every place its data covers: it
    names no role, bound or open, and what it measures is observed at places. A measure is not
    where a family of it is published by datasets of flows between parties alone
    (`_PARTY_DATASETS`), or by those alone among the provenances the definition names. A
    definition naming a variable states no measure, so `between_parties` answers for it.

    The build of such a definition reads the countries with data alone where the full list of
    places is too large or cannot be read (`dfo_data_tools.materialise.reads.place_scope`), and
    its version says so in a `coverage_below_scope` warning."""
    shape = document.get("shape")
    if not shape or document.get("roles") or document.get("open_roles"):
        return False
    if "variable" in shape:
        return not between_parties(shape["variable"])
    measure = {key: shape[name] for key, name in SHAPE_FIELDS.items() if name in shape}
    families = enabled_rules().working.families_for({"kind": "statvar_schema", **measure})
    stated = document.get("family")
    provenance = document.get("facets", {}).get("provenance")
    named = frozenset(provenance["set"] if isinstance(provenance, dict) else [provenance])
    return not any(
        family.datasets and (family.datasets & named or family.datasets) <= _PARTY_DATASETS
        for family in families
        if stated is None or family.id == stated
    )


def left_out_codes(document: Mapping[str, Any]) -> tuple[frozenset[str], frozenset[str]]:
    """The code columns the public base definition `document` leaves out, whose every code its rows
    therefore hold: those whose codes add up to its total, and the rest.

    The codes of a column add up to the total where its code system is `summable` and every dataset
    read states the column on every variable (`declared_by_every_statvar_of`). A variable with no
    code would be a part of the total that no code shows. A definition naming a variable leaves
    nothing out. Where it names no family, a column must pass in each family of its measure that has
    the slots it states."""
    shape = document.get("shape")
    if not shape or "variable" in shape:
        return frozenset(), frozenset()
    measure = {key: shape[name] for key, name in SHAPE_FIELDS.items() if name in shape}
    stated = document.get("family")
    slots = shape.get("slots", {})
    families = [
        family
        for family in enabled_rules().working.families_for({"kind": "statvar_schema", **measure})
        if (family.id == stated if stated else slots.keys() <= {*family.properties})
    ]
    if not families:
        return frozenset(), frozenset()
    provenance = document.get("facets", {}).get("provenance")
    named = provenance["set"] if isinstance(provenance, dict) else [provenance]
    datasets = frozenset().union(
        *(family.datasets for family in families), *(_COMPOSED_OF.get(ref, ()) for ref in named)
    )
    bound = {slot for slot, binding in slots.items() if binding is not None}
    columns = frozenset.union(*(frozenset(family.properties) for family in families)) - bound
    systems = {column: _CODE_SYSTEMS[column] for column in columns & _CODE_SYSTEMS.keys()}
    adding_up = frozenset(
        column
        for column, system in systems.items()
        if datasets
        and system.summable
        and datasets <= {*system.declared_by_every_statvar_of}
        and all(column in family.properties for family in families)
    )
    return adding_up, frozenset(systems) - adding_up


def bound_codes(document: Mapping[str, Any]) -> dict[str, frozenset[str]]:
    """The codes that the public base definition `document` binds each code column to. Its rows hold
    each of them with the codes below it (`CodeIndex.expansion`). A column bound to a code without
    those below it (`exact`), or to none (`absent`), has nothing to break down and is left out."""
    slots = (document.get("shape") or {}).get("slots", {})
    return {
        slot: frozenset(binding["set"] if isinstance(binding, dict) else [binding])
        for slot, binding in slots.items()
        if binding is not None
        and slot in _CODE_SYSTEMS
        and not (isinstance(binding, dict) and "set" not in binding)
    }


def is_summable(column: str) -> bool:
    """Whether the codes of the code column `column` add up, by its code system's declaration."""
    return _CODE_SYSTEMS[column].summable


def member_query(document: Mapping[str, Any]) -> MemberQuery:
    """What the base definition `document`, at either identity version, asks of the data. A version 2
    one states its family, which binds the columns the definition leaves out: to the value its
    source fixes, or open. It is never hashed.

    Raises:
        IdentityError: the working taxonomy has no family `document` names for its shape.
    """
    if document.get("identity_version") != 2:
        return MemberQuery(document)
    query: dict[str, Any] = dict(document, identity_version=identity.IDENTITY_VERSION)
    query.pop("party_totals", None)
    family_id = query.pop("family", None)
    slots = {slot["property"]: slot for slot in query["slots"]}
    if family_id is not None:
        families = enabled_rules().working.families_for(query["shape"])
        family = next((f for f in families if f.id == family_id), None)
        if family is None:
            raise identity.IdentityError("schema_violation", "Unknown family for member read")
        for prop, ref in family.fixed_bindings(query).items():
            slots.setdefault(prop, {"property": prop, "binding": {"state": "value", "ref": ref}})
        for prop in family.properties:
            slots.setdefault(prop, {"property": prop, "binding": {"state": "unbound"}})
    query["slots"] = [
        slots[prop] for prop in sorted(slots) if slots[prop]["binding"]["state"] != "absent"
    ]
    return MemberQuery(query)


@cache
def _log_unpublished_source(ref: str, five_tuple: str) -> None:
    """Log a source a read took data from that no family of its five-tuple publishes, once a
    process for each pair. `ref` is a graph provenance, never a caller's text."""
    logger.warning(
        "source %s serves %s and no dataset family publishes it there",
        ref,
        five_tuple,
        extra={
            JSON_FIELDS_ATTR: {
                "event": "identity_source_unpublished",
                "source": ref,
                "five_tuple": five_tuple,
            }
        },
    )


def import_search_query(
    document: Mapping[str, Any],
    *,
    sources: Collection[str] = (),
    near_family: Collection[str] = (),
    family: str | None = None,
) -> dict:
    """Translate the legacy query behind a fresh read. It does not apply to a saved definition.

    The family is the one that has the variables the query reads (`select_family`):
    `sources` names the datasets the read took them from, where the caller knows them, and
    a family must publish every one. A source no family of the five-tuple publishes is
    logged (`_log_unpublished_source`) before the read is refused. `near_family` names the
    datasets of the base or sibling family the query derives from, and a family publishing
    any of them is preferred. `family` is the id of the family the read is already placed in,
    where the caller knows it: that one is taken, and nothing is selected.
    Every property of that family the query omits is written `absent`, and any it leaves
    unbound stays unbound."""
    rules = enabled_rules()
    query = project_v1(dict(document, identity_version=identity.IDENTITY_VERSION), rules)
    if family is not None:
        placed = next((f for f in rules.working.families if f.id == family), None)
        if placed is None:
            raise identity.IdentityError("schema_violation", "Unknown family")
        import_v1_slots(query, placed)
    elif families := rules.mint_families(query, sources=sources, near_family=near_family):
        for ref in sorted(unpublished_sources(families, sources)):
            _log_unpublished_source(ref, families[0].five_tuple)
        selected = select_family(
            query,
            families,
            allow_composite=True,
            sources=frozenset(sources),
            near_family=frozenset(near_family),
        )
        import_v1_slots(query, selected)
    query["identity_version"] = 2
    return search_projection(query)


def family_datasets(document: Mapping[str, Any]) -> frozenset[str]:
    """The datasets publishing the family an identity version 2 `document` states, the
    datasets a definition derived from it reads. Empty for a document stating none."""
    family_id = document.get("family")
    if document.get("identity_version") != 2 or family_id is None:
        return frozenset()
    family = next((f for f in enabled_rules().working.families if f.id == family_id), None)
    if family is None:
        raise identity.IdentityError("schema_violation", "Unknown family")
    return family.datasets


def search_projection(document: Mapping[str, Any]) -> dict:
    """Choose a family for a fresh Search projection without consulting graph state."""
    projection = canonical_projection(document, rules=enabled_rules(), choose_family=True)
    _check_roles(projection)
    return projection


def _check_roles(projection: dict) -> None:
    for role in projection["entities"]:
        if role in ROLES:
            continue
        target = enabled_rules().aliases.get(role, role)
        if role in ENGINE_ROLES or target in ENGINE_ROLES or target in ROLES:
            raise identity.IdentityError(
                "schema_violation", "Exact graph role conflicts with a public axis"
            )


@cache
def rules_digest() -> str:
    """Scope durable answers to the packaged taxonomy and node names."""
    digest = hashlib.sha256()
    for name in (*TAXONOMY_FILES, "aliases.json"):
        digest.update(
            hashlib.sha256((Path(__file__).with_name("taxonomy") / name).read_bytes()).digest()
        )
    return digest.hexdigest()


def engine_bytes(document: Mapping[str, Any]) -> bytes:
    """Write the public canonical bytes of an engine-shaped version 2 identity."""
    rules = enabled_rules()
    projection = canonical_projection(document, rules=rules)
    _check_roles(projection)
    return canonicalize(public_definition(projection), rules=rules)


def check_posted_identity(document: Mapping[str, Any]) -> None:
    """Refuse an engine-shaped version 2 identity a caller posts unless it is well formed and
    each slot it states, bound or unbound, is its family's. One naming no family may leave
    unbound only a property some family declares (`check_posted_slots`).

    Raises:
        IdentityError: as `engine_bytes` raises, and for a slot refused so.
    """
    engine_bytes(document)
    check_posted_slots(document, rules=enabled_rules())


def registry_bytes(document: dict) -> bytes:
    """Validate public restores and engine sidecars before any durable write."""
    shape = document.get("shape")
    if isinstance(shape, dict) and "kind" in shape:
        result = engine_bytes(document)
    else:
        result = canonicalize(document, rules=enabled_rules())
    registry_projection(json.loads(result), "2")
    return result


def input_projection(document: dict) -> dict:
    """The in-memory form of the public version 2 document `document` a caller supplies
    (`registry_projection`), refused unless it is canonical under the current rules. A stored
    definition is read through `registry_projection` alone, since its hash proves it.

    Raises:
        IdentityError: `document` is not canonical under the current rules, or as
            `registry_projection` raises.
    """
    if json.loads(canonicalize(document, rules=enabled_rules())) != document:
        raise identity.IdentityError("schema_violation", "Noncanonical definition")
    return registry_projection(document, "2")


def registry_projection(document: dict, version: str) -> dict:
    """The in-memory form of the canonical stored definition `document` at registry `version`.

    It reads `document` alone: the alias table, the taxonomy and the graph leave it unchanged,
    so a definition reads back the same for as long as it is stored. A spec1 document is its
    own form. A version 2 document is its engine projection (`engine_definition`, its open roles
    sorted and an empty `facets` or `open_roles` omitted as the identity core sorts and omits
    them), except where that
    projection would drop a member or give one the engine cannot read: a derived definition and
    one with `unread_members` keep the public document.

    Raises:
        IdentityError: the versions disagree, or the engine projection does not write
            `document` back.
    """
    if version != str(document.get("identity_version")):
        raise identity.IdentityError(
            "schema_violation", "Registry and document identity versions disagree"
        )
    if version == identity.IDENTITY_VERSION:
        return document
    if version != "2":
        raise identity.IdentityError("unsupported_identity_version", "Unknown registry version")
    if "inputs" in document or "steps" in document or unread_members(document):
        return document
    projection = engine_definition(document)
    # The engine names sort apart from the public ones (provider is origin, recipient is
    # destination), so the open roles are sorted again as the identity core sorts them.
    projection["open_roles"] = sorted(projection["open_roles"])
    for key in ("facets", "open_roles"):
        if not projection[key]:
            del projection[key]
    if public_definition(projection) != document:
        raise identity.IdentityError(
            "schema_violation", "Definition cannot be represented by this engine"
        )
    return projection
