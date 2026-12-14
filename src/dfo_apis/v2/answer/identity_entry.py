"""Turn a stored definition into the engine's `dataset_resubmit` identity entry.

The registry stores spec1 identity documents. `base_definition` writes one in the public
definition form, `identity_version` 1, which `dfo_apis.datasets.identities.edit.apply_edit`
edits. `identity_entry` writes a public definition back as the spec1 identity entry that
`describe` posts, echoing the spec1 id it hashes to as the entry's `variable_text`, the
mapping ai's `resolve_definition` posts. The two are inverse over every spec1 document.
"""

from collections.abc import Mapping
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.datasets.identities.definition import engine_definition, public_definition
from dfo_apis.search.models.doors.request import ResubmitIdentityEntry
from dfo_apis.stores.specs.reader import StoredDefinition

SPEC1_DEFINITION_VERSION = 1
"""The public `identity_version` of a definition hashed under spec1 rules."""


class NotDescribable(ValueError):
    """A definition no spec1 identity entry can state: an identity version 2 or derived
    definition, or a spec1 definition edited to state a family, `party_totals` or an absent
    slot, none of which spec1 has."""


def base_definition(stored: StoredDefinition) -> dict[str, Any]:
    """The public definition of a spec1 stored definition, with `identity_version` 1.

    Raises:
        NotDescribable: the stored definition is not spec1.
    """
    if stored.identity_version != identity.IDENTITY_VERSION:
        raise NotDescribable(
            f"{stored.spec_id} is hashed under identity version {stored.identity_version}, "
            "and only spec1 definitions map to an identity entry"
        )
    definition = public_definition(identity.build_projection(dict(stored.identity)))
    definition["identity_version"] = SPEC1_DEFINITION_VERSION
    return definition


def identity_entry(definition: Mapping[str, Any]) -> ResubmitIdentityEntry:
    """The identity entry that resolves `definition` again, a public definition with
    `identity_version` 1, its `variable_text` the spec1 id the identity hashes to.

    Raises:
        NotDescribable: `definition` is not a spec1 base definition.
        dfo_spec_kit.identity.IdentityError: the definition breaks the identity rules.
    """
    if definition.get("identity_version") != SPEC1_DEFINITION_VERSION:
        raise NotDescribable("Only an identity version 1 definition maps to an identity entry")
    if stated := sorted(definition.keys() & {"family", "party_totals", "inputs", "steps"}):
        raise NotDescribable(f"A spec1 identity has no {stated[0]}")
    document = engine_definition(definition)
    if any(slot["binding"]["state"] == "absent" for slot in document["slots"]):
        raise NotDescribable("A spec1 identity has no absent slot")
    document["identity_version"] = identity.IDENTITY_VERSION
    # A spec1 document omits an empty facet map and an empty open-role list.
    for member in ("facets", "open_roles"):
        if not document[member]:
            del document[member]
    projection = identity.build_projection(document)
    return ResubmitIdentityEntry.model_validate(
        {"variable_text": identity.spec_id_from_value(projection), "identity": projection}
    )


def stored_identity_entry(stored: StoredDefinition) -> ResubmitIdentityEntry:
    """The identity entry that resolves a spec1 stored definition again: its identity as
    stored, with its spec id as `variable_text`.

    Raises:
        NotDescribable: the stored definition is not spec1.
    """
    if stored.identity_version != identity.IDENTITY_VERSION:
        raise NotDescribable(
            f"{stored.spec_id} is hashed under identity version {stored.identity_version}, "
            "and only spec1 definitions map to an identity entry"
        )
    return ResubmitIdentityEntry.model_validate(
        {"variable_text": stored.spec_id, "identity": dict(stored.identity)}
    )
