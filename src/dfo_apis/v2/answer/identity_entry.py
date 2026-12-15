"""A stored definition as the engine's describe entry and as the public definition an edit
applies to, at either identity version.

`describe_entry` writes a stored base definition as the `DescribeEntry` that `describe`
posts: its identity as stored and the id it is stored under, with no words.
`base_definition` writes it in the public definition form that
`dfo_apis.datasets.identities.edit.apply_edit` edits, with `identity_version` 1 for a spec1
definition and 2 for one hashed under identity version 2. A derived definition has neither.
"""

from collections.abc import Mapping
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.reader import StoredDefinition
from search.engine.entry.describe import DescribeEntry

SPEC1_DEFINITION_VERSION = 1
"""The public `identity_version` of a definition hashed under spec1 rules."""


class NotDescribable(ValueError):
    """A stored definition the describe entry cannot state: a derived definition, which
    names inputs and steps and no measure."""


def is_derived(document: Mapping[str, Any]) -> bool:
    """Whether the stored identity `document` is a derived definition."""
    return "inputs" in document or "steps" in document


def base_definition(stored: StoredDefinition) -> dict[str, Any]:
    """The public definition of the stored base definition `stored`, at its identity version.

    Raises:
        NotDescribable: `stored` is a derived definition.
    """
    _check_base(stored)
    if stored.identity_version == identity.IDENTITY_VERSION:
        definition = public_definition(identity.build_projection(dict(stored.identity)))
        definition["identity_version"] = SPEC1_DEFINITION_VERSION
        return definition
    # A stored version 2 base identity is the engine projection of its public definition
    # (`runtime.registry_projection`), which writes it back as stored.
    return public_definition(dict(stored.identity))


def describe_entry(stored: StoredDefinition) -> DescribeEntry:
    """The describe entry of the stored base definition `stored`: its identity as stored,
    under its id.

    Raises:
        NotDescribable: `stored` is a derived definition.
        pydantic.ValidationError: this process's identity model cannot read `stored`.
    """
    _check_base(stored)
    return DescribeEntry(
        dataset_id=stored.spec_id, identity=BaseIdentity.model_validate(dict(stored.identity))
    )


def _check_base(stored: StoredDefinition) -> None:
    if is_derived(stored.identity):
        raise NotDescribable(f"{stored.spec_id} is a derived definition")
