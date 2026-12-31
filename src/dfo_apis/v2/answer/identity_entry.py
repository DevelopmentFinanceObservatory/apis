"""A stored definition as the engine's describe entry and as the public definition an edit
applies to, at either identity version.

`describe_entry` writes a stored base definition as the `DescribeEntry` that `describe`
posts: its identity as stored and the id it is stored under, with no words.
`base_definition` writes it as the identity version 2 public definition route 5 edits
(`dfo_apis.v2.edits`): a version 2 definition as stored, and a spec1 one imported under the
packaged cutover taxonomy (`edits.public_of`). A derived definition has neither.
"""

import json
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit import identity
from pydantic import ValidationError

from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.edits import public_of
from search.engine.entry.describe import DescribeEntry


class NotDescribable(ValueError):
    """A stored definition the describe entry cannot state: a derived definition, which
    names inputs and steps and no measure, and a version 2 base kept in its public form
    because the engine projection cannot hold it (`runtime.registry_projection`), or a
    definition this process's identity model does not read."""


class PinnedVariable(NotDescribable):
    """A stored base definition that names one variable. The engine describes a measure whose
    variable it chooses, so such a definition has no description and no options. Its roles are
    keyed as its caller spelled them, any name the variable declares, where every other
    definition names the engine's axes."""


def is_derived(document: Mapping[str, Any]) -> bool:
    """Whether the stored identity `document` is a derived definition."""
    return "inputs" in document or "steps" in document


def base_definition(stored: StoredDefinition) -> dict[str, Any] | None:
    """The identity version 2 public definition an edit of the stored base definition `stored`
    applies to, or `None` for a spec1 definition the importer reads. A spec1 definition is
    read through its describe entry's identity, as route 5 reads it.

    Raises:
        NotDescribable: as `describe_entry` raises for a spec1 definition, and for a derived one.
    """
    if stored.identity_version == identity.IDENTITY_VERSION:
        return public_of(describe_entry(stored).identity.model_dump(mode="json", exclude_none=True))
    _check_base(stored)
    # The registry bytes are the canonical public definition the id hashes.
    return json.loads(stored.identity_bytes)


def describe_entry(stored: StoredDefinition) -> DescribeEntry:
    """The describe entry of the stored base definition `stored`: its identity as stored,
    under its id.

    Raises:
        PinnedVariable: `stored` names one variable.
        NotDescribable: `stored` is a derived definition, a version 2 base in its public form,
            or one this process's identity model does not read.
    """
    _check_base(stored)
    shape = stored.identity.get("shape")
    if isinstance(shape, Mapping) and (shape.get("kind") == "stat_var" or "variable" in shape):
        raise PinnedVariable(f"{stored.spec_id} names one variable")
    if stored.identity_version == "2" and not (isinstance(shape, Mapping) and "kind" in shape):
        raise NotDescribable(f"{stored.spec_id} has no engine projection")
    try:
        engine_identity = BaseIdentity.model_validate(dict(stored.identity))
    except ValidationError as exc:
        raise NotDescribable(f"{stored.spec_id} is not read by the identity model") from exc
    return DescribeEntry(dataset_id=stored.spec_id, identity=engine_identity)


def _check_base(stored: StoredDefinition) -> None:
    if is_derived(stored.identity):
        raise NotDescribable(f"{stored.spec_id} is a derived definition")
