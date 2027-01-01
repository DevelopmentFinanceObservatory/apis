"""A stored definition, at either identity version, as the engine's describe entry and as the public
definition an edit applies to. A derived definition has neither.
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
    """A derived definition, a version 2 base in its public form, or one this identity model does
    not read.
    """


class PinnedVariable(NotDescribable):
    """A stored base definition that names one variable, so it has no description and no options."""


def is_derived(document: Mapping[str, Any]) -> bool:
    return "inputs" in document or "steps" in document


def base_definition(stored: StoredDefinition) -> dict[str, Any] | None:
    """The identity version 2 public definition an edit of `stored` applies to, or `None` for a
    spec1 definition the importer reads.

    Raises `NotDescribable` for a derived definition, and as `describe_entry` does for spec1.
    """
    if stored.identity_version == identity.IDENTITY_VERSION:
        return public_of(describe_entry(stored).identity.model_dump(mode="json", exclude_none=True))
    _check_base(stored)
    # The registry bytes are the canonical public definition the id hashes.
    return json.loads(stored.identity_bytes)


def describe_entry(stored: StoredDefinition) -> DescribeEntry:
    """Raises `PinnedVariable` or `NotDescribable`."""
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
