"""The public definition an edit of a stored base dataset starts from, with the scope `options`
applied. It calls no model.

A spec1 base compiles as spec1 and is then imported as route 5's import form does, so a spec1 base
and its identity version 2 import edit to one dataset.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any

from dfo_spec_kit.identity import IdentityError
from pydantic import Field, TypeAdapter, ValidationError

from dfo_apis.search.models.spec.scope import ChoiceOrigin, Entry, PartScope
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope.edits import ScopeTableError
from dfo_apis.search.scope.stored_scope import StoredScope
from dfo_apis.search.scope.vocabulary import option_axis
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import IdentityRules
from dfo_apis.v2.edits import public_base
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_names import (
    PUBLIC_OPTION_ID_PATTERN,
    engine_option,
    public_cause,
    public_option,
)

MAX_OPTIONS = 6
"""At most one per scope axis."""

_OPTION_ID = TypeAdapter(Annotated[str, Field(pattern=PUBLIC_OPTION_ID_PATTERN, max_length=128)])


def checked_options(options: object) -> list[str]:
    """Raises `ProblemError` (`400 request_invalid`) for anything but 1 to `MAX_OPTIONS` option ids."""
    if not isinstance(options, list) or not 0 < len(options) <= MAX_OPTIONS:
        raise ProblemError(
            "request_invalid",
            detail=f"options lists 1 to {MAX_OPTIONS} option ids.",
            pointer="/options",
        )
    for index, option in enumerate(options):
        try:
            _OPTION_ID.validate_python(option, strict=True)
        except ValidationError:
            raise ProblemError(
                "request_invalid",
                detail="An option id is <axis>:<value> of at most 128 characters, such as flow_scope:inclusive.",
                pointer=f"/options/{index}",
            ) from None
    return [engine_option(option) for option in options]


def options_definition(
    stored: StoredScope,
    options: Sequence[str],
    *,
    base_id: str,
    rules: IdentityRules | None = None,
) -> dict[str, Any]:
    """The identity version 2 public definition of `base_id` with the scope `options` applied.

    Call it with the release bound.

    Raises:
        ProblemError: `422 requested_option_unavailable` or `conflicting_requested_options`, and
            as `public_v2` raises.
    """
    entries = [
        Entry(
            axis=option_axis(option),
            option_id=option,
            provenance="explicit",
            origin=ChoiceOrigin(choice_id=f"{base_id}:{option_axis(option)}"),
        )
        for option in options
    ]
    try:
        scope = stored.compile(entries)
    except ScopeTableError as exc:
        raise not_applicable(base_id, exc) from None
    if not isinstance(scope, PartScope):
        cause = public_cause(scope.cause)
        raise ProblemError(
            scope.code,
            detail=f"{public_option(options[scope.entry])} cannot apply to {base_id}: {cause}.",
            pointer=f"/options/{scope.entry}",
            cause=cause,
        )
    return public_v2(scope.compiled.identity, rules=rules)


def not_applicable(base_id: str, exc: ScopeTableError) -> ProblemError:
    return ProblemError(
        "requested_option_unavailable",
        detail=f"The options cannot apply to {base_id}: {exc}.",
        pointer="/options",
        cause="option_not_applicable",
    )


def public_v2(compiled: BaseIdentity, *, rules: IdentityRules | None = None) -> dict[str, Any]:
    """Raises `ProblemError` (`422`) for a spec1 identity the import refuses, or `placement_error`
    for an identity the rules do not read.
    """
    document = compiled.model_dump(mode="json", exclude_none=True)
    try:
        return public_base(document, rules=enabled_rules() if rules is None else rules)
    except IdentityError as exc:
        raise ProblemError("placement_error", detail=str(exc)) from None
