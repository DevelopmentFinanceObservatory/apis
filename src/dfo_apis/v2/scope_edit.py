"""The public definition an edit of a stored base dataset starts from, with the edit's scope
`options` applied.

An option id is one declared option of a scope rule (`dfo_apis.search.scope.vocabulary`),
such as `flow_scope:inclusive`, `measure_basis:gross` or `sector:120+130`.
`options_definition` compiles the base's stored scope with those options switched on
(`stored_scope.StoredScope.compile`). Every axis the options do not
name keeps the option the base has unless that option conflicts with a switched one, and
then moves as a default does. The identity the scope compiles to is the edited dataset.
It reads the code index and coverage of the bound release and calls no model.

The result is an identity version 2 public definition at either identity version of the
base. A spec1 base compiles as spec1 and its result is imported under the cutover taxonomy
(`import_v1.import_publishable`), the import route 5's import form runs. So a spec1 base and
its identity version 2 import edit to one dataset.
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
"""Options one edit names: at most one per scope axis."""

_OPTION_ID = TypeAdapter(Annotated[str, Field(pattern=PUBLIC_OPTION_ID_PATTERN, max_length=128)])


def checked_options(options: object) -> list[str]:
    """The engine's ids of `options` as posted: a list of 1 to `MAX_OPTIONS` option ids.

    Raises:
        ProblemError: `400 request_invalid` at `/options`, or at the id it refuses.
    """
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
    """The identity version 2 public definition of the stored dataset `base_id`, whose scope
    `stored` is built over (`stored_scope.read_stored_scope`), with the scope `options`
    applied, imported under `rules`, the enabled identity rules when `None` (`public_v2`).
    An empty `options` gives the base itself in that form. Call it with the release bound.

    Raises:
        ProblemError: `422 requested_option_unavailable` at `/options/<i>` for an option on
            an axis the base has no choice on, one the axis does not offer, or one that
            cannot serve. Its `cause` is the option's reason on the release, such as
            `provider_not_offered` or `option_not_covered`. The same code comes at `/options` with the cause
            `option_not_applicable` for options whose bindings the base's identity cannot
            take together. `422 conflicting_requested_options` for two options that
            conflict, its `cause` the conflict. As `public_v2` raises for the result.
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
    """`422 requested_option_unavailable` at `/options`, cause `option_not_applicable`, for
    options whose bindings the identity of the base `base_id` cannot take, as reading its
    stored scope or compiling options over it raises (`scope.edits.ScopeTableError`)."""
    return ProblemError(
        "requested_option_unavailable",
        detail=f"The options cannot apply to {base_id}: {exc}.",
        pointer="/options",
        cause="option_not_applicable",
    )


def public_v2(compiled: BaseIdentity, *, rules: IdentityRules | None = None) -> dict[str, Any]:
    """The identity version 2 public definition of the engine identity `compiled`, imported
    under the cutover taxonomy of `rules`, the enabled identity rules when `None`, when it is
    spec1 (`edits.public_base`).

    Raises:
        ProblemError: `422` with the importer's reason as the code for a spec1 identity the
            import refuses, and `422 placement_error` for an identity the identity rules do
            not read.
    """
    document = compiled.model_dump(mode="json", exclude_none=True)
    try:
        return public_base(document, rules=enabled_rules() if rules is None else rules)
    except IdentityError as exc:
        raise ProblemError("placement_error", detail=str(exc)) from None
