"""The public definition an edit of a stored base dataset starts from, with the edit's scope
`options` applied.

An option id is one declared option of a scope rule (`dfo_apis.search.scope.vocabulary`),
such as `provider:inclusive`, `measure_basis:gross` or `sector:120+130`.
`options_definition` compiles the base's scope with those options switched on
(`search.engine.entry.dataset_resubmit.stored_scope`): every axis the options do not name
keeps the option the base has, and the identity the scope compiles to is the edited
dataset. It reads the code index and coverage of the bound release and calls no model.

The result is an identity version 2 public definition at either identity version of the
base: a spec1 base compiles as spec1 and its result is imported under the cutover taxonomy
(`import_v1.import_publishable`), the import route 5's import form runs, so a spec1 base and
its identity version 2 import edit to one dataset.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_publishable
from dfo_apis.search.models.spec.scope import ChoiceOrigin, Entry, PartScope
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import SCOPE_OPTION_ID_PATTERN
from dfo_apis.search.scope.vocabulary import option_axis
from dfo_apis.stores.specs.runtime import enabled_rules, registry_bytes
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine.entry.dataset_resubmit import stored_scope

MAX_OPTIONS = 6
"""Options one edit names: at most one per scope axis."""

_OPTION_ID = re.compile(SCOPE_OPTION_ID_PATTERN)


def checked_options(options: object) -> list[str]:
    """`options` as posted: a list of 1 to `MAX_OPTIONS` option ids.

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
        if not isinstance(option, str) or _OPTION_ID.fullmatch(option) is None:
            raise ProblemError(
                "request_invalid",
                detail="An option id is <axis>:<value>, such as provider:inclusive.",
                pointer=f"/options/{index}",
            )
    return list(options)


def options_definition(
    base: BaseIdentity, options: Sequence[str], *, base_id: str, coverage: CoverageSnapshot
) -> dict[str, Any]:
    """The identity version 2 public definition of `base`, the stored dataset `base_id`, with
    the scope `options` applied, over the release's `coverage`. An empty `options` gives the
    base itself in that form. Call it with the release bound.

    Raises:
        ProblemError: `422 requested_option_unavailable` at `/options/<i>` for an option on
            an axis the base has no choice on, one the axis does not offer, or one that
            cannot serve. `422 conflicting_requested_options` for two options that conflict.
            `422` with the importer's reason as the code for a spec1 result the cutover
            import refuses.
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
    scope = stored_scope(base, coverage=coverage, entries=entries)
    if not isinstance(scope, PartScope):
        raise ProblemError(
            scope.code,
            detail=f"{options[scope.entry]} cannot apply to {base_id}: {scope.cause}.",
            pointer=f"/options/{scope.entry}",
        )
    return public_v2(scope.compiled.identity)


def public_v2(compiled: BaseIdentity) -> dict[str, Any]:
    """The identity version 2 public definition of the engine identity `compiled`, imported
    under the cutover taxonomy when it is spec1.

    Raises:
        ProblemError: `422` with the importer's reason as the code for a spec1 identity the
            import refuses.
    """
    document = compiled.model_dump(mode="json", exclude_none=True)
    if document.get("identity_version") == 2:
        return json.loads(registry_bytes(document))
    projection = identity.build_projection(document)
    spec_id = identity.spec_id_from_value(projection)
    rules = enabled_rules()
    reference = Reference(key=spec_id, spec_id=spec_id, definition=projection)
    try:
        canonical = import_publishable(reference, rules.baseline, dict(rules.aliases))
    except Held as held:
        raise ProblemError(str(held), detail=f"The importer holds {spec_id}: {held}.") from None
    except identity.IdentityError as exc:
        raise ProblemError("placement_error", detail=str(exc)) from None
    return json.loads(canonical)
