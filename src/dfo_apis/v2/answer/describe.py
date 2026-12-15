"""`describe`: the answer part for one definition, composed without a model call.

`describe` posts the definition as one `dataset_resubmit` identity entry and runs the engine's
resubmit path over it, the path a posted Spec identity takes today. The engine elects the
definition's members from the identity itself, so no extraction or bind runs.
"""

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.doors.response import Part, Resolution
from dfo_apis.v2.answer.identity_entry import identity_entry
from search.engine.core import RequestBudget, resolve_async
from search.engine.deps import SearchDeps, pipeline_deps


async def describe(definition: Mapping[str, Any], *, context: SearchDeps) -> Part:
    """The answer part for `definition`, a public definition with `identity_version` 1.

    `context` gives the engine its clients, caches and memos through `pipeline_deps`, the
    binding the v1 resolve route uses. The part's status is the engine's: `definite`, or a
    refused or empty part with its alternatives.

    Raises:
        NotDescribable: the definition has no spec1 identity entry (`identity_entry`).
        dfo_spec_kit.identity.IdentityError: the definition breaks the identity rules.
        dfo_apis.search.runtime.errors.EngineInputError: the engine refuses the identity
            outright, such as `requested_option_unavailable`.
    """
    (part,) = (await describe_resolution(definition, context=context)).parts
    return part


async def describe_resolution(
    definition: Mapping[str, Any],
    *,
    context: SearchDeps,
    option_coverage: bool = False,
    answer: bool = False,
    budget: RequestBudget | None = None,
) -> Resolution:
    """The whole buffered resolution `describe` takes its one part from, with the
    diagnostics that say whether a read behind it was cut.

    `option_coverage` sets `include_option_coverage`, so the part's slot, entity and facet
    options carry what the coverage probes found: each slot option's rows and parent, and
    each option's coverage. `answer` sets `include_observations` and `include_skills`, the
    reads a route 4 answer shows: the part's preview and the departures its observations
    raise, and the answer's `guides`. `budget` is the caller's request budget, whose
    deadlines the run keeps; without one the run starts its own. Raises as `describe` does.
    """
    options = (
        ResolveOptions(
            include_option_coverage=option_coverage,
            include_observations=answer,
            include_skills=answer,
        )
        if option_coverage or answer
        else None
    )
    request = ResolveRequest(
        input=DatasetResubmitInput(entries=[identity_entry(definition)]),
        response_options=options,
    )
    response = await resolve_async(request, budget=budget, **pipeline_deps(context))
    if not isinstance(response, Resolution):
        raise TypeError(f"An identity entry resolved to a {response.kind} answer")
    return response
