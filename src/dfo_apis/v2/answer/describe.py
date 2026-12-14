"""`describe`: the answer part for one definition, composed without a model call.

`describe` posts the definition as one `dataset_resubmit` identity entry and runs the engine's
resubmit path over it, the path a posted Spec identity takes today. The engine elects the
definition's members from the identity itself, so no extraction or bind runs.
"""

from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.doors.request import DatasetResubmitInput, ResolveRequest
from dfo_apis.search.models.doors.response import Part, Resolution
from dfo_apis.v2.answer.identity_entry import identity_entry
from search.engine.core import resolve_async
from search.engine.deps import SearchDeps


async def describe(definition: Mapping[str, Any], *, context: SearchDeps) -> Part:
    """The answer part for `definition`, a public definition with `identity_version` 1.

    `context` gives the engine its graph, resolver, SDMX, materialise and cache clients, as
    the v1 resolve route passes them. The part's status is the engine's: `definite`, or a
    refused or empty part with its alternatives.

    Raises:
        NotDescribable: the definition has no spec1 identity entry (`identity_entry`).
        dfo_spec_kit.identity.IdentityError: the definition breaks the identity rules.
        dfo_apis.search.runtime.errors.EngineInputError: the engine refuses the identity
            outright, such as `requested_option_unavailable`.
    """
    request = ResolveRequest(input=DatasetResubmitInput(entries=[identity_entry(definition)]))
    response = await resolve_async(
        request,
        graph=context.graph,
        resolver=context.resolver,
        admission=context.admission,
        llm=context.llm,
        sdmx=context.sdmx,
        materialise_graph=context.materialise_graph,
        materialise_sdmx=context.materialise_sdmx,
        rate_cache=context.rate_cache,
        population_memo=context.population_memo,
        place_options_pool=context.place_options_pool,
        shared_skills_index=context.skills_index,
        response_cache=context.response_cache,
        # A durable response cache shares one memo loop, as the v1 resolve route runs it.
        shared_memo_loop=getattr(context.response_cache, "durable", None) is not None,
        part_memo=context.part_memo,
        generation=context.generation,
    )
    if not isinstance(response, Resolution):
        raise TypeError(f"An identity entry resolved to a {response.kind} answer")
    (part,) = response.parts
    return part
