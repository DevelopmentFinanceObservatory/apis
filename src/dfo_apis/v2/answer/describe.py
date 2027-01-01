"""`describe`: the answer part for one stored dataset.

The engine reads the definition as stored, with no words, so no model is called and the part states
no departure from a question.
"""

from dfo_apis.search.models.request import ResolveOptions
from dfo_apis.search.models.response import Part, Resolution
from dfo_apis.search.runtime.answer_profile import answering, description
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.identity_entry import describe_entry
from search.engine.core import RequestBudget, resolve_async
from search.engine.deps import SearchDeps, pipeline_deps
from search.engine.entry.describe import DescribeInput, DescribeRequest


async def describe(stored: StoredDefinition, *, context: SearchDeps) -> Part:
    """Raises `NotDescribable` (derived), `IdentityError`, `EngineInputError` or
    `MintedQueryMismatch`.
    """
    (part,) = (await describe_resolution(stored, context=context)).parts
    return part


async def describe_resolution(
    stored: StoredDefinition,
    *,
    context: SearchDeps,
    option_coverage: bool = False,
    answer: bool = False,
    budget: RequestBudget | None = None,
) -> Resolution:
    """The whole buffered resolution behind `describe`.

    `option_coverage` shows what the coverage probes found, `answer` adds the preview and guides.
    Raises as `describe` does.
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
    request = DescribeRequest(
        input=DescribeInput(entry=describe_entry(stored)), response_options=options
    )
    with answering(description(option_coverage=option_coverage, answer=answer)):
        response = await resolve_async(
            request, identity_version=2, budget=budget, **pipeline_deps(context)
        )
    if not isinstance(response, Resolution):
        raise TypeError(f"A described dataset resolved to a {response.kind} answer")
    return response
