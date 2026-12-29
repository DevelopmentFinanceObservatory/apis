"""`describe`: the answer part for one stored dataset, composed without a model call.

`describe` posts the stored definition to the engine's describe entry
(`search.engine.entry.describe.DescribeRequest`), at either identity version. The engine
reads the definition as stored, with no words, elects its members from the identity itself
and mints the part under the stored id. So no extraction or bind runs and the part states no
departure from a question.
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
    """The answer part for the stored base definition `stored`.

    `context` gives the engine its clients, caches and memos through `pipeline_deps`, the
    binding the v1 resolve route uses. The part's status is the engine's: `definite`, or a
    refused or empty part with its alternatives.

    Raises:
        NotDescribable: `stored` is a derived definition (`describe_entry`).
        dfo_spec_kit.identity.IdentityError: the definition breaks the identity rules.
        dfo_apis.search.runtime.errors.EngineInputError: the engine refuses the identity
            outright, such as `requested_option_unavailable`.
        dfo_apis.search.runtime.errors.MintedQueryMismatch: the engine read another member
            query than the stored definition's.
    """
    (part,) = (await describe_resolution(stored, context=context)).parts
    return part


async def describe_resolution(
    stored: StoredDefinition,
    *,
    context: SearchDeps,
    option_coverage: bool = False,
    answer: bool = False,
    compared: tuple[str, ...] = (),
    budget: RequestBudget | None = None,
) -> Resolution:
    """The whole buffered resolution `describe` takes its one part from, with the
    diagnostics that say whether a read behind it was cut.

    `option_coverage` sets `include_option_coverage`, so the part's slot, entity and facet options
    show what the coverage probes found: every slot option's rows and parent, and every option's
    coverage. `answer` sets `include_observations` and `include_skills`, the reads a route 4 answer
    shows: the part's preview and the departures its observations raise, and the answer's `guides`.
    The run answers under `answer_profile.description`, which says what it counts and leaves out.
    `compared` is its `compared_variables`.
    `budget` is the caller's request budget, whose deadlines the run keeps. Without one the run
    starts a budget. Raises as `describe` does.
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
    profile = description(
        option_coverage=option_coverage, answer=answer, compared_variables=compared
    )
    with answering(profile):
        response = await resolve_async(
            request, identity_version=2, budget=budget, **pipeline_deps(context)
        )
    if not isinstance(response, Resolution):
        raise TypeError(f"A described dataset resolved to a {response.kind} answer")
    return response
