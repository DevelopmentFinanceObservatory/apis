"""`describe`: the answer part for one stored dataset, composed without a model call.

`describe` posts the stored definition to the engine's describe entry
(`search.engine.entry.describe.DescribeRequest`), at either identity version. The engine
reads the definition as stored, with no words, elects its members from the identity itself
and mints the part under the stored id. So no extraction or bind runs and the part states no
departure from a question.
"""

from dfo_apis.search.models.doors.request import ResolveOptions
from dfo_apis.search.models.doors.response import Part, Resolution
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.identity_entry import describe_entry
from search.engine.core import RequestBudget, resolve_async
from search.engine.deps import SearchDeps, pipeline_deps
from search.engine.entry.describe import DescribeInput, DescribeRequest
from search.engine.region.bound_options import counting_bound_options
from search.engine.region.unshown_reads import leaving_slot_menus_out, leaving_unshown_out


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
    menus: bool = True,
    budget: RequestBudget | None = None,
) -> Resolution:
    """The whole buffered resolution `describe` takes its one part from, with the
    diagnostics that say whether a read behind it was cut.

    `option_coverage` sets `include_option_coverage`, so the part's slot, entity and facet
    options show what the coverage probes found: every slot option's rows and parent, and
    every option's coverage. `answer` sets `include_observations` and `include_skills`, the reads
    a route 4 answer shows: the part's preview and the departures its observations raise, and the
    answer's `guides`. An `answer` without `option_coverage` leaves out the previews and menus no
    route 4 part shows (`unshown_reads.leaving_unshown_out`), and so does a describe without
    `option_coverage` that asks for no `menus`. Any run without `option_coverage` lists no slot
    menu (`unshown_reads.leaving_slot_menus_out`), so it reads no family for one. `budget` is the caller's request
    budget, whose deadlines the run keeps. Without one the run starts a budget. The run counts
    the other values of a bound slot (`bound_options.counting_bound_options`). Raises as
    `describe` does.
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
    unshown = not option_coverage and (answer or not menus)
    with (
        counting_bound_options(),
        leaving_unshown_out(unshown),
        leaving_slot_menus_out(not option_coverage),
    ):
        response = await resolve_async(request, budget=budget, **pipeline_deps(context))
    if not isinstance(response, Resolution):
        raise TypeError(f"A described dataset resolved to a {response.kind} answer")
    return response
