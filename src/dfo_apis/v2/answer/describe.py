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
    request = ResolveRequest(input=DatasetResubmitInput(entries=[identity_entry(definition)]))
    response = await resolve_async(request, **pipeline_deps(context))
    if not isinstance(response, Resolution):
        raise TypeError(f"An identity entry resolved to a {response.kind} answer")
    (part,) = response.parts
    return part
