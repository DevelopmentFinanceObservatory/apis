from __future__ import annotations

from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache


async def resolve_candidates(
    state: ResolveState, *, rate_cache: RateTableCache | None = None
) -> RegionResult | None:
    """Return a definite or candidates result when ambiguity yields data.

    Return ``None`` when a capped alternate blocks the path, when no alternate was
    evaluated, or when none survives beside an elected shape with data only outside the
    years read.
    ``rate_cache`` is passed to bound-unit probes and single-survivor
    observations. Its default is a no-op.
    """
    from dfo_apis.search.resolve.answer.candidates.admission import admit_alternates
    from dfo_apis.search.resolve.answer.candidates.collapse import assemble_candidates

    admission = await admit_alternates(state)
    if admission.blocked or not admission.evaluated:
        return None
    return await assemble_candidates(state, admission, rate_cache=rate_cache)
