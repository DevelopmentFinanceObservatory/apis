from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.resolve.answer.composite_answer import ComponentReads
from dfo_apis.search.resolve.answer.reading import ReadingDecision
from dfo_apis.search.resolve.answer.refusals import national_currency_refusal
from dfo_apis.search.resolve.facets.scope_decision import (
    ScopeDecision,
    decide_after_read,
    states_answer,
)
from dfo_apis.search.resolve.grounding.related_read import cancel_related_reads
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.grounding.state_records import AnswerMark, MintedComposite
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.materialise.vocabulary.errors import (
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
)

if TYPE_CHECKING:
    from dfo_apis.search.resolve.answer.candidates.build.alternates import _Candidate


logger = logging.getLogger(__name__)


def component_reads(state: ResolveState) -> ComponentReads:
    """The request clients a composite answer's component reads run on, with the request's
    catalogue as the part found it, before its source scope narrowed it."""
    return ComponentReads(
        graph=state.graph,
        sdmx=state.sdmx,
        coverage=state.coverage,
        materialise_graph=state.materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        rate_cache=state.rate_cache,
        deadline=state.deadline,
        catalogue=state.request_catalogue or current_catalogue(),
    )


def _drop_related_read(state: ResolveState) -> None:
    """Cancel the related-measures read started for the answer (`ResolveState.related_read`),
    whose result nothing will state."""
    if state.related_read is not None:
        cancel_related_reads((state.related_read,))
        state.related_read = None


def failed_closed(
    state: ResolveState,
    mark: AnswerMark,
    *,
    candidate: _Candidate | None = None,
    refusal: FacetNotAvailableError | FacetBindingUnsupportedError | None = None,
) -> RegionResult:
    """The refusal of an answer that cannot stand, describing `candidate` where the
    candidates door answers (`ResolveState.no_data(candidate=)`). It is the answer to
    `refusal` where its national-currency filtering refused
    (`refusals.national_currency_refusal`), else no_data `facet_not_available` for a
    definite answer read as a composite that no scope states. The refused answer contributes nothing: the part's warnings, departure
    facts, re-election warning and judgement are restored to `mark`, taken where its
    producer's answer became specific, before the elected answer is grounded or the
    candidates are (`ResolveState.mark_answer`), and the related-measures read started for
    it is cancelled."""
    state.restore(mark)
    _drop_related_read(state)
    if refusal is not None:
        return national_currency_refusal(state, refusal, candidate=candidate)
    return state.no_data("facet_not_available", candidate=candidate, llm_usage=state.var_usage)


async def finished_scope(
    state: ResolveState,
    spec: Spec,
    *,
    decision: ScopeDecision | None,
    minted: MintedComposite | None,
    reading: ReadingDecision | None,
) -> ScopeDecision | None:
    """The scope the finished definite answer `spec` states. It is `decision`, decided
    before the preview launched, where that decision states `spec`
    (`scope_decision.states_answer`), judged by `reading`, the reading the answer's rows
    were read under, and `minted`, the composite its Spec was minted as. Any other is a
    decision made for another answer, so `spec` is decided again
    (`scope_decision.decide_after_read`), which chooses nothing and fails closed. That
    decision reads coverage and scans families, so it alone runs off the event loop. It
    returns None where `spec` is minted as a composite or its rows were read within a
    composite's population, and the caller answers `failed_closed` in its place. Only a
    returned decision keeps `minted` on the state (`ResolveState.minted`).

    Each producer of a definite answer, `_assemble_definite_answer` and
    `candidate_collapse._assemble_definite`, calls it once, before its related read is
    awaited or any of its trailing tasks launch, and includes the decision it returns on the
    result (`RegionResult.scope_decision`)."""
    minted_as_spec = minted is not None and minted.mint.spec_id == spec.spec_id
    read_within = reading is not None and reading.table is not None
    if decision is None or not states_answer(
        decision, spec, minted=minted_as_spec, read_within=read_within
    ):
        logger.warning(
            "scope decided for %s before the preview launched, but the answer is %s",
            None if decision is None else decision.spec_id,
            spec.spec_id,
        )
        decision = await asyncio.to_thread(
            decide_after_read,
            spec,
            minted=minted_as_spec,
            read_within=read_within,
            selection=state.scope_selection,
            operations=state.operations,
            excluded=state.excluded_sources,
            coverage=state.coverage,
        )
    if decision is not None:
        state.minted = minted
    return decision
