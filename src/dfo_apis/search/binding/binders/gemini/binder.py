from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
    bind_universal,
    stated_reading,
    states_same_reading,
    validate_requested_all_bindings,
)
from dfo_apis.search.binding.binders.assembly import elected_result
from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.election import holds_mentioned_values, reelect
from dfo_apis.search.binding.binders.house_policy import PolicyPool
from dfo_apis.search.binding.stated_words_read import read_stated_words
from dfo_apis.search.runtime.config import settings

if TYPE_CHECKING:
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM

# A shape joins the rated pool above the floor and within `RATED_POOL_FRACTION` of the best.
RATED_POOL_FLOOR = 0.1
RATED_POOL_FRACTION = 0.1

# A pick rated below this makes the part ask.
DECLINE_FLOOR = 0.6

# Wider than float rounding, far narrower than the two decimals a rating has.
_BOUND_SLACK = 1e-9


class GeminiBinder:
    """Elects and binds with `bind.bind_universal`, then runs the house policies over a rated pool.

    A pick rated below `DECLINE_FLOOR`, or not rated, declines and no policy runs.
    """

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return settings().engine_model

    @property
    def reads_query_text(self) -> bool:
        return False

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        """Raises `LLMInfraError` for a failed read."""
        return await read_stated_words(
            request.variable,
            request.shape,
            request.words,
            bindings=request.bindings,
            served=request.served,
            llm=llm,
        )

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        output, usage = await bind_universal(
            request.variable,
            request.shapes,
            admitted_qualifiers=request.admitted_qualifiers,
            admitted_ties=request.admitted_ties,
            withheld_measure_axes=request.withheld_measure_axes,
            dropped_qualifier_phrases=request.dropped_qualifier_phrases,
            candidate_menus=request.candidate_menus,
            frame=request.frame,
            refused=request.refused,
            availability=request.availability,
            llm=llm,
        )
        if output.ask or not 0 <= output.chosen_shape_index < len(request.shapes):
            return BindResult(output=output, binder=self.name), usage
        shapes = request.shapes
        output = with_valid_requested_all(
            output, shapes[output.chosen_shape_index], request.dropped_qualifier_phrases
        )
        ratings = shape_ratings(output, len(shapes))
        if pick_rating(shapes, output, ratings) < DECLINE_FLOOR:
            return BindResult(output=declined(output), binder=self.name), usage
        pool, holds = rated_pool(shapes, output, ratings)
        choice = request.apply_policies(pool, ratings=ratings, holds=holds, drafts=output.bindings)
        elected = nominated_near_best(
            reelect(output, choice, shapes, request.admitted_qualifiers), ratings
        )
        result = elected_result(
            request,
            elected=elected.chosen_shape_index,
            drafts=elected.bindings,
            binder=self.name,
            pool=pool,
            choice=choice,
            reply=elected,
        )
        return result, usage


_UNRATED_PICK_ASK = "the reply rates its chosen shape as measuring something else"


def declined(output: _UniversalBindOutput) -> _UniversalBindOutput:
    """`output` as a decline, so the part refuses as a reply that asked does."""
    return output.model_copy(
        update={
            "ask": _UNRATED_PICK_ASK,
            "bindings": [],
            "also_plausible": None,
            "nearest_refused_index": None,
            "unplaced": [],
        }
    )


def with_valid_requested_all(
    output: _UniversalBindOutput, pick: ShapeDraft, dropped_qualifier_phrases: Sequence[str]
) -> _UniversalBindOutput:
    """Validate `requested_all` claims on the pick, before the pool and `reelect` read them.

    The drafts as written are validated too, else a demoted claim would return when `reelect`
    grounds from them.
    """
    update: dict[str, object] = {}
    update["bindings"], _applied = validate_requested_all_bindings(
        output.bindings, dropped_qualifier_phrases, slot_keys=pick.slot_keys
    )
    if output.drafted is not None:
        update["drafted"], _applied = validate_requested_all_bindings(
            output.drafted, dropped_qualifier_phrases, slot_keys=pick.slot_keys
        )
    return output.model_copy(update=update)


def shape_ratings(output: _UniversalBindOutput, size: int) -> dict[int, float]:
    """The reply's rating by menu index. Bad indices are skipped, out-of-range ratings read 0, the
    last duplicate wins, and readers treat a missing shape as 0.
    """
    return {
        entry.index: entry.rating if 0.0 <= entry.rating <= 1.0 else 0.0
        for entry in output.measuring
        if 0 <= entry.index < size
    }


def pick_rating(
    shapes: Sequence[ShapeDraft], output: _UniversalBindOutput, ratings: Mapping[int, float]
) -> float:
    """An unrated pick takes the best rating of a shape the menu states as its reading, else 0."""
    chosen = output.chosen_shape_index
    if chosen in ratings:
        return ratings[chosen]
    return max(
        (
            rating
            for index, rating in ratings.items()
            if index != chosen
            and states_same_reading(shapes[chosen], shapes[index], output.bindings)
        ),
        default=0.0,
    )


def rated_pool(
    shapes: Sequence[ShapeDraft], output: _UniversalBindOutput, ratings: Mapping[int, float]
) -> tuple[PolicyPool, dict[int, bool]]:
    """The rated pool of the elected shape, and whether each has its mentioned values.

    The pick stays whatever its rating, as do shapes the menu states as its reading, so the rank
    tie-break can choose. Any other shape must share its denominator and have every named value, so
    the phrase's words stand before any policy runs.
    """
    chosen = output.chosen_shape_index
    pick = shapes[chosen]
    denominator = stated_reading(pick).denominator
    best = max(ratings.values(), default=0.0)
    holds = {chosen: True}
    for index, shape in enumerate(shapes):
        if index == chosen:
            continue
        if states_same_reading(pick, shape, output.bindings):
            holds[index] = holds_mentioned_values(pick, shape, output.bindings)
            continue
        rating = ratings.get(index, 0.0)
        if (
            rating > RATED_POOL_FLOOR
            and near_best(rating, best, RATED_POOL_FRACTION)
            and stated_reading(shape).denominator == denominator
            and holds_mentioned_values(pick, shape, output.bindings)
        ):
            holds[index] = True
    return PolicyPool(measuring=tuple(holds)), holds


def nominated_near_best(
    output: _UniversalBindOutput, ratings: Mapping[int, float]
) -> _UniversalBindOutput:
    """Keep only nominations rated near the best. No denominator test, so a highly rated reading of
    another denominator stays a rival.
    """
    if not output.also_plausible:
        return output
    best = max(ratings.values(), default=0.0)
    kept = [
        index
        for index in output.also_plausible
        if near_best(ratings.get(index, 0.0), best, RATED_POOL_FRACTION)
    ]
    if kept == output.also_plausible:
        return output
    return output.model_copy(update={"also_plausible": kept})


def near_best(rating: float, best: float, fraction: float) -> bool:
    """A rating exactly at the bound counts, whatever the float product rounds to."""
    return rating >= (1.0 - fraction) * best - _BOUND_SLACK
