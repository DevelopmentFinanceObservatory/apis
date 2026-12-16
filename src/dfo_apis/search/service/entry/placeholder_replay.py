"""Rebuild a dataset_resubmit placeholder entry that includes its part's form
(`ResubmitPlaceholderEntry.form`) with no model call.

A refusal the reads decided, which the pass returned before any binder call
(`RegionResult.binder_awaited` false), is resolved again from its form through the parsed
fan-out (`dataset_entries.resolve_parsed_entries`) under a model that refuses every call
(`_WithheldModel`), so the code that refused the part refuses it again with its reason,
options, terms and refs. Each form replays in its fan-out, concurrently under the
request semaphore, to the request deadline. A part whose replay reaches the model, refuses
for another reason, stands on a degraded read, fails or runs out of time comes back as the
bare stub of its posted reason, logged; the other replays keep their rebuilt parts, and the
click on the sibling never fails for it (`replayed_regions`). Forms past the replay budget,
the parsed door's part and entity caps, are restated as stubs too (`within_budget`).

A refusal that offers a choice after the bind, `unit_not_resolved` or `role_not_resolved`,
is built from its form and the closed-vocabulary facts the entry posts beside it, with no
read (`choice_region`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Mapping

from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    QuantityRequest,
    StatedWordsRequest,
)
from dfo_apis.search.models.doors.request import (
    ParsedPart,
    ResubmitParsedEntry,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.reading.matches.entity_checks import entity_count
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.reading.words.unit_text import (
    UnitDefaultPolicy,
    UnitNotResolved,
    bind_unit_text,
)
from dfo_apis.search.resolve.answer.candidates.phase_place_materialise import unit_alternatives
from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool
from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
from dfo_apis.search.resolve.records.result import RegionResult, with_entity_words
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.config import SEARCH_MAX_PARTS, settings
from dfo_apis.search.runtime.errors import EngineInfraError, EngineInputError
from dfo_apis.search.service.entry.dataset_entries import resolve_parsed_entries
from dfo_apis.search.service.entry.parsed import interpret_parts
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader

logger = logging.getLogger(__name__)

# The refusals a placeholder rebuilds from its posted facts.
CHOICE_REASONS = frozenset({"unit_not_resolved", "role_not_resolved"})


def replays_form(entry: ResubmitPlaceholderEntry) -> bool:
    """Whether `entry` is rebuilt by resolving its form again (`replayed_regions`)."""
    return entry.form is not None and entry.reason not in CHOICE_REASONS


def within_budget(
    entries: list[tuple[int, ResubmitPlaceholderEntry]],
) -> list[tuple[int, ResubmitPlaceholderEntry]]:
    """The first of `entries` whose forms fit the replay budget, in entry order: at most
    `SEARCH_MAX_PARTS` forms (`caps.max_parts`) naming at most `max_entities` distinct
    entities together (`caps.max_entities`, counted as `entity_checks.entity_count` counts
    them). A form past the budget is restated as its stub, so a click never refuses for it."""
    kept: list[tuple[int, ResubmitPlaceholderEntry]] = []
    forms: list[ParsedPart] = []
    for index, entry in entries:
        if (
            entry.form is None
            or len(kept) >= SEARCH_MAX_PARTS
            or entity_count([*forms, entry.form]) > settings().max_entities
        ):
            logger.warning(
                "placeholder entries from %d restated as stubs: past the replay budget", index
            )
            break
        kept.append((index, entry))
        forms.append(entry.form)
    return kept


class _ModelWithheld(Exception):
    """A replayed form reached a model call."""


class _WithheldModel:
    """The binder and model one form's replay runs under: every call raises
    `_ModelWithheld` and is recorded in `reached`."""

    name = "withheld"
    model = "withheld"
    reads_query_text = False

    def __init__(self) -> None:
        self.reached = False

    def _refuse(self) -> _ModelWithheld:
        self.reached = True
        return _ModelWithheld("a replayed placeholder form reached a model call")

    async def read_quantity(
        self, request: QuantityRequest, *, llm: SupportsLLM
    ) -> tuple[QuantityOutput, dict | None]:
        raise self._refuse()

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        raise self._refuse()

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        raise self._refuse()

    async def generate_structured(self, *, prompt: str, system: str, schema: type) -> tuple:
        raise self._refuse()


@dataclasses.dataclass(frozen=True, slots=True)
class Replayed:
    """What `replayed_regions` rebuilt: the regions by posted index, and the indices whose
    replay failed, ran out of time or read degraded, whose stub is marked degraded so no
    cache stores the response (`RegionResult.degraded`)."""

    regions: dict[int, RegionResult]
    lost: frozenset[int]


# The failures a replay expects from its reads, logged without a traceback.
_EXPECTED_FAILURES = (TimeoutError, EngineInfraError, EngineInputError)


async def replayed_regions(
    entries: list[tuple[int, ResubmitPlaceholderEntry]],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    pac: bool,
    deadline: float,
    coverage: CoverageSnapshot,
) -> Replayed:
    """The regions `entries`' forms resolve to again, by posted index, each including its
    entry's facts (`_restated`). Each form replays in its fan-out under a separate
    `_WithheldModel`, concurrently, its legs under the request semaphore and `deadline`.
    An entry missing from the result is restated as its stub: its replay reached a model
    call, refused for a reason other than its entry's, stood on a degraded read, failed or
    ran out of time. The last two leave a stub a later read may not repeat, so their
    indices are `Replayed.lost`. A failure the reads expect (`_EXPECTED_FAILURES`) is
    logged at warning and any other with its traceback."""

    async def replay(
        index: int, entry: ResubmitPlaceholderEntry
    ) -> tuple[RegionResult | None, bool]:
        assert entry.form is not None, "a replayed placeholder carries its form"
        model = _WithheldModel()
        try:
            regions = await resolve_parsed_entries(
                [(index, ResubmitParsedEntry(part=entry.form))],
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=model,
                binder=model,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                pac=pac,
                deadline=deadline,
                include_option_coverage=False,
                stream_slot_options=False,
                include_observations=False,
                stream_observations=False,
                coverage=coverage,
            )
        except Exception as exc:
            logger.warning(
                "placeholder entry %d (%s) restated as a stub: its replay failed on %s: %s",
                index,
                entry.reason,
                type(exc).__name__,
                exc,
                exc_info=not isinstance(exc, _EXPECTED_FAILURES),
            )
            return None, True
        region = regions[index]
        if model.reached or region.degraded or region.no_data_reason != entry.reason:
            logger.warning(
                "placeholder entry %d (%s) restated as a stub: its replay %s",
                index,
                entry.reason,
                "reached a model call"
                if model.reached
                else f"answered {region.status} {region.no_data_reason}"
                + (" on a degraded read" if region.degraded else ""),
            )
            return None, region.degraded and not model.reached
        return _restated(region, entry), False

    replays = await asyncio.gather(*(replay(index, entry) for index, entry in entries))
    indexed = list(zip((index for index, _ in entries), replays, strict=True))
    return Replayed(
        regions={index: region for index, (region, _) in indexed if region is not None},
        lost=frozenset(index for index, (_, lost) in indexed if lost),
    )


def _restated(region: RegionResult, entry: ResubmitPlaceholderEntry) -> RegionResult:
    """`region`, a replayed form's refusal, including what its entry posts: its variable
    text, separation, origin, excluded sources and restatement, and the warnings it
    includes, the part's warnings. A warning the form raises on the parsed door alone, such as
    `time_window_defaulted` on a raw-text part, stays off."""
    return dataclasses.replace(
        region,
        variable_text=entry.variable_text,
        separate=entry.separate,
        origin=entry.origin,
        excluded_sources=frozenset(entry.excluded_sources),
        restatement=entry.restatement,
        warnings=tuple(entry.warnings),
    )


def choice_region(entry: ResubmitPlaceholderEntry, index: int) -> RegionResult | None:
    """The `unit_not_resolved` or `role_not_resolved` refusal `entry` restates, built from
    its form and the facts it posts beside it with no read or model call. Its options are
    built from the form as the first answer's were (`conjoin._options`). It states no
    entity refs, since it binds no place (`RegionResult.refs_unread`).

    A unit refusal reads its currencies again from the form's unit text under the posted
    bound roles (`unit.bind.bind_unit_text`). A role refusal states the posted readings and
    untold places, its untold names in the form's order. Two untold places written alike
    are told apart by no label here, which only the graph contains
    (`RegionResult.untold_labels`). None, logged, where current facts do not support the
    refusal: a form the parsed door refuses (`parsed.interpret_parts`), a unit text that
    does not refuse, or a reading that does not direct exactly the untold places; the part
    is then restated as its stub. It reads nothing, so the door's first validation loop
    calls it."""
    form = entry.form
    assert form is not None and entry.reason in CHOICE_REASONS, (
        "choice_region restates a choice refusal's posted form"
    )
    pointer = f"/input/entries/{index}/form"
    try:
        interpretation = interpret_parts([form], pointer_prefixes=[pointer])
    except EngineInputError as exc:
        logger.warning(
            "placeholder entry %d restated as a stub: the parsed door refuses its form: %s",
            index,
            exc,
        )
        return None
    region = RegionResult(
        variable_text=entry.variable_text,
        status="no_data",
        specs=(),
        no_data_reason=entry.reason,
        warnings=tuple(entry.warnings),
        timing_by_step={},
        earliest_index=index,
        separate=entry.separate,
        origin=entry.origin,
        excluded_sources=frozenset(entry.excluded_sources),
        restatement=entry.restatement,
        parsed_form=form,
        refs_unread=True,
    )
    region = with_entity_words(
        region,
        interpretation.entity_words[0],
        surfaces=interpretation.entity_surfaces[0],
    )
    if entry.reason == "unit_not_resolved":
        assert form.unit_text is not None, "the entry's validator requires the unit text"
        policy = UnitDefaultPolicy(
            currency=settings().unit_default_currency, base_year=_no_base_year
        )
        try:
            outcome = bind_unit_text(
                form.unit_text, policy=policy, bound_roles=frozenset(entry.bound_roles)
            )
        except _BaseYearRead:
            outcome = None
        if not isinstance(outcome, UnitNotResolved):
            logger.warning(
                "placeholder entry %d restated as a stub: its unit text no longer refuses",
                index,
            )
            return None
        return dataclasses.replace(
            region,
            unit_alternatives=unit_alternatives(outcome),
            unit_bound_roles=frozenset(entry.bound_roles),
        )
    untold = {text for group in entry.untold_groups for text in group}
    if not untold or any(set(reading) != untold for reading in entry.direction_readings):
        logger.warning(
            "placeholder entry %d restated as a stub: its readings do not direct exactly "
            "its untold places",
            index,
        )
        return None
    return dataclasses.replace(
        region,
        unresolved_entity_names=tuple(
            dict.fromkeys(e.identity for e in form.entities or () if e.identity in untold)
        ),
        untold_groups=tuple(tuple(group) for group in entry.untold_groups),
        untold_labels=(None,) * len(entry.untold_groups),
        role_assignments=tuple(dict(reading) for reading in entry.direction_readings),
    )


class _BaseYearRead(Exception):
    """The unit binder asked for a base year, which only a text that does not refuse does."""


def _no_base_year() -> int:
    """The base year of a unit text that refuses, which the unit binder never reads: a
    refusal returns before completion (`unit_text.complete`)."""
    raise _BaseYearRead
