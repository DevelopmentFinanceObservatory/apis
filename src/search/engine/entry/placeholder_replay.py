"""Rebuild a dataset_resubmit placeholder entry that carries its part's form
(`ResubmitPlaceholderEntry.form`) with no model call.

A refusal the reads decided, which the pass returned before any binder call
(`RegionResult.binder_awaited` false), is resolved again from its form through the parsed
fan-out (`dataset_entries.resolve_parsed_entries`) under a model that refuses every call
(`_WithheldModel`), so the code that refused the part refuses it again with its reason,
options, terms and refs. A part whose replay reaches the model, or whose replay fails or
runs out of time, comes back as the bare stub of its posted reason, logged at warning; the
click on its sibling never fails for it (`replayed_regions`).

A refusal that offers a choice after the bind, `unit_not_resolved` or `role_not_resolved`,
is built from its form and the closed-vocabulary facts the entry posts beside it, with no
read (`choice_region`).
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping

from dc_sdmx import SdmxClient as MaterialiseSdmxClient
from entity_resolution import Admission, EntityResolver
from materialise import GraphReader
from materialise.rate_tables import RateTableCache
from search.engine.binders.base import (
    BindRequest,
    BindResult,
    QuantityRequest,
    StatedWordsRequest,
)
from search.engine.clients.graph import EngineGraphClient
from search.engine.clients.llm import SupportsLLM
from search.engine.clients.sdmx import EngineSdmxClient
from search.engine.config import settings
from search.engine.entry.dataset_entries import resolve_parsed_entries
from search.engine.entry.parsed import interpret_parts
from search.engine.errors import EngineInputError
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.quantity_read import QuantityOutput
from search.engine.region.phase_place_materialise import unit_alternatives
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.region.result import RegionResult, with_entity_words
from search.engine.unit.bind import UnitDefaultPolicy, UnitNotResolved, bind_unit_text
from search.models import ResubmitParsedEntry, ResubmitPlaceholderEntry
from series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)

# The refusals a placeholder rebuilds from its posted facts rather than by a replay.
CHOICE_REASONS = frozenset({"unit_not_resolved", "role_not_resolved"})


def replays_form(entry: ResubmitPlaceholderEntry) -> bool:
    """Whether `entry` is rebuilt by resolving its form again (`replayed_regions`)."""
    return entry.form is not None and entry.reason not in CHOICE_REASONS


class _ModelWithheld(Exception):
    """A replayed form reached a model call."""


class _WithheldModel:
    """The binder and model a replay runs under: every call raises `_ModelWithheld` and
    records the fan-out index of the part that made it in `reached`, or every index where
    the call names no part (`everyone`)."""

    name = "withheld"
    model = "withheld"
    reads_query_text = False

    def __init__(self) -> None:
        self.reached: set[int] = set()
        self.everyone = False

    def _refuse(self, part: int | None) -> _ModelWithheld:
        if part is None:
            self.everyone = True
        else:
            self.reached.add(part)
        return _ModelWithheld("a replayed placeholder form reached a model call")

    async def read_quantity(
        self, request: QuantityRequest, *, llm: SupportsLLM
    ) -> tuple[QuantityOutput, dict | None]:
        raise self._refuse(request.part)

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        raise self._refuse(request.part)

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        raise self._refuse(request.part)

    async def generate_structured(self, *, prompt: str, system: str, schema: type) -> tuple:
        raise self._refuse(None)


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
) -> dict[int, RegionResult]:
    """The regions `entries`' forms resolve to again, by posted index, each carrying its
    entry's own facts (`_restated`). An entry missing from the result is restated as its
    stub: its replay reached a model call, or the replay failed or ran out of time."""
    model = _WithheldModel()
    try:
        regions = await resolve_parsed_entries(
            [
                (index, ResubmitParsedEntry(part=entry.form))
                for index, entry in entries
                if entry.form
            ],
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
            "placeholder entries %s restated as stubs: their replay failed on %s: %s",
            [index for index, _ in entries],
            type(exc).__name__,
            exc,
        )
        return {}
    rebuilt: dict[int, RegionResult] = {}
    for position, (index, entry) in enumerate(entries):
        region = regions[index]
        if model.everyone or position in model.reached or region.status != "no_data":
            logger.warning(
                "placeholder entry %d (%s) restated as a stub: its replay reached a model call",
                index,
                entry.reason,
            )
            continue
        rebuilt[index] = _restated(region, entry)
    return rebuilt


def _restated(region: RegionResult, entry: ResubmitPlaceholderEntry) -> RegionResult:
    """`region`, a replayed form's refusal, carrying what its entry posts: its variable
    text, separation, origin, excluded sources and restatement, and the warnings it
    carries, the part's own. A warning the form raises on the parsed door alone, such as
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


def choice_region(entry: ResubmitPlaceholderEntry, index: int) -> RegionResult:
    """The `unit_not_resolved` or `role_not_resolved` refusal `entry` restates, built from
    its form and the facts it posts beside it with no read or model call. Its options are
    built from the form as the first answer's were (`conjoin._options`). It states no
    entity refs, since it binds no place (`RegionResult.refs_unread`).

    A unit refusal reads its currencies again from the form's unit text under the posted
    bound roles (`unit.bind.bind_unit_text`), and refuses `request_invalid` where that text
    does not refuse. A role refusal states the posted readings and untold places, its
    untold names in the form's order. Two untold places written alike are told apart by
    no label here, which only the graph holds (`RegionResult.untold_labels`)."""
    form = entry.form
    assert form is not None and entry.reason in CHOICE_REASONS, (
        "choice_region restates a choice refusal's posted form"
    )
    pointer = f"/input/entries/{index}/form"
    interpretation = interpret_parts([form], pointer_prefixes=[pointer])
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
            raise EngineInputError(
                f"entry {index}'s unit text does not refuse unit_not_resolved",
                code="request_invalid",
                pointer=f"{pointer}/unit_text",
            )
        return dataclasses.replace(
            region,
            unit_alternatives=unit_alternatives(outcome),
            unit_bound_roles=frozenset(entry.bound_roles),
        )
    untold = {text for group in entry.untold_groups for text in group}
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
    refusal returns before completion (`unit.bind._complete`)."""
    raise _BaseYearRead
