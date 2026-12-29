"""An answer over a dataset whose current stored version is withdrawn states what was asked
and nothing read from the data (`search.engine.withheld_figures`)."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import time
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Collection, Iterable, Iterator
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeAliasType, cast, get_args

import pytest
from pydantic import BaseModel

from dfo_apis.search.families.dataset_content import lookup_names
from dfo_apis.search.models.outcomes import NoData
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import (
    ParsedInput,
    ResolveOptions,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    PartSource,
    Resolution,
    ResolveResponse,
    UnsupportedPart,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.models.spec.options import SlotOption
from dfo_apis.search.models.spec.resolved_facts import DownloadFacts, DownloadLicence
from dfo_apis.search.models.spec.scope import (
    DerivedSide,
    DerivedWhole,
    Option,
    OptionAvailability,
    SideBinding,
    SlotBinding,
)
from dfo_apis.search.models.spec.spec import NearestRealSpec, Relaxation, Spec
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.grammar import GraphRef, SlotValue, TimeWindow
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityBindingAbsent
from dfo_apis.search.models.terms.vocab import (
    DepartureCode,
    NoDataGate,
    ObservationsOmissionReason,
)
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.scope.axes.provider_options import basis_conflicts, scope_option
from dfo_apis.search.scope.compile import Compiled
from dfo_apis.search.scope.compile import compile as compile_scope
from dfo_apis.search.scope.edits import apply_binding
from dfo_apis.search.scope.rules import CONFLICTS
from dfo_apis.search.scope.tables import AxisTable, CompileFacts, Conflict
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer.candidates import Expanded, PartReadings
from dfo_apis.v2.answer.expand import withheld
from dfo_apis.v2.answer.projection import project, project_named
from dfo_data_tools.indexes.code_index.model.scope_conventions import INCLUSIVE_SOURCES
from dfo_data_tools.platform.runtime.request_deadline import until_deadline
from search.engine import withheld_fields, withheld_figures, withheld_options
from search.engine.app import search_documents
from search.engine.deps import SearchDeps, search_deps
from search.engine.envelope import iter_response_specs, now_ms
from search.engine.events import (
    DoneEvent,
    DoneTelemetry,
    EntityOptionsEvent,
    Event,
    FacetOptionsEvent,
    LateDepartures,
    ObservationsEvent,
    PartSources,
    PlaceOptionsEvent,
    ResponseEvent,
    SentenceEvent,
    SlotOptionsEvent,
)
from search.engine.response_cache_keys import from_entry, to_entry
from search.engine.withheld_fields import (
    DEPARTURES,
    FIELDS,
    WARNINGS,
    Row,
    UnruledField,
    Whose,
    models_in,
    without_data,
    without_others,
)
from search.engine.withheld_figures import withhold, withholding
from search.engine.withheld_options import Picks
from search.scope.side import side_rule
from tests.apis.search import test_composite_answer as composite
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search import test_whole_total_bind_e2e as whole
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope import test_whole_option as whole_option
from tests.apis.search.support._harness import (
    offline_events,
    offline_resolve,
)
from tests.apis.search.support._oda_answer import oda_to_kenya as _oda_to_kenya
from tests.apis.search.support._picks import Pick, stated_picks
from tests.apis.search.test_minted_sources import (
    _coverage,  # noqa: F401  # fixture
    _extender_release,  # noqa: F401  # fixture
    listing,  # noqa: F401  # fixture
)
from tests.apis.search.test_response_cache_concurrency import _make_scope
from tests.apis.v2.answer.conftest import CONTEXT, schema_errors
from tests.apis.v2.answer.test_projection import PANEL
from tests.fixtures import make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_DONORS_TO_ETHIOPIA = {
    (dac2a.DAC2A_MEMBER, dac2a.FRA, dac2a.ETH): 100,
    (dac2a.DAC2A_MEMBER, dac2a.DEU, dac2a.ETH): 200,
}
# Gross grants, an aid type beside the total ODA the questions ask for.
_OTHER_AID_TYPE = (
    "Amount_FinancialFlow_Gross_Disbursement_DACTypeOfFinanceGrants_DAC2aAidType201_Nominal"
)
# Each question names a group, so its answer counts the group's members.
_GROUP_QUESTIONS = {
    "every-donor": (
        lambda: dac2a.fresh_request(
            [("to", "Ethiopia")],
            message="official development assistance from every donor to Ethiopia",
            open_role="donor",
            time_text="latest",
        ),
        _DONORS_TO_ETHIOPIA,
    ),
    "every-recipient": (dac2a.SCENARIOS["H1"], dac2a.HELD),
    "every-recipient-latest": (dac2a.SCENARIOS["H1-latest"], dac2a.HELD),
}


_LICENCE = DownloadLicence(label="an open licence")


def _group_answer(monkeypatch: pytest.MonkeyPatch, question: str) -> Resolution:
    request, held = _GROUP_QUESTIONS[question]
    dac2a.patched_coverage(monkeypatch, held)
    response = offline_resolve(
        request(),
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(held),
    )
    assert isinstance(response, Resolution)
    # The offline catalogue names no licence.
    (part,) = response.parts
    assert isinstance(part, DefinitePart) and part.spec.resolved.download is not None
    download = part.spec.resolved.download.model_copy(update={"licence": _LICENCE})
    resolved = part.spec.resolved.model_copy(update={"download": download})
    spec = part.spec.model_copy(update={"resolved": resolved})
    return response.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]})


def _stated(part: Part) -> str:
    """What a reader sees of `part`: its sentence, departures and coverage line."""
    lines = [part.rendered_sentence or "", *(departure.text for departure in part.departures)]
    if isinstance(part, DefinitePart):
        lines += [
            part.spec.resolved.rendered_sentence or "",
            json.dumps(part.spec.resolved.coverage.model_dump(mode="json")),
        ]
    return "\n".join(lines)


def _digits(text: str) -> set[str]:
    """The numbers in `text`, without the digit of a table's name such as DAC2a."""
    return set(re.findall(r"(?<![A-Za-z\d])\d+", text))


@pytest.mark.parametrize("code", ["observations_withdrawn", "withdrawal_check_failed"])
@pytest.mark.parametrize("cached", [False, True], ids=["computed", "from-the-cache"])
@pytest.mark.parametrize("question", _GROUP_QUESTIONS)
def test_a_withheld_group_answer_holds_no_digit_the_question_lacks(
    monkeypatch: pytest.MonkeyPatch, question: str, cached: bool, code: str
) -> None:
    """The question's own years may stand. An answer stored before the takedown is worded as
    one computed after it. A dataset that could not be checked is worded as a withdrawn one,
    and `code` is both the omission's reason and the part's warning."""
    response: ResolveResponse = _group_answer(monkeypatch, question)
    computed = response
    if cached:
        response = from_entry(
            to_entry(response)[0],
            query=response.query_echo.raw_query,
            extract_skipped=False,
            start_ms=now_ms(),
            llm_usage=None,
        )
    asked = {"2019", "2021"} if question == "every-recipient" else set()
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    assert _digits(_stated(part)) - asked

    known = frozenset({part.spec.spec_id}) if code == "observations_withdrawn" else None
    answer = withhold(response, known)

    (shown,) = answer.shown.parts
    assert isinstance(shown, DefinitePart)
    assert _digits(_stated(shown)) - asked == set()
    assert _digits(answer.shown.rendered_sentence or "") - asked == set()
    resolved = shown.spec.resolved
    assert (resolved.headline, resolved.scope) == (None, None)
    # Of the file's facts only the licence, which is the source's, stays.
    assert resolved.download == DownloadFacts(rows_exact=False, licence=_LICENCE)
    assert (resolved.stat_vars.member_count, resolved.stat_vars.member_count_exact) == (0, False)
    assert resolved.observations is not None and resolved.observations.omitted is not None
    assert resolved.observations.omitted.reason == code
    assert (resolved.observations.series, resolved.observations.total_obs) == ([], 0)
    assert [w.spec_id for w in shown.warnings if w.code == code] == [part.spec.spec_id]
    assert {(row.years, row.series) for row in shown.sources} <= {(None, None)}
    fresh = withhold(computed, known).shown.parts[0]
    assert _stated(shown) == _stated(fresh)
    # The definition and the names it bound are the question's.
    assert shown.spec.definition == part.spec.definition


_RECORDINGS = Path(__file__).parents[2] / "fixtures"
_CONTRACT = Path(__file__).parents[3] / "contract"


def _resolutions(document: object) -> Iterator[Resolution]:
    """Every resolution in a recording, less those a scenario breaks on purpose."""
    if isinstance(document, dict):
        if document.get("kind") == "resolution" and isinstance(document.get("parts"), list):
            with suppress(ValueError):
                yield Resolution.model_validate(document)
            return
        document = list(document.values())
    if isinstance(document, list):
        for item in document:
            yield from _resolutions(item)


def _recorded_answers() -> list[tuple[str, Resolution]]:
    folders = (
        _RECORDINGS / "recorded_answers",
        _RECORDINGS / "consumer_surface_recordings",
        _CONTRACT / "client" / "scenarios",
    )
    answers = PANEL + [
        (path.stem, answer)
        for folder in folders
        for path in sorted(folder.glob("*.json"))
        for answer in _resolutions(json.loads(path.read_bytes()))
    ]
    return [(case, _with_source_ids(answer)) for case, answer in answers]


def _with_source_ids(response: Resolution) -> Resolution:
    """`response` with the identity the engine gives each source row that states years, and its
    id, which no recording holds: the part's own on the current row, else the one it posts."""

    def named(row: PartSource, index: int, part: DefinitePart | NoDataPart) -> PartSource:
        entry = row.request.entries[index] if row.request else None
        if row.years is None:
            return row
        if row.current and isinstance(part, DefinitePart):
            served = part.spec.definition.identity
            return row.model_copy(update={"spec_id": part.spec.spec_id, "served": served})
        assert isinstance(entry, ResubmitIdentityEntry)
        return row.model_copy(
            update={"spec_id": identity_spec_id(entry.identity), "served": entry.identity}
        )

    parts = [
        part.model_copy(update={"sources": [named(row, index, part) for row in part.sources]})
        if isinstance(part, DefinitePart | NoDataPart)
        else part
        for index, part in enumerate(response.parts)
    ]
    return response.model_copy(update={"parts": parts})


RECORDED = _recorded_answers()

_NOT_FROM_THE_DATA = re.compile(
    r"""
    # Ids, hashes and versions.
    (^|.*\.)(spec_id|shape_id|member_digest|coverage_stamp|capability_version|rule_version
      |schema_version|measure)$
    | .*\.offers\.\[\]$ | .*scope_choices\.(choices\.\[\]\.)?id$
    # The definition, whose hash is the dataset's id.
    | (^|.*\.)(definition|identity|base|compiled\.identity)\..*
    # Names, of properties, codes and units.
    | .*(property|measurement_denominator|ref|facets\.unit)\.(ref|label)$
    | .*(shape|expansion\.added\.\[\]|scope_choices\.choices\.\[\]\.options\.\[\])\.label$
    | .*\.(option_id|active)$
    # What the reader asked, and where in the question it stands.
    | (restatement|operations)\..* | .*\.trace\.requested_window\..*
    | .*\.(start|end)$ | .*entity_choice$
    # Counts that follow from the definition, and the service's own settings and timings.
    | .*\.shape\.member_count$ | .*\.stat_vars\.served_count$
    | .*\.open_axis_facts\.\[\]\.distinct_count$ | candidates\.max_candidates$
    | .*\.default_base_year$ | timing_ms\..*
    """,
    re.VERBOSE,
)
"""Where a withheld part may hold a number that its question and its definition do not."""


def _numbers(value: object, path: tuple[str, ...] = ()) -> Iterator[tuple[str, str]]:
    """Each number in `value`, a part as JSON, with the path it stands at."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _numbers(item, (*path, key))
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item, (*path, "[]"))
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield ".".join(path), str(value)
    elif isinstance(value, str):
        for number in _digits(value.replace(",", "")):
            yield ".".join(path), number


def _asked_numbers(response: Resolution, part: Part) -> set[str]:
    """The numbers of the question, and the years, units and names its definitions bind. A
    candidates part also counts its readings."""
    held = {number for _, number in _numbers(response.query_echo.raw_query or "")}
    for spec in iter_response_specs([part]):
        window = spec.definition.identity.requested_window
        held |= {number for _, number in _numbers(window.model_dump(mode="json"))}
        held |= _digits(spec.resolved.shape.label)
        unit = spec.resolved.facets.get("unit")
        held |= _digits(unit.label or "") if unit is not None else set()
    if isinstance(part, CandidatesPart):
        held.add(str(len(part.candidates.specs)))
    return held


def _left(response: Resolution, part: Part) -> set[tuple[str, str]]:
    """The numbers of the withheld `part` that only the data can have given. A zero is the
    neutral value of a count the wire requires."""
    asked = _asked_numbers(response, part) | {"0"}
    return {
        (path, number)
        for path, number in _numbers(part.model_dump(mode="json"))
        if number not in asked and not _NOT_FROM_THE_DATA.match(path)
    }


@pytest.mark.parametrize(("case", "response"), RECORDED, ids=[case for case, _ in RECORDED])
def test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked(
    caplog: pytest.LogCaptureFixture, case: str, response: Resolution
) -> None:
    """Each recorded answer, which lost the facts its renderer read, is worded again, says why
    each of its Specs has no figure and holds no number that only the data can have given, in
    any field of `/api` or in what `/v2` makes of it."""
    answer = withhold(response, None)

    assert "withholding_failed" not in caplog.text
    assert isinstance(answer.shown, Resolution)
    assert [part.status for part in answer.shown.parts] == [p.status for p in response.parts]
    warned = {
        w.spec_id
        for part in answer.shown.parts
        for w in part.warnings
        if w.code == "withdrawal_check_failed"
    }
    assert warned == answer.reasons.keys()
    for part in answer.shown.parts:
        if isinstance(part, DefinitePart):
            assert part.spec.resolved.headline is None
            assert part.spec.resolved.rendered_sentence
        assert _left(response, part) == set()
    # The neutral values pass the contract's own checks.
    dumped = answer.shown.model_dump(mode="json")
    assert Resolution.model_validate(dumped).model_dump(mode="json") == dumped
    with edit_checks.unchecked():
        projected = project_named(answer.shown, context=CONTEXT)
        before = project(response, context=CONTEXT)
    assert schema_errors(projected.answer) == []
    # A withheld part names the datasets it named before, on both APIs.
    assert [[s.spec_id for s in iter_response_specs([p])] for p in answer.shown.parts] == [
        [s.spec_id for s in iter_response_specs([p])] for p in response.parts
    ]
    assert [_named_datasets(part) for part in projected.answer["parts"]] == [
        _named_datasets(part) for part in before["parts"]
    ]
    # A dataset the answer names with no row of its definition fails the request.
    projected.named.rows_of(projected.answer)
    for part in projected.answer["parts"]:
        for candidate in part.get("candidates", []):
            assert candidate["dataset"] in _withheld_datasets(candidate)
        # A candidate's warning stands on the candidate alone.
        assert _withheld_datasets(part) == ([part["dataset"]] if "dataset" in part else [])
    assert withhold(response, frozenset({"spec_" + "0" * 32})).shown is response


def _withheld_datasets(node: dict[str, Any]) -> list[dict[str, str]]:
    """The dataset each withdrawal warning of a `/v2` part or candidate names."""
    codes = {"observations_withdrawn", "withdrawal_check_failed"}
    return [w["dataset"] for w in node.get("warnings", []) if w["code"] in codes]


def _named_datasets(part: dict[str, Any]) -> list[object]:
    """The dataset of a `/v2` part, then of each of its candidates."""
    return [part.get("dataset"), *(c.get("dataset") for c in part.get("candidates", []))]


def _recorded(case: str) -> Resolution:
    return next(response for name, response in RECORDED if name == case)


def test_a_withheld_answer_names_none_of_the_variables_it_serves() -> None:
    """The read plan names the variables that hold data, which `/v2` lists in a warning."""
    recorded = next(r for _, r in RECORDED if isinstance(r.parts[0], DefinitePart))
    response = recorded.model_copy(deep=True)
    part = cast(DefinitePart, response.parts[0])
    part.spec.resolved.stat_vars.per_series_members = [GraphRef(ref="sv/served", label="Served")]

    shown = cast(Resolution, withhold(response, None).shown)

    held = cast(DefinitePart, shown.parts[0]).spec.resolved
    assert held.stat_vars.per_series_members is None
    assert held.observations is not None
    assert held.observations.omitted is not None


def test_a_part_with_one_withdrawn_candidate_warns_of_that_one() -> None:
    """On `/api` the part warns and names the candidate. On `/v2` the candidate alone warns. The
    other candidate stays as it was."""
    response = _recorded("weo-005")
    (part,) = response.parts
    assert isinstance(part, CandidatesPart)
    withdrawn, clean = part.candidates.specs
    shown = withhold(response, frozenset({withdrawn.spec_id})).shown
    (after,) = shown.parts
    assert isinstance(after, CandidatesPart)
    assert [w.spec_id for w in after.warnings if w.code == "observations_withdrawn"] == [
        withdrawn.spec_id
    ]
    first, second = (spec.resolved.observations for spec in after.candidates.specs)
    assert first is not None and first.omitted is not None
    assert first.omitted.reason == "observations_withdrawn"
    assert second == clean.resolved.observations
    with edit_checks.unchecked():
        (projected,) = project(shown, context=CONTEXT)["parts"]
    named = {candidate["dataset"]["id"]: candidate for candidate in projected["candidates"]}
    assert _withheld_datasets(projected) == []
    assert _withheld_datasets(named[withdrawn.spec_id]) == [named[withdrawn.spec_id]["dataset"]]
    assert _withheld_datasets(named[clean.spec_id]) == []


def test_a_withdrawn_reading_of_an_ambiguous_name_warns_on_its_candidate() -> None:
    """`/v2` reads each reading of an ambiguous name as an answer of its own."""
    asked = next(
        response
        for _, response in RECORDED
        if len(response.parts) == 1
        and isinstance(response.parts[0], NoDataPart)
        and response.parts[0].no_data.reason == "entity_ambiguous"
    )
    readings = [_recorded(case).parts[0] for case in ("crs-001", "crs-025")]
    assert all(isinstance(reading, DefinitePart) for reading in readings)
    expanded = Expanded(asked, {0: PartReadings(cast("Any", tuple(readings)), 2, False)})
    withdrawn = cast("DefinitePart", readings[0]).spec.spec_id
    with edit_checks.unchecked():
        answer = project(withheld(expanded, frozenset({withdrawn})), context=CONTEXT)
    (part,) = answer["parts"]
    named = {c["dataset"]["id"]: _withheld_datasets(c) for c in part["candidates"]}
    assert {key: len(found) for key, found in named.items()}[withdrawn] == 1
    assert sum(len(found) for found in named.values()) == 1
    assert _withheld_datasets(part) == []
    assert schema_errors(answer) == []


def test_a_part_keeps_its_figures_beside_a_withdrawn_equivalent_reading() -> None:
    """On `/api` the part's warning names the reading and not the part's dataset. `/v2` lists no
    equivalent reading, so its answer is the one before the takedown."""
    response = _recorded("choose-option-beside-definite")
    before = response.parts[0]
    assert isinstance(before, DefinitePart)
    (twin,) = before.spec.resolved.equivalent_readings or ()
    shown = withhold(response, frozenset({twin.spec_id})).shown
    after = shown.parts[0]
    assert isinstance(after, DefinitePart)
    assert [w.spec_id for w in after.warnings if w.code == "observations_withdrawn"] == [
        twin.spec_id
    ]
    assert after.rendered_sentence == before.rendered_sentence
    kept, changed = (
        part.spec.resolved.model_dump(exclude={"equivalent_readings"}) for part in (before, after)
    )
    assert kept == changed
    (reading,) = after.spec.resolved.equivalent_readings or ()
    assert reading.resolved.observations is not None
    assert reading.resolved.observations.omitted is not None
    assert reading.resolved.observations.omitted.reason == "observations_withdrawn"
    with edit_checks.unchecked():
        assert project(shown, context=CONTEXT) == project(response, context=CONTEXT)


_SOURCE_FIXTURES = ("_coverage", "_extender_release", "listing")


@pytest.mark.usefixtures(*_SOURCE_FIXTURES)
def test_a_part_with_its_figures_lists_a_withdrawn_source_without_years() -> None:
    """ODA to Kenya reads DAC2a and lists IATI, whose dataset is withdrawn, beside it. The row
    keeps its name and its request, in the answer and in the event that lists the sources again,
    and the rest of the part stays. `/v2` states no year of a source."""
    response = _oda_to_kenya()
    assert isinstance(response, Resolution)
    (before,) = response.parts
    assert isinstance(before, DefinitePart)
    (row,) = [row for row in before.sources if row.years is not None and not row.current]
    assert row.series is not None and row.spec_id is not None
    assert row.spec_id != before.spec.spec_id
    listed = FacetOptionsEvent(
        spec_id=before.spec.spec_id,
        axis="provenance",
        options=[],
        truncated=False,
        sources=[PartSources(part_index=0, sources=before.sources)],
    )
    events: list[Event] = [ResponseEvent(response=response), listed]

    async def through() -> list[Event]:
        return [
            event
            async for event in withholding(
                _replay(events), _Reader({row.spec_id}), previews_asked=False
            )
        ]

    first, second = asyncio.run(through())

    assert isinstance(first, ResponseEvent) and isinstance(second, FacetOptionsEvent)
    (after,) = first.response.parts
    assert isinstance(after, DefinitePart) and second.sources is not None
    bare = row.model_copy(update={"years": None, "series": None})
    for rows in (after.sources, second.sources[0].sources):
        assert rows == [bare if source is row else source for source in before.sources]
    assert after == before.model_copy(update={"sources": after.sources})
    assert first.response.rendered_sentence == response.rendered_sentence
    with edit_checks.unchecked():
        answer = project(first.response, context=CONTEXT)
        assert answer == project(response, context=CONTEXT)
    assert schema_errors(answer) == []


@pytest.mark.usefixtures(*_SOURCE_FIXTURES)
def test_a_cached_answer_still_says_which_dataset_each_source_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where withdrawn datasets are checked, with `/v2` mounted or not. A takedown of an
    unrelated dataset then leaves every source its years."""
    cache = two_part_deps(monkeypatch, _Reader(())).response_cache
    assert cache is not None
    _oda_to_kenya(cache)
    cached = _oda_to_kenya(cache)
    assert cache.stats().hits == 1
    assert withhold(cached, frozenset({"spec_" + "0" * 32})).shown is cached


def _beside(part: Part) -> dict[str, set[tuple[str, str]]]:
    """The years and counts `part` states of each dataset it does not answer with, by the
    dataset's id, each with the place it stands at."""
    found: dict[str, set[tuple[str, str]]] = {}

    def add(spec_id: str | None, place: str, *stated: object) -> None:
        assert spec_id is not None
        dumped = [s.model_dump() if isinstance(s, BaseModel) else s for s in stated]
        numbers = {(f"{place}.{path}", number) for path, number in _numbers(dumped)}
        found.setdefault(spec_id, set()).update(numbers)

    for index, row in enumerate(getattr(part, "sources", [])):
        if row.years is not None:
            add(row.spec_id, f"source {index}", row.years, row.series)
    for spec in iter_response_specs([part]):
        for index, measure in enumerate(spec.resolved.alternative_measures or ()):
            add(measure.definition.spec_id, f"{spec.spec_id} {index}", measure.served_rows)
        scope = spec.resolved.scope_choices
        if scope is None:
            continue
        for index, component in enumerate(scope.compiled.components):
            place = f"{spec.spec_id} component {index}"
            spans = [list(span) for span in component.periods or ()]
            add(identity_spec_id(component.identity), place, spans, component.stat_vars)
        if scope.derived is not None:
            spans = [list(span) for span in scope.derived.years or ()]
            for side in (scope.derived.part, scope.derived.whole):
                add(side.spec_id, f"{spec.spec_id} derived", spans)
    answering = {spec.spec_id for spec in iter_response_specs([part])}
    return {key: numbers for key, numbers in found.items() if numbers and key not in answering}


def test_a_recorded_part_states_nothing_of_another_dataset_that_is_withdrawn() -> None:
    """Every dataset a recorded part names beside its own is withdrawn in turn. Its years and
    counts go, and those of the other datasets, the part's figures and its sentence stay."""
    places: Counter[str] = Counter()
    for case, response in RECORDED:
        for index, part in enumerate(response.parts):
            stated = _beside(part)
            for spec_id, numbers in stated.items():
                shown = withhold(response, frozenset({spec_id})).shown
                assert isinstance(shown, Resolution)
                after = shown.parts[index]
                left = _beside(after)
                assert spec_id not in left, case
                for other in stated.keys() - {spec_id}:
                    # A derived whole states one span of years for two datasets.
                    lost = {place for place, _ in stated[other] - left.get(other, set())}
                    assert all("derived" in place for place in lost), case
                assert after.rendered_sentence == part.rendered_sentence, case
                if isinstance(part, DefinitePart):
                    assert isinstance(after, DefinitePart)
                    resolved = after.spec.resolved
                    assert resolved.headline == part.spec.resolved.headline, case
                    assert resolved.coverage == part.spec.resolved.coverage, case
                places.update(
                    {
                        next((k for k in ("source", "component", "derived") if k in p), "measure")
                        for p, _ in numbers
                    }
                )
    # The recordings hold no derived whole.
    assert places.keys() >= {"source", "component", "measure"}, places


@pytest.mark.parametrize("known", [True, False], ids=["withdrawn", "unchecked"])
def test_a_candidate_keeps_its_figures_beside_its_own_withdrawn_equivalent_reading(
    known: bool,
) -> None:
    """The engine can leave a registry twin on the first of several candidates."""
    twinned = _recorded("choose-option-beside-definite").parts[0]
    response = _recorded("weo-005")
    (part,) = response.parts
    assert isinstance(twinned, DefinitePart) and isinstance(part, CandidatesPart)
    (twin,) = twinned.spec.resolved.equivalent_readings or ()
    first, second = part.candidates.specs
    resolved = first.resolved.model_copy(update={"equivalent_readings": [twin]})
    first = first.model_copy(update={"resolved": resolved})
    held = part.candidates.model_copy(update={"specs": [first, second]})
    response = response.model_copy(update={"parts": [part.model_copy(update={"candidates": held})]})

    answer = withhold(response, frozenset({twin.spec_id}) if known else None)

    (shown,) = answer.shown.parts
    assert isinstance(shown, CandidatesPart)
    codes = {"observations_withdrawn", "withdrawal_check_failed"}
    warned = {w.spec_id for w in shown.warnings if w.code in codes}
    assert warned == ({twin.spec_id} if known else {s.spec_id for s in (first, second, twin)})
    (reading,) = shown.candidates.specs[0].resolved.equivalent_readings or ()
    assert reading.resolved.observations is not None and reading.resolved.observations.omitted
    if known:
        assert shown.rendered_sentence == part.rendered_sentence
        assert shown.candidates.specs[1] is second
    with edit_checks.unchecked():
        projected = project_named(answer.shown, context=CONTEXT)
    projected.named.rows_of(projected.answer)
    assert schema_errors(projected.answer) == []


def test_a_part_that_cannot_be_rebuilt_goes_out_bare_and_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every recorded answer, with the rebuilding of every part and of the answer failing."""

    def fail(*_: object, **__: object) -> None:
        raise LookupError("a field with no ruling")

    for name in ("without_data", "compose_envelope_sentence", "_beside_twins"):
        monkeypatch.setattr(withheld_figures, name, fail)
    bare = 0
    for case, response in RECORDED:
        caplog.clear()
        answer = withhold(response, None)
        assert isinstance(answer.shown, Resolution)
        if answer.shown is response:
            continue
        bare += 1
        assert "withholding_failed" in caplog.text and "no ruling" not in caplog.text, case
        assert {r.levelname for r in caplog.records} == {"ERROR"}
        assert {r.json_fields["event"] for r in caplog.records} == {"withholding_failed"}
        assert [p.status for p in answer.shown.parts] == [p.status for p in response.parts]
        for part, held in zip(answer.shown.parts, response.parts, strict=True):
            assert _left(response, part) == set(), case
            # The check may have worked, and a fault does not clear in a minute.
            assert "minute" not in part.model_dump_json(), case
            # A refusal that states nothing of the data is not rebuilt.
            if part != held and not isinstance(part, UnsupportedPart):
                assert "withdrawal_check_failed" in {w.code for w in part.warnings}, case
        with edit_checks.unchecked():
            projected = project_named(answer.shown, context=CONTEXT)
        projected.named.rows_of(projected.answer)
        assert schema_errors(projected.answer) == [], case
    assert bare > 200


def test_a_stream_whose_later_events_cannot_be_rebuilt_ends_with_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _group_answer(monkeypatch, "every-recipient")
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    spec_id = part.spec.spec_id
    done = DoneEvent(
        elapsed_ms=5, timed_out=False, degraded_leg=False, trace_id="t", telemetry=DoneTelemetry()
    )
    events: list[Event] = [
        ResponseEvent(response=response),
        ObservationsEvent(spec_id=spec_id, observations=SpecObservations.model_construct()),
        done,
    ]

    def fail(*_: object, **__: object) -> None:
        raise LookupError("a field with no ruling")

    monkeypatch.setattr(withheld_figures, "without_data", fail)

    async def through() -> list[Event]:
        return [
            event
            async for event in withholding(
                _replay(events), _Reader({spec_id}), previews_asked=False
            )
        ]

    sent = asyncio.run(through())
    assert [event.kind for event in sent] == ["response", "done"]
    assert sent[1] == done


def test_the_walk_finds_the_figures_of_a_recorded_answer() -> None:
    """Most recorded answers state a number that only their data gave."""
    found = [case for case, answer in RECORDED if any(_left(answer, p) for p in answer.parts)]
    assert len(found) > len(RECORDED) / 2


def test_a_refusal_that_dates_the_data_it_did_not_find_loses_the_years_unchecked() -> None:
    """It names no dataset, so no set of withdrawn ones can hold it."""
    (response,) = [answer for case, answer in PANEL if case == "weo-032"]
    assert [d.code for d in response.parts[0].departures] == ["year_unavailable"]
    (shown,) = cast(Resolution, withhold(response, None).shown).parts
    assert shown.departures == []
    assert "1980" not in (shown.rendered_sentence or "")


@pytest.mark.parametrize("time_text", ["2015-2020", "latest"])
def test_a_withheld_composite_states_no_year_its_tables_serve(
    monkeypatch: pytest.MonkeyPatch, time_text: str
) -> None:
    """Its components state the years each serves, and its provider options the years they
    cover, the active one's label included."""
    composite.streamed_composite(monkeypatch)
    # The imputed table ends in 2020 and the bilateral one goes on.
    provider._cover(monkeypatch, range(2005, 2021))
    request = composite._fresh()
    (asked,) = cast(ParsedInput, request.input).parts
    parts = [asked.model_copy(update={"time_text": time_text})]
    question = composite.QUESTION.replace("2015 to 2020", time_text)
    request = request.model_copy(
        update={
            "input": request.input.model_copy(update={"parts": parts, "user_message": question})
        }
    )
    (response,) = [
        e.response for e in composite.stream_events(request) if isinstance(e, ResponseEvent)
    ]
    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    scope = part.spec.resolved.scope_choices
    assert scope is not None and all(c.periods for c in scope.compiled.components)

    (shown,) = withhold(response, frozenset({part.spec.spec_id})).shown.parts

    assert isinstance(shown, DefinitePart)
    assert _left(response, shown) == set()
    kept = shown.spec.resolved.scope_choices
    assert kept is not None
    assert [c.provenance for c in kept.compiled.components] == [
        c.provenance for c in scope.compiled.components
    ]
    assert [[o.option_id for o in c.options] for c in kept.choices] == [
        [o.option_id for o in c.options] for c in scope.choices
    ]


@pytest.mark.parametrize(
    "option",
    [
        scope_option("inclusive", window=(2020, 2020)),
        scope_option(
            "inclusive",
            OptionAvailability(status="partial", years=[(2005, 2007), (2010, 2020)]),
            window=(2010, 2020),
        ),
        scope_option("inclusive", label="Aid, all donors"),
    ],
    ids=["latest", "partial", "undated"],
)
def test_a_withheld_provider_option_states_no_year(option: Option) -> None:
    shown = without_data(option)
    assert set(_numbers(shown.model_dump(mode="json"))) == set()
    named = scope_option("inclusive").label
    assert shown.label == ("Aid, all donors" if option.label == "Aid, all donors" else named)
    assert shown.option_id == option.option_id


def test_an_option_that_moves_the_destination_states_no_year_in_its_label() -> None:
    """The label of an option that reads developing countries in place of all recipients says
    so after its years."""
    recipients = (provider._ALL_RECIPIENTS, provider._DEVELOPING)
    identity = provider._dac2a_identity("Gross", destination=provider._ALL_RECIPIENTS)

    def inclusive(imputed: Iterable[int]) -> Option:
        facts = provider._dac2a_facts([*imputed], destinations=recipients)
        table = provider.provider_rule(identity, None, facts)
        assert table is not None
        (option,) = [o for o in table.options if o.option_id == "provider:inclusive"]
        return option

    dated = inclusive(range(2016, 2019))
    assert {"2016", "2018"} <= _digits(dated.label)
    shown = without_data(dated)
    assert set(_numbers(shown.model_dump(mode="json"))) == set()
    assert shown.label == inclusive(provider._ALL_YEARS).label


def test_every_field_an_answer_or_its_stream_can_hold_has_a_ruling() -> None:
    """A field added to one of these models, or to a new one inside them, fails here until
    `withheld_fields.FIELDS` says what becomes of it."""
    unread, seen = list(models_in(Event)), set()
    unruled: set[str] = set()
    while unread:
        model = unread.pop()
        if model in seen:
            continue
        seen.add(model)
        origin = model.__pydantic_generic_metadata__["origin"] or model
        row = FIELDS.get(origin)
        if row is None:
            unruled.add(origin.__name__)
            continue
        if not isinstance(row, Row):
            continue
        fields = model.model_fields
        ruled = Counter([*row.stays, *row.emptied, *row.rebuilt])
        held = Counter([*fields, *model.__private_attributes__])
        unruled |= {f"{origin.__name__}.{name}" for name in (ruled - held) + (held - ruled)}
        unread += [
            inner
            for name, info in fields.items()
            if name not in row.emptied
            for inner in models_in(info.annotation)
        ]
    # A withheld Spec's preview is built new, from the reason alone.
    assert unruled == {SpecObservations.__name__}
    # A row for a model nothing holds rules on nothing.
    held_models = {m.__pydantic_generic_metadata__["origin"] or m for m in seen}
    # `IdentitySlot.binding` holds one at version 2, which its annotation leaves out.
    assert FIELDS.keys() - held_models == {IdentityBindingAbsent}


def test_a_figure_of_two_datasets_or_of_an_unknown_one_goes() -> None:
    """A derived whole states the years its part and its whole both serve. A row that does not
    know its dataset cannot be checked, and stays while nothing is withdrawn."""
    ids = ["spec_" + digit * 32 for digit in "123"]
    part, whole = (
        DerivedSide(spec_id=spec_id, option_id="provider:bilateral", populations={})
        for spec_id in ids[:2]
    )
    derived = DerivedWhole(
        axis="provider", kind="option", part=part, whole=whole, years=[(2015, 2020)]
    )
    assert [without_others(derived, frozenset({i})).years for i in ids[:2]] == [None, None]
    assert without_others(derived, frozenset({ids[2]})) is derived

    row = PartSource.model_validate(
        {"key": "dataset/x", "label": "x", "kind": "equivalent", "current": False}
        | {"status": "offered", "years": {"first": 2015, "last": 2020}, "series": 3}
    )
    bare = without_others(row, frozenset({ids[2]}))
    assert (bare.label, bare.years, bare.series) == ("x", None, None)
    assert without_others(row, frozenset()) is row


def _holds_a_number(annotation: object) -> bool:
    """Whether a field annotated `annotation` holds a number, a model of numbers that takes its
    dataset from the field, or a model the table does not list."""
    if isinstance(annotation, TypeAliasType):
        return _holds_a_number(annotation.__value__)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        origin = annotation.__pydantic_generic_metadata__["origin"] or annotation
        row = FIELDS.get(origin)
        return not isinstance(row, Row) or Whose.HOLDER in row.figures.values()
    return annotation in (int, float) or any(map(_holds_a_number, get_args(annotation)))


def test_every_number_says_which_dataset_it_was_read_from() -> None:
    """A field that can hold a number fails here until its row in `withheld_fields.FIELDS` says
    whether it may speak of another dataset than the part's own, and how that one is named."""
    undecided, unnamed = set(), set()
    for model, row in FIELDS.items():
        if not isinstance(row, Row):
            continue
        fields = model.model_fields
        numbers = {name for name, info in fields.items() if _holds_a_number(info.annotation)}
        undecided |= {f"{model.__name__}.{name}" for name in numbers - row.figures.keys()}
        assert row.figures.keys() <= fields.keys() | model.__private_attributes__.keys()
        others = {name for name, whose in row.figures.items() if whose is Whose.OTHER}
        assert others <= row.emptied.keys()
        assert bool(others) == (row.datasets is not None)
        unnamed |= {
            f"{model.__name__}.{name}"
            for name, whose in row.figures.items()
            if whose is Whose.UNNAMED
        }
    assert undecided == set()
    # It reaches a reader of a part beside a withdrawn dataset, since no row names it.
    assert unnamed == {"Departure.text"}


def _pick(spec: Spec, pick: Pick) -> Spec:
    """The answer the search door gives when `pick` of `spec` is posted."""
    axis, value = pick
    if axis != "scope":
        binding = SlotBinding(slot=axis, state="value", refs=[value])
        return provider._resubmit(
            apply_binding(spec.definition.identity, binding, (), identity_version="spec1"), None
        )
    choice = provider._provider(spec)
    return provider._resubmit(
        provider._scope(spec).base.identity, [provider._switch(value, choice)]
    )


@pytest.mark.parametrize("time", ["2015-2020", "latest"])
def test_an_option_loses_its_rows_and_years_while_the_dataset_a_pick_of_it_reads_is_withdrawn(
    monkeypatch: pytest.MonkeyPatch, time: str
) -> None:
    """Each option that states rows or years is picked at the search door, and the dataset
    served is withdrawn. That option states them no more, and every other one still does."""
    provider._cover(monkeypatch, range(2016, 2024))
    spec = provider._ask("health aid from the United States to Kenya", time=time)
    part = DefinitePart(status="definite", variable_text="health aid", spec=spec)
    stated = stated_picks(spec)
    served = {pick: _pick(spec, pick).spec_id for pick in stated}
    assert ("scope", "provider:inclusive") in stated or time == "latest"
    # The option in force is the answer itself, which `withhold` treats as a whole.
    for spec_id in set(served.values()) - {spec.spec_id}:
        (shown,) = withhold(_answer_of(part), frozenset({spec_id})).shown.parts
        assert isinstance(shown, DefinitePart)
        left = {pick: held for pick, held in stated.items() if served[pick] != spec_id}
        assert stated_picks(shown.spec) == left
        assert shown.spec.resolved.headline == spec.resolved.headline
        assert "observations_withdrawn" not in {w.code for w in shown.warnings}
    # A set that cannot be read hides them all.
    (unchecked,) = withhold(_answer_of(part), None).shown.parts
    assert stated_picks(unchecked.spec) == {}


def _answer_of(part: Part) -> Resolution:
    return _recorded("crs-001").model_copy(update={"parts": [part]})


def _serving(spec: Spec, variable: str | None, preview: SpecObservations | None = None) -> Spec:
    """`spec` serving `variable`, or not saying what it serves, with `preview`."""
    resolved = spec.resolved.model_copy(update={"observations": preview})
    served = None if variable is None else frozenset({variable})
    return spec.model_copy(update={"resolved": resolved.stating_served_variables(served)})


def _unnamed() -> Spec:
    """A Spec of a variable that no row names."""
    (part,) = _recorded("weo-005").parts
    assert isinstance(part, CandidatesPart)
    return _serving(part.candidates.specs[1], "sv/other")


def _candidates_of(spec: Spec) -> Part:
    (part,) = _recorded("weo-005").parts
    assert isinstance(part, CandidatesPart)
    held = part.candidates.model_copy(update={"specs": [spec, _unnamed()]})
    return part.model_copy(update={"candidates": held})


def _refusal(gate: NoDataGate, **near: object) -> Part:
    return NoDataPart(
        status="no_data",
        variable_text="v",
        no_data=NoData(reason="no_observations", gate=gate, message="No data.", **cast(Any, near)),
    )


def _definite(spec: Spec) -> Part:
    return DefinitePart(status="definite", variable_text="v", spec=spec)


def _beside_its_reading(spec: Spec) -> Part:
    own = _unnamed()
    resolved = own.resolved.model_copy(update={"equivalent_readings": [spec]})
    return _definite(own.model_copy(update={"resolved": resolved}))


_PLACES: dict[str, Callable[[Spec], Part]] = {
    "DefinitePart.spec": _definite,
    "ResolvedSpec.equivalent_readings": _beside_its_reading,
    "CandidateSet.specs": _candidates_of,
    "NoData.flagged_match": lambda spec: _refusal(
        "no_member_has_data_at_place", flagged_match=spec
    ),
    "NoData.alternate_match": lambda spec: _refusal(
        "only_alternate_has_data", alternate_match=spec
    ),
    "NoData.nearest_real": lambda spec: _refusal(
        "no_member_has_data_at_place",
        flagged_match=_unnamed(),
        nearest_real=[
            NearestRealSpec(
                spec_id=spec.spec_id,
                definition=spec.definition,
                resolved=spec.resolved,
                relaxation=Relaxation(axis="where", dropped_value_dcids=[]),
            )
        ],
    ),
}
"""A part that holds a Spec in each field of a part that can."""


def test_every_field_that_holds_a_spec_is_one_a_named_row_is_tested_in() -> None:
    """`iter_response_specs` alone says which Specs are withheld. A field added for a Spec fails
    here until `_PLACES` has it, and the next test then fails until that function yields it."""
    unread, seen, holding = list(models_in(Part)), set(), set()
    while unread:
        model = unread.pop()
        if model in seen:
            continue
        seen.add(model)
        for name, info in model.model_fields.items():
            inner = list(models_in(info.annotation))
            if any(issubclass(each, Spec) for each in inner):
                holding.add(f"{model.__name__}.{name}")
            unread += inner
    assert holding == _PLACES.keys()


_WHOLE = SpecObservations(series=[], total_obs=0, truncated=False)


@pytest.mark.parametrize("place", _PLACES)
@pytest.mark.parametrize(
    ("variable", "preview", "kept"),
    [
        pytest.param("sv/named", None, False, id="not-read"),
        pytest.param(None, None, False, id="unknown-variables"),
        pytest.param("sv/named", _WHOLE.stating_incomplete(True), False, id="incomplete"),
        pytest.param("sv/unrelated", None, True, id="another-variable"),
        pytest.param("sv/named", _WHOLE, True, id="read-whole"),
        pytest.param(
            "sv/named",
            omitted_observations("observations_preview_too_large", "too large"),
            True,
            id="left-out-by-a-limit",
        ),
    ],
)
def test_a_spec_shows_figures_beside_a_named_row_only_by_a_preview_without_it(
    place: str, variable: str | None, preview: SpecObservations | None, kept: bool
) -> None:
    """Wherever a part holds it, computed or restored from the cache, which hands on an answer it
    does not keep to the requests that wait for it."""
    (recorded,) = _recorded("weo-005").parts
    assert isinstance(recorded, CandidatesPart)
    spec = _serving(recorded.candidates.specs[0], variable, preview)
    computed = _answer_of(_PLACES[place](spec))
    entry = to_entry(computed)[0]
    restored = from_entry(entry, query=None, extract_skipped=False, start_ms=0, llm_usage=None)
    responses: list[ResolveResponse] = [computed, restored]
    rows = frozenset({WithheldRows(version_id="cv_other", stat_var="sv/named")})
    for response in responses:
        answer = withhold(response, frozenset(), rows=rows)

        assert {key: why.code for key, why in answer.reasons.items()} == (
            {} if kept else {spec.spec_id: "withdrawal_check_failed"}
        )
        assert (answer.shown is response) == kept
        assert withhold(response, frozenset()).shown is response
        if not kept:
            (shown,) = [
                each
                for each in iter_response_specs(answer.shown.parts)
                if each.spec_id == spec.spec_id
            ]
            held = shown.resolved
            assert (held.headline, held.stat_vars.member_count) == (None, 0)
            assert held.observations is not None and held.observations.omitted is not None
            assert held.observations.omitted.reason == "withdrawal_check_failed"
            # An unread set of withdrawn datasets is another cause, with another text.
            unread = withhold(response, None, rows=rows).reasons[spec.spec_id]
            assert unread.code == "withdrawal_check_failed"
            assert unread.message != held.observations.omitted.message


def test_every_omission_reason_says_whether_a_preview_leaves_data_unread() -> None:
    """A reason added to the vocabulary counts as unread until it is ruled on here and in
    `SETTLED_OMISSION_REASONS`."""
    settled = {
        "observations_no_points",
        "observations_nothing_to_probe",
        "observations_preview_too_large",
        "observations_windowed_scope_unsupported",
        "observations_withdrawn",
        "withdrawal_check_failed",
    }
    unread = {
        "observations_bulk_fetch_failed",
        "observations_clients_unavailable",
        "observations_converted_scope_unsupported",
        "observations_no_dispatchable_facet",
        "observations_no_matching_source",
        "observations_probe_failed",
        "observations_timed_out",
    }
    reasons = get_args(ObservationsOmissionReason)
    assert settled | unread == set(reasons)
    assert {
        reason for reason in reasons if omitted_observations(reason, "left out").incomplete
    } == unread


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
def test_a_request_that_waits_on_an_identical_one_shows_no_figure_that_one_hides(
    streamed: bool,
) -> None:
    """The first request's read timed out, so the cache keeps no answer, and hands it to the
    request that waits. Neither form it is sent in says that the preview is incomplete."""
    (recorded,) = _recorded("weo-005").parts
    assert isinstance(recorded, CandidatesPart)
    partial_read = _WHOLE.stating_incomplete(True)
    spec = _serving(recorded.candidates.specs[0], "sv/named", None if streamed else partial_read)
    response = _answer_of(_definite(spec))
    events: list[Event] = [
        ResponseEvent(response=response),
        *([ObservationsEvent(spec_id=spec.spec_id, observations=partial_read)] if streamed else []),
        DoneEvent(
            elapsed_ms=1,
            timed_out=True,
            degraded_leg=False,
            trace_id="t",
            telemetry=DoneTelemetry(),
        ),
    ]
    rows = [WithheldRows(version_id="cv_other", stat_var="sv/named")]

    async def shown(sent: AsyncGenerator[Event]) -> list[Event]:
        through = withholding(sent, _Reader((), rows=rows), previews_asked=streamed)
        return [event async for event in through]

    async def both() -> tuple[list[Event], list[Event]]:
        cache = ResponseCache()
        first, second = (_make_scope(cache, trailing=streamed) for _ in range(2))
        assert await first.lookup_raw("q", reader="r") is None
        waiting = asyncio.create_task(second.lookup_raw("q", reader="r"))
        await asyncio.sleep(0)
        first.note_health(timed_out=True)
        for event in events:
            await first.observe(event)
        handed = await waiting
        assert handed is not None and second.served_unstored
        wire = [event.model_dump_json() for event in events]
        assert not any("incomplete" in event for event in wire)
        hit = second.hit_events(handed, start_ms=now_ms())
        return await shown(_replay(events)), await shown(hit)

    for sent in asyncio.run(both()):
        (answer,) = [event.response for event in sent if isinstance(event, ResponseEvent)]
        (held,) = [each.resolved for each in iter_response_specs(answer.parts)]
        assert (held.headline, held.stat_vars.member_count) == (None, 0)
        assert held.observations is not None and held.observations.omitted is not None
        assert held.observations.omitted.reason == "withdrawal_check_failed"


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
def test_a_candidate_is_compared_by_the_preview_another_part_reads_of_it(streamed: bool) -> None:
    """A question of two parts can answer one with a dataset that the other has as a candidate."""
    (recorded,) = _recorded("weo-005").parts
    assert isinstance(recorded, CandidatesPart)
    spec = _serving(recorded.candidates.specs[0], "sv/named")
    read = _serving(spec, "sv/named", _WHOLE)
    parts = [_definite(spec if streamed else read), _candidates_of(spec)]
    response = _recorded("weo-005").model_copy(update={"parts": parts})
    rows = [WithheldRows(version_id="cv_other", stat_var="sv/named")]
    events: list[Event] = [
        ResponseEvent(response=response),
        *([ObservationsEvent(spec_id=spec.spec_id, observations=_WHOLE)] if streamed else []),
    ]

    async def through() -> list[Event]:
        reader = _Reader((), rows=rows)
        return [event async for event in withholding(_replay(events), reader, previews_asked=True)]

    assert [a is b for a, b in zip(asyncio.run(through()), events, strict=True)] == [
        True for _ in events
    ]


def test_a_switch_that_moves_a_default_of_another_axis_reads_the_moved_dataset() -> None:
    """The inclusive scope conflicts with the active measure basis, a default, so a switch to
    it compiles with another basis."""
    moved = 0
    for _, response in RECORDED:
        for spec in iter_response_specs(response.parts):
            scope = spec.resolved.scope_choices
            if scope is None or ("scope", "provider:inclusive") not in stated_picks(spec):
                continue
            basis = next(c for c in scope.choices if c.axis == "measure_basis")
            others = [
                o.option_id
                for o in basis.options
                if o.option_id != basis.active and o.availability.status == "available"
            ]
            if not others:
                continue
            tables = tuple(
                AxisTable(
                    axis=choice.axis,
                    options=tuple(choice.options),
                    preference=(choice.active, *(others if choice is basis else ())),
                    held=choice.active,
                    rules={option.option_id: "test" for option in choice.options},
                )
                for choice in scope.choices
            )
            conflict = Conflict("provider:inclusive", basis.active, "test")
            switch = provider._switch("provider:inclusive", provider._provider(spec))
            compiled = compile_scope(
                scope.base.identity,
                [switch],
                CompileFacts(axes=tables, conflicts=(conflict,)),
                identity_version="spec1",
            )
            assert isinstance(compiled, Compiled)
            assert next(c.active for c in compiled.choices if c.axis == "measure_basis") in others
            shown = Picks().shown(spec, frozenset({compiled.spec_id}))
            assert ("scope", "provider:inclusive") not in stated_picks(shown)
            moved += 1
    assert moved


def test_a_switch_moves_at_most_one_default_of_another_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`withheld_options._switches` moves one default at a time. Of the declared conflicts, only
    those of the inclusive scope with a measure basis make a switch to an option that states
    years move one."""
    stale = (
        "a conflict between scope options is declared that withheld_options._switches was not "
        "written for: a switch that moves two defaults reads a dataset it does not look up"
    )
    src = Path(__file__).parents[3] / "src"
    declared = Counter(
        path.name
        for folder in ("dfo_apis/search", "search")
        for path in (src / folder).rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and "Conflict" in (getattr(node.func, "id", None), getattr(node.func, "attr", None))
    )
    assert declared == {"rules.py": 1, "provider_options.py": 1, "side.py": 1}, stale

    every_part = [*CONFLICTS, *(c for row in INCLUSIVE_SOURCES for c in basis_conflicts(row))]
    pairs = {(c.first, c.second.partition(":")[0]) for c in every_part}
    assert pairs == {("provider:inclusive", "measure_basis")}, stale

    # The donor side declares its conflicts only while its members are not the option in force.
    base, _ = whole_option._total_base(monkeypatch)
    donors = side_rule("donor")(base, None, whole_option._facts())
    assert donors is not None
    pairs = {(c.first, c.second.partition(":")[0]) for c in donors.conflicts}
    assert pairs == {("donor:members", "provider")}, stale
    members = donors.option("donor:members")
    assert members is not None and donors.held != members.option_id, stale
    assert not withheld_options._years_stated(members), stale


def _failing_at(
    monkeypatch: pytest.MonkeyPatch, call: int | None, *, own: BaseIdentity | None = None
) -> list[int]:
    """Make the calculation of a content fail at `call`, or each time but for `own`, and list the
    calls."""
    calls: list[int] = []

    def failing(identity: BaseIdentity, *, sources: Collection[str]) -> frozenset[str]:
        calls.append(len(calls))
        if (call is None and identity != own) or calls[-1] == call:
            raise LookupError("the reader's own words")
        return lookup_names(identity, sources=sources)

    monkeypatch.setattr(withheld_options, "lookup_names", failing)
    return calls


_UNRELATED = frozenset({"spec_" + "f" * 32})


def test_an_option_loses_its_years_when_one_id_of_a_switch_cannot_be_worked_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The id that failed can be the withdrawn dataset's, whichever of a switch's ids it is."""
    (part,) = _recorded("answer-definite-fetch").parts
    assert isinstance(part, DefinitePart)
    held = part.spec.resolved.model_copy(update={"slot_options": [], "entity_options": []})
    spec = part.spec.model_copy(update={"resolved": held})
    stated = stated_picks(spec)
    calls = _failing_at(monkeypatch, -1)
    assert stated_picks(Picks().shown(spec, _UNRELATED)) == stated
    assert len(calls) > len(stated) > 0
    for call in calls:
        _failing_at(monkeypatch, call)
        picks = Picks()
        assert len(stated_picks(picks.shown(spec, _UNRELATED))) == len(stated) - 1, call
        assert picks.faulted([spec.spec_id])


@pytest.mark.parametrize("after", [False, True], ids=["in-the-answer", "after-the-answer"])
def test_a_fault_in_the_options_is_logged_once_and_warned_of(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, after: bool
) -> None:
    """The answer keeps its own figures. The part warns, or the `done` event of a menu sent
    after the answer."""
    response = _recorded("answer-definite-fetch")
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    menus = part.spec.resolved.slot_options
    options = len(stated_picks(part.spec))
    if after:
        options = sum(o.served_rows is not None for menu in menus for o in menu.options)
        bare = {"slot_options": [], "entity_options": [], "scope_choices": None}
        resolved = part.spec.resolved.model_copy(update=bare)
        part = part.model_copy(update={"spec": part.spec.model_copy(update={"resolved": resolved})})
        response = response.model_copy(update={"parts": [part]})
    events: list[Event] = [
        ResponseEvent(response=response),
        *(
            SlotOptionsEvent(
                spec_id=part.spec.spec_id, key=m.key, options=m.options, truncated=False
            )
            for m in menus
        ),
        DoneEvent(
            elapsed_ms=5,
            timed_out=False,
            degraded_leg=False,
            trace_id="t",
            telemetry=DoneTelemetry(),
        ),
    ]
    _failing_at(monkeypatch, None, own=part.spec.definition.identity)

    async def through() -> list[Event]:
        return [
            event
            async for event in withholding(
                _replay(events), _Reader(_UNRELATED), previews_asked=False
            )
        ]

    sent = asyncio.run(through())

    (record,) = caplog.records
    assert record.json_fields["event"] == "withholding_failed"  # ty: ignore[unresolved-attribute]
    assert record.json_fields["options"] == options > 1  # ty: ignore[unresolved-attribute]
    assert "the reader's own words" not in caplog.text
    answer, *offered, done = sent
    assert isinstance(answer, ResponseEvent) and isinstance(done, DoneEvent)
    assert {
        o.served_rows for e in offered if isinstance(e, SlotOptionsEvent) for o in e.options
    } == {None}
    (shown,) = answer.response.parts
    assert isinstance(shown, DefinitePart)
    assert shown.spec.resolved.headline == part.spec.resolved.headline
    code = "withdrawal_check_failed"
    warned = [[w for w in held if w.code == code] for held in (shown.warnings, done.warnings)]
    assert [len(found) for found in warned] == ([0, 1] if after else [1, 0])
    # It names no dataset, since no dataset's own figures are left out.
    assert {w.spec_id for found in warned for w in found} == {None}
    with edit_checks.unchecked():
        projected = project(answer.response, context=CONTEXT)
    assert schema_errors(projected) == []
    (on_v2,) = projected["parts"]
    assert [w.get("dataset") for w in on_v2.get("warnings", []) if w["code"] == code] == (
        [] if after else [None]
    )


@pytest.mark.parametrize("time", [None, "latest", "2021"], ids=["every-year", "latest", "asked"])
def test_a_departure_loses_the_year_of_a_total_whose_dataset_is_withdrawn(
    monkeypatch: pytest.MonkeyPatch, time: str | None
) -> None:
    """A part that lists each donor says when the official donors' total ends. The total is
    asked for by name, and the dataset served is withdrawn. The year goes from every text."""

    def asked(time: str | None) -> Resolution:
        part = {"entities": [whole.TO_ETHIOPIA], "variable": whole.VARIABLE}
        response = whole._resolve(part | ({"time": time} if time else {}))
        assert isinstance(response, Resolution)
        return response

    whole.coverage(monkeypatch, total_years=(2019, 2020))
    fresh = asked("2021")
    entry = from_entry(
        to_entry(fresh, row_identities=True)[0],
        query="",
        extract_skipped=True,
        start_ms=now_ms(),
        llm_usage=None,
    )
    assert isinstance(entry, Resolution)
    (part,) = fresh.parts
    assert isinstance(part, DefinitePart)
    if time == "2021":
        binding = SideBinding(role="origin", refs=["DACOfficialDonors"])
        total = identity_spec_id(
            apply_binding(part.spec.definition.identity, binding, (), identity_version="spec1")
        )
    else:
        (named,) = asked(time).parts
        assert isinstance(named, DefinitePart)
        assert named.spec.definition.identity.entities["origin"] == ["DACOfficialDonors"]
        total = named.spec.spec_id

    for response in (fresh, entry):
        assert "ends in 2020" in (response.rendered_sentence or "")
        assert withhold(response, _UNRELATED).shown is response
        late = LateDepartures(
            part_index=0, spec_id=part.spec.spec_id, departures=response.parts[0].departures
        )
        done = DoneEvent(
            elapsed_ms=5,
            timed_out=False,
            degraded_leg=False,
            trace_id="t",
            telemetry=DoneTelemetry(),
            late_departures=[late],
        )
        events: list[Event] = [ResponseEvent(response=response), done]

        async def through(events: list[Event] = events) -> list[Event]:
            return [
                event
                async for event in withholding(
                    _replay(events), _Reader({total}), previews_asked=False
                )
            ]

        answer, end = asyncio.run(through())
        assert isinstance(answer, ResponseEvent) and isinstance(end, DoneEvent)
        assert isinstance(answer.response, Resolution)
        (shown,) = answer.response.parts
        assert [d.code for d in shown.departures] == [d.code for d in part.departures]
        assert end.late_departures[0].departures == shown.departures
        (text,) = [d.text for d in shown.departures if d.code == "year_unavailable"]
        assert _digits(text) == {"2021"}
        assert text in (answer.response.rendered_sentence or "")
        assert "2020" not in _digits(answer.response.rendered_sentence or "")
        with edit_checks.unchecked():
            projected = json.dumps(project(answer.response, context=CONTEXT))
        assert text in projected and "undated" not in projected
        # The part keeps its own figures.
        assert isinstance(shown, DefinitePart)
        assert shown.spec.resolved.coverage == part.spec.resolved.coverage


def test_a_total_that_cannot_be_named_loses_its_year_while_anything_is_withdrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    whole.coverage(monkeypatch, total_years=(2019, 2020))
    (part,) = whole._resolve(
        {"entities": [whole.TO_ETHIOPIA], "time": "2021", "variable": whole.VARIABLE}
    ).parts
    departures = [d.model_copy(update={"total": None}) for d in part.departures]
    assert Picks().departures(departures, [part.spec.spec_id], frozenset()) == departures
    shown = Picks().departures(departures, [part.spec.spec_id], _UNRELATED)
    assert "2020" not in _digits(" ".join(d.text for d in shown))


def test_the_dataset_of_an_option_is_worked_out_once_for_the_answer_and_its_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A menu sent after the answer names its Spec by id. Its options follow the answer's, and
    those of a Spec the answer does not hold go."""
    response = _recorded("crs-001")
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    menu = max(part.spec.resolved.slot_options, key=lambda m: len(m.options))
    counted = [o for o in menu.options if o.served_rows is not None]
    assert len(counted) > 1
    hashed: list[str] = []

    def counting(identity: BaseIdentity, *, sources: Collection[str]) -> frozenset[str]:
        hashed.append(identity_spec_id(identity))
        return lookup_names(identity, sources=sources)

    monkeypatch.setattr(withheld_options, "lookup_names", counting)

    def event(spec_id: str) -> SlotOptionsEvent:
        return SlotOptionsEvent(
            spec_id=spec_id, key=menu.key, options=menu.options, truncated=False
        )

    async def sent(withdrawn: set[str]) -> list[Event]:
        events: list[Event] = [
            ResponseEvent(response=response),
            event(part.spec.spec_id),
            event(part.spec.spec_id),
            event("spec_" + "0" * 32),
        ]
        return [
            e async for e in withholding(_replay(events), _Reader(withdrawn), previews_asked=False)
        ]

    asyncio.run(sent(set()))
    assert hashed == []
    asyncio.run(sent({"spec_" + "f" * 32}))
    assert len(hashed) == len(set(hashed))
    picked = next(i for i in hashed if i != part.spec.spec_id)
    _, first, second, unknown = asyncio.run(sent({picked}))
    assert isinstance(first, SlotOptionsEvent) and isinstance(unknown, SlotOptionsEvent)
    assert first == second
    assert [o.value for o in first.options] == [o.value for o in menu.options]
    left = [o for o in first.options if o.served_rows is not None]
    assert len(left) < len(counted)
    assert {o.served_rows for o in unknown.options} == {None}


@pytest.mark.parametrize("place", ["country/UGA", None], ids=["named", "unnamed"])
def test_a_place_on_offer_loses_its_years_with_the_dataset_that_binds_it(place: str | None) -> None:
    spec = next(
        s
        for _, response in RECORDED
        for s in iter_response_specs(response.parts)
        if s.definition.identity.entities.keys() == {"observationAbout"}
    )
    ref = None if place is None else GraphRef(ref=place, label="Uganda")
    offered = PlaceOptionsEvent(
        spec_id=spec.spec_id,
        role="observationAbout",
        scope="peers",
        anchor_ref="country/KEN",
        options=[
            SlotOption(
                value=SlotValue(ref=ref, value_kind="entity"),
                coverage=CoverageBare(
                    has_data=True, window=TimeWindow(start_year=1990, end_year=2020)
                ),
            )
        ],
        truncated=False,
    )
    identity = spec.definition.identity
    picked = identity_spec_id(
        identity.model_copy(update={"entities": {"observationAbout": ["country/UGA"]}})
    )
    picks = Picks()
    picks.shown(spec, frozenset({picked}))

    (option,) = picks.shown_menu(offered, spec.spec_id, frozenset({picked})).options
    assert option.coverage == CoverageBare(has_data=True)
    other = picks.shown_menu(offered, spec.spec_id, frozenset({"spec_" + "f" * 32}))
    assert (other is offered) == (place is not None)


def test_a_field_with_no_ruling_is_not_shown(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    unruled = {**FIELDS, GraphRef: Row(stays=frozenset({"ref"}))}
    monkeypatch.setattr(withheld_fields, "FIELDS", unruled)
    with pytest.raises(UnruledField):
        without_data(GraphRef(ref="country/KEN", label="Kenya"))
    response = _recorded("crs-001")
    withhold(response, None)
    # The line names the field, so whoever reads the alert knows what to rule on.
    unruled = {record.json_fields.get("unruled") for record in caplog.records}
    assert "GraphRef.label is not in withheld_fields.FIELDS" in unruled


def test_every_code_says_whether_a_withheld_part_keeps_it() -> None:
    assert DEPARTURES.keys() == set(get_args(DepartureCode))
    registry = json.loads((_CONTRACT / "registries" / "codes.json").read_bytes())
    assert WARNINGS.keys() == {
        entry["code"]
        for entry in registry["entries"]
        for mapping in entry["mappings"]
        if mapping["channel"] == "diagnostics_warning" and mapping["endpoint"].startswith("search")
    }


def test_a_response_level_warning_stays_for_the_part_that_states_its_figures() -> None:
    """The response repeats a warning of its clean part, which stays, and one of its withheld
    part, which goes."""
    answers = dict(PANEL)
    withheld, clean = (answers[case].parts[0] for case in ("crs-001", "crs-025"))
    assert isinstance(withheld, DefinitePart)
    of_withheld, of_clean = (
        Warning(code="role_scope_defaulted", severity="info", message=message)
        for message in ("12 donors", "7 donors")
    )
    response = answers["crs-001"].model_copy(
        update={
            "parts": [
                withheld.model_copy(update={"warnings": [of_withheld]}),
                clean.model_copy(update={"warnings": [of_clean]}),
            ],
            "diagnostics": answers["crs-001"].diagnostics.model_copy(
                update={"warnings": [of_withheld, of_clean]}
            ),
        }
    )

    shown = withhold(response, frozenset({withheld.spec.spec_id})).shown

    assert shown.diagnostics.warnings == [of_clean]
    assert shown.parts[1].warnings == [of_clean]


class _Reader:
    """The set of withdrawn datasets, counting its lookups."""

    def __init__(self, ids: Iterable[str] | None, *, rows: Iterable[WithheldRows] = ()) -> None:
        self.ids = None if ids is None else frozenset(ids)
        self._rows = frozenset(rows)
        self.begun = self.looked_up = 0

    def begin(self) -> None:
        self.begun += 1

    async def current(self) -> frozenset[str] | None:
        self.looked_up += 1
        return self.ids

    def rows(self) -> frozenset[WithheldRows]:
        return self._rows


async def _replay(events: list[Event]) -> AsyncGenerator[Event]:
    for event in events:
        yield event


def test_a_stream_states_a_withdrawn_part_without_figures_in_every_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dac2a.patched_coverage(monkeypatch, dac2a.HELD)
    graph, sdmx = dac2a.materialise()
    request = dac2a.SCENARIOS["H1"]()
    request = request.model_copy(
        update={"response_options": ResolveOptions(include_observations=True)}
    )
    events = offline_events(
        request,
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(),
        materialise_graph=graph,
        materialise_sdmx=sdmx,
        stream_slot_options=True,
    )
    (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    spec_id = part.spec.spec_id
    assert any(isinstance(e, ObservationsEvent) and e.observations.series for e in events)
    reader = _Reader({spec_id})

    async def through() -> list[Event]:
        return [event async for event in withholding(_replay(events), reader, previews_asked=True)]

    sent = asyncio.run(through())

    assert (reader.begun, reader.looked_up) == (1, 1)
    assert [e.kind for e in sent] == [e.kind for e in events]
    asked = {"2019", "2021"}
    for event in sent:
        if isinstance(event, SentenceEvent) and event.spec_id == spec_id:
            assert _digits("".join(token.text for token in event.sentence_plan)) <= asked
            bound = [slot.binding.model_dump(mode="json") for slot in event.slots]
            assert {number for _, number in _numbers(bound)} == asked
        elif isinstance(event, EntityOptionsEvent | SlotOptionsEvent) and event.spec_id == spec_id:
            assert {(o.served_rows, o.member_count) for o in event.options} <= {(None, None)}
        elif isinstance(event, ResponseEvent):
            (shown,) = event.response.parts
            assert "observations_withdrawn" in {w.code for w in shown.warnings}
            assert _digits(_stated(shown)) <= asked
        elif isinstance(event, ObservationsEvent) and event.spec_id == spec_id:
            assert (event.observations.series, event.headline) == ([], None)
            assert event.observations.omitted is not None
            assert event.observations.omitted.reason == "observations_withdrawn"
        elif isinstance(event, FacetOptionsEvent):
            rows = [row for entry in event.sources or () for row in entry.sources]
            assert {(row.years, row.series) for row in rows} <= {(None, None)}


class _EarlyTimers(asyncio.SelectorEventLoop):
    """A loop whose timers fire ahead of time, as uvloop's can, so that a deadline's cancellation
    comes while the clock is short of the deadline."""

    def call_at(
        self, when: float, callback: Callable[..., object], *args: Any, context: Any = None
    ) -> asyncio.TimerHandle:
        return super().call_at(when - 0.05, callback, *args, context=context)


def test_a_stream_whose_preview_has_a_named_row_states_no_figure_in_any_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preview comes last, and the answer before it is withheld as a buffered one is."""
    dac2a.patched_coverage(monkeypatch, dac2a.HELD)
    graph, sdmx = dac2a.materialise()
    request = dac2a.SCENARIOS["H1"]()
    events = offline_events(
        request.model_copy(update={"response_options": ResolveOptions(include_observations=True)}),
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(),
        materialise_graph=graph,
        materialise_sdmx=sdmx,
        stream_slot_options=True,
    )
    (answered,) = [e for e in events if isinstance(e, ResponseEvent)]
    (preview,) = [e for e in events if isinstance(e, ObservationsEvent)]
    series = preview.observations.series[0]
    row = WithheldRows(
        version_id="cv_other",
        stat_var=series.stat_var.ref,
        nodes=frozenset(entity.ref for entity in series.entities),
        first_period=series.points[-1].date,
    )

    async def through(rows: WithheldRows, *, asked: bool = True) -> tuple[list[Event], int]:
        """What is sent, and how many events were read when the response went out."""
        read: list[Event] = []

        async def reading() -> AsyncGenerator[Event]:
            for event in events:
                read.append(event)
                yield event

        sent, at_response = [], 0
        stream = withholding(reading(), _Reader((), rows=[rows]), previews_asked=asked)
        async for event in stream:
            sent.append(event)
            if isinstance(event, ResponseEvent):
                at_response = len(read)
        return sent, at_response

    sent, at_response = asyncio.run(through(row))

    # The same answer with the preview embedded, as a buffered request gets it.
    (part,) = answered.response.parts
    assert isinstance(part, DefinitePart)
    resolved = part.spec.resolved.model_copy(update={"observations": preview.observations})
    spec = part.spec.model_copy(update={"resolved": resolved})
    embedded = answered.response.model_copy(
        update={"parts": [part.model_copy(update={"spec": spec})]}
    )
    (shown,) = [e.response for e in sent if isinstance(e, ResponseEvent)]
    assert shown == withhold(embedded, frozenset(), rows=frozenset({row})).shown
    assert [e.kind for e in sent] == [e.kind for e in events]
    asked = {"2019", "2021"}
    assert _digits(_stated(shown.parts[0])) <= asked
    for event in sent:
        if isinstance(event, SentenceEvent):
            assert _digits("".join(token.text for token in event.sentence_plan)) <= asked
        elif isinstance(event, EntityOptionsEvent | SlotOptionsEvent):
            assert {(o.served_rows, o.member_count) for o in event.options} <= {(None, None)}
        elif isinstance(event, ObservationsEvent):
            assert (event.observations.series, event.headline) == ([], None)

    # A preview that does not come, for a failed read, an error or the hard deadline, was compared
    # with nothing, so the answer states no figure. It is sent before the error is raised.
    before = events[: events.index(preview)]
    closed: list[bool] = []

    async def cut_short(
        error: Exception | None, *, named: WithheldRows = row, leaves: bool = False
    ) -> tuple[list[Event], Exception]:
        """What is sent of a stream that raises `error`, or never ends, in place of the preview.
        Half a second in comes the hard deadline, or a reader that `leaves` ahead of it."""

        async def reading() -> AsyncGenerator[Event]:
            try:
                for event in before:
                    yield event
                if error is not None:
                    raise error
                await asyncio.Event().wait()
            finally:
                closed.append(True)

        sent: list[Event] = []
        try:
            async with (
                asyncio.timeout(0.5 if leaves else None),
                until_deadline(time.monotonic() + (60 if leaves else 0.5)),
            ):
                async for event in withholding(
                    reading(), _Reader((), rows=[named]), previews_asked=True
                ):
                    sent.append(event)  # noqa: PERF401 (an error keeps what was sent before it)
        except Exception as raised:
            return sent, raised
        raise AssertionError("the stream ended with no error")

    async def ending_with(*last: Event) -> list[Event]:
        ended = [*before, *last, *(event for event in events if isinstance(event, DoneEvent))]
        reader = _Reader((), rows=[row])
        return [event async for event in withholding(_replay(ended), reader, previews_asked=True)]

    *expected, done = asyncio.run(ending_with())
    assert isinstance(done, DoneEvent)
    (unchecked,) = [e.response for e in expected if isinstance(e, ResponseEvent)]
    assert "withdrawal_check_failed" in {w.code for w in unchecked.parts[0].warnings}
    assert _digits(_stated(unchecked.parts[0])) <= asked
    fault = RuntimeError("a trailing step failed")
    assert asyncio.run(cut_short(fault)) == (expected, fault)
    for loop in (asyncio.SelectorEventLoop, _EarlyTimers):
        sent, raised = asyncio.run(cut_short(None), loop_factory=loop)
        assert (sent, type(raised)) == (expected, TimeoutError)
    timed_out = omitted_observations("observations_timed_out", "ran past its deadline")
    lost = preview.model_copy(update={"observations": timed_out, "headline": None})
    *sent, omitted, _ = asyncio.run(ending_with(lost))
    assert sent == expected
    assert isinstance(omitted, ObservationsEvent) and omitted.observations.omitted is not None
    assert omitted.observations.omitted.reason == "withdrawal_check_failed"
    # An answer that the row cannot touch keeps its figures.
    sent, _ = asyncio.run(cut_short(fault, named=replace(row, stat_var="another")))
    assert sent == before
    # A client that goes away ahead of the deadline ends the stream, and nothing more is made.
    closed.clear()
    sent, _ = asyncio.run(cut_short(None, leaves=True))
    assert not any(isinstance(event, ResponseEvent) for event in sent)
    assert closed == [True]

    # A response waits for its preview only where that one can have the row.
    response_first = events.index(answered) + 1
    assert at_response > response_first
    for rows, previews in ((replace(row, stat_var="another"), True), (row, False)):
        sent, at_response = asyncio.run(through(rows, asked=previews))
        assert at_response == response_first
        assert [e.kind for e in sent] == [e.kind for e in events]
        # The request that asked for no preview compares nothing, so its answer has no figures.
        (shown,) = [e.response for e in sent if isinstance(e, ResponseEvent)]
        assert (_digits(_stated(shown.parts[0])) <= asked) is not previews
    # One that does not state its variables waits.
    cached = type(answered.response).model_validate_json(answered.response.model_dump_json())
    events[response_first - 1] = ResponseEvent(response=cached)
    assert asyncio.run(through(replace(row, stat_var="another")))[1] > response_first


def test_a_stream_that_names_no_withdrawn_dataset_passes_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _group_answer(monkeypatch, "every-recipient")
    events: list[Event] = [
        ResponseEvent(response=response),
        DoneEvent(
            elapsed_ms=5,
            timed_out=False,
            degraded_leg=False,
            trace_id="t",
            telemetry=DoneTelemetry(),
        ),
    ]

    async def through() -> list[Event]:
        return [
            event async for event in withholding(_replay(events), _Reader(()), previews_asked=False)
        ]

    assert [a is b for a, b in zip(asyncio.run(through()), events, strict=True)] == [True, True]


def two_part_request() -> dict[str, Any]:
    """France's ODA to every recipient, then every donor's to Ethiopia."""
    france, ethiopia = dac2a.SCENARIOS["H1"](), _GROUP_QUESTIONS["every-donor"][0]()
    parts = [*france.input.parts, *ethiopia.input.parts]  # ty: ignore[unresolved-attribute]
    both = france.input.model_copy(update={"parts": parts})
    return france.model_copy(update={"input": both}).model_dump(mode="json", exclude_none=True)


def two_part_deps(monkeypatch: pytest.MonkeyPatch, reader: _Reader) -> SearchDeps:
    """The offline engine over both parts' rows and France's rows of one other aid type, which
    a menu of the first part offers, with a response cache and `reader`."""
    held = {
        **dac2a.HELD,
        **_DONORS_TO_ETHIOPIA,
        (_OTHER_AID_TYPE, dac2a.FRA, dac2a.ETH): 50,
    }
    dac2a.patched_coverage(monkeypatch, held)
    graph = dac2a.graph_with_parties()
    return search_deps(
        graph=graph,
        resolver=make_resolver(graph),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(held),
        documents=search_documents(),
        response_cache=ResponseCache(),
        withdrawn_datasets=reader,
    )
