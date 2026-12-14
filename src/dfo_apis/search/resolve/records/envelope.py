"""Pure response-envelope assembly, with no LLM or graph calls.

The module has no dependency on the pipeline, so core and conjoin can import it.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping

from dfo_apis.search.models.doors.response import (
    CatalogueAnswer,
    DeclinedAnswer,
    Part,
    Resolution,
    ResolveResponse,
    Skill,
)
from dfo_apis.search.models.parts.envelope import (
    Diagnostics,
    QueryEcho,
    Timing,
    Warning,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.vocab import (
    EntryPath,
    PipelineStepName,
)
from dfo_apis.search.render.parts.envelope import compose_envelope_sentence
from dfo_apis.search.resolve.records.events import (
    DoneEvent,
    DoneTelemetry,
    Event,
    EventSink,
    ResponseEvent,
    StepEvent,
)
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.telemetry.trace import get_trace_id


def now_ms() -> int:
    """Current monotonic time in milliseconds."""
    return int(time.monotonic() * 1000)


async def _emit_step(
    emit: EventSink | None, variable_index: int, step: PipelineStepName, *, ms: int
) -> None:
    """Emit a `step` event for a step that ran, when streaming."""
    if emit is not None:
        await emit(StepEvent(variable_index=variable_index, step=step, ran=True, ms=ms))


def make_query_echo(
    query: str,
    extract_skipped: bool,
    *,
    entry_path: EntryPath = "raw_text",
) -> QueryEcho:
    """Build a query echo with its entry path and normalised query text."""
    return QueryEcho(
        entry_path=entry_path,
        raw_query=query,
        normalized_query=query.strip() or None,
        extract_skipped=extract_skipped,
    )


def make_diagnostics(
    engine_build: str,
    warnings: list[Warning],
    timing_by_step: dict[str, int],
    total_ms: int,
    *,
    llm_usage: dict[str, int] | None = None,
) -> Diagnostics:
    """Build diagnostics with request timing, warnings, and optional token usage."""
    return Diagnostics(
        engine_build=engine_build,
        trace_id=get_trace_id(),
        warnings=warnings,
        timing_ms=Timing(total=total_ms, by_step=timing_by_step or None),
        llm_usage=llm_usage,
    )


def with_step_timing[R: Resolution | CatalogueAnswer | DeclinedAnswer](
    response: R, step: str, ms: int
) -> R:
    """`response` with `ms` booked under `step` in the envelope's `timing_ms.by_step`, for
    a step that ran outside the handler that built the response. A response without
    timing passes through."""
    timing = response.diagnostics.timing_ms
    if timing is None:
        return response
    by_step = {**(timing.by_step or {}), step: ms}
    diagnostics = response.diagnostics.model_copy(
        update={"timing_ms": timing.model_copy(update={"by_step": by_step})}
    )
    return response.model_copy(update={"diagnostics": diagnostics})


def iter_response_specs(parts: list[Part]) -> Iterator[Spec]:
    """Yield every response Spec and its equivalent readings, including candidates
    and all matched Specs on no-data parts. Called after region collapse.
    """
    for part in parts:
        if part.status == "definite":
            yield from _spec_and_twins(part.spec)
        elif part.status == "candidates":
            for spec in part.candidates.specs:
                yield from _spec_and_twins(spec)
        elif part.status == "no_data":
            for spec in part.no_data.nearest_real or []:
                yield from _spec_and_twins(spec)
            if part.no_data.flagged_match is not None:
                yield from _spec_and_twins(part.no_data.flagged_match)
            if part.no_data.alternate_match is not None:
                yield from _spec_and_twins(part.no_data.alternate_match)


def _spec_and_twins(spec: Spec) -> Iterator[Spec]:
    yield spec
    yield from spec.resolved.equivalent_readings or []


def _skills_map(
    parts: list[Part], *, include_skills: bool, index: SkillsIndex | None
) -> dict[str, Skill] | None:
    """Return `None` when skills were not requested, `{}` when none are attached,
    or the index entries for all skill ids on response Specs. Missing ids violate
    the shared `SkillsIndex` snapshot invariant and raise `KeyError`.
    """
    if not include_skills:
        return None
    ids: set[str] = set()
    for spec in iter_response_specs(parts):
        if spec.resolved.skills is not None:
            ids.update(spec.resolved.skills)
    if not ids:
        return {}
    assert index is not None, (
        "a Spec carrying resolved.skills requires the same index snapshot to be here"
    )
    skills: dict[str, Skill] = {}
    for skill_id in ids:
        front_matter = index.skills[skill_id].front_matter
        skills[skill_id] = Skill(
            id=front_matter.id,
            name=front_matter.name,
            description=front_matter.description,
            content_version=front_matter.content_version,
        )
    return skills


SKILLS_INDEX_INCOMPLETE = "skills_index_incomplete"


def _skills_index_incomplete_msg() -> str:
    return (
        "Skills were requested and matches were returned, but the index generation "
        "those matches were read from may omit skills the platform publishes, because "
        "a read stopped at a budget or bound, the build's content budget ran out "
        "before a skill's turn, or a build step failed, so the "
        "matches are not a complete account of which skills apply."
    )


def skills_index_incomplete_warning(
    *, skills: Mapping[str, Skill] | None, skills_index: SkillsIndex | None
) -> Warning | None:
    """Warn when the response's skill matches come from an index that may omit published
    skills.

    `skills` is the response's skills map (`_skills_map`). Return ``None`` when skills were
    not requested, none matched, or the snapshot's ``may_omit_published_skills`` flag is
    false. A request made before the index's first build gets ``skills_index_unavailable``
    from its handler instead.
    """
    if skills and skills_index is not None and skills_index.may_omit_published_skills:
        return Warning(
            code=SKILLS_INDEX_INCOMPLETE,
            severity="warn",
            message=_skills_index_incomplete_msg(),
        )
    return None


def make_response(
    echo: QueryEcho,
    diag: Diagnostics,
    parts: list[Part],
    *,
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
) -> Resolution:
    """Build a resolution and its composed sentence pair.

    This is the sole engine constructor, keeping the sentence and plan in sync.
    `include_skills` preserves the request option when parts have no Specs.
    `dfo_data_tools.indexes.skills_index` shares the generation used by part builders. Skill matches read from
    an index that may omit published skills add ``skills_index_incomplete`` to `diag`'s
    warnings, once for the response.
    """
    composed = compose_envelope_sentence(parts)
    rendered_sentence, sentence_plan = composed if composed is not None else (None, None)
    skills = _skills_map(parts, include_skills=include_skills, index=skills_index)
    incomplete = skills_index_incomplete_warning(skills=skills, skills_index=skills_index)
    if incomplete is not None:
        diag = diag.model_copy(update={"warnings": [*diag.warnings, incomplete]})
    return Resolution(
        query_echo=echo,
        diagnostics=diag,
        parts=parts,
        rendered_sentence=rendered_sentence,
        sentence_plan=sentence_plan,
        skills=skills,
    )


def _terminal_events(
    response: ResolveResponse,
    *,
    start_ms: int,
    timed_out: bool = False,
    degraded_leg: bool,
    llm_usage: dict | None = None,
) -> tuple[Event, Event]:
    """Build terminal response and done events for early-exit paths."""
    return (
        ResponseEvent(response=response),
        DoneEvent(
            elapsed_ms=now_ms() - start_ms,
            timed_out=timed_out,
            degraded_leg=degraded_leg,
            trace_id=get_trace_id(),
            telemetry=DoneTelemetry(llm_usage=llm_usage),
        ),
    )
