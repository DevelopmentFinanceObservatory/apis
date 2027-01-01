"""Build provenance sources, citations and warnings for minted components.

A component with a description, and a note narration, keep lineage alone (`lineage_only`).
"""

from __future__ import annotations

import datetime
import hashlib
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from dfo_frame_grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX

from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.assembler.core.cited_sources import cited_rows
from dfo_data_tools.assembler.core.ports import NamedSeries, ResolvedFrame
from dfo_data_tools.assembler.intents.bind import BoundSeries
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.blocks import UNNAMED_SOURCE
from dfo_data_tools.description.text.citation import citation_line, figures_processed
from dfo_data_tools.description.text.compose import change_step
from dfo_data_tools.description.words.vocabulary import named_source
from dfo_data_tools.indexes.source_facts.partial_period import reaches
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

DESCRIPTION_PROVENANCE_MEMBERS = ("sources", "freshness", "warnings", "citation")
_LICENCE_MAX = 200
_REF_MAX = 200  # the envelope's `sources[].ref` maximum
_CITATION_MAX = 500
_WARNING_DETAIL_MAX = 500
_WARNINGS_MAX = 50  # the envelope's `warnings` maximum
_SOURCE_ID_RE = re.compile(r"^src_[a-z0-9_]{1,60}$")
_UNATTRIBUTED_SOURCE_ID = "src_unattributed"
UNATTRIBUTED_SOURCE_NAME = "Unattributed source"
_DERIVED_SPEC_PREFIX = "ops_"  # a derived frame's spec id, its recipe's roots cited on it
# The envelope requires a non-empty `licence`; this says the graph declares none for the source.
_LICENCE_NOT_STATED = "Not stated"

# Materialiser warning codes to the envelope vocabulary. Unknown codes raise.
WARNING_KIND_BY_CODE: Mapping[str, str] = {
    # No live revision endpoint confirms the frame's upstream state.
    "revision_unavailable": "provisional",
    "facet_default_selected": "comparability_break",
    "enrichment_unavailable": "coverage_gap",
    # The value's transformations are unknown.
    "processing_level_undeclared": "provisional",
    "coverage_below_scope": "coverage_gap",
    "empty_result": "coverage_gap",
    "deflator_projected": "estimated",
    "currency_unmapped_omitted": "coverage_gap",
    "deflator_missing_omitted": "coverage_gap",
    "stat_vars_summed": "comparability_break",
    # A flow between two reporting organisations can be counted twice.
    "reporters_summed": "comparability_break",
    "reporters_combined": "comparability_break",
    "places_or_donors_overlap": "comparability_break",
    "unit_not_as_stated": "comparability_break",
    "withheld_by_registry": "coverage_gap",
    "origin_catalogue_stale": "provisional",
    "un_system_unavailable": "coverage_gap",
    "official_donors_read": "coverage_gap",
}

WARNINGS_AS_CAVEATS = frozenset({"places_or_donors_overlap", "official_donors_read"})
"""Warning codes a described card states as caveats: nothing in the version's record states them and
a described card has no `provenance.warnings`.
"""


def warning_caveats(provenance: Mapping[str, object]) -> list[dict[str, object]]:
    warnings = cast("Sequence[Mapping[str, object]]", provenance["warnings"])
    return [
        {"kind": warning["code"], "text": warning["detail"]}
        for warning in warnings
        if warning.get("code") in WARNINGS_AS_CAVEATS
    ]


def _derive_source_id(*, raw_ref: str) -> str:
    """A deterministic `src_` id, keeping a ref already shaped as one."""
    if _SOURCE_ID_RE.match(raw_ref):
        return raw_ref
    slug = re.sub(r"[^a-z0-9]+", "_", raw_ref.lower()).strip("_")[:40] or "source"
    digest = hashlib.sha256(raw_ref.encode()).hexdigest()[:8]
    return f"src_{slug}_{digest}"[:60]


def citation_sources_by_ref(manifest: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    """The manifest's citation entries by `ref`.

    It keeps one entry per `(ref, processing_level)`; the fields read here do not vary by level.
    """
    citation = cast(Mapping[str, object], manifest.get("citation") or {})
    entries = cast(Sequence[Mapping[str, object]], citation.get("sources") or ())
    by_ref: dict[str, Mapping[str, object]] = {}
    for entry in entries:
        by_ref.setdefault(cast(str, entry["ref"]), entry)
    return by_ref


def _build_sources_for_refs(
    *, raw_refs: Sequence[str | None], resolved_frame: ResolvedFrame
) -> tuple[tuple[dict[str, object], ...], dict[str | None, str]]:
    """`sources[]` and each raw ref's minted source id.

    A `None` ref on an `ops_` frame stands for every source the manifest cites and maps to the
    first. On a dataset frame it is the unattributed source. `ref` is left out when over `_REF_MAX`,
    since a truncated dcid would name another node.
    """
    citation_by_ref = citation_sources_by_ref(resolved_frame.manifest)
    retrieved = resolved_frame.retrieved_on
    derived = resolved_frame.manifest.get(
        "computed"
    ) is True or resolved_frame.frame_ref.spec_id.startswith(_DERIVED_SPEC_PREFIX)
    cited_refs: list[str | None] = [*citation_by_ref] if derived and citation_by_ref else [None]

    id_by_raw_ref: dict[str | None, str] = {}
    sources: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for raw_ref in (ref for raw in raw_refs for ref in (cited_refs if raw is None else [raw])):
        source_id = (
            _derive_source_id(raw_ref=raw_ref) if raw_ref is not None else _UNATTRIBUTED_SOURCE_ID
        )
        id_by_raw_ref.setdefault(raw_ref, source_id)
        if source_id in seen_ids:
            continue
        seen_ids.add(source_id)
        cited = citation_by_ref.get(raw_ref, {}) if raw_ref is not None else {}
        source: dict[str, object] = {
            "id": source_id,
            "name": UNATTRIBUTED_SOURCE_NAME
            if raw_ref is None
            else _source_name(raw_ref, cited=cited, labels=resolved_frame.labels)[:LABEL_MAX],
            "url": str(cited.get("url") or ""),
            "licence": str(cited.get("license") or _LICENCE_NOT_STATED)[:_LICENCE_MAX],
        }
        if retrieved is not None:
            source["retrieved"] = retrieved.isoformat()
        if raw_ref is not None and len(raw_ref) <= _REF_MAX:
            source["ref"] = raw_ref
        for member, key in (("source", "ref"), ("data_commons", "id")):
            named = cast("Mapping[str, str] | None", cited.get(member))
            if named is not None:
                source[member] = {
                    "id": named[key][:LABEL_MAX],
                    "name": named["label"][:LABEL_MAX],
                }
        sources.append(source)
    if None in raw_refs:
        id_by_raw_ref[None] = id_by_raw_ref[cited_refs[0]]
    return tuple(sources), id_by_raw_ref


def _source_name(ref: str, *, cited: Mapping[str, object], labels: Mapping[str, str]) -> str:
    label = cast("str | None", cited.get("label"))
    return named_source(ref, label, labels.get(ref)) or UNNAMED_SOURCE


def source_names(refs: Sequence[str], *, resolved_frame: ResolvedFrame) -> list[str]:
    cited = citation_sources_by_ref(resolved_frame.manifest)
    return [
        _source_name(ref, cited=cited.get(ref, {}), labels=resolved_frame.labels) for ref in refs
    ]


def build_sources(
    *, bound_series: Sequence[BoundSeries], resolved_frame: ResolvedFrame
) -> tuple[tuple[dict[str, object], ...], dict[str | None, str]]:
    raw_refs = list(
        dict.fromkeys(ref for one in bound_series for ref in one.source_refs or (None,))
    )
    return _build_sources_for_refs(raw_refs=raw_refs, resolved_frame=resolved_frame)


def build_all_sources(
    *, resolved_frame: ResolvedFrame
) -> tuple[tuple[dict[str, object], ...], dict[str | None, str]]:
    columns = cast("Sequence[str]", resolved_frame.frame["columns"])
    if PROVENANCE_COLUMN not in columns:
        return (), {}
    index = columns.index(PROVENANCE_COLUMN)
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    stat_var = columns.index(STAT_VAR_COLUMN)
    cells = dict.fromkeys(
        (cast("str | None", row[index]), cast("str | None", row[stat_var])) for row in rows
    )
    raw_refs = cited_rows(resolved_frame.manifest, cells)
    return _build_sources_for_refs(raw_refs=raw_refs, resolved_frame=resolved_frame)


def _build_citation(
    *, sources: Sequence[Mapping[str, object]], retrieved: datetime.date | None, processed: bool
) -> str:
    names = [cast(str, one["name"]) for one in sources]
    return citation_line(retrieved=retrieved, sources=names, processed=processed)[:_CITATION_MAX]


@dataclass(frozen=True)
class _RefField:
    """A counted field of a manifest warning.

    A field `with_years` is `{count, entities}`, any other `{count, refs}`. A field of `provenance`
    refs is named as source citations are.
    """

    key: str
    lead: str
    one: str
    many: str
    with_years: bool = False
    provenance: bool = False


REF_FIELDS = (
    _RefField("unserved_entities", "Not served", "entity", "entities"),
    _RefField("off_cadence_members", "At a different frequency", "series", "series"),
    _RefField(
        "out_of_window_members", "No observations in the requested years", "series", "series"
    ),
    _RefField("unserved_members", "Under another source, unit or method", "series", "series"),
    _RefField("withheld_members", "Withheld series", "series", "series"),
    _RefField("withheld_provenances", "Withheld sources", "source", "sources", provenance=True),
    _RefField("omitted_entities", "Left out", "entity", "entities"),
    _RefField("omitted_entity_years", "Left out", "entity", "entities", with_years=True),
)


def warned_refs(*, manifest: Mapping[str, object]) -> list[str]:
    """The `dcid:` refs the warnings' counted fields include, other than provenances."""
    return _warned(manifest, provenance=False)


def warned_provenance_refs(*, manifest: Mapping[str, object]) -> list[str]:
    """The provenance refs the warnings' counted fields include.

    A card names each by its source citation, since the graph's `name` for a base provenance
    differs.
    """
    return _warned(manifest, provenance=True)


def _warned(manifest: Mapping[str, object], *, provenance: bool) -> list[str]:
    warnings = cast("Sequence[Mapping[str, object]]", manifest.get("warnings") or ())
    return [
        ref
        for warning in warnings
        for field in REF_FIELDS
        if field.provenance is provenance
        for ref, _years in _named_items(_counted(warning, field), field)
    ]


def _counted(warning: Mapping[str, object], field: _RefField) -> Mapping[str, object]:
    return cast("Mapping[str, object]", warning.get(field.key) or {})


def _named_items(counted: Mapping[str, object], field: _RefField) -> list[tuple[str, str]]:
    if not field.with_years:
        return [(ref, "") for ref in cast("Sequence[str]", counted.get("refs", ()))]
    entities = cast("Sequence[Mapping[str, object]]", counted.get("entities", ()))
    return [
        (cast(str, entity["ref"]), f" ({', '.join(cast('Sequence[str]', entity['years']))})")
        for entity in entities
    ]


def _translate_warnings(
    warnings: Sequence[Mapping[str, object]], *, labels: Mapping[str, str]
) -> list[dict[str, object]]:
    """Map manifest warnings to the envelope's `{kind, code, detail}`, dropping `severity`.

    Raises:
        AssertionError: an unmapped code.
    """
    translated: list[dict[str, object]] = []
    for warning in warnings:
        code = cast(str, warning["code"])
        if code not in WARNING_KIND_BY_CODE:
            raise AssertionError(
                f"manifest warning code {code!r} has no entry in mint's own "
                "envelope-kind translation table (_WARNING_KIND_BY_CODE)"
            )
        detail = str(warning["message"])
        present = [
            (field, counted) for field in REF_FIELDS if (counted := _counted(warning, field))
        ]
        for index, (field, counted) in enumerate(present):
            names = [
                labels.get(ref, ref.removeprefix(STAT_VAR_REF_PREFIX))[:LABEL_MAX] + years
                for ref, years in _named_items(counted, field)
                if not field.provenance or named_source(ref, labels.get(ref))
            ]
            room = (_WARNING_DETAIL_MAX - len(detail)) // (len(present) - index)
            detail += _named_refs(field, names, count=cast(int, counted["count"]), budget=room)
        translated.append(
            {
                "kind": WARNING_KIND_BY_CODE[code],
                "code": code,
                "detail": detail[:_WARNING_DETAIL_MAX],
            }
        )
    return translated


def _named_refs(field: _RefField, names: Sequence[str], *, count: int, budget: int) -> str:
    """`" {lead}: "` and as many whole `names` as fit `budget`, closed by a full stop.

    When no name fits, the count is stated whatever the budget, so the field keeps its count.
    """
    lead = field.lead
    counted = f"{count} {field.one if count == 1 else field.many}"
    if field.provenance:
        distinct = list(dict.fromkeys(names))
        for shown in range(len(distinct), 0, -1):
            rest = " and others" if shown < len(distinct) or count > len(names) else ""
            text = f" {lead}: {counted} ({', '.join(distinct[:shown])}{rest})."
            if len(text) <= budget:
                return text
        return f" {lead}: {counted}."
    for shown in range(len(names), 0, -1):
        hidden = count - shown
        text = f" {lead}: {', '.join(names[:shown])}{f' and {hidden} more' if hidden > 0 else ''}."
        if len(text) <= budget:
            return text
    return f" {lead}: {counted}."


@dataclass(frozen=True)
class LeftOut:
    """The observation group a rolling component leaves out, one per display label, and the period they
    have no value at."""

    period: str
    series: tuple[NamedSeries, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(one.label for one in self.series)


def _left_out_warning(*, period: str, names: Sequence[str]) -> dict[str, object]:
    """The `coverage_gap` warning naming the groups a rolling component leaves out at `period`."""
    count = len(names)
    lead = f"{count} series {'has' if count == 1 else 'have'} no {period} value: "
    labels = [name[:LABEL_MAX] for name in names]
    for shown in range(count, 0, -1):
        hidden = count - shown
        detail = lead + ", ".join(labels[:shown]) + (f" and {hidden} more" if hidden else "")
        if len(detail) <= _WARNING_DETAIL_MAX:
            break
    return {"kind": "coverage_gap", "detail": detail[:_WARNING_DETAIL_MAX]}


def with_left_out_warning(
    *, provenance: Mapping[str, object], period: str, names: Sequence[str]
) -> dict[str, object]:
    """`provenance` with the left-out groups warning first, so the `_WARNINGS_MAX` cut keeps it."""
    warnings = cast("Sequence[Mapping[str, object]]", provenance["warnings"])
    return {
        **provenance,
        "warnings": [_left_out_warning(period=period, names=names), *warnings][:_WARNINGS_MAX],
    }


@dataclass(frozen=True)
class ChangeLeftOut:
    """The change a stat card's intent asks for and the card leaves out.

    `reason` is `basis_unobserved` or `change_undefined`. `basis` is `[from, to]` and `periods` the
    ones the reason concerns.
    """

    reason: Literal["basis_unobserved", "change_undefined"]
    basis: tuple[str, str]
    periods: tuple[str, ...]


def _change_left_out_warning(change: ChangeLeftOut) -> dict[str, object]:
    from_period, to_period = change.basis
    if change.reason == "basis_unobserved":
        verb = "has" if len(change.periods) == 1 else "have"
        why = f"{' and '.join(change.periods)} {verb} no value"
    else:
        why = "it cannot be computed from their values"
    return {
        "kind": "change_left_out",
        "detail": f"the change from {from_period} to {to_period} is left out: {why}",
    }


def with_change_left_out_warning(
    *, provenance: Mapping[str, object], change: ChangeLeftOut
) -> dict[str, object]:
    """`provenance` with the left-out change warning first.

    The left-out groups warning goes ahead of it, so apply this one first.
    """
    warnings = cast("Sequence[Mapping[str, object]]", provenance["warnings"])
    return {
        **provenance,
        "warnings": [_change_left_out_warning(change), *warnings][:_WARNINGS_MAX],
    }


def _data_through(manifest: Mapping[str, object]) -> str | None:
    coverage = cast(Mapping[str, object], manifest.get("coverage") or {})
    window = cast(Mapping[str, object], coverage.get("window") or {})
    end_year = window.get("end_year")
    return str(end_year) if end_year is not None else None


def drawn_rows(
    *, series: Sequence[ResolvedSeries], periods: Mapping[str, Collection[str]]
) -> list[Mapping[str, object]] | None:
    """The frame rows a card draws, `None` for one that binds no group and draws the whole frame."""
    if not series:
        return None
    return [
        row
        for one in series
        for row in one.rows
        if row.get(TIME_PERIOD_COLUMN) in periods.get(one.id, ())
    ]


def _frame_rows(frame: Mapping[str, object]) -> list[Mapping[str, object]]:
    columns = list(cast("Sequence[str]", frame.get("columns") or ()))
    return [
        dict(zip(columns, row, strict=True))
        for row in cast("Sequence[Sequence[object]]", frame.get("rows") or ())
    ]


def recorded_incomplete_after(
    manifest: Mapping[str, object],
) -> list[Mapping[str, object]] | None:
    """The version's stored `incomplete_after` entries, `None` when completeness is unknown."""
    held = manifest.get("incomplete_after")
    return None if held is None else list(cast("Sequence[Mapping[str, object]]", held))


def drawn_partial_entries(
    *, resolved_frame: ResolvedFrame, rows: Sequence[Mapping[str, object]] | None
) -> list[Mapping[str, object]] | None:
    """The version's `partial` entries that a drawn row reaches.

    `rows` of `None` means the whole frame. Returns `None` when the version stores no record.
    """
    entries = recorded_incomplete_after(resolved_frame.manifest)
    if entries is None:
        return None
    marked = [entry for entry in entries if entry.get("status") == "partial"]
    if not marked:
        return []
    drawn = [
        (period, (row.get(PROVENANCE_COLUMN), _bare(stat_var)))
        for row in (_frame_rows(resolved_frame.frame) if rows is None else rows)
        if isinstance(period := row.get(TIME_PERIOD_COLUMN), str)
        and isinstance(stat_var := row.get(STAT_VAR_COLUMN), str)
    ]
    return [entry for entry in marked if _drawn_reaches(entry, drawn)]


def _drawn_reaches(
    entry: Mapping[str, object], drawn: Sequence[tuple[str, tuple[object, str]]]
) -> bool:
    cells = {
        (entry.get("provenance"), _bare(stat_var))
        for stat_var in cast("Sequence[str]", entry["stat_vars"])
    }
    mark = cast(str, entry["partial_period"])
    return any(cell in cells and reaches(period, mark) for period, cell in drawn)


def partial_period(
    *, resolved_frame: ResolvedFrame, rows: Sequence[Mapping[str, object]] | None
) -> bool:
    """Whether a drawn row reaches a recorded partial period.

    A version that recorded nothing reads as complete.
    """
    return bool(drawn_partial_entries(resolved_frame=resolved_frame, rows=rows))


def _bare(stat_var: str) -> str:
    return stat_var.removeprefix(STAT_VAR_REF_PREFIX)


def card_derivation_steps(component: Mapping[str, object]) -> list[Step]:
    """The steps a card takes after drawing its selection: a stat card's `change`, else none."""
    change = cast("Mapping[str, object] | None", component.get("change"))
    if change is None:
        return []
    return [
        change_step(
            derivation=cast(str, change["derivation"]),
            basis=cast("Sequence[str]", change["basis"]),
        )
    ]


def build_provenance(
    *,
    resolved_frame: ResolvedFrame,
    sources: tuple[dict[str, object], ...],
    card_steps: Sequence[Step],
    clock: Callable[[], datetime.datetime],
    drawn: Sequence[Mapping[str, object]] | None,
) -> dict[str, object]:
    """The provenance of a card drawn from `resolved_frame`, citing `sources`.

    `drawn` of `None` judges `freshness.partial_period` over the whole frame.
    """
    manifest = resolved_frame.manifest
    record = resolved_frame.description_record
    warnings = cast(Sequence[Mapping[str, object]], manifest.get("warnings") or ())
    data_through = _data_through(manifest)
    return {
        "inputs": [
            {
                "spec_id": resolved_frame.frame_ref.spec_id,
                "content_version": resolved_frame.frame_ref.content_version,
            }
        ],
        "execution_ref": resolved_frame.replay_key,
        "sources": list(sources),
        "freshness": {
            "data_through": data_through,
            "last_refreshed": None,
            "next_expected": None,
            "partial_period": partial_period(resolved_frame=resolved_frame, rows=drawn),
        },
        "warnings": _translate_warnings(warnings, labels=resolved_frame.labels),
        "generated_at": clock().astimezone(datetime.UTC).isoformat().replace("+00:00", "Z"),
        "citation": _build_citation(
            sources=sources,
            retrieved=resolved_frame.retrieved_on,
            processed=resolved_frame.manifest.get("computed") is True
            or figures_processed(
                version_id=resolved_frame.frame_ref.spec_id,
                steps=[*(() if record is None else record.known_steps), *card_steps],
            ),
        ),
        "refreshed_from": None,
    }


def refreshed_provenance(
    *, provenance: Mapping[str, object], refreshed_from: int
) -> dict[str, object]:
    """`provenance` with `refreshed_from`, the stored revision whose intent was rendered."""
    return {**provenance, "refreshed_from": refreshed_from}


def lineage_only(provenance: Mapping[str, object]) -> dict[str, object]:
    return {
        member: value
        for member, value in provenance.items()
        if member not in DESCRIPTION_PROVENANCE_MEMBERS
    }


def build_frameless_provenance(*, clock: Callable[[], datetime.datetime]) -> dict[str, object]:
    return {
        "inputs": [],
        "execution_ref": None,
        "generated_at": clock().astimezone(datetime.UTC).isoformat().replace("+00:00", "Z"),
        "refreshed_from": None,
    }
