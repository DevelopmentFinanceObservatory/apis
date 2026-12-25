"""Builds provenance sources, citations, and warnings for minted components.

Data components cite bound-observation group sources. `source_card` cites all frame sources.
`execution_ref` names the replay key of a derived frame's recipe, and is `None` for a dataset
frame and a note narration. A component with a description, and a note narration, keep lineage
alone (`lineage_only`)."""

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
"""The provenance members a lineage-only provenance leaves out, since a description carries
what they hold."""

_LICENCE_MAX = 200
_REF_MAX = 200  # the envelope's `sources[].ref` maximum
_CITATION_MAX = 500
_WARNING_DETAIL_MAX = 500
_WARNINGS_MAX = 50  # the envelope's `warnings` maximum
_SOURCE_ID_RE = re.compile(r"^src_[a-z0-9_]{1,60}$")
_UNATTRIBUTED_SOURCE_ID = "src_unattributed"
UNATTRIBUTED_SOURCE_NAME = "Unattributed source"
_DERIVED_SPEC_PREFIX = "ops_"  # a derived frame's spec id, its recipe's roots cited on it
# The envelope requires a non-empty `licence`. This states that the graph
# declares no licence for the source. It names no licence belonging to it.
_LICENCE_NOT_STATED = "Not stated"

# Maps materialiser warning codes to the envelope vocabulary.
# Unknown codes raise. Parity tests cover both catalogues.
WARNING_KIND_BY_CODE: Mapping[str, str] = {
    # No live revision endpoint confirms the frame's upstream state.
    "revision_unavailable": "provisional",
    # The deployment selected one of several graph facet values.
    "facet_default_selected": "comparability_break",
    # Some rows lack a graph value for the requested enrichment column.
    "enrichment_unavailable": "coverage_gap",
    # The source declares no processing tier, so the value's transformations are unknown.
    "processing_level_undeclared": "provisional",
    # The frame covers less than the requested scope.
    "coverage_below_scope": "coverage_gap",
    # Filtering did not leave any observations.
    "empty_result": "coverage_gap",
    # The conversion uses a projected exchange rate or price deflator.
    "deflator_projected": "estimated",
    # Rows of entities no single currency names were left out of the conversion.
    "currency_unmapped_omitted": "coverage_gap",
    # Rows in years the deflator table lacks were left out of a constant-price conversion.
    "deflator_missing_omitted": "coverage_gap",
    # The groupby sums multiple statistical variables into one family total.
    "stat_vars_summed": "comparability_break",
    # The total adds accounts several reporting organisations file, which can count a flow
    # between two of them twice.
    "reporters_summed": "comparability_break",
    # The frame sets numbers of several reporting organisations whose accounts overlap side by
    # side, so adding them can count a flow between two of them twice.
    "reporters_combined": "comparability_break",
    # A sum or a mean adds places or donors that include the same amounts, or may.
    "places_or_donors_overlap": "comparability_break",
    # The figures are in another unit than the dataset asks for, which nothing converts them to.
    "unit_not_as_stated": "comparability_break",
    # Every facet for an observation group sits under a provenance the origin registry does not admit.
    "withheld_by_registry": "coverage_gap",
    # The origin catalogue that admitted the frame's sources is past its staleness limit.
    "origin_catalogue_stale": "provisional",
    # The UN System Data Commons refused reads for some requested places.
    "un_system_unavailable": "coverage_gap",
    # An official-finance measure's provider side reads its official providers, leaving out the rows
    # of the private providers that report to the same table.
    "official_donors_read": "coverage_gap",
}

WARNINGS_AS_CAVEATS = frozenset({"places_or_donors_overlap", "official_donors_read"})
"""The warning codes a described card states as a caveat of the same kind, since no step or
caveat of the version's record states them and a described card has no `provenance.warnings`."""


def warning_caveats(provenance: Mapping[str, object]) -> list[dict[str, object]]:
    """The caveats of the `provenance` warnings whose code is in `WARNINGS_AS_CAVEATS`."""
    warnings = cast("Sequence[Mapping[str, object]]", provenance["warnings"])
    return [
        {"kind": warning["code"], "text": warning["detail"]}
        for warning in warnings
        if warning.get("code") in WARNINGS_AS_CAVEATS
    ]


def _derive_source_id(*, raw_ref: str) -> str:
    """Returns a deterministic `src_` id.

    Refs already shaped as legal source ids keep their ids."""
    if _SOURCE_ID_RE.match(raw_ref):
        return raw_ref
    slug = re.sub(r"[^a-z0-9]+", "_", raw_ref.lower()).strip("_")[:40] or "source"
    digest = hashlib.sha256(raw_ref.encode()).hexdigest()[:8]
    return f"src_{slug}_{digest}"[:60]


def citation_sources_by_ref(manifest: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    """Keys the manifest's `citation.sources[]` by `ref`.

    The manifest keeps one entry per `(ref, processing_level)` pair. The fields read here do not
    vary by level, so the first entry for a ref stands for all of them."""
    citation = cast(Mapping[str, object], manifest.get("citation") or {})
    entries = cast(Sequence[Mapping[str, object]], citation.get("sources") or ())
    by_ref: dict[str, Mapping[str, object]] = {}
    for entry in entries:
        by_ref.setdefault(cast(str, entry["ref"]), entry)
    return by_ref


def _build_sources_for_refs(
    *, raw_refs: Sequence[str | None], resolved_frame: ResolvedFrame
) -> tuple[tuple[dict[str, object], ...], dict[str | None, str]]:
    """Builds `sources[]` and maps each raw ref to its minted source id.

    `name`, `url` and `licence` come from the manifest's citation entry for
    the ref (`citation_sources_by_ref`). Without one, `name` is the frame's
    label of the ref, else `UNNAMED_SOURCE`, `url` is `""` and `licence` is
    `_LICENCE_NOT_STATED`, since the envelope requires all three. `retrieved`
    is the frame's `retrieved_on`, left out where the frame has none.
    A `None` ref, a row that names no provenance, on a derived (`ops_`) frame
    stands for every source the manifest cites, its roots' sources, and maps to
    the first of them. On a dataset frame, or with no cited source, it is the
    unattributed source, since a dataset row with no provenance names none of
    its version's sources.
    `ref` is the raw ref, the provenance dcid a renderer looks the source up by. It is left
    out for the unattributed source and for a raw ref over `_REF_MAX`, since a truncated
    dcid would name another node.
    `source` and `data_commons` include the citation entry's members of the
    same names as `{id, name}`, and are left out where the entry has none, as
    on a dataset version minted before the origin catalogue.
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
    """The name of the source `ref`: its citation entry's label, else the frame's label of it,
    else `UNNAMED_SOURCE` (`named_source`)."""
    label = cast("str | None", cited.get("label"))
    return named_source(ref, label, labels.get(ref)) or UNNAMED_SOURCE


def source_names(refs: Sequence[str], *, resolved_frame: ResolvedFrame) -> list[str]:
    """The name `sources[]` gives each of `refs` on a card over `resolved_frame`."""
    cited = citation_sources_by_ref(resolved_frame.manifest)
    return [
        _source_name(ref, cited=cited.get(ref, {}), labels=resolved_frame.labels) for ref in refs
    ]


def build_sources(
    *, bound_series: Sequence[BoundSeries], resolved_frame: ResolvedFrame
) -> tuple[tuple[dict[str, object], ...], dict[str | None, str]]:
    """`sources[]` for the refs a data component's bound observation groups are cited by
    (`BoundSeries.source_refs`), deduplicated in first-seen order."""
    raw_refs = list(
        dict.fromkeys(ref for one in bound_series for ref in one.source_refs or (None,))
    )
    return _build_sources_for_refs(raw_refs=raw_refs, resolved_frame=resolved_frame)


def build_all_sources(
    *, resolved_frame: ResolvedFrame
) -> tuple[tuple[dict[str, object], ...], dict[str | None, str]]:
    """Builds `source_card` sources from the refs the frame's rows are cited by
    (`cited_rows`), in first-seen order.

    A ref with no citation entry is handled by `_build_sources_for_refs`."""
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
    """The envelope's citation: `dfo_data_tools.description.text.citation.citation_line` over the sources' names,
    limited to `_CITATION_MAX` characters."""
    names = [cast(str, one["name"]) for one in sources]
    return citation_line(retrieved=retrieved, sources=names, processed=processed)[:_CITATION_MAX]


@dataclass(frozen=True)
class _RefField:
    """A counted field of a manifest warning: its key, the words that lead its names on a
    card, and the noun, one and many, that counts them when no name fits. A field `with_years`
    is `{count, entities}`, each entity a `{ref, years}` (`dfo_apis.datasets.wire.models.manifest.
    CountedEntityYearsModel`); any other is `{count, refs}` (`CountedRefsModel`). A field of
    `provenance` refs list provenances, which a card names as source citations do
    (`warned_provenance_refs`), not entities, members or observation group."""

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
    """The `dcid:` refs the counted fields of `manifest`'s warnings include, other than
    provenances, in warning and field order: the entities, group members and observation group a card
    names by label (`_translate_warnings`)."""
    return _warned(manifest, provenance=False)


def warned_provenance_refs(*, manifest: Mapping[str, object]) -> list[str]:
    """The `dcid:` refs of the provenances the counted fields of `manifest`'s warnings include,
    in warning and field order. A card identifies each by the name of its source citation, which the
    graph's `name` for a base provenance does not give."""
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
    """Each ref `counted` includes, with the text that follows its name on a card: its years
    in brackets for a field `with_years`, `" (1990-2001, 2004)"`, else nothing."""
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
    """Maps manifest warnings to the envelope's `{kind, code, detail}`: `kind` from the closed
    vocabulary, and `code`, the manifest's code, so a reader can choose by code which
    warnings it shows.

    A warning's `detail` is its message, then, for each counted field it includes, the field's
    lead words and its refs' `labels`, the bare dcid where `labels` has none, each followed by
    its years where the field has them (`_named_refs`). A provenance `labels` has no name for is
    counted and left unnamed. The fields share the room the message leaves within
    `_WARNING_DETAIL_MAX` equally, and a field's unused share passes to the next. Drops
    `severity` and raises `AssertionError` for an unmapped code."""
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
    """`" {lead}: "`, then as many whole `names` as fit within `budget` characters, with
    `" and N more"` for the `count` not named, closed by a full stop. When no name fits, the
    count stands for them all, whatever the budget, so the field keeps its count.

    A `provenance` field states its `count` with the field's noun and names each distinct name
    once in brackets, since provenances of one Dataset share its name:
    `" Withheld sources: 8 sources (A, B and others)."`, `" Withheld sources: 8 sources."` when
    no name fits. "and others" closes the names when a withheld ref goes unnamed: one the
    field counts but does not include, or one whose name the budget leaves out."""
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
        """The display labels of the observation group, in their order."""
        return tuple(one.label for one in self.series)


def _left_out_warning(*, period: str, names: Sequence[str]) -> dict[str, object]:
    """The `coverage_gap` warning naming the observation group a rolling component leaves out at
    `period`: the count, the period, then the names in order, joined by `", "`.

    When every name would take the detail past `_WARNING_DETAIL_MAX`, the names that do not
    fit are replaced by `" and N more"`."""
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
    """`provenance` with the left-out observation group warning first in `warnings`, ahead of the
    frame manifest's in their order, and the list limited to `_WARNINGS_MAX` entries."""
    warnings = cast("Sequence[Mapping[str, object]]", provenance["warnings"])
    return {
        **provenance,
        "warnings": [_left_out_warning(period=period, names=names), *warnings][:_WARNINGS_MAX],
    }


@dataclass(frozen=True)
class ChangeLeftOut:
    """The change a stat card's intent asks for and the card leaves out.

    `reason` is `basis_unobserved` when a basis period has no observed value, and
    `change_undefined` when the change's value is not finite or a `percent_change` starts from a
    value at or below zero. `basis` is the change's `[from, to]` periods, and `periods` the one
    or two of them the reason concerns: the unobserved ones, or both."""

    reason: Literal["basis_unobserved", "change_undefined"]
    basis: tuple[str, str]
    periods: tuple[str, ...]


def _change_left_out_warning(change: ChangeLeftOut) -> dict[str, object]:
    """The `change_left_out` warning for a stat card that leaves out `change`, naming the
    basis and why: "the change from 2015 to 2020 is left out: 2020 has no value"."""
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
    """`provenance` with the left-out change warning first in `warnings`, ahead of the frame
    manifest's in their order, and the list limited to `_WARNINGS_MAX` entries. A rolling
    card's left-out observation group warning goes ahead of it (`with_left_out_warning`)."""
    warnings = cast("Sequence[Mapping[str, object]]", provenance["warnings"])
    return {
        **provenance,
        "warnings": [_change_left_out_warning(change), *warnings][:_WARNINGS_MAX],
    }


def _data_through(manifest: Mapping[str, object]) -> str | None:
    """The last year of the applied window, or `None` when the manifest records no window."""
    coverage = cast(Mapping[str, object], manifest.get("coverage") or {})
    window = cast(Mapping[str, object], coverage.get("window") or {})
    end_year = window.get("end_year")
    return str(end_year) if end_year is not None else None


def drawn_rows(
    *, series: Sequence[ResolvedSeries], periods: Mapping[str, Collection[str]]
) -> list[Mapping[str, object]] | None:
    """The frame rows a card draws: each resolved observation group's rows in the periods `periods` gives
    for that observation group's id, none for an observation group it does not name. `None` for a card that binds no
    observation group, which draws on the whole frame."""
    if not series:
        return None
    return [
        row
        for one in series
        for row in one.rows
        if row.get(TIME_PERIOD_COLUMN) in periods.get(one.id, ())
    ]


def _frame_rows(frame: Mapping[str, object]) -> list[Mapping[str, object]]:
    """A frame document's rows keyed by column."""
    columns = list(cast("Sequence[str]", frame.get("columns") or ()))
    return [
        dict(zip(columns, row, strict=True))
        for row in cast("Sequence[Sequence[object]]", frame.get("rows") or ())
    ]


def recorded_incomplete_after(
    manifest: Mapping[str, object],
) -> list[Mapping[str, object]] | None:
    """The entries stating how complete a frame's rows are, as its version stored them
    (`incomplete_after` of `dfo_apis.datasets.versions.manifests.manifest.version_document`). A dataset version's are
    as its mint judged them, a computed version's as its publish derived them
    (`dfo_apis.datasets.versions.manifests.lineage_incomplete`). `None` when the version stores none, whose
    completeness is unknown."""
    held = manifest.get("incomplete_after")
    return None if held is None else list(cast("Sequence[Mapping[str, object]]", held))


def drawn_partial_entries(
    *, resolved_frame: ResolvedFrame, rows: Sequence[Mapping[str, object]] | None
) -> list[Mapping[str, object]] | None:
    """The `partial` entries of the frame's version record (`recorded_incomplete_after`) that a
    row the card draws, from `rows` or else the whole frame, reaches: a row whose
    `provenance` and `stat_var` cells the entry names, and whose period reaches the entry's
    `partial_period` (`dfo_data_tools.indexes.source_facts.partial_period.reaches`). A row with no `provenance` cell is
    named by an entry with none. `unmarked` and `unknown` entries are never drawn partial.
    `[]` when the card draws none. `None` when the version stores no record. Nothing is read
    beyond the frame's manifest."""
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
    """Whether a row the card draws reaches a partial period its version recorded for the row's
    cells (`drawn_partial_entries`), so the card has only part of that source's data
    there. A version that recorded nothing reads as complete."""
    return bool(drawn_partial_entries(resolved_frame=resolved_frame, rows=rows))


def _bare(stat_var: str) -> str:
    return stat_var.removeprefix(STAT_VAR_REF_PREFIX)


def card_derivation_steps(component: Mapping[str, object]) -> list[Step]:
    """The steps a card takes after drawing its selection: a stat card's `change` between its
    two basis periods (`dfo_data_tools.description.text.compose.change_step`), else none."""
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
    """The provenance of a card drawn from `resolved_frame`, citing `sources`. The citation
    routes through the DFO as the steps known to have made the card's numbers decide
    (`dfo_data_tools.description.text.citation.figures_processed`): the version's, then the card's
    `card_steps`. `freshness.partial_period` judges the rows the card draws, `drawn`
    (`drawn_rows`), or the whole frame's for `None`."""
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
    """`provenance` with `refreshed_from` naming the stored revision whose intent was rendered
    on the frame in `inputs`. Create and revise leave `refreshed_from` at `None`."""
    return {**provenance, "refreshed_from": refreshed_from}


def lineage_only(provenance: Mapping[str, object]) -> dict[str, object]:
    """`provenance` without `DESCRIPTION_PROVENANCE_MEMBERS`."""
    return {
        member: value
        for member, value in provenance.items()
        if member not in DESCRIPTION_PROVENANCE_MEMBERS
    }


def build_frameless_provenance(*, clock: Callable[[], datetime.datetime]) -> dict[str, object]:
    """Builds `note_narration` provenance: lineage alone, with no inputs, and the timestamp."""
    return {
        "inputs": [],
        "execution_ref": None,
        "generated_at": clock().astimezone(datetime.UTC).isoformat().replace("+00:00", "Z"),
        "refreshed_from": None,
    }
