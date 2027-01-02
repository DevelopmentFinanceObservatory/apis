from __future__ import annotations

import datetime
import hashlib
import importlib.resources
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import cache
from typing import cast

from dfo_frame_grammar import DeflationBasis
from pydantic import MISSING

from dfo_apis.datasets.versions.manifests.description_facts import (
    CHOICE_RANKING,
    CHOOSE_SOURCE_OP,
    CHOOSE_SOURCE_POLICY,
    CHOSEN_OVER_DISAGREEMENT,
    CONTINUE_SERIES_POLICY,
    CONVERSION_GAP_CODES,
    CONVERT_OP,
    CONVERT_POLICY,
    MAX_CHOICE_OTHERS,
    METHOD_STATUS_FILE,
    METHOD_STATUS_PACKAGE,
    RETRIEVE_OP,
    YEARS_DIMENSION,
    bare,
    bounded_text,
)
from dfo_apis.datasets.wire.records.versions import VersionRecord
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_data_tools.description.records.facts import (
    CaveatFact,
    CodeIndexStamp,
    ComposedVariable,
    DescriptionRecord,
    InputVersion,
    LabelEvidence,
    PipelineStep,
    SeriesFacts,
    SourceEvidence,
)
from dfo_data_tools.description.records.steps import (
    CONTINUE_SERIES_OP,
    Choice,
    ComposedUnit,
    LeftOut,
    SimpleUnit,
    Step,
    StepRef,
    Summed,
    Unit,
    VariableSide,
    VersionRef,
)
from dfo_data_tools.description.records.stored import LONG_TEXT_MAX_LENGTH
from dfo_data_tools.description.text.steps_text import bound_entities
from dfo_data_tools.description.words.vocabulary import MEASUREMENT_DENOMINATOR, Vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.stated_unit import stated_unit_label
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

_STATE_UNIT_OP = "state_unit"


_RANK_OP = "rank"


_PARTY_TOTAL_REASON = "party_total"


_STATE_UNIT_POLICY = "state_unit_for_stat_type"


def mint_steps(
    *,
    trace: Mapping[str, object],
    definition: Mapping[str, object],
    deflation_basis: DeflationBasis | None = None,
) -> list[Step]:
    """DFO's choices at the mint of a version, as steps in order."""
    others_by_axis = {
        cast(str, choice["axis"]): [
            StepRef(ref=bare(ref))
            for candidate in cast("Sequence[Mapping[str, object]]", choice["candidates"])[1:]
            if isinstance(ref := candidate.get("ref"), str)
        ]
        for choice in cast("Sequence[Mapping[str, object]]", trace.get("choices", ()))
    }
    steps: list[Step] = []
    for facet in cast("Sequence[Mapping[str, object]]", trace.get("facets", ())):
        if (
            facet.get("basis") == "deployment_fallback"
            and facet.get("selection_reason") == CHOSEN_OVER_DISAGREEMENT
            and isinstance(ref := facet.get("ref"), str)
        ):
            others = others_by_axis.get(cast(str, facet.get("axis")), [])
            steps.append(
                Step(
                    id=next_step_id(steps),
                    op=CHOOSE_SOURCE_OP,
                    policy=CHOOSE_SOURCE_POLICY,
                    choice=Choice(
                        chosen=StepRef(ref=bare(ref)),
                        others=others[:MAX_CHOICE_OTHERS],
                        ranking=list(CHOICE_RANKING),
                    ),
                )
            )
    for continuation in cast("Sequence[Mapping[str, object]]", trace.get("continuations", ())):
        steps.append(
            Step(
                id=next_step_id(steps),
                op=CONTINUE_SERIES_OP,
                policy=CONTINUE_SERIES_POLICY,
                params={"method": continuation["method"], "periods": continuation["periods"]},
            )
        )
    stated_units = dict.fromkeys(
        (cast(str, entry["unit"]), cast(str, entry["reason"]), cast(str, entry["stat_type"]))
        for entry in cast("Sequence[Mapping[str, object]]", trace.get("stated_units", ()))
    )
    for unit, reason, stat_type in stated_units:
        steps.append(
            Step(
                id=next_step_id(steps),
                op=_STATE_UNIT_OP,
                policy=_STATE_UNIT_POLICY,
                params={"reason": reason, "stat_type": stat_type},
                unit=SimpleUnit(ref=unit, label=stated_unit_label(unit) or MISSING),
            )
        )
    target = _conversion_target(definition, deflation_basis=deflation_basis)
    for entry in cast("Sequence[Mapping[str, object]]", trace.get("conversion") or ()):
        members = cast("Sequence[Mapping[str, object]]", entry.get("members", ()))
        native = {cast(str, member["native_unit"]) for member in members}
        step = Step(id=next_step_id(steps), op=CONVERT_OP, policy=CONVERT_POLICY)
        update: dict[str, object] = {}
        if len(native) == 1:
            update["converted_from"] = SimpleUnit(ref=bare(native.pop()))
        if target is not None:
            update["unit"] = target
        if left_out := entry.get("left_out"):
            update["left_out"] = [
                LeftOut.model_validate(item)
                for item in cast("Sequence[Mapping[str, object]]", left_out)
            ]
        steps.append(step.model_copy(update=update) if update else step)
    return steps


def mint_caveats(facts: ManifestFacts, steps: Sequence[Step]) -> list[CaveatFact]:
    """Estimated values and left-out data, as caveats. A trace from before conversions counted what
    they left out gets the gap from its warnings.
    """
    trace = facts.trace
    conversions = [step for step in steps if step.op == CONVERT_OP]
    entries = cast("Sequence[Mapping[str, object]]", trace.get("conversion") or ())
    caveats = [
        CaveatFact(kind="estimated", step=step.id, count=projected)
        for step, entry in zip(conversions, entries, strict=True)
        if (projected := cast("Mapping[str, int]", entry.get("projected", {})).get("count"))
    ]
    codes = {cast(str, warning["code"]) for warning in facts.warnings}
    counted = any("left_out" in entry for entry in entries)
    caveats.extend(
        CaveatFact(kind="coverage_gap", step=step.id)
        for step in conversions
        if (isinstance(step.left_out, list) and step.left_out)
        or (not counted and codes.intersection(CONVERSION_GAP_CODES))
    )
    caveats.extend(
        _entities_caveat(cast("Sequence[str]", gap["entities"]))
        for gap in cast("Sequence[Mapping[str, object]]", trace.get("coverage_gaps", ()))
    )
    caveats.extend(
        _entities_caveat(
            cast("Sequence[str]", gap["entities"]),
            series=[bare(variable)] if isinstance(variable := gap.get("variable"), str) else [],
        )
        for gap in origin_gaps(facts)
    )
    return caveats


def origin_gaps(facts: ManifestFacts) -> Sequence[Mapping[str, object]]:
    return cast("Sequence[Mapping[str, object]]", facts.trace.get("origin_gaps", ()))


def caveat_codes(
    record: DescriptionRecord, *, trace: Mapping[str, object], codes: Collection[str]
) -> list[str | None]:
    """For each caveat of `record`, the warning code among `codes` that states the same, or `None`."""
    steps = {step.id: step for step in record.known_steps}

    def causes(fact: CaveatFact) -> Iterable[str]:
        if fact.kind == "estimated":
            return ["deflator_projected"]
        if fact.kind != "coverage_gap":
            return []
        if fact.step is not None:
            step = steps[fact.step]
            return _conversion_codes(step) if step.op == CONVERT_OP else []
        return _gap_codes(fact, trace)

    return [
        next((code for code in causes(fact) if code in codes), None)
        for fact in record.caveats or ()
    ]


def _conversion_codes(step: Step) -> Sequence[str]:
    if step.left_out is MISSING or not step.left_out:
        return CONVERSION_GAP_CODES
    reasons = {f"{gap.reason}_omitted" for gap in step.left_out}
    return [code for code in CONVERSION_GAP_CODES if code in reasons]


def _gap_codes(fact: CaveatFact, trace: Mapping[str, object]) -> Sequence[str]:
    """A trace with no gap for these places is of a version whose warnings alone state them."""
    places = set(fact.entities)

    def gaps(member: str) -> Iterable[Mapping[str, object]]:
        return (
            gap
            for gap in cast("Sequence[Mapping[str, object]]", trace.get(member) or ())
            if places <= {bare(ref) for ref in cast("Sequence[str]", gap["entities"])}
        )

    if codes := [cast(str, gap["code"]) for gap in gaps("origin_gaps")]:
        return codes
    if any(gaps("coverage_gaps")):
        return []
    return ["withheld_by_registry" if fact.series else "un_system_unavailable"]


def _entities_caveat(entities: Sequence[str], *, series: Sequence[str] = ()) -> CaveatFact:
    """The places were named by the request, so the caveat is bounded."""
    return CaveatFact(
        kind="coverage_gap",
        series=list(series),
        entities=[bare(entity) for entity in entities],
    )


def shared_deflation_basis(series: SeriesFacts) -> DeflationBasis | None:
    bases = {
        count.unit.deflation_basis
        for count in series.by_source_unit or ()
        if isinstance(count.unit, SimpleUnit)
        and count.unit.currency is not MISSING
        and count.unit.prices == "constant"
    }
    if len(bases) != 1:
        return None
    (basis,) = bases
    return None if basis is MISSING else basis


def stored_unit_request(definition: Mapping[str, object]) -> Mapping[str, object] | None:
    identity = cast("Mapping[str, object]", definition.get("identity", {}))
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets", {}))
    request = facets.get("unit", {}).get("request")
    return cast("Mapping[str, object]", request) if isinstance(request, Mapping) else None


def _conversion_target(
    definition: Mapping[str, object], *, deflation_basis: DeflationBasis | None
) -> SimpleUnit | None:
    """A currency keyed by role names no one unit."""
    request = stored_unit_request(definition)
    if request is None:
        return None
    currency = request.get("currency")
    if not (isinstance(currency, str) and len(currency) == 3 and currency.isupper()):
        return None
    unit = {key: request[key] for key in ("currency", "prices", "base_year") if key in request}
    if deflation_basis is not None and unit.get("prices") == "constant":
        unit["deflation_basis"] = deflation_basis
    return SimpleUnit.model_validate(unit)


def next_step_id(steps: Sequence[Step]) -> str:
    return f"m{len(steps) + 1}"


def computed_inputs(steps: Sequence[Step]) -> list[InputVersion]:
    retrieved: dict[str, InputVersion] = {}
    for step in steps:
        if step.op == RETRIEVE_OP and isinstance(step.input, VersionRef):
            ref = step.input
            retrieved.setdefault(
                ref.content_version,
                InputVersion.model_validate(ref.model_dump(exclude={"at_mint"})),
            )
    return list(retrieved.values())


def step_caveats(steps: Sequence[Step]) -> list[CaveatFact]:
    return [
        *(
            CaveatFact(kind="coverage_gap", step=step.id)
            for step in steps
            if isinstance(step.left_out, list)
            and any(left_out_gap(step, gap) for gap in step.left_out)
        ),
        *reporter_caveats(steps),
    ]


def left_out_gap(step: Step, left_out: LeftOut) -> bool:
    """Whether what `step` left out is a gap in the data.

    Only the party totals of a ranked role are none, when no member of them is unranked and no total
    is undeclared, as then no ranked party lost a row. A step that did not count raises the caveat,
    as its coverage is unknown.
    """
    if left_out.reason != _PARTY_TOTAL_REASON or step.op != _RANK_OP:
        return True
    ranked = step.params.get("rank_by") if isinstance(step.params, dict) else None
    if not (isinstance(ranked, list) and left_out.role in ranked):
        return True
    return left_out.unranked_members != 0 or left_out.undeclared_totals != 0


def reporter_caveats(steps: Sequence[Step]) -> list[CaveatFact]:
    """No record stores the `reporters_combined` caveat: a read states it."""
    return [
        CaveatFact(kind="reporters_summed", step=step.id)
        for step in steps
        if step.reporters_summed is not MISSING
    ]


def composed_variables(
    entries: Sequence[Mapping[str, object]] | None,
) -> list[ComposedVariable] | None:
    if not entries:
        return None
    return [
        ComposedVariable(
            variable=bare(cast(str, entry["stat_var"])),
            relation=cast(str, entry["relation"]),
            first=[bare(ref) for ref in cast("Sequence[str]", entry["first"])],
            second=[bare(ref) for ref in cast("Sequence[str]", entry["second"])],
        )
        for entry in entries
    ]


def source_evidence(citation: Mapping[str, object]) -> list[SourceEvidence]:
    """Each cited source once. Pipeline steps shared by several sources stay on the first alone, so
    that a description states them once.
    """
    seen: set[str] = set()
    listed: list[list[PipelineStep]] = []
    sources = []
    for source in cast("Sequence[Mapping[str, object]]", citation.get("sources", ())):
        ref = cast(str, source["ref"])
        if ref in seen:
            continue
        seen.add(ref)
        documentation = cast("Mapping[str, object] | None", source.get("documentation"))
        steps = (
            None
            if documentation is None
            else _pipeline_steps(
                cast("Sequence[Mapping[str, object]]", documentation.get("transformation_log", ()))
            )
        )
        if steps in listed:
            steps = []
        elif steps:
            listed.append(steps)
        sources.append(
            SourceEvidence(
                ref=ref,
                name=bounded_text(source.get("label")),
                licence=bounded_text(source.get("license")),
                downloaded=None
                if documentation is None
                else _leading_date(documentation.get("last_update")),
                pipeline_steps=steps,
            )
        )
    return sources


def named_refs(record: DescriptionRecord, *, dimension_values: bool = True) -> list[str]:
    """The dcids a record's facts name, sorted. Without `dimension_values` a dimension names only
    the codes it narrows to.
    """
    refs: set[str] = set()
    if (variables := record.variables) is not None:
        if variables.variable is not None:
            refs.add(variables.variable)
        refs.update(item.value for item in variables.fixed)
        refs.update(
            item.value for item in variables.shape if item.property == MEASUREMENT_DENOMINATOR
        )
        for dimension in variables.dimensions or []:
            if dimension_values:
                refs.update(value.value for value in dimension.values or ())
            refs.update(dimension.narrowed_to)
    refs.update(step_named_refs(record))
    units: list[Unit] = [count.unit for count in record.series.by_source_unit or []]
    for step in record.known_steps:
        units.extend(unit for unit in (step.unit, step.converted_from) if unit is not MISSING)
    for unit in units:
        if isinstance(unit, ComposedUnit):
            refs.update(
                side.stat_var
                for side in (unit.numerator, unit.denominator)
                if isinstance(side, VariableSide)
            )
    for caveat in record.caveats or []:
        refs.update(caveat.series)
        refs.update(caveat.entities)
    return sorted(refs)


def step_named_refs(record: DescriptionRecord) -> list[str]:
    """In step order, since a step's sentence names its first refs first, and a capped read keeps
    them.
    """
    refs: dict[str, None] = {}
    for step in record.known_steps:
        refs.update(dict.fromkeys(ref.ref for ref in _step_refs(step)))
        refs.update(dict.fromkeys(bound_entities(step)))
    return list(refs)


def graph_named_refs(
    record: DescriptionRecord,
    *,
    inputs: Sequence[DescriptionRecord],
    index: CodeIndex,
    indexed: Vocabulary,
) -> set[str]:
    """The dcids a description of `record` labels from a graph read. Dimension values are left out:
    a card labels only those it draws.
    """
    variables = record.variables
    properties = (
        []
        if variables is None
        else [
            *(fixed.property for fixed in variables.fixed),
            *(dimension.property for dimension in variables.dimensions or []),
        ]
    )
    named = unlabelled(
        named_refs(record, dimension_values=False),
        properties,
        index=index,
        indexed=indexed,
    )
    return named.union(*(title_named(held, index=index, indexed=indexed) for held in inputs))


def title_refs(record: DescriptionRecord) -> list[str]:
    if (variables := record.variables) is None or record.computed is not None:
        return []
    refs = {item.value for item in variables.fixed}
    refs.update(item.value for item in variables.shape if item.property == MEASUREMENT_DENOMINATOR)
    refs.update(code for dimension in variables.dimensions or [] for code in dimension.narrowed_to)
    if variables.variable is not None:
        refs.add(variables.variable)
    return sorted(refs)


def title_named(record: DescriptionRecord, *, index: CodeIndex, indexed: Vocabulary) -> set[str]:
    variables = record.variables
    properties = (
        []
        if variables is None or record.computed is not None
        else [
            *(fixed.property for fixed in variables.fixed),
            *(d.property for d in variables.dimensions or [] if d.narrowed_to),
        ]
    )
    return unlabelled(title_refs(record), properties, index=index, indexed=indexed)


def unlabelled(
    refs: Iterable[str], properties: Iterable[str], *, index: CodeIndex, indexed: Vocabulary
) -> set[str]:
    return {dcid for dcid in refs if index.code_by_dcid(dcid) is None} | {
        prop
        for prop in properties
        if axis_for_role(prop) is None and indexed.axis_name(prop) is None
    }


def with_labels(
    record: DescriptionRecord, labels: Mapping[str, str], *, read: datetime.date
) -> DescriptionRecord:
    """`record` with the label of each dcid its facts name and its evidence lacks. An empty label is
    left out.
    """
    held = {label.ref for label in record.evidence.labels or []}
    added = [
        LabelEvidence(ref=ref, label=label, read=read)
        for ref in named_refs(record)
        if ref not in held and (label := bounded_text(labels.get(ref))) is not None
    ]
    if not added:
        return record
    evidence = record.evidence.model_copy(
        update={
            "labels": sorted([*(record.evidence.labels or []), *added], key=lambda label: label.ref)
        }
    )
    return record.model_copy(update={"evidence": evidence})


def _step_refs(step: Step) -> Iterable[StepRef]:
    if isinstance(step.choice, Choice):
        yield step.choice.chosen
        yield from step.choice.others
    if isinstance(step.summed, Summed):
        yield from step.summed.variables


@cache
def method_status_build() -> str:
    data = (
        importlib.resources.files(METHOD_STATUS_PACKAGE) / "data" / METHOD_STATUS_FILE
    ).read_bytes()
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def index_stamp(code_index: CodeIndex) -> CodeIndexStamp:
    stamp = code_index.stamp
    return CodeIndexStamp(
        content_hash=stamp.content_hash,
        exported_at=current_release().exported_at,
        graph_endpoint=stamp.graph_endpoint,
    )


def trace_index_stamp(trace: Mapping[str, object]) -> CodeIndexStamp | None:
    stamp = trace.get("code_index_stamp")
    return None if stamp is None else CodeIndexStamp.model_validate(stamp)


def manifest_facts(version: VersionRecord) -> ManifestFacts:
    if not isinstance(version.facts, ManifestFacts):
        raise ValueError(f"{version.subject_id} holds no dataset version's facts")
    return version.facts


def coverage_rows(coverage: Mapping[str, object]) -> int | None:
    rows = coverage.get("rows")
    return rows if isinstance(rows, int) else None


def coverage_years(coverage: Mapping[str, object]) -> int | None:
    for dimension in cast("Sequence[Mapping[str, object]]", coverage.get("dimensions", ())):
        if dimension.get("label") == YEARS_DIMENSION and isinstance(
            count := dimension.get("count"), int
        ):
            return count
    return None


def _leading_date(value: object) -> datetime.date | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.date.fromisoformat(value[:10])
    except ValueError:
        return None


def _pipeline_steps(log: Sequence[Mapping[str, object]]) -> list[PipelineStep]:
    """A step without a title is left out."""
    steps = []
    for entry in log:
        if (title := bounded_text(entry.get("transformation"))) is None:
            continue
        description = bounded_text(entry.get("description"), limit=LONG_TEXT_MAX_LENGTH)
        steps.append(PipelineStep(title=title, description=description or title))
    return steps
