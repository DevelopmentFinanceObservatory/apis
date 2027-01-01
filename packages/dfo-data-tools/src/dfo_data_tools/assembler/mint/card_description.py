"""Compose a card revision's description from the record of the version it draws.

A card with a description keeps lineage alone in provenance and names sources by dcid. A card has
none when its version has no record, or a source has no dcid and no computation input to name in its
place. The words are read from the frame, with no further reads.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

from dfo_frame_grammar import STAT_VAR_COLUMN
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX

from dfo_data_tools.assembler.core.frame_view import facet_dimension_names
from dfo_data_tools.assembler.core.ports import ResolvedFrame, VocabularySource
from dfo_data_tools.assembler.intents.bind import BoundSeries
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.assembler.mint.dispatch import MintedComponent
from dfo_data_tools.assembler.mint.provenance import (
    LeftOut,
    card_derivation_steps,
    citation_sources_by_ref,
    drawn_partial_entries,
    lineage_only,
    warning_caveats,
)
from dfo_data_tools.assembler.mint.selection import in_stated_units, selection_facts
from dfo_data_tools.assembler.mint.source_refs import renamed_source_refs, source_dcids, source_refs
from dfo_data_tools.description.records.card_facts import CardFacts
from dfo_data_tools.description.records.facts import CaveatFact, DescriptionRecord, SelectionFacts
from dfo_data_tools.description.records.steps import VersionRef
from dfo_data_tools.description.text.blocks import drawn_inputs
from dfo_data_tools.description.text.compose import (
    SELECT_OP,
    describe_card,
    describe_source_card,
    version_title,
)
from dfo_data_tools.description.words.vocabulary import (
    SourceDocumentFacts,
    Vocabulary,
    build_vocabulary,
)

__all__ = ["DescribedRevision", "with_card_description"]


@dataclass(frozen=True)
class DescribedRevision:
    """The card revision a description describes, and where its words come from.

    `live` marks a render, which is stored nowhere. `card` is `None` for an `/api` card. `names` are
    the version build's names, which tell two datasets of one title apart. `stored_names` name what
    has no name today.
    """

    vocabulary_source: VocabularySource
    component_id: str
    revision: int
    live: bool = False
    card: CardFacts | None = None
    names: Mapping[str, str] = field(default_factory=dict)
    stored_names: Mapping[str, str] = field(default_factory=dict)


def with_card_description(
    *,
    minted: MintedComponent,
    member: str,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame | None,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    described: DescribedRevision,
    left_out: LeftOut | None = None,
) -> MintedComponent:
    """`minted` with its description, or unchanged when the card has none.

    `merged_intent` must have its relative periods resolved.
    """
    record = resolved_frame.description_record if resolved_frame is not None else None
    if record is None:
        return minted
    assert resolved_frame is not None  # a record comes from the frame
    selection = (
        selection_facts(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            drawn_periods=lead_periods(minted, member=member),
        )
        if member != "source_card" and bound_series
        else None
    )
    names = source_dcids(minted.provenance)
    unattributed = minted.source_ids.get(None)
    if unattributed is not None:
        # A row naming no source shares the id of the first source its frame cites, so the
        # description names it by the first computation input.
        computed_from = _computed_from(record, selection) if member != "source_card" else None
        if computed_from is None or any(
            minted.source_ids[ref] == unattributed
            for bound in bound_series
            for ref in bound.source_refs
        ):
            return minted
        names[unattributed] = computed_from
    if any(ref not in names for _, ref in source_refs(minted.component)):
        return minted
    component = cast("Mapping[str, object]", renamed_source_refs(minted.component, names))
    vocabulary = _card_vocabulary(
        vocabulary=described.vocabulary_source.current(),
        resolved_frame=resolved_frame,
        names=described.names,
    )
    stored = {
        ref: name
        for ref, name in described.stored_names.items()
        # A label that repeats its dcid is no name.
        if vocabulary.label(ref) in (None, ref) and vocabulary.unit_noun(ref) is None
    }
    if stored:
        vocabulary = _card_vocabulary(
            vocabulary=vocabulary,
            resolved_frame=resolved_frame,
            names={**described.names, **stored},
        )
    frame_ref = resolved_frame.frame_ref
    frame = (
        VersionRef(id=frame_ref.spec_id, content_version=frame_ref.content_version)
        if described.live
        else None
    )
    # The description states these, since `lineage_only` drops
    # `provenance.freshness.partial_period`.
    marked = drawn_partial_entries(resolved_frame=resolved_frame, rows=minted.drawn)
    # An `/api` card keeps the date its version's description gives.
    retrieved = record.evidence.prepared if described.card is None else resolved_frame.retrieved_on
    if member == "source_card":
        sources = cast("Sequence[str]", component["source_refs"])
        if not sources:
            return minted
        description = describe_source_card(
            record,
            vocabulary,
            sources=sources,
            component_id=described.component_id,
            revision=described.revision,
            retrieved=retrieved,
            frame=frame,
            marked=marked,
        )
    elif selection is not None:
        drawn_variables = {
            coordinate.value
            for one in selection.series
            for coordinate in one.coordinates
            if coordinate.column == STAT_VAR_COLUMN and coordinate.value is not None
        }
        description = describe_card(
            record,
            selection,
            vocabulary,
            component_id=described.component_id,
            revision=described.revision,
            retrieved=retrieved,
            frame=frame,
            steps=card_derivation_steps(component),
            caveats=[
                *(
                    _left_out_caveats(left_out, drawn_variables=drawn_variables)
                    if left_out is not None
                    else []
                ),
                *_change_left_out_caveats(minted),
            ],
            warnings=warning_caveats(minted.provenance),
            inputs=resolved_frame.input_records,
            marked=marked,
            card=described.card,
            stated=in_stated_units(selection, series=series, resolved_frame=resolved_frame),
        )
    else:
        return minted
    return dataclasses.replace(
        minted,
        component=component,
        provenance=lineage_only(minted.provenance),
        description=_marked_at_mint(description, stored) if stored else description,
    )


def _marked_at_mint(served: Any, stored: Mapping[str, str]) -> Any:
    if isinstance(served, list):
        return [_marked_at_mint(each, stored) for each in served]
    if not isinstance(served, dict):
        return served
    marked = {name: _marked_at_mint(each, stored) for name, each in served.items()}
    ref = served.get("ref", served.get("stat_var"))
    if isinstance(ref, str) and ref in stored and served.get("label") == stored[ref]:
        marked["at_mint"] = True
    return marked


def lead_periods(minted: MintedComponent, *, member: str) -> dict[str, frozenset[str]]:
    """The periods each observation group's lead is chosen from.

    A stat card uses its headline period alone, so the lead never states a change's basis figure.
    """
    if member != "stat_card":
        return dict(minted.drawn_periods)
    headline = cast("str", minted.component["period"])
    return {series_id: periods & {headline} for series_id, periods in minted.drawn_periods.items()}


def _computed_from(record: DescriptionRecord, selection: SelectionFacts | None) -> str | None:
    """The first computation input of a drawn group that names no source, if any has an id."""
    if record.computed is None:
        return None
    inputs = record.computed.inputs if selection is None else drawn_inputs(record, selection)
    return next((one.id for one in inputs if one.id is not None), None)


def _left_out_caveats(left_out: LeftOut, *, drawn_variables: Set[str]) -> list[CaveatFact]:
    """`coverage_gap` caveats for groups left out at `left_out.period`, grouped by omitted
    variables.
    """
    facets = facet_dimension_names()
    variables_by_entities: dict[tuple[str, ...], list[str | None]] = {}
    for one in left_out.series:
        entities = tuple(
            value
            for name, value in one.coordinates.items()
            if name != STAT_VAR_COLUMN and name not in facets
        )
        variable = one.coordinates.get(STAT_VAR_COLUMN)
        if variable is not None:
            names: list[str | None] = [variable.removeprefix(STAT_VAR_REF_PREFIX)]
        elif entities:
            names = [None]
        else:
            names = [value for name, value in one.coordinates.items() if name in facets]
        variables = variables_by_entities.setdefault(entities, [])
        variables.extend(name for name in names if name not in variables)
    entities_by_variables: dict[frozenset[str], tuple[list[str], list[str]]] = {}
    for entities, variables in variables_by_entities.items():
        named = [variable for variable in variables if variable is not None]
        if len(named) < len(variables) or set(named) >= drawn_variables:
            named = []
        _, grouped = entities_by_variables.setdefault(frozenset(named), (named, []))
        grouped.extend(entity for entity in entities if entity not in grouped)
    return [
        CaveatFact(
            kind="coverage_gap",
            series=series,
            entities=entities,
            periods=[left_out.period],
            step=SELECT_OP,
        )
        for series, entities in entities_by_variables.values()
    ]


def _change_left_out_caveats(minted: MintedComponent) -> list[CaveatFact]:
    change = minted.change_left_out
    if change is None:
        return []
    return [CaveatFact(kind="change_left_out", periods=list(change.periods), reason=change.reason)]


def _card_vocabulary(
    *,
    vocabulary: Vocabulary,
    resolved_frame: ResolvedFrame,
    names: Mapping[str, str] = MappingProxyType({}),
) -> Vocabulary:
    """`vocabulary` with the frame's labels and source facts filling the names it lacks.

    It adds no read. A variable's bare dcid label wins over its `dcid:` one, which may describe the
    rows (such as ranks). `names` go before every other label.
    """
    given = resolved_frame.labels
    labels = {ref.removeprefix(STAT_VAR_REF_PREFIX): label for ref, label in given.items()} | {
        ref: label for ref, label in given.items() if not ref.startswith(STAT_VAR_REF_PREFIX)
    }
    sources: dict[str, SourceDocumentFacts] = {}
    for ref, cited in citation_sources_by_ref(resolved_frame.manifest).items():
        label = cast("str | None", cited.get("label"))
        if label and label != ref:
            labels[ref] = label
        publisher = cast("Mapping[str, str] | None", cited.get("source"))
        documentation = cast("Mapping[str, object] | None", cited.get("documentation"))
        facts = resolved_frame.source_documents.get(ref, SourceDocumentFacts())
        sources[ref] = SourceDocumentFacts(
            publisher=facts.publisher or (publisher["ref"] if publisher is not None else None),
            last_downloaded=facts.last_downloaded
            or (cast("str | None", documentation.get("last_update")) if documentation else None),
            next_release=facts.next_release,
        )
    labels |= vocabulary.labels
    sources |= vocabulary.sources

    def built(labels: Mapping[str, str]) -> Vocabulary:
        return build_vocabulary(
            index=vocabulary.index,
            measure_index=vocabulary.measure_index,
            labels=labels,
            sources=sources,
            graph_generation=resolved_frame.graph_generation,
            catalogue_build=resolved_frame.catalogue_build,
            definitions=dict(resolved_frame.descriptions) | dict(vocabulary.definitions),
        )

    described = built(labels)
    titles = {
        held.id: title
        for held in resolved_frame.input_records
        if (title := version_title(held, described)) is not None
    }
    return built(labels | titles | dict(names)) if titles or names else described
