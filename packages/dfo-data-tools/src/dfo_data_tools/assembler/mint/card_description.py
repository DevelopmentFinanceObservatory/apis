"""Composes a card revision's description from the record of the version it draws.

A card over a frame whose version has a description record includes a `card_revision`
description. A line chart, bar chart, table or stat card takes it from `describe_card`, over
that record, the card's selection facts (`dfo_data_tools.assembler.mint.selection.selection_facts`) and today's
words. A stat card's change is the step after its selection. A source card takes it from
`describe_source_card`, over the documents of the sources it lists.

A card with a description keeps lineage alone in provenance (`lineage_only`), and names each
source by its dcid, a `description.sources[].ref` (`dfo_data_tools.assembler.mint.source_refs`). an observation group of a
computed version whose rows name no source was computed from the inputs its variable was
computed from (`dfo_data_tools.description.text.blocks.drawn_inputs`): the card's description lists the sources
those inputs' records credit (`ResolvedFrame.input_records`) and then those inputs as sources,
its citation line names those sources, and the observation group names the first input whose id
appears in the record. The version's caveats reach it through its record, and the manifest warnings the record does
not state become caveats of their own (`warning_caveats`). The card adds other caveats only for
facts about its selection: the observation group a rolling card leaves out make `coverage_gap` caveats on its
`select` step, at the period they have no value at, one per set of entities they are about,
naming those entities and the variables left out for them, which the composer words. A caveat
leaves its variables unnamed when they are every variable the card draws. an observation group known by
facet values alone, such as a unit the frame has no row in, is named by those values. A stat
card that leaves out the change its intent asks for (`MintedComponent.change_left_out`) makes a
`change_left_out` caveat naming the one or two basis periods it concerns and its reason.

A card over a version with no record, a card naming a source with no dcid and no input to
name in its place, a source card listing no source and a note narration have no description.
Nor does a card whose observation group names no source when the record has no input id, as on an
`ops_` version published without steps, or where another observation group names the source the frame
cites first, which provenance names those observation groups by (`dfo_data_tools.assembler.mint.provenance`); its
provenance lists every source the frame cites.
A source card lists the sources of the frame's rows, so one over a computed version whose rows
name none has no description.

The words are the `VocabularySource`'s, with the frame's labels filling what they lack: the
labels the frame store resolved for the frame's refs, under a variable's bare dcid, the label
and publisher of each source the frame's manifest cites, and what each source's document says,
its last download and next release, as the frame store read it
(`ResolvedFrame.source_documents`), and the title of each version a computed version was
computed from, worded from the input records the frame store read
(`ResolvedFrame.input_records`). They do not add any read, and are clipped and blank-filtered as
the Datasets description door's are (`build_vocabulary`). The description's vocabulary
revision hashes the source's code index with the graph generation and
catalogue build the frame store read the frame under (`ResolvedFrame.graph_generation`,
`ResolvedFrame.catalogue_build`), so a frame read at another generation or under another build
moves it.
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

    `live` marks a render, whose description includes `rendering: "live"` and the frame it drew
    on, and is stored nowhere. `card` is what a card of `/v2` knows of its version
    (`describe_card`), `None` for one of `/api`. `names` are the words the version's build
    gave the datasets its steps name, by id, which a calculation's steps read in place of
    any other: two datasets of one title are told apart in them. `stored_names` are those it
    read for anything else, by dcid, which name what has no name today, marked `at_mint`."""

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
    """`minted` with its description, its sources named by dcid and lineage-only provenance,
    or `minted` unchanged when the card has no description.

    `merged_intent` is the intent the card is minted from, its relative periods resolved.
    `left_out` names the observation group a rolling card leaves out."""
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
        # A row naming no source shares the id of the first source its frame cites
        # (`dfo_data_tools.assembler.mint.provenance`), and the description names it by the first input it
        # lists.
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
    # The entries of the version's record a row the card draws reaches, which the dropped
    # `provenance.freshness.partial_period` judged, so the description states them.
    marked = drawn_partial_entries(resolved_frame=resolved_frame, rows=minted.drawn)
    # A card of `/api` keeps the date that the description of its version gives.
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
    """`served` with `at_mint` on each reference that has its name from `stored`."""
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
    """The periods each observation group's lead is chosen from: the periods the card draws, and for a stat
    card the headline period alone, so the lead states the headline figure or none and never a
    change's basis period."""
    if member != "stat_card":
        return dict(minted.drawn_periods)
    headline = cast("str", minted.component["period"])
    return {series_id: periods & {headline} for series_id, periods in minted.drawn_periods.items()}


def _computed_from(record: DescriptionRecord, selection: SelectionFacts | None) -> str | None:
    """Return the first eligible input ID for the card. With a selection, use only inputs
    from drawn groups without a source (`dfo_data_tools.description.text.blocks.drawn_inputs`). Without a
    selection, use the version's input list. Return `None` for a dataset version or when
    no eligible input has an ID."""
    if record.computed is None:
        return None
    inputs = record.computed.inputs if selection is None else drawn_inputs(record, selection)
    return next((one.id for one in inputs if one.id is not None), None)


def _left_out_caveats(left_out: LeftOut, *, drawn_variables: Set[str]) -> list[CaveatFact]:
    """Return `coverage_gap` caveats for groups left out at `left_out.period`. Group by
    omitted variables, using bare dcids, and list the affected entities in encounter order.

    Entity values come from dimensions other than the variable and facets. Omit variable
    names when a group names none or when the entity is missing from every drawn variable.
    For a group with neither variable nor entity, name its facet values."""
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
    """The `change_left_out` caveat naming the basis periods of the change a stat card leaves
    out, or none when it draws its change or asks for none."""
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
    """`vocabulary` with the frame's labels, its variables' descriptions
    (`ResolvedFrame.descriptions`) and its cited sources' document facts added where it names
    none, built through `build_vocabulary` under the graph generation and catalogue build the
    frame was read at. A cited source's facts are the frame's
    (`ResolvedFrame.source_documents`), with the publisher its citation names and the last
    update its cited documentation records filling what those lack. Each input record the
    frame has (`ResolvedFrame.input_records`) is labelled by its title in those words
    (`version_title`), as the Datasets description door labels it. Where the frame labels a
    variable under its `dcid:` ref and its bare dcid, the bare one is the variable's own name, and
    the other says what the rows have of it, such as ranks. `names` go before every other label."""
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
