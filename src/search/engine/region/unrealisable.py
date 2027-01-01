"""Unbind bound values that together match no member, so the answer reads what applies.

A declared default or elected measure partition gives way first, then values bound as a slot's sole
option, then a minimal set of the request's values. Engine-chosen values go silently. A
request-named value is recorded as a requirement, so leaving it out refuses or departs. One only the
bind model read is disclosed and never refuses. A resubmit treats every posted value as
request-named. No dcid reaches prose.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from dfo_apis.search.binding.bind import slot_label, sole_option_properties
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.measure_election import without_values
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.materialise.results import BoundValuesUnrealisable
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.materialise_step import Departed
from search.engine.region.phase_election import _settle_sole_options
from search.engine.region.state import (
    Requirement,
    ResolveState,
    code_requirement,
    unapplied_departure,
    unjudged_requirement,
    with_requirement,
)
from search.engine.region.value_labels import named_values


def unbind_unrealisable(state: ResolveState, unrealisable: BoundValuesUnrealisable) -> None:
    """Unbind values of `unrealisable` and leave `state` to resolve again.

    What the engine derived from each unbound property goes with it. Each value the words name by
    its name alone, or by a term naming no code, gets its own requirement, so binding one does not
    meet another. The caller must read the qualifier records again over the remaining bindings.
    """
    engine_chosen = state.measure_elected_properties | state.defaulted_properties
    unnamed = sole_option_properties(state.bindings)
    properties = unrealisable.relaxation(engine_chosen=engine_chosen, unnamed=unnamed)
    for prop in sorted(properties - engine_chosen - unnamed):
        bound = _bound_values(state.bindings, prop)
        labels = _value_labels(bound, graph=state.graph)
        named = named_values(state, prop, bound, labels, settled=state)
        model = tuple(value for value in bound if value not in named)
        slot = _slot_name(state.shape_draft, prop)
        _require(state, _model_value_requirements(prop, model, labels, slot=slot))
        values = tuple(value for value in bound if value not in model)
        if not values:
            continue
        terms = asked_terms(state, prop)
        if not terms:
            names = dict.fromkeys(labels[value] for value in values if value in labels)
            departure = _unapplied(" and ".join(names), prop) if names else None
            _require(
                state,
                _value_requirements(
                    prop,
                    values,
                    labels,
                    departure,
                    unnamed=_unnamed_departure(slot, prop),
                    named_only=True,
                ),
            )
        for asked, codes in terms:
            departure = _unapplied(asked, prop)
            named = tuple(state.codes_named(asked, prop))
            if all_codes := tuple(dict.fromkeys((*codes, *(ref.ref for ref in named)))):
                requirements = [
                    code_requirement(
                        property_dcid=prop,
                        codes=all_codes,
                        asked=asked,
                        named=named,
                        departure=departure,
                        origin="unbinding",
                    )
                ]
            else:
                requirements = _value_requirements(
                    prop,
                    values,
                    labels,
                    departure,
                    unnamed=_unnamed_departure(slot, prop),
                    named_only=False,
                )
            _require(state, requirements)
    released: dict[str | None, tuple[str, ...]] = {
        prop: _bound_values(state.bindings, prop) for prop in properties
    }
    state.bindings = _with_forced_values(
        without_values(state.bindings, properties), state.shape_draft, released
    )
    state.forget_bound(properties)
    state.admitted_qualifiers = tuple(
        match for match in state.admitted_qualifiers if match.code_system not in properties
    )


def _with_forced_values(
    bindings: list[SlotBindingDraft],
    shape: ShapeDraft,
    released: Mapping[str | None, Sequence[str]],
) -> list[SlotBindingDraft]:
    """Bind each single-member slot left open to the value its population forces, unless the
    unbinding released that value, so each unbinding releases a value for good.
    """
    forced = _settle_sole_options(bindings, shape)
    return [
        claim
        if claim.kind == "value"
        and not set(claim.value_dcids) <= set(released.get(claim.property_dcid, ()))
        else draft
        for draft, claim in zip(bindings, forced, strict=True)
    ]


def _unapplied(asked: str, prop: str) -> Departed:
    return unapplied_departure(asked, asked=asked, property_dcid=prop)


def _unnamed_departure(slot: str, prop: str) -> Departed:
    """Names the value by its slot, as the request worded nothing for it."""
    value = f"a requested {slot} value"
    return (
        Warning(
            code=QUERY_QUALIFIER_DROPPED,
            severity="degraded",
            message=f"{value[0].upper()}{value[1:]} was not applied.",
        ),
        DepartureFact(code="measure_not_applied", binding_ref=f"how:{prop}", values=(value,)),
    )


def _slot_name(shape: ShapeDraft, prop: str) -> str:
    key = next(
        (key for key in shape.slot_keys if key.property_dcid == prop),
        SlotKeyDraft(axis="how", property_dcid=prop, label=prop),
    )
    return slot_label(key)


def _value_requirements(
    prop: str,
    values: Sequence[str],
    labels: Mapping[str, str],
    departure: Departed | None,
    *,
    unnamed: Departed,
    named_only: bool,
) -> list[Requirement]:
    """A nameless value departs `unnamed`, which names its slot and no value."""
    requirements = []
    for value in values:
        label = labels.get(value)
        shared = departure if label is not None or not named_only else None
        own = _unapplied(label, prop) if label is not None else None
        requirements.append(
            code_requirement(
                property_dcid=prop,
                codes=(value,),
                asked=label,
                named=(GraphRef(ref=value, label=label),) if label is not None else (),
                departure=shared or own,
                origin="unbinding",
                alone=own if shared else None,
                generic=unnamed if label is None else None,
            )
        )
    return requirements


def _require(state: ResolveState, requirements: Iterable[Requirement]) -> None:
    for requirement in requirements:
        state.requirements = with_requirement(state.requirements, requirement)


def unbind_posted(state: _DefinitionState, unrealisable: BoundValuesUnrealisable) -> None:
    properties = unrealisable.relaxation()
    for prop in sorted(properties):
        drop_posted_values(state, prop, _bound_values(state.bindings, prop))
    state.bindings = without_values(state.bindings, properties)


def drop_posted_values(state: _DefinitionState, prop: str, values: Sequence[str]) -> None:
    """A refusal identifies unnamed values by dcid."""
    labels = _value_labels(values, graph=state.graph)
    names = [name for value in values if (name := labels.get(value))]
    asked = " and ".join(dict.fromkeys(names)) if names else None
    state.requirements = with_requirement(
        state.requirements,
        code_requirement(
            property_dcid=prop,
            codes=tuple(values),
            asked=asked,
            named=tuple(GraphRef(ref=dcid, label=label) for dcid, label in labels.items()),
            departure=_unapplied(asked, prop) if asked is not None else None,
            origin="posted",
        ),
    )


def disclose_posted_values(
    state: _DefinitionState, prop: str, values: Sequence[str]
) -> tuple[str, ...]:
    """Record posted values no read member includes as unjudged requirements, so the answer departs
    them. Returns the values with no name.
    """
    labels = _value_labels(values, graph=state.graph)
    for value in values:
        label = labels.get(value)
        requirement = (
            unjudged_requirement(label, asked=label, property_dcid=prop, origin="posted")
            if label is not None
            else Requirement(
                term=ResolvedQualifier(text=value, named=[], disposition="unbound"),
                origin="posted",
                generic=_unnamed_departure(_slot_name(state.shape_draft, prop), prop),
            )
        )
        state.requirements = with_requirement(state.requirements, requirement)
    return tuple(value for value in values if value not in labels)


def _model_value_requirements(
    prop: str, values: Sequence[str], labels: Mapping[str, str], *, slot: str
) -> list[Requirement]:
    """These do not refuse (`Requirement.refuses`)."""
    requirements = []
    for value in values:
        label = labels.get(value)
        requirements.append(
            code_requirement(
                property_dcid=prop,
                codes=(value,),
                asked=label,
                named=(GraphRef(ref=value, label=label),) if label is not None else (),
                departure=_unapplied(label, prop) if label is not None else None,
                origin="unbinding",
                generic=_unnamed_departure(slot, prop) if label is None else None,
                refuses=False,
            )
        )
    return requirements


def asked_terms(state: ResolveState, prop: str) -> list[tuple[str, tuple[str, ...]]]:
    """The request's words for the values bound on `prop`, each with the codes they ask for. Empty
    when no recorded term names them.
    """
    terms: dict[str, list[str]] = {}
    for match in state.admitted_qualifiers:
        if match.code_system == prop:
            terms.setdefault(match.matched_text, []).append(match.code_dcid)
    if not terms:
        for qualifier in state.query_qualifiers:
            if qualifier.slot == prop and qualifier.disposition == "bound":
                terms.setdefault(qualifier.text, []).extend(ref.ref for ref in qualifier.named)
    return [(asked, tuple(dict.fromkeys(codes))) for asked, codes in terms.items()]


def _bound_values(bindings: Sequence[SlotBindingDraft], prop: str) -> tuple[str, ...]:
    return tuple(
        dcid
        for binding in bindings
        if binding.property_dcid == prop
        for dcid in binding.value_dcids
    )


def _value_labels(values: Sequence[str], *, graph: EngineGraphClient) -> dict[str, str]:
    index = get_index()
    indexed = {
        dcid: row.short_name or row.label
        for dcid in values
        if (row := index.code_by_dcid(dcid)) is not None
    }
    unindexed = [dcid for dcid in values if dcid not in indexed]
    graph_labels = graph.node_labels_batch(unindexed) if unindexed else {}
    return {dcid: name for dcid in values if (name := indexed.get(dcid) or graph_labels.get(dcid))}
