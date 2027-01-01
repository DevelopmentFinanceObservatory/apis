"""What an answer assumed: each value it filled that its request did not ask for.

Read from a resolved Spec's records and the names the request's door corrected, with no graph or
model call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.search.models.parts.assumption import (
    MAX_ASSUMPTION_TEXT_CHARS,
    Assumption,
)
from dfo_apis.search.models.parts.departure import (
    UNIT_REF,
    WHERE_REF,
    role_ref,
)
from dfo_apis.search.models.request import (
    Operation,
    asked_open_axes,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedFilter,
)
from dfo_apis.search.models.terms.entity import (
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    SentenceToken,
)
from dfo_apis.search.models.terms.identity import IdentityFacetValueRequest
from dfo_apis.search.render.heading import Heading, heading_for
from dfo_apis.search.render.phrases.labels import humanize_ref, join_labels
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.labels import without_property_suffix
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
    role_wording,
)

CLAUSE_LEAD = "Assumed: "
CLAUSE_SEPARATOR = "; "
# The members of a place scope that reads the world as one total.
_WORLD = "Earth"
_COUNTRY_DCID = "country/"


@dataclass(frozen=True)
class NameCorrection:
    """An entity name the extraction wrote in place of the request's words for it, when those words
    list no name or alias of the entity. `asked` is the request's words, `ref` the entity's dcid.
    """

    asked: str
    ref: str


def assumptions_for(
    spec: Spec,
    *,
    corrections: Sequence[NameCorrection] = (),
    asked_axes: frozenset[RoleAxis] = frozenset(),
    operations: Sequence[Operation] = (),
    own_spec: Spec | None = None,
) -> list[Assumption]:
    """The values `spec` filled that its request did not ask for, in clause order.

    `own_spec` is the Spec the request resolved to before a same-shape merge, None when `spec` is
    the original. Declared defaults are read from it, since a merge can rank a slot one member left
    open as `text_recognized`. `asked_axes` and the axes `operations` run over count as asked, so
    they state no open role.
    """
    heading = heading_for(spec).heading
    slots = (own_spec or spec).resolved.trace.slot_filters
    fixed = {
        slot_filter.key.as_ref(): _defaulted_values(slot_filter)
        for slot_filter in slots
        if slot_filter.refs and slot_filter.provenance == "declared_default"
    }
    defaults = [
        _declared_default(slot_filter, refs=fixed[ref])
        for slot_filter in spec.resolved.trace.slot_filters
        if (ref := slot_filter.key.as_ref()) in fixed
        and fixed[ref] == _defaulted_values(slot_filter)
    ]
    return [
        *_name_corrections(spec, corrections),
        *defaults,
        *_base_year(spec),
        *_open_roles(spec, heading, asked_axes, operations),
        *_place_scope(spec),
    ]


def _name_corrections(spec: Spec, corrections: Sequence[NameCorrection]) -> list[Assumption]:
    asked = {correction.ref: correction.asked for correction in corrections}
    items: list[Assumption] = []
    for entity in spec.resolved.entities:
        words = asked.pop(entity.ref, None)
        if words is not None and (item := _name_corrected(entity, asked=words)) is not None:
            items.append(item)
    return items


def _name_corrected(entity: ResolvedEntity, *, asked: str) -> Assumption | None:
    """None when the words would exceed `Assumption.text`, since they are the request's."""
    text = f'"{asked}" read as {_entity_label(entity)}'
    if len(text) > MAX_ASSUMPTION_TEXT_CHARS:
        return None
    return Assumption(
        kind="name_corrected",
        binding_ref=role_ref(entity.role),
        text=text,
        refs=[entity.ref],
        asked=asked,
    )


def _entity_label(entity: ResolvedEntity) -> str:
    return humanize_ref(entity.ref, entity.label)


def _defaulted_values(slot_filter: ResolvedFilter) -> set[str]:
    """The values a declared default fixed: the code system's declared codes where the slot binds
    one, which excludes codes a measure basis reads beside them, else every bound value.
    """
    refs = {value.ref for value in slot_filter.refs}
    prop = slot_filter.key.property
    declaration = get_index().declarations.get(prop.ref) if prop is not None else None
    if declaration is None:
        return refs
    return refs & {default.code for default in declaration.defaults} or refs


def _declared_default(slot_filter: ResolvedFilter, *, refs: set[str]) -> Assumption:
    stated = slot_filter.model_copy(
        update={"refs": [value for value in slot_filter.refs if value.ref in refs]}
    )
    return Assumption(
        kind="declared_default",
        binding_ref=stated.key.as_ref(),
        text=declared_default_text(stated),
        refs=[value.ref for value in stated.refs],
    )


_LACKS = {"exchange_rates": "no exchange rate", "deflators": "no deflator"}


def _base_year(spec: Spec) -> list[Assumption]:
    """The base year taken where the request named none and the declared one does not convert. At
    the declared year the unit already names it.
    """
    unit = (spec.definition.identity.facets or {}).get("unit")
    resolved, conversion = spec.resolved.facets.get("unit"), spec.resolved.unit_conversion
    if (
        not isinstance(unit, IdentityFacetValueRequest)
        or unit.request.base_year is None
        or resolved is None
        or (resolved.request_basis or {}).get("base_year") != "declared_default"
        or conversion is None
        or conversion.default_base_year == unit.request.base_year
    ):
        return []
    year, default = unit.request.base_year, conversion.default_base_year
    return [
        Assumption(
            kind="declared_default",
            binding_ref=UNIT_REF,
            text=f"constant {year} prices, since {default} has {_LACKS[conversion.default_year_lacks]}",
            refs=[str(year)],
        )
    ]


def common_assumptions(lists: Sequence[Sequence[Assumption]]) -> list[Assumption]:
    """The items every list has, compared whole, in the first one's order."""
    if not lists:
        return []
    first, *rest = lists
    return [item for item in first if all(item in others for others in rest)]


def declared_default_text(slot_filter: ResolvedFilter) -> str:
    """The words for a declared default: each bound value's full code-index label, else its graph
    label without the property suffix.
    """
    index = get_index()
    prop = slot_filter.key.property
    property_label = prop.label if prop is not None else None
    labels: list[str] = []
    for value in slot_filter.refs:
        row = index.code_by_dcid(value.ref)
        labels.append(
            row.label
            if row is not None
            else without_property_suffix(humanize_ref(value.ref, value.label), property_label)
        )
    return join_labels(labels)


def _open_roles(
    spec: Spec,
    heading: Heading,
    asked_axes: frozenset[RoleAxis],
    operations: Sequence[Operation],
) -> list[Assumption]:
    """An `open_role` assumption for each stated flow role no request word asked for.

    The destination shares the where slot, so beside a place scope it states no open role.
    """
    identity = spec.definition.identity
    asked = {role_key_axis(key) for key in identity.entities} | asked_open_axes(
        {*(identity.open_roles or ()), *asked_axes}, operations
    )
    scope = spec.resolved.scope
    scoped = role_key_axis(scope.axis) if scope is not None else None
    place_scoped = scope is not None and scope.axis == "observationAbout"
    wording = role_wording(heading.family)
    return [
        Assumption(
            kind="open_role",
            binding_ref=role_ref(phrase.axis),
            text=f"every {wording.noun(phrase.axis).singular}",
        )
        for phrase in heading.roles
        if phrase.axis is not None
        and (not phrase.entity_dcids or phrase.axis == scoped)
        and phrase.axis not in asked
        and not (place_scoped and phrase.axis == "destination")
    ]


def _place_scope(spec: Spec) -> list[Assumption]:
    scope = spec.resolved.scope
    if scope is None or scope.axis != "observationAbout":
        return []
    return [Assumption(kind="place_scope", binding_ref=WHERE_REF, text=_place_scope_text(spec))]


def _place_scope_text(spec: Spec) -> str:
    """The place scope's words from its members. A `country/` dcid counts as a country whatever its
    type, since the graph types some (Hong Kong, Cayman Islands) as administrative areas.
    """
    scope = spec.resolved.scope
    members = scope.members if scope is not None else []
    if [member.ref for member in members] == [_WORLD]:
        return "the world as a whole"
    if members and all(
        member.entity_type == "Country" or member.ref.startswith(_COUNTRY_DCID)
        for member in members
    ):
        return "every country with data"
    if scope is not None and scope.unsettled:
        return "every place that could be checked"
    return "every place"


def clause_tokens(texts: Sequence[str], *, after_text: bool) -> list[SentenceToken]:
    """The assumptions clause naming `texts`, [] when empty. `after_text` adds the leading space."""
    if not texts:
        return []
    words: list[str] = [" "] if after_text else []
    words.append(CLAUSE_LEAD)
    for position, text in enumerate(texts):
        if position:
            words.append(CLAUSE_SEPARATOR)
        words.append(text)
    words.append(".")
    return [SentenceToken(kind="text", text=word, segment="assumption") for word in words]
