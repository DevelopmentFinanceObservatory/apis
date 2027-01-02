"""One shape's place context: how it binds places, where it is probed and read, and its place
warnings.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.shape import (
    ShapeDraft,
    entities_by_role,
    is_role_bearing,
    role_names_by_axis,
)
from dfo_apis.search.families.values.bound_values import shape_member_facts
from dfo_apis.search.families.values.measure_election import shape_query
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import DIRECTION_DISCARDED, PLACE_SCOPE_DEFAULTED
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.standard import FacetBatch
from dfo_apis.search.retrieval.units.departures import WarningKey, direction_discarded, warning_key
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import DefaultScopeIndexSourcedError
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from search.engine.region.convertibility import survivor_declared_roles
from search.engine.region.decisions import place_scope_defaulted_warning
from search.engine.region.place_roles import (
    PlaceAssignment,
    PlaceLists,
    PlaceRoles,
    place_order,
    settle_place_sets,
    settled_roles,
    undecided_sets,
    where_binding,
)
from search.engine.region.place_set import PlaceNode

if TYPE_CHECKING:
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex

# `"every_place"` and `"countries_fallback"` are the two default scopes.
PlaceMode = Literal["bound", "discovered", "every_place", "countries_fallback"]

PLACE_WARNING_CODES = frozenset({DIRECTION_DISCARDED, PLACE_SCOPE_DEFAULTED})


@dataclass(frozen=True)
class PlaceContext:
    roles: PlaceRoles
    # `None` probes the one bound place, or no place on a role-bearing shape with no destination.
    probe_dcids: tuple[str, ...] | None
    mode: PlaceMode
    scope_warning: Warning | None

    @property
    def where(self) -> SlotBindingDraft | None:
        return where_binding(self.roles.where_dcids)

    @property
    def probe_places(self) -> list[str] | None:
        return None if self.probe_dcids is None else list(self.probe_dcids)

    @property
    def default_scope(self) -> DefaultPlaceScope | None:
        if self.mode == "bound" or self.mode == "discovered":
            return None
        return DefaultPlaceScope(
            places=self.probe_dcids or (), every_place=self.mode == "every_place"
        )

    @property
    def warnings(self) -> tuple[Warning, ...]:
        directions = direction_discarded_warnings(self.roles)
        return directions if self.scope_warning is None else (*directions, self.scope_warning)

    @property
    def departure_facts(self) -> dict[WarningKey, DepartureFact]:
        """Departures for dropped directions the words stated. An inferred direction warns but
        writes no departure.
        """
        words = self.roles.direction_words
        return {
            warning_key(warning): direction_discarded(words.get(name, name), axis)
            for warning, (name, axis) in zip(
                direction_discarded_warnings(self.roles),
                self.roles.discarded_directions,
                strict=True,
            )
            if name not in self.roles.inferred_directions
        }

    def presence_for(self, presence: ConsultedPresence | None) -> ConsultedPresence | None:
        """The presence read on a default scope, else `None`. A default scope without one raises
        `AssertionError`.
        """
        if self.default_scope is None:
            return None
        if presence is None:
            raise AssertionError("a default-scoped place context needs its presence read")
        return presence

    def settled(self, mat: Materialised) -> PlaceContext:
        """The context the answer is read over: the open axes, discovered members or default scope
        `mat` settled on.
        """
        place = self
        if not self.roles.open_axes <= mat.open_axes:
            place = dataclasses.replace(
                self,
                roles=dataclasses.replace(
                    self.roles, open_axes=self.roles.open_axes & mat.open_axes
                ),
            )
        if mat.discovered_scope is not None:
            return dataclasses.replace(
                place, probe_dcids=tuple(mat.discovered_scope.member_dcids), mode="discovered"
            )
        if mat.default_scope is not None:
            return dataclasses.replace(
                place,
                probe_dcids=mat.default_scope.places,
                mode=_default_scope_mode(mat.default_scope),
                scope_warning=place_scope_defaulted_warning(mat.default_scope),
            )
        return place


def _default_scope_mode(scope: DefaultPlaceScope) -> PlaceMode:
    return "every_place" if scope.every_place else "countries_fallback"


def settled_shape(shape: ShapeDraft, mat: Materialised) -> ShapeDraft:
    """`shape` declaring the roles the elected members share.

    A role-bearing shape declares the union of its recalled members' roles, which can include an
    axis the elected members lack.
    """
    if not is_role_bearing(shape) or not mat.sv_dcids or mat.member_facts is None:
        return shape
    roles = survivor_declared_roles(mat)
    if roles == ("observationAbout",) or (
        frozenset(roles) == frozenset(shape.declared_roles or ()) and not shape.optional_roles
    ):
        return shape
    return dataclasses.replace(shape, declared_roles=roles, optional_roles=frozenset())


def settle_place(place: PlaceContext, mat: Materialised, warnings: list[Warning]) -> PlaceContext:
    settled = place.settled(mat)
    before, after = place.scope_warning, settled.scope_warning
    if before is not None and after is not None and before != after:
        warnings[:] = [after if w is before else w for w in warnings]
    return settled


def stamp_offered_place_warnings(
    warnings: list[Warning],
    offered: Iterable[tuple[str, PlaceContext]],
    *,
    departure_facts: dict[WarningKey, DepartureFact],
) -> None:
    """Append each offered spec's place warnings that the shape in play lacks, stamped with its
    `spec_id`.
    """
    in_play = {
        (w.code, w.message) for w in warnings if w.code in PLACE_WARNING_CODES and w.spec_id is None
    }
    for spec_id, place in offered:
        departure_facts.update(place.departure_facts)
        warnings.extend(
            w.model_copy(update={"spec_id": spec_id})
            for w in place.warnings
            if (w.code, w.message) not in in_play
        )


def install_place_warnings(
    warnings: list[Warning],
    place: PlaceContext,
    *,
    departure_facts: dict[WarningKey, DepartureFact],
) -> None:
    """Replace every place warning with `place`'s. A removed warning's departure fact stays but
    reaches no part.
    """
    warnings[:] = [w for w in warnings if w.code not in PLACE_WARNING_CODES]
    warnings.extend(place.warnings)
    departure_facts.update(place.departure_facts)


def empty_place_context() -> PlaceContext:
    return PlaceContext(
        roles=PlaceRoles(
            destination_dcids=[],
            origin_dcids=[],
            open_axes=frozenset(),
            resolved_entities={},
            roles=[],
            where_dcids=[],
            obs_destination_dcid=None,
        ),
        probe_dcids=None,
        mode="bound",
        scope_warning=None,
    )


def takes_default_scope(shape: ShapeDraft, roles: PlaceRoles | PlaceAssignment) -> bool:
    named = roles.where_dcids if isinstance(roles, PlaceRoles) else roles.sets
    return not named and not is_role_bearing(shape)


def direction_discarded_warnings(roles: PlaceRoles) -> tuple[Warning, ...]:
    words = roles.direction_words
    return tuple(
        Warning(
            code=DIRECTION_DISCARDED,
            severity="warn",
            message=(
                f"{words.get(name, name)} was named as the {axis_noun(axis)}; this shape "
                "reports the place as its own subject, so the direction was dropped."
            ),
        )
        for name, axis in roles.discarded_directions
    )


def cannot_take_default_scope(shape: ShapeDraft) -> bool:
    """Whether `shape` is subject-only with an index-sourced population.

    Its members are absent from `sv_arc_facts`, so a presence read would miss them. A catalogue
    family does take a default scope.
    """
    return not is_role_bearing(shape) and shape_member_facts(shape, shape_query(shape, (), ()))[1]


def default_scope_stat_vars(shapes: Iterable[ShapeDraft]) -> list[str]:
    """The statistical variables of the subject-only shapes, for a default-scope presence read.

    Raises `DefaultScopeIndexSourcedError` for a shape that cannot take one, so callers leave such
    alternates out.
    """
    stat_vars: dict[str, None] = {}
    for shape in shapes:
        if is_role_bearing(shape):
            continue
        if cannot_take_default_scope(shape):
            raise DefaultScopeIndexSourcedError(
                f"subject-only shape {shape.shape_id!r} is index-sourced; a default-scope "
                "presence read covers only its sv_arc_facts"
            )
        stat_vars.update(dict.fromkeys(shape.sv_arc_facts or {}))
    return list(stat_vars)


def place_context(
    shape: ShapeDraft,
    roles: PlaceRoles,
    *,
    stat_vars: Sequence[str],
    presence: ConsultedPresence | None,
) -> PlaceContext:
    """Build `shape`'s place context from its bound places.

    A default scope needs `presence` (else `AssertionError`). A role-bearing shape with no
    destination takes neither a place nor a default scope.
    """
    where = roles.where_dcids
    if takes_default_scope(shape, roles):
        if presence is None:
            raise AssertionError(
                f"shape {shape.shape_id!r} binds no place and no default-scope presence was read"
            )
        scope = presence.consulted_union(stat_vars)
        return PlaceContext(
            roles=roles,
            probe_dcids=scope.places,
            mode=_default_scope_mode(scope),
            scope_warning=place_scope_defaulted_warning(scope),
        )
    probe_dcids = None if len(where) <= 1 else tuple(where)
    return PlaceContext(roles=roles, probe_dcids=probe_dcids, mode="bound", scope_warning=None)


def subject_as_destination(shape: ShapeDraft, place: PlaceContext) -> PlaceContext:
    """`place` with each subject named as a destination, for a shape with no flow role.

    The identity then names the side its rows are read on.
    """
    subject = [dcid for dcid, role in place.roles.roles if role == "observationAbout"]
    if (
        not subject
        or "destination" not in role_names_by_axis(shape)
        or any(axis == "origin" for _name, axis in place.roles.discarded_directions)
    ):
        return place
    roles = dataclasses.replace(
        place.roles,
        destination_dcids=subject,
        resolved_entities=entities_by_role(shape=shape, by_axis={"destination": subject}),
        roles=[(dcid, "destination") for dcid in subject],
        named_alone=frozenset(("destination", dcid) for _key, dcid in place.roles.named_alone),
        discarded_directions=(),
        inferred_directions=frozenset(),
        direction_words={},
    )
    return dataclasses.replace(place, roles=roles)


@dataclass(frozen=True)
class UnsettledPlace:
    """One shape's places before its place sets settle."""

    shape: ShapeDraft
    assignment: PlaceAssignment
    index: CodeIndex
    admitted: frozenset[tuple[str, str]] = frozenset()
    stat_vars: tuple[str, ...] = ()
    presence: ConsultedPresence | None = None

    def _role_name(self, key: EntityRoleKey) -> str | None:
        if key == "observationAbout":
            return key
        return role_names_by_axis(self.shape).get(key)

    @property
    def admission_questions(self) -> set[tuple[str, str]]:
        return {
            (role, graph_type)
            for place_set in self.assignment.distinct_sets
            if place_set.members
            for graph_type in (
                *(() if place_set.node is None else place_set.node.graph_types),
                *(() if place_set.member_type is None else (place_set.member_type,)),
            )
            for key in self.assignment.roles_of(place_set)
            if (role := self._role_name(key)) is not None
        }

    def _admits(self, key: EntityRoleKey, graph_type: str) -> bool:
        return (self._role_name(key), graph_type) in self.admitted

    @property
    def decided(self) -> bool:
        return not undecided_sets(self.assignment, admits=self._admits, index=self.index)

    def context(self, places: PlaceLists) -> PlaceContext:
        return place_context(
            self.shape,
            settled_roles(self.shape, self.assignment, places),
            stat_vars=self.stat_vars,
            presence=self.presence,
        )

    def unread(self) -> PlaceContext:
        """The context before the read. Raises `PlaceSetTooLargeError` when already settled and over
        the Spec bound.
        """
        return self.context(
            settle_place_sets(
                self.assignment,
                admits=self._admits,
                index=self.index,
                has_data=lambda _places: False,
                bound=settings().max_child_places if self.decided else None,
            )
        )

    @property
    def read_places(self) -> tuple[str, ...]:
        """The node and members one facet read covers.

        Empty for a role-bearing shape, and over the Spec bound, so a node with no data refuses
        without reading the members.
        """
        if is_role_bearing(self.shape) or self.decided:
            return ()
        members = self.unread().roles.where_dcids
        if len(members) > settings().max_child_places:
            return ()
        nodes = [
            cast(PlaceNode, place_set.node).dcid
            for place_set in undecided_sets(self.assignment, admits=self._admits, index=self.index)
        ]
        return tuple(place_order([*nodes, *members]))

    def settle[T](
        self, read: Callable[[PlaceContext, FacetBatch | None], T]
    ) -> tuple[PlaceContext, T]:
        """Settle the sets and return the context with the Spec's read there.

        Every read shares one `FacetBatch`. Read errors propagate, and too many places raise
        `PlaceSetTooLargeError`.
        """
        read_places = self.read_places
        batch = FacetBatch(read_places) if read_places else None
        reads: dict[tuple[tuple[str, tuple[str, ...]], ...], tuple[PlaceContext, T]] = {}

        def read_at(places: PlaceLists) -> tuple[PlaceContext, T]:
            key = tuple(sorted(places.items()))
            if key not in reads:
                context = self.context(places)
                reads[key] = (context, read(context, batch))
            return reads[key]

        places = settle_place_sets(
            self.assignment,
            admits=self._admits,
            index=self.index,
            has_data=lambda places: holds_data(read_at(places)[1]),
            bound=settings().max_child_places,
        )
        return read_at(places)


def unread_context(place: PlaceContext | UnsettledPlace) -> PlaceContext:
    return place.unread() if isinstance(place, UnsettledPlace) else place


def holds_data(result: object) -> bool:
    return isinstance(result, Materialised) and result.has_data


def settle_sets[T](
    place: PlaceContext | UnsettledPlace, read: Callable[[PlaceContext, FacetBatch | None], T]
) -> tuple[PlaceContext, T]:
    if isinstance(place, UnsettledPlace):
        return place.settle(read)
    return place, read(place, None)


def with_where(bindings: Sequence[SlotBindingDraft], place: PlaceContext) -> list[SlotBindingDraft]:
    kept = [b for b in bindings if not (b.axis == "where" and b.property_dcid is None)]
    return kept if place.where is None else [*kept, place.where]
