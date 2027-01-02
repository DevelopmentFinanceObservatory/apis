"""Shape classification and `ShapeDraft` construction. Pure: no I/O, no LLM, no graph calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from dfo_apis.search.families.axis import classify_axis
from dfo_apis.search.families.count_units import is_count_unit, is_person_count_unit
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.series.reading_coverage import ReadingCoverage

# This `Axis` is the binder's slot axis, unrelated to `RoleAxis`.
from dfo_apis.search.models.terms.vocab import Axis
from dfo_apis.search.runtime.errors import RoleEntityUnplaced
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import SourceRef
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX, DataCommons
from dfo_data_tools.platform.vocabulary.declared_roles import roles_by_axis
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

STANDARD_SHAPE_LABEL = "standard Data Commons"

type Pool = Literal["ours", "un_system"]
"""Whose recall reached a shape. The two pools score on different scales, so each has a separate
floor.
"""


@dataclass(frozen=True)
class SlotKeyDraft:
    """`property_dcid` is `None` for the when and source slots."""

    axis: Axis
    property_dcid: str | None  # None for when/source
    label: str


@dataclass(frozen=True, slots=True)
class UpstreamSource:
    source: SourceRef
    data_commons: DataCommons


@dataclass(frozen=True)
class ShapeDraft:
    """A shape before grounding: five-tuple dcids and ordered slot keys."""

    shape_id: str
    label: str

    # `""` marks an absent arc.
    pop_type_dcid: str
    meas_prop_dcid: str
    stat_type_dcid: str
    meas_qual_dcid: str | None
    meas_denom_dcid: str | None

    slot_keys: tuple[SlotKeyDraft, ...]

    # `None` on a shape derive did not build.
    pop_type_name: str | None = field(default=None, compare=False)
    # True for a ProvisionalNode denominator, even with a dcid. It takes precedence over
    # `meas_denom_dcid` in identity and shape ids.
    meas_denom_unresolved: bool = False
    sv_arc_facts: dict[str, dict] | None = field(default=None, compare=False)
    # False when `sv_arc_facts` is a recall sample. Directly built drafts default to complete, so
    # readers do not widen facts of unknown completeness.
    sv_arc_facts_complete: bool = field(default=True, compare=False)
    # The catalogue family the shape stands for beside `sv_arc_facts`. `None` once narrowed.
    held_family: FamilyKey | None = field(default=None, compare=False)
    # Role classes of a ratio family other than its base, so a ratio and its by-creditor twin are
    # one shape.
    twin_families: tuple[FamilyKey, ...] = field(default=(), compare=False)
    # The `shape_id` of the menu shape spanning ratio twins that this one was resolved from.
    menu_shape_id: str | None = field(default=None, compare=False)
    # The role set an election narrowed the shape to.
    held_roles: frozenset[str] | None = field(default=None, compare=False)
    # Members the mint's walk is seeded with, so a narrowed shape seeds from recalled members, never
    # a whole family. `None` seeds all.
    walk_seeds: frozenset[str] | None = field(default=None, compare=False)
    # Slots a breakdown decision left out. A member asserting one is not in the identity, so
    # admission drops it.
    omitted_slots: frozenset[str] = field(default=frozenset(), compare=False)
    # "axis:property_dcid" to the values members assert.
    slot_taxonomy: dict[str, list[str]] | None = field(default=None, compare=False)
    # False when the taxonomy comes from a recall sample, which bind display and truncation depend
    # on.
    slot_taxonomy_index_sourced: bool = field(default=False, compare=False)
    # Taxonomy keys that cover the whole family, so their menus are not truncated.
    whole_taxonomy_keys: frozenset[str] = field(default=frozenset(), compare=False)
    # Members per bound property and option value, `None` where undecided. Set only on resubmits
    # that count options.
    bound_option_members: Mapping[str, Mapping[str, Mapping[str, MemberFacts] | None]] | None = (
        field(default=None, compare=False)
    )
    # Best cosine score of recalled members, `None` for topic expansion only. It may not be the
    # label's member.
    representative_score: float | None = field(default=None, compare=False)
    # Sorting only, for expansion-only groups. Floors use `measured_score`, confidence
    # `representative_score`.
    expansion_rank_score: float | None = field(default=None, compare=False)
    # Uncapped topic-root score of an expansion-only group.
    expansion_root_score: float | None = field(default=None, compare=False)
    # The bind menu seats a topic root with every leaf or none.
    expansion_root: str | None = field(default=None, compare=False)
    # `None` is an unrun or failed probe, `False` means it ran and found nothing.
    place_available: bool | None = field(default=None, compare=False)
    # Set only when the part names a place other than a country. An empty mapping means no data
    # there, `None` means unread.
    named_place_coverage: Mapping[str, ReadingCoverage] | None = field(default=None, compare=False)
    # A read that found no data shows absence at these places only.
    availability_places: frozenset[str] = field(default=frozenset(), compare=False)
    # `None` in the set is a facet with no unit. The field is `None` without a probe or data.
    place_units: frozenset[str | None] | None = field(default=None, compare=False)
    # `None` for role-bearing shapes, whose observations the subject-facet probe cannot see.
    member_coverage: Mapping[str, ReadingCoverage] | None = field(default=None, compare=False)
    value_labels: dict[str, str] | None = field(default=None, compare=False)
    # In first-seen arc order. `None` unless derive or promote built the draft.
    declared_roles: tuple[str, ...] | None = field(default=None, compare=False)
    # Declared roles some member lacks. A query may fill them.
    optional_roles: frozenset[str] = field(default=frozenset(), compare=False)
    recalled: bool = field(default=False, compare=False)
    # Members retrieval scored, which may not sort first in `sv_arc_facts`.
    scored_members: frozenset[str] = field(default=frozenset(), compare=False)
    # Every member was added by recall past the cut. It displaces only shapes of its five-tuple.
    rival: bool = field(default=False, compare=False)
    # Every member is a rival row recall added for an unread query phrase.
    closure: bool = field(default=False, compare=False)
    # Families this shape is another convention basis of. The binder skips it while one of them is
    # on the menu.
    basis_of: frozenset[str] = field(default=frozenset(), compare=False)
    # A superseded dcid deriving as its UN successor stays in our pool.
    pool: Pool = field(default="ours", compare=False)
    # Datasets the part may answer from, in serving order, `None` before candidacy. Part of equality
    # and hash, since a named and unnamed part read different rows.
    datasets: tuple[str, ...] | None = None
    # Only an identity naming a dataset implies its invariants.
    named_dataset: str | None = None
    # False for shapes rebuilt from a posted identity. Expansion-only shapes count as retrieved, so
    # a missing score caps confidence.
    retrieved: bool = field(default=True, compare=False)

    @property
    def rank_score(self) -> float | None:
        return (
            self.representative_score
            if self.representative_score is not None
            else self.expansion_rank_score
        )

    @property
    def measured_score(self) -> float | None:
        """The score the floor and weak-match band read."""
        return (
            self.representative_score
            if self.representative_score is not None
            else self.expansion_root_score
        )


_WHEN_SLOT = SlotKeyDraft(axis="when", property_dcid=None, label="time window")
_SOURCE_SLOT = SlotKeyDraft(axis="source", property_dcid=None, label="data source")

# In resolved slots, but not in the bind prompt or identity hash.
_WHERE_SLOT = SlotKeyDraft(axis="where", property_dcid=None, label="place")


def is_ratio_backed_sv(sv_dcid: str) -> bool:
    """The `_AsAFractionOf_` suffix falls outside sibling construction's grammar, so refinement is
    off.
    """
    return "_AsAFractionOf_" in sv_dcid


def identity_shape_for(
    *,
    pop_type_dcid: str | None,
    meas_prop_dcid: str | None,
    stat_type_dcid: str | None,
    meas_qual_dcid: str | None,
    meas_denom_dcid: str | None,
    meas_denom_unresolved: bool = False,
) -> dict:
    """Empty dcids are left out. An unresolved denominator wins over its dcid, which may dangle."""
    shape: dict[str, object] = {"kind": "statvar_schema"}
    if pop_type_dcid:
        shape["population_type"] = pop_type_dcid
    if meas_prop_dcid:
        shape["measured_property"] = meas_prop_dcid
    if stat_type_dcid:
        shape["stat_type"] = stat_type_dcid
    if meas_qual_dcid:
        shape["measurement_qualifier"] = meas_qual_dcid
    if meas_denom_unresolved:
        shape["measurement_denominator"] = {"unresolved": True}
    elif meas_denom_dcid:
        shape["measurement_denominator"] = {"ref": meas_denom_dcid}
    return shape


def declared_role_names(shape: ShapeDraft) -> tuple[str, ...]:
    if shape.declared_roles in (None, ("observationAbout",)):
        return ()
    return shape.declared_roles or ()


def required_role_names(shape: ShapeDraft) -> tuple[str, ...]:
    return tuple(role for role in declared_role_names(shape) if role not in shape.optional_roles)


def declares_shape_roles(shape: ShapeDraft, roles: Sequence[str]) -> bool:
    """A draft without declared roles accepts any set."""
    if shape.declared_roles is None:
        return True
    declared = frozenset(roles)
    union = frozenset(shape.declared_roles)
    return union - shape.optional_roles <= declared <= union


def is_role_bearing(shape: ShapeDraft) -> bool:
    return bool(declared_role_names(shape))


def role_class(shape: ShapeDraft) -> frozenset[str]:
    """A set, since `declared_roles` keeps arc order."""
    return frozenset(declared_role_names(shape))


def measures_count(shape: ShapeDraft) -> bool:
    """A UN or SDG variable measures `value` and says it counts only through its unit."""
    if shape.meas_prop_dcid == "count":
        return True
    units = shape.place_units
    return bool(units) and all(is_count_unit(unit) for unit in units)


def counts_persons(shape: ShapeDraft) -> bool:
    if shape.pop_type_dcid == "Person" and measures_count(shape):
        return True
    units = shape.place_units
    return bool(units) and all(is_person_count_unit(unit) for unit in units)


def is_un_shape(shape: ShapeDraft) -> bool:
    members = shape.sv_arc_facts
    return bool(members) and all(dcid.startswith(UN_ID_PREFIX) for dcid in members)


def role_names_by_axis(shape: ShapeDraft) -> dict[RoleAxis, str]:
    """Raises `ValueError` when two roles name one axis."""
    return roles_by_axis(declared_role_names(shape))


def entities_by_role(
    *,
    shape: ShapeDraft,
    by_axis: Mapping[RoleAxis, Sequence[str]] | None = None,
    subject: Sequence[str] = (),
    role_names: Mapping[RoleAxis, str] | None = None,
) -> dict[str, list[str]]:
    """Flow-axis entities by wire role name.

    Raises `RoleEntityUnplaced` for an unassignable entity and `ValueError` when declared roles
    share an axis.
    """
    declared = declared_role_names(shape)
    if not declared:
        return {"observationAbout": list(subject)} if subject else {}
    if subject:
        raise RoleEntityUnplaced(
            f"shape {shape.shape_id!r} declares {declared!r} and no subject role; "
            f"{list(subject)!r} has no role to bind under"
        )
    names = dict(role_names) if role_names is not None else roles_by_axis(declared)
    bound: dict[str, list[str]] = {}
    for axis, dcids in (by_axis or {}).items():
        if not dcids:
            continue
        name = names.get(axis)
        if name is None:
            raise RoleEntityUnplaced(
                f"shape {shape.shape_id!r} declares {declared!r}, which names no "
                f"role on the {axis!r} flow axis; {list(dcids)!r} has no role to bind under"
            )
        bound[name] = list(dcids)
    return bound


def family_label(
    *,
    population_type_label: str,
    member_constraints: Sequence[Mapping[str, str]],
    prop_labels: Mapping[str, str],
    value_labels: Mapping[str, str],
) -> str:
    """Label a family by population type and the values every member shares."""
    first, *rest = member_constraints
    shared = [
        f"{prop_labels.get(prop, prop)}={value_labels.get(value, value)}"
        for prop, value in first.items()
        if all(member.get(prop) == value for member in rest)
    ]
    if not shared:
        return population_type_label
    return f"{population_type_label} [{', '.join(shared)}]"


def shape_draft_from(
    *,
    shape_id: str,
    label: str,
    pop_type_dcid: str,
    meas_prop_dcid: str,
    stat_type_dcid: str,
    meas_qual_dcid: str | None,
    meas_denom_dcid: str | None,
    constraint_props: list[str],
    pop_type_name: str | None = None,
    prop_labels: dict[str, str],
    prop_observed_values: dict[str, list[str]],
    meas_denom_unresolved: bool = False,
    sv_arc_facts: dict[str, dict] | None = None,
    sv_arc_facts_complete: bool = True,
    slot_taxonomy: dict[str, list[str]] | None = None,
    representative_score: float | None = None,
    expansion_rank_score: float | None = None,
    expansion_root_score: float | None = None,
    expansion_root: str | None = None,
    place_available: bool | None = None,
    place_units: frozenset[str | None] | None = None,
    value_labels: dict[str, str] | None = None,
    declared_roles: tuple[str, ...] | None = None,
    optional_roles: frozenset[str] = frozenset(),
    recalled: bool,
    retrieved: bool = True,
) -> ShapeDraft:
    """`""` marks an absent five-tuple arc."""
    constraint_slot_keys: list[SlotKeyDraft] = []
    for prop_dcid in constraint_props:
        observed = prop_observed_values.get(prop_dcid, [])
        axis = classify_axis(prop_dcid, observed)
        # The draft keeps the graph's label, which the binder reads. Humanising happens on the wire.
        label_text = prop_labels.get(prop_dcid, prop_dcid)
        constraint_slot_keys.append(
            SlotKeyDraft(axis=axis, property_dcid=prop_dcid, label=label_text)
        )

    all_slots = (*tuple(constraint_slot_keys), _WHERE_SLOT, _WHEN_SLOT, _SOURCE_SLOT)

    return ShapeDraft(
        shape_id=shape_id,
        label=label,
        pop_type_dcid=pop_type_dcid,
        meas_prop_dcid=meas_prop_dcid,
        stat_type_dcid=stat_type_dcid,
        meas_qual_dcid=meas_qual_dcid,
        meas_denom_dcid=meas_denom_dcid,
        slot_keys=all_slots,
        meas_denom_unresolved=meas_denom_unresolved,
        pop_type_name=pop_type_name,
        sv_arc_facts=sv_arc_facts,
        sv_arc_facts_complete=sv_arc_facts_complete,
        slot_taxonomy=slot_taxonomy,
        representative_score=representative_score,
        expansion_rank_score=expansion_rank_score,
        expansion_root_score=expansion_root_score,
        expansion_root=expansion_root,
        place_available=place_available,
        place_units=place_units,
        value_labels=value_labels,
        declared_roles=declared_roles,
        optional_roles=optional_roles,
        recalled=recalled,
        retrieved=retrieved,
    )
