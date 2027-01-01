"""Which readings are offered beside the elected one, P, and which answers when P has no data where
asked.

If P has no data, a twin or five-tuple equivalent with data answers, else a lone sibling differing
only on measurement qualifier; several are offered without P. Otherwise rivals are other readings
with data that the model nominated or that read P's measure and differ on an open axis. Twins and
equivalents never are, nor are readings differing only on closed axes (bar an unmatched stated
base). Scores never set status, a pinned part has no candidates, and unknown data counts as present.
The caller passes data and nominations in, so this module is pure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, is_un_shape, role_class
from dfo_apis.search.models.terms.vocab import CandidateBasis
from dfo_apis.search.reading.matches.quantity import denominator_meaning
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS

_DEFAULT_STAT_TYPE = "measuredValue"


@dataclass(frozen=True, slots=True)
class OpenAxes:
    """An axis is open when neither the frame names a value nor P is at its stated default."""

    stat_type: bool
    denominator: bool
    price_basis: bool


CLOSED_AXES = OpenAxes(stat_type=False, denominator=False, price_basis=False)


@dataclass(frozen=True, slots=True)
class MenuReading:
    index: int
    shape: ShapeDraft
    has_data: bool | None
    nominated: bool = False
    registry_twin: bool = False


@dataclass(frozen=True, slots=True)
class Alternative:
    """A reading the status rule offers beside P, by menu index, with why."""

    index: int
    basis: CandidateBasis


@dataclass(frozen=True, slots=True)
class StatusPlan:
    """What the rule makes of P's menu, before P's read settles whether P has data."""

    rivals: tuple[Alternative, ...] = ()
    twins: tuple[int, ...] = ()
    equivalents: tuple[int, ...] = ()
    stand_ins: tuple[int, ...] = ()
    # Nominated readings a refusal can carry as its alternate match.
    riders: tuple[int, ...] = ()
    # Every other admissible reading has a confirmed absence.
    sole: bool = False


def holds_default_price_basis(shape: ShapeDraft) -> bool:
    qualifier = shape.meas_qual_dcid
    if qualifier is None:
        return True
    index = get_measure_index()
    order = index.reading_order(PRICE_BASIS_AXIS)
    return bool(order) and qualifier in index.reading_set(order[0])


def open_axes(
    elected: ShapeDraft, *, stat_type_named: bool, form_named: bool, price_basis_named: bool
) -> OpenAxes:
    return OpenAxes(
        stat_type=not stat_type_named and elected.stat_type_dcid != _DEFAULT_STAT_TYPE,
        denominator=not form_named
        and (elected.meas_denom_dcid is not None or elected.meas_denom_unresolved),
        price_basis=not price_basis_named and not holds_default_price_basis(elected),
    )


def _differing_axes(elected: ShapeDraft, other: ShapeDraft) -> frozenset[str]:
    """Denominators differ when they mean another base, so `Count_Person` and `PerCapita` match."""
    differing = set()
    if elected.stat_type_dcid != other.stat_type_dcid:
        differing.add("stat_type")
    if elected.meas_qual_dcid != other.meas_qual_dcid:
        differing.add("price_basis")
    if denominator_meaning(elected) != denominator_meaning(other):
        differing.add("denominator")
    return frozenset(differing)


def _one_measure(elected: ShapeDraft, other: ShapeDraft) -> bool:
    return (
        elected.pop_type_dcid == other.pop_type_dcid
        and elected.meas_prop_dcid == other.meas_prop_dcid
        and is_un_shape(elected) == is_un_shape(other)
    )


def _one_family(elected: ShapeDraft, other: ShapeDraft) -> bool:
    return _one_measure(elected, other) and not _differing_axes(elected, other)


def shares_role_class(elected: ShapeDraft, other: ShapeDraft) -> bool:
    """Same declared roles in any arc order."""
    return role_class(elected) == role_class(other)


def _may_stand_in(elected: ShapeDraft, other: ShapeDraft) -> bool:
    """A role-bearing shape may stand in for a subject-only `elected`, since the role-class walk can
    replace it. The walked shape must then share the elected role class.
    """
    return (
        _one_measure(elected, other)
        and _differing_axes(elected, other) == {"price_basis"}
        and (
            shares_role_class(elected, other)
            or (is_role_bearing(other) and not is_role_bearing(elected))
        )
    )


def _rival_basis(
    elected: ShapeDraft,
    reading: MenuReading,
    *,
    axes: OpenAxes,
    base_unmatched: bool,
) -> CandidateBasis | None:
    other = reading.shape
    if reading.registry_twin or _one_family(elected, other):
        return None
    if _one_measure(elected, other):
        open_ = {
            axis
            for axis, is_open in (
                ("stat_type", axes.stat_type),
                ("price_basis", axes.price_basis),
                ("denominator", axes.denominator),
            )
            if is_open
        }
        differing = _differing_axes(elected, other)
        if differing & open_:
            return "structural"
        if reading.nominated and base_unmatched and "denominator" in differing:
            return "nominated"
        return None
    return "nominated" if reading.nominated else None


def plan_status(
    elected: ShapeDraft,
    menu: Sequence[MenuReading],
    *,
    axes: OpenAxes,
    base_unmatched: bool = False,
) -> StatusPlan:
    """The candidate budget is applied later, to what the part offers."""
    present = [reading for reading in menu if reading.has_data is not False]
    rivals: list[Alternative] = []
    for reading in present:
        basis = _rival_basis(elected, reading, axes=axes, base_unmatched=base_unmatched)
        if basis is not None:
            rivals.append(Alternative(index=reading.index, basis=basis))
    return StatusPlan(
        rivals=tuple(rivals),
        twins=tuple(reading.index for reading in present if reading.registry_twin),
        equivalents=tuple(
            reading.index
            for reading in present
            if not reading.registry_twin and _one_family(elected, reading.shape)
        ),
        stand_ins=tuple(
            reading.index for reading in present if _may_stand_in(elected, reading.shape)
        ),
        riders=tuple(reading.index for reading in present if reading.nominated),
        sole=not present,
    )
