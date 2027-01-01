"""`StatVar` entity roles from its `observationProperties` arc.

The graph owns the set of role names, which is open. An empty arc means `observationAbout`.
"""

from __future__ import annotations

from typing import Literal

from dfo_data_tools.platform.vocabulary.roles import GENERIC_ROLE_WORDING as _GENERIC_ROLE_WORDING
from dfo_data_tools.platform.vocabulary.roles import ROLE_AXES as _ROLE_AXES
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from dfo_data_tools.platform.vocabulary.roles import axis_for_role as axis_for_role

_OBSERVATION_ABOUT = "observationAbout"


def axis_noun(axis: RoleAxis | Literal["observationAbout"]) -> str:
    """Anything but `destination` reads as `origin`."""
    return _GENERIC_ROLE_WORDING.noun("destination" if axis == "destination" else "origin").singular


class DegenerateObservationProperties(Exception):
    """An explicit `observationAbout` could let two scope bindings address one observation slot."""

    def __init__(self, *, observation_properties: tuple[str, ...]) -> None:
        self.observation_properties = observation_properties
        super().__init__(
            "observationProperties non-emptily declares observationAbout "
            f"(the default subject role belongs to an absent arc): "
            f"{observation_properties!r}"
        )


def declared_roles(observation_properties: tuple[str, ...]) -> tuple[str, ...]:
    """Raises `DegenerateObservationProperties`."""
    if not observation_properties:
        return (_OBSERVATION_ABOUT,)
    if _OBSERVATION_ABOUT in observation_properties:
        raise DegenerateObservationProperties(observation_properties=observation_properties)
    return tuple(observation_properties)


def roles_by_axis(roles: tuple[str, ...]) -> dict[RoleAxis, str]:
    """Raises `ValueError` when two roles map to one axis."""
    by_axis: dict[RoleAxis, str] = {}
    for role in roles:
        axis = axis_for_role(role)
        if axis is None:
            continue
        if axis in by_axis:
            raise ValueError(
                f"two declared roles name the {axis!r} axis: {by_axis[axis]!r} and {role!r}"
            )
        by_axis[axis] = role
    return by_axis


KNOWN_ROLE_NAMES: frozenset[str] = frozenset(_ROLE_AXES) | {_OBSERVATION_ABOUT}
"""Role names known without a graph read, to tell a role from a typo. A `StatVar` can declare a real
role outside this set.
"""
