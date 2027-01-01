"""Where runs answer differently, as one `AnswerProfile`.

Both response caches key every non-default field, so an answer under one profile never serves
another.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields

from dfo_apis.stores.specs.issued import IdentityVersion


@dataclass(frozen=True, kw_only=True)
class AnswerProfile:
    party_totals_left_out: bool = False
    """Fresh answers are read without party totals, as `/v2` mints every definition with an open
    party role.
    """
    unshown_left_out: bool = False
    """Answers leave out the previews and menus a `/v2` answer part does not show."""
    slot_menus_left_out: bool = False
    """No slot menu is listed and no family read for one, while facet menus are still built."""
    counts_bound_options: bool = False
    """Whether to list and count the other values of a bound slot of a graph-walked family."""
    base_years_settled: bool = False
    """A constant-price question naming no base year takes the nearest one with a rate and states it
    as an assumption, since the tables' declared year can lack a rate and refuse.
    """
    unread_base_warned: bool = False
    """Warn when a posted `quantity.base` is not grounded in the part's words, so no base is read
    from it.
    """
    describes: bool = False
    """The run describes a stored dataset, so nothing in its departures was asked for."""
    counts_recent_parties: bool = False
    """The headline counts members with data in neighbouring years, which only `/v2` states."""
    checks_answer: bool = False

    @property
    def lists_no_slot_menu(self) -> bool:
        return self.slot_menus_left_out or self.unshown_left_out


API = AnswerProfile()
V2 = AnswerProfile(
    party_totals_left_out=True,
    unshown_left_out=True,
    base_years_settled=True,
    counts_recent_parties=True,
    checks_answer=True,
)
_PROFILE: ContextVar[AnswerProfile] = ContextVar("answer_profile", default=API)


@contextmanager
def answering(profile: AnswerProfile) -> Generator[None]:
    token = _PROFILE.set(profile)
    try:
        yield
    finally:
        _PROFILE.reset(token)


def current() -> AnswerProfile:
    return _PROFILE.get()


def key_members(profile: AnswerProfile, identity_version: IdentityVersion) -> dict[str, object]:
    """What a cache key states about `profile`. A default profile at version 1 adds nothing."""
    members: dict[str, object] = {
        field.name: value
        for field in fields(profile)
        if (value := getattr(profile, field.name)) != field.default
    }
    if identity_version == 2:
        members["identity_version"] = 2
    return members


def description(*, option_coverage: bool, answer: bool) -> AnswerProfile:
    """The profile a stored dataset is described under."""
    return AnswerProfile(
        describes=True,
        counts_bound_options=True,
        unshown_left_out=answer and not option_coverage,
        slot_menus_left_out=not option_coverage,
        counts_recent_parties=answer,
    )
