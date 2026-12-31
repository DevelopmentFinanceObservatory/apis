"""What a run answers with where `/api` and `/v2` differ, as one `AnswerProfile`.

`/api` sets nothing and answers with the defaults. `/v2`'s routes state a profile around
their engine run (`answering`), and the threads and tasks that copy the run's context read
it (`current`). Both response caches key every field that is not its default, with the
identity version issued (`key_members`), so an answer under one never serves another.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields

from dfo_apis.stores.specs.issued import IdentityVersion


@dataclass(frozen=True, kw_only=True)
class AnswerProfile:
    """How one run's answers differ from `/api`'s. Every default is `/api`'s."""

    party_totals_left_out: bool = False
    """Fresh answers are read without party totals, as `/v2` mints every definition with an
    open party role (`stores.specs.v2.PARTY_TOTALS_DEFAULT`)."""
    unshown_left_out: bool = False
    """Answers leave out the previews and menus a `/v2` answer part does not show
    (`search.engine.region.unshown_reads`)."""
    slot_menus_left_out: bool = False
    """Answers list no slot menu and read no family for one, while they build every facet
    menu. `unshown_left_out` covers it (`lists_no_slot_menu`)."""
    counts_bound_options: bool = False
    """Answers list and count the other values of a bound slot of a graph-walked family: a
    resubmit reads them (`bound_options.read_bound_options`) and a first answer counts those
    the code index lists. Otherwise such a slot lists its bound value alone, uncounted."""
    base_years_settled: bool = False
    """A constant-price question that names no base year takes the nearest one its currency
    has a rate for (`conversion.settled_base_year`) and states it as an assumption, where
    the conversion tables' declared year can lack a rate and refuse `rate_coverage_gap`. A
    base year the question names is kept. A series declared in the unit asked for answers as it
    is (`phase_shared.asks_for_declared_unit`), and one whose figures the unit would only rename
    answers without it or refuses (`phase_shared.renamed_by_unit`)."""
    unread_base_warned: bool = False
    """A posted `quantity.base` the part's words do not ground, so that no base is read from
    it (`phase_rank_bind._names_base`), carries a `query_qualifier_dropped` warning."""
    by_year_ends_window: bool = False
    """A question's "by 2015" asks for the years to 2015 (`corrections._years_to_a_bound`),
    where a reader gives the one year."""
    describes: bool = False
    """The run describes a stored dataset, so its departures say of nothing that it was asked
    for (`departures.without_request_words`)."""
    counts_recent_parties: bool = False
    """The headline counts the members with data in the years beside its own
    (`Headline.recent_parties`), which only `/v2` states."""

    @property
    def lists_no_slot_menu(self) -> bool:
        return self.slot_menus_left_out or self.unshown_left_out


API = AnswerProfile()
"""`/api`'s profile."""
V2 = AnswerProfile(
    party_totals_left_out=True,
    unshown_left_out=True,
    base_years_settled=True,
    by_year_ends_window=True,
    counts_recent_parties=True,
)
"""The profile `/v2` resolves a question or parts under."""

_PROFILE: ContextVar[AnswerProfile] = ContextVar("answer_profile", default=API)


@contextmanager
def answering(profile: AnswerProfile) -> Generator[None]:
    """Answer the block's runs under `profile`."""
    token = _PROFILE.set(profile)
    try:
        yield
    finally:
        _PROFILE.reset(token)


def current() -> AnswerProfile:
    """The running block's profile (`answering`)."""
    return _PROFILE.get()


def key_members(profile: AnswerProfile, identity_version: IdentityVersion) -> dict[str, object]:
    """What a cache key states of the answers under `profile` issued at `identity_version`: each field that is not its default, under its
    name, and the version where it is 2. A `/api` run adds none."""
    members: dict[str, object] = {
        field.name: value
        for field in fields(profile)
        if (value := getattr(profile, field.name)) != field.default
    }
    if identity_version == 2:
        members["identity_version"] = 2
    return members


def description(*, option_coverage: bool, answer: bool) -> AnswerProfile:
    """The profile a stored dataset is described under. It counts the other values of a bound
    slot. Without `option_coverage` it lists no slot menu, and an `answer` without it leaves
    out what a `/v2` answer part does not show."""
    return AnswerProfile(
        describes=True,
        counts_bound_options=True,
        unshown_left_out=answer and not option_coverage,
        slot_menus_left_out=not option_coverage,
        counts_recent_parties=answer,
    )
