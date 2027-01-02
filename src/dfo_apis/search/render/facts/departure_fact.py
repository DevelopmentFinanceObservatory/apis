"""The engine's record of one way a part's answer differs from its request, without text."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.terms.vocab import (
    DEPARTURE_ORDER,
    DepartureCode,
    OperationVerb,
    PartyClass,
    UndirectedRule,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

PartyReason = Literal["named_as_party", "named_source", "source_unresolved", "no_own_data"]
"""Why an organisation the query names is read as a party and not as the source."""

type ContributionRecipient = Literal["party", "total", "residual"]

Unconfirmed = Literal["measure", "place", "year", "condition", "part"]


@dataclass(frozen=True, slots=True)
class UndirectedReading:
    """`listed_by` is set only where `rule` is `declaration`."""

    axis: RoleAxis
    rule: UndirectedRule
    listed_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class UnservedMembers:
    """Members without values of a set bound beside other places. `noun` names one member of a party
    read through its agencies, None for places.
    """

    label: str
    dcid: str | None
    size: int
    asked: str
    entities: tuple[str, ...]
    noun: str | None = None


@dataclass(frozen=True, slots=True)
class SummedCode:
    name: str
    code: str | None


@dataclass(frozen=True)
class DepartureFact:
    """One way a part's answer differs from its request, for code.

    `asked` is the request's wording and `shown` what the answer shows instead; either may be None.
    Every other field is set only by the codes whose text reads it, and is empty otherwise. Some
    change meaning with their companions:
    - `data_years`: the years before conversion beside `converted_years`, and the years the total
      covers under `limited_by` `whole_total`.
    - `entities` names only the places named one by one where `sets` names the set members.
    """

    code: DepartureCode
    binding_ref: str | None
    asked: str | None = None
    shown: str | None = None
    verb: OperationVerb | None = None
    party_reason: PartyReason | None = None
    over: RoleAxis | None = None
    places: Literal["none", "one", "many"] | None = None
    entities: tuple[str, ...] = ()
    sets: tuple[UnservedMembers, ...] = ()
    members: tuple[str, ...] = ()
    unit: str | None = None
    group: str | None = None
    group_size: int | None = None
    group_dcid: str | None = None
    excluded: tuple[str, ...] = ()
    included: tuple[str, ...] = ()
    sum_differs: bool = False
    parties: tuple[str, ...] = ()
    party_noun: str | None = None
    whole_of: tuple[PartyClass, ...] = ()
    total: tuple[str, ...] = ()
    side_classes: tuple[PartyClass, ...] = ()
    inferred: bool = False
    members_in_words: bool = False
    sources: tuple[str, ...] = ()
    latest_years: tuple[int, int] | None = None
    readings: bool = False
    requested_years: tuple[int | None, int | None] | None = None
    data_years: tuple[int, int] | None = None
    converted_years: tuple[int, int] | None = None
    limited_by: (
        Literal[
            "exchange_rates",
            "deflators",
            "imputed_multilateral",
            "published_total",
            "whole_total",
            "passed_over",
        ]
        | None
    ) = None
    covered_years: tuple[tuple[int, int], ...] = ()
    omitted_years: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = ()
    omitted_unnamed: int = 0
    omission_undecided: bool = False
    some_series: bool = False
    projected_years: tuple[int, int] | None = None
    limits: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    unasked: bool = False
    left_out: bool = False
    counted: bool = False
    summed: tuple[SummedCode, ...] = ()
    code_noun: str | None = None
    absent: SummedCode | None = None
    read_by: UndirectedRule | None = None
    listed_by: str | None = None
    recipient: ContributionRecipient | None = None
    defaulted_from: tuple[str, ...] = ()
    last_year: int | None = None
    totalled: bool = False
    named: bool = False
    unconfirmed: Unconfirmed | None = None


def ordered_facts(facts: Iterable[DepartureFact]) -> tuple[DepartureFact, ...]:
    """Without repeats, in `DEPARTURE_ORDER`. An `official_donors_read` quoting the request replaces
    its side's unquoted one.
    """
    distinct = dict.fromkeys(facts)
    asked = {
        fact.binding_ref
        for fact in distinct
        if fact.code == "official_donors_read" and fact.asked is not None
    }
    kept = [
        fact
        for fact in distinct
        if not (
            fact.code == "official_donors_read" and fact.asked is None and fact.binding_ref in asked
        )
    ]
    return tuple(sorted(kept, key=lambda fact: DEPARTURE_ORDER.index(fact.code)))
