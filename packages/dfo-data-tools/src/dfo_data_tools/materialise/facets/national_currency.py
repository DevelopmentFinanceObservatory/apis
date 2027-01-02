"""Each place's one national currency, read from the graph's `nationalCurrencyOf` arcs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal, Protocol

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.materialise.facets.candidates import (
    MemberProbe,
    NationalCurrency,
    PlaceAdmission,
    unit_currency_code,
)
from dfo_data_tools.materialise.facets.facets import (
    currency_native_matches,
    subject_probe,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    FacetBindingUnsupportedError,
    UpstreamResponseError,
)

_NATIONAL_CURRENCY_OF = "nationalCurrencyOf"
_CURRENCY_UNIT = "CurrencyUnit"
_MAX_CURRENCY_UNITS = 5000
"""A truncated read fails."""
_SUBJECT_ROLE = "observationAbout"

type GapReason = Literal[
    "no_national_currency", "several_national_currencies", "no_facet_in_national_currency"
]
_GAP_REASONS: tuple[GapReason, ...] = (
    "no_national_currency",
    "several_national_currencies",
    "no_facet_in_national_currency",
)


class NationalCurrencyReader(Protocol):
    """Satisfied by both the materialise graph reader and the Graph API's."""

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage: ...

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...


@dataclass(frozen=True)
class CoverageGap:
    role: str
    reason: GapReason
    entities: tuple[str, ...]

    def as_trace_entry(self) -> dict[str, object]:
        return {"role": self.role, "reason": self.reason, "entities": list(self.entities)}


def read_national_currency_codes(
    reader: NationalCurrencyReader, *, deadline: float | None
) -> dict[str, frozenset[str]]:
    """The ISO codes of the currencies naming each place; unnamed places are absent.

    Raises `UpstreamResponseError` when the unit listing is truncated.
    """
    page = reader.node_subjects(
        _CURRENCY_UNIT, property="typeOf", max_results=_MAX_CURRENCY_UNITS, deadline=deadline
    )
    if page.truncated:
        raise UpstreamResponseError(
            f"more than {_MAX_CURRENCY_UNITS} nodes name {_CURRENCY_UNIT!r} by typeOf"
        )
    units = page.dcids
    # `typeOf` stops a node coming back with no arcs, which the read would retry.
    arcs = reader.node_arcs_many(
        list(units), properties=(_NATIONAL_CURRENCY_OF, "typeOf"), deadline=deadline
    )
    named: dict[str, set[str]] = {}
    for unit in units:
        code = unit_currency_code(unit)
        if code is None:
            continue
        for place in (arcs.get(unit) or {}).get(_NATIONAL_CURRENCY_OF, ()):
            named.setdefault(place, set()).add(code)
    return {place: frozenset(codes) for place, codes in named.items()}


def read_national_currencies(
    reader: NationalCurrencyReader, *, deadline: float | None
) -> dict[str, str]:
    """A place two currencies name has none."""
    return {
        place: next(iter(codes))
        for place, codes in read_national_currency_codes(reader, deadline=deadline).items()
        if len(codes) == 1
    }


def narrow_to_national_currency(
    probe: MemberProbe,
    national_currency: NationalCurrency,
    *,
    reader: NationalCurrencyReader,
    deadline: float | None,
) -> tuple[MemberProbe, tuple[CoverageGap, ...]]:
    """`probe` narrowed to each place's facets in its national currency, with the places left with
    none.

    Raises `FacetBindingUnsupportedError`, before any read, for a role other than `observationAbout`
    or a role-bearing probe.
    """
    _require_subject_probe(probe, national_currency)
    if not probe.by_place:
        return probe, ()
    codes = read_national_currency_codes(reader, deadline=deadline)
    return narrow_to_currencies(probe, national_currency, codes=codes)


def _require_subject_probe(probe: MemberProbe, national_currency: NationalCurrency) -> None:
    if national_currency.role != _SUBJECT_ROLE or not isinstance(probe.admission, PlaceAdmission):
        raise FacetBindingUnsupportedError(
            "a national-currency unit binding serves a subject-only variable at its "
            f"{_SUBJECT_ROLE} places; this request binds role {national_currency.role!r} "
            "or a variable with other roles",
            facet_pointer="/facets/unit",
        )


def national_currency_facets(
    facets: Sequence[Facet], held: frozenset[str]
) -> tuple[list[Facet], GapReason | None]:
    """A mint and a Search read both select through here, so they choose the same facets."""
    if len(held) != 1:
        return [], "no_national_currency" if not held else "several_national_currencies"
    (code,) = held
    own = currency_native_matches(facets, "unit", code)
    return own, None if own else "no_facet_in_national_currency"


@dataclass(frozen=True)
class NationalCurrencyHold:
    """The filter key digests `codes` and `stat_vars`, so a memo keyed on it never serves a read
    made under another map, as after a conversion catalogue reload.
    """

    codes: Mapping[str, frozenset[str]] = field(compare=False)
    stat_vars: frozenset[str]

    @cached_property
    def key(self) -> str:
        listed = json.dumps(
            [
                sorted((place, sorted(held)) for place, held in self.codes.items()),
                sorted(self.stat_vars),
            ],
            separators=(",", ":"),
        )
        return f"national_currency:{hashlib.sha256(listed.encode()).hexdigest()[:16]}"

    def admit(self, stat_var: str, entity: str, facets: Sequence[Facet]) -> list[Facet]:
        own, _ = national_currency_facets(facets, self.codes.get(entity, frozenset()))
        return own


def narrow_to_currencies(
    probe: MemberProbe,
    national_currency: NationalCurrency,
    *,
    codes: Mapping[str, frozenset[str]],
) -> tuple[MemberProbe, tuple[CoverageGap, ...]]:
    """Keep only each place's national-currency facets, and rebuild candidates, admission and
    breadth.

    Raises `FacetBindingUnsupportedError` for a role other than `observationAbout` or a role-bearing
    probe.
    """
    _require_subject_probe(probe, national_currency)
    if not probe.by_place:
        return probe, ()
    narrowed: dict[str, list[Facet]] = {}
    left_out: dict[GapReason, list[str]] = {}
    for place, facets in probe.by_place.items():
        own, reason = national_currency_facets(facets, codes.get(place, frozenset()))
        if reason is not None:
            left_out.setdefault(reason, []).append(place)
        if reason in (None, "no_facet_in_national_currency"):
            narrowed[place] = own
    gaps = tuple(
        CoverageGap(role=_SUBJECT_ROLE, reason=reason, entities=tuple(sorted(left_out[reason])))
        for reason in _GAP_REASONS
        if reason in left_out
    )
    rebuilt = replace(
        subject_probe(narrowed, list(probe.by_place)),
        places=probe.places,
        every_place=probe.every_place,
        settled=probe.settled,
        variable_breadth=probe.variable_breadth,
    )
    return rebuilt, gaps
