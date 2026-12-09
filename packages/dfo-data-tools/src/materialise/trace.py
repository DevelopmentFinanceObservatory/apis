"""Defines the plain-data trace each materialisation returns in its manifest.

`ManifestTrace` extends `dfo_frame_grammar`'s `FrameTrace` and avoids imports
from `facets`, `window`, and `ceiling`. The pipeline converts richer values
through their `as_trace_entry()` methods.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import cast

from statvar_members import FiveTuple, MemberFamily

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolvedStatVar:
    """One `StatVar`'s ref, role keys, and surviving row count.

    `roles` is `request.declared_roles`. `observation_count` is per member,
    after filtering and duplicate-facet collapse. Group coverage reports the
    combined row count and cannot show which member contributed zero rows.
    `measured_property`, `stat_type` and `measurement_denominator` are the arcs a graph read
    of the `StatVar` states (`MaterialisationRequest.stat_type`), `None` when none was read.
    `denominator_unresolved` is whether that read found a `measurementDenominator` the graph
    cannot resolve, which `measurement_denominator` cannot name.
    """

    ref: str
    roles: tuple[str, ...]
    observation_count: int
    measured_property: str | None = None
    stat_type: str | None = None
    measurement_denominator: str | None = None
    denominator_unresolved: bool = False

    def as_trace_entry(self) -> dict[str, object]:
        """Returns a JSON-safe entry with `roles` as a list. It has `stat_type` and
        `measurement_denominator`, the latter null for none, only when `stat_type` is set,
        `measured_property` when it is set too, and `denominator_unresolved` only when it is
        true."""
        entry: dict[str, object] = {
            "ref": self.ref,
            "roles": list(self.roles),
            "observation_count": self.observation_count,
        }
        if self.stat_type is not None:
            entry["stat_type"] = self.stat_type
            entry["measurement_denominator"] = self.measurement_denominator
            if self.measured_property is not None:
                entry["measured_property"] = self.measured_property
        if self.denominator_unresolved:
            entry["denominator_unresolved"] = True
        return entry


def stated_five_tuples(entries: Iterable[Mapping[str, object]]) -> dict[str, FiveTuple]:
    """The `measuredProperty`, `statType` and `measurementDenominator` each
    `resolved_stat_vars` entry states (`ResolvedStatVar.as_trace_entry`), as a `FiveTuple`
    with those arcs, by `ref`. An entry stating no `stat_type`, as every entry of a trace
    written before entries stated them, is left out, and one stating no `measured_property`,
    as every entry of a trace written before entries stated it, has none. An entry stating
    `denominator_unresolved` true has a denominator the graph cannot resolve, so its measure
    is no count (`code_index.additivity.measure_is_count`)."""
    return {
        cast(str, entry["ref"]): FiveTuple(
            measured_property=cast("str | None", entry.get("measured_property")),
            stat_type=cast(str, entry["stat_type"]),
            measurement_denominator=cast("str | None", entry.get("measurement_denominator")),
            denominator_unresolved=entry.get("denominator_unresolved") is True,
        )
        for entry in entries
        if isinstance(entry.get("stat_type"), str)
    }


@dataclass(frozen=True)
class StatedFamily:
    """What a trace states of the family an identity admits. `members` is the family, `None`
    when member resolution could not state the whole of it, `stub_candidates` the `dcid:`
    refs the member walk left out of it as stubs (`MemberGroup.stub_candidates`), and
    `multi_valued_candidates` those it left out because a constraint arc of each includes two
    or more values (`MemberGroup.multi_valued_candidates`). Only a walk that read every
    candidate names them, so a truncated walk names none, as it states no digest or count.
    Entries keep batch-read standing, like a family's dominated members, so their `typeOf` is
    unchecked. `multi_valued_count` is how many there are, `None` for
    `len(multi_valued_candidates)`. A family read back from a trace has at most
    `MULTI_VALUED_SHOWN` of them beside the full count."""

    members: MemberFamily | None
    stub_candidates: tuple[str, ...] = ()
    multi_valued_candidates: tuple[str, ...] = ()
    multi_valued_count: int | None = None


UNKNOWN_FAMILY = StatedFamily(members=None)
"""The family stated unknown, with a null digest and count and no candidates left out."""

_LEFT_OUT_KEYS = ("stub_candidates", "multi_valued_candidates")
"""The trace fields that name the candidates a family leaves out, each omitted when empty."""

MULTI_VALUED_SHOWN = 20
"""How many of the multi-valued candidates a trace names. A census family can set aside
hundreds, so the trace names the first in sorted order beside `multi_valued_count`."""


def family_fields(family: StatedFamily) -> dict[str, object]:
    """The trace fields that state `family`: `family_member_digest` and `family_member_count`,
    both null without members, `stub_candidates`, and `multi_valued_candidates` with
    `multi_valued_count`. The list has the first `MULTI_VALUED_SHOWN` in sorted order and the
    count how many there are. The candidate fields are omitted when there are none, and the
    multi-valued pair also without members, since it qualifies a stated family."""
    members = family.members
    fields: dict[str, object] = {
        "family_member_digest": members.digest if members is not None else None,
        "family_member_count": members.count if members is not None else None,
    }
    if family.stub_candidates:
        fields["stub_candidates"] = list(family.stub_candidates)
    if members is not None and family.multi_valued_candidates:
        fields["multi_valued_candidates"] = sorted(family.multi_valued_candidates)[
            :MULTI_VALUED_SHOWN
        ]
        fields["multi_valued_count"] = (
            len(family.multi_valued_candidates)
            if family.multi_valued_count is None
            else family.multi_valued_count
        )
    return fields


def with_family(trace: Mapping[str, object], family: StatedFamily) -> dict[str, object]:
    """`trace` with its family fields (`family_fields`) stating `family` in place of the previous family fields."""
    kept = {
        key: value
        for key, value in trace.items()
        if key not in _LEFT_OUT_KEYS and key != "multi_valued_count"
    }
    return {**kept, **family_fields(family)}


def trace_family(trace: Mapping[str, object]) -> StatedFamily:
    """The family a trace's family fields (`family_fields`) state, with no members when the
    digest or count is null or absent, as on a version stored before the fields existed."""
    digest = trace.get("family_member_digest")
    count = trace.get("family_member_count")
    members = (
        MemberFamily(digest=cast(str, digest), count=cast(int, count))
        if digest is not None and count is not None
        else None
    )
    stubs = cast("list[str]", trace.get("stub_candidates", []))
    multi_valued = cast("list[str]", trace.get("multi_valued_candidates", []))
    return StatedFamily(
        members=members,
        stub_candidates=tuple(stubs),
        multi_valued_candidates=tuple(multi_valued),
        multi_valued_count=cast("int | None", trace.get("multi_valued_count")),
    )


@dataclass(frozen=True)
class RecordedFamily:
    """A `StatedFamily` as a store records it: `stated` at the head confirmation
    `confirmed_at`, resolved under `basis` (`datasets_api.adapter.family_basis`)."""

    stated: StatedFamily
    confirmed_at: datetime
    basis: str


def family_stated_at(
    recorded: RecordedFamily | None, *, confirmed_at: datetime | None, basis: str
) -> StatedFamily:
    """The family a response confirmed at `confirmed_at` under the serving `basis` states: the
    `recorded` family when it was recorded at that confirmation under that basis, and
    `UNKNOWN_FAMILY` otherwise, including when none was recorded, since a later confirmation
    or another basis may admit another family."""
    if recorded is None or recorded.confirmed_at != confirmed_at or recorded.basis != basis:
        return UNKNOWN_FAMILY
    return recorded.stated


def recorded_family_json(recorded: RecordedFamily) -> dict[str, object]:
    """The JSON object a store keeps for `recorded`: its `family_fields`, `confirmed_at` and
    `basis`. `parse_recorded_family` reads it back."""
    return {
        **family_fields(recorded.stated),
        "confirmed_at": recorded.confirmed_at.isoformat(),
        "basis": recorded.basis,
    }


def parse_recorded_family(value: object) -> RecordedFamily | None:
    """The `RecordedFamily` a `recorded_family_json` object has. `None` for a NULL column and
    for a value this code cannot read, such as one a newer image wrote with other types, so a
    reader states the family unknown and logs the value."""
    if value is None:
        return None
    stored = cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}
    confirmed_at = _recorded_instant(stored)
    if confirmed_at is None or not _readable_family(stored):
        logger.warning("Stored member family is unreadable; stating it unknown: %r", value)
        return None
    return RecordedFamily(
        stated=trace_family(stored),
        confirmed_at=confirmed_at,
        basis=cast(str, stored["basis"]),
    )


def _recorded_instant(stored: Mapping[str, object]) -> datetime | None:
    """The timezone-aware `confirmed_at` of a stored family, `None` when it has none."""
    text = stored.get("confirmed_at")
    try:
        instant = datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        return None
    return instant if instant is not None and instant.tzinfo is not None else None


def _readable_family(value: Mapping[str, object]) -> bool:
    """Whether every field of a stored family has the type `recorded_family_json` writes."""
    digest = value.get("family_member_digest")
    count = value.get("family_member_count")
    multi_valued_count = value.get("multi_valued_count")
    left_out = [value.get(key, []) for key in _LEFT_OUT_KEYS]
    return (
        (digest is None or isinstance(digest, str))
        and all(
            number is None or (isinstance(number, int) and not isinstance(number, bool))
            for number in (count, multi_valued_count)
        )
        and all(
            isinstance(refs, list) and all(isinstance(ref, str) for ref in refs)
            for refs in left_out
        )
        and isinstance(value.get("basis"), str)
    )


@dataclass(frozen=True)
class ManifestTrace:
    """Plain-data trace record returned with each materialisation.

    Each facet's `selection_reason` is caller-supplied free text.
    """

    applied_window: dict[str, object] | None
    # The graph serving revision the run read (`GenerationStamp.token`), `None` when unknown.
    graph_revision: str | None
    # Each source the run read and its refresh token, sorted by source.
    source_revisions: tuple[dict[str, object], ...]
    resolved_stat_vars: tuple[dict[str, object], ...]
    facets: tuple[dict[str, object], ...]
    normalisations: tuple[dict[str, object], ...]  # Empty because this library applies zero.
    conversion: tuple[dict[str, object], ...] | None
    # Omitted when no conversion runs. Otherwise one entry per recipe and
    # table-version pair, sorted by recipe then table versions: `recipe`,
    # `rate_table_version`, and `deflator_table_version` when a deflator
    # joined, then `members` (each member's
    # bare `StatVar` ref and native unit, sorted by `StatVar`), and the members'
    # fallback/projected counts with sorted, deduplicated examples capped at
    # 10, and `left_out` when the conversion left data out: one `{reason, count, of}` per
    # reason and counted kind. One entry per recipe and table-version pair.
    frame_grammar_version: str  # Semver label, e.g. "1.0.0".
    materialiser_build: str
    capability_version: str
    code_index_stamp: dict[str, object] | None = None
    # Index stamp fields, attached by `datasets_api.manifest.assemble_manifest`
    # when available. Omitted from `to_dict()` when `None`.
    origin_catalogue_build_id: str | None = None
    # The origin catalogue build that admitted the manifest's data, attached
    # by `datasets_api.manifest.assemble_manifest`. Omitted from `to_dict()`
    # when `None`, as on versions minted before the catalogue existed.
    family: MemberFamily | None = None
    # The population the definition's identity admits, from the request. `None` when the
    # resolver could not state the whole of it, and on a trace that describes no one family.
    stub_candidates: tuple[str, ...] = ()
    # The `dcid:` refs the member walk left out of the family under a confirmed root because
    # a trusted read of each has no definition arc or does not find any node, and no read showed
    # one (`MemberGroup.stub_candidates`).
    # Omitted from `to_dict()` when empty.
    multi_valued_candidates: tuple[str, ...] = ()
    # The `dcid:` refs the member walk left out under a confirmed root because a constraint
    # arc of each includes two or more values (`MemberGroup.multi_valued_candidates`), empty for
    # a truncated walk. Entries keep batch-read standing, so their `typeOf` is unchecked.
    # `to_dict()` names the first `MULTI_VALUED_SHOWN` in sorted order beside
    # `multi_valued_count`, and omits both when empty.
    coverage_gaps: tuple[dict[str, object], ...] = ()
    # The places a national-currency unit binding serves no row at, one entry per role and
    # reason (`national_currency.CoverageGap.as_trace_entry`): `role`, `reason` and the
    # `entities` in dcid order. Omitted from `to_dict()` when empty.
    choices: tuple[dict[str, object], ...] = ()
    # Each axis the deployment's default policy chose a value on over disagreeing candidates
    # (`facets.FacetSelection.choice_entry`): `axis`, `ranking`, and `candidates` in rank
    # order, the chosen value first, each with the `places`, `years` and `observations` the
    # ranking read. Omitted from `to_dict()` when empty.
    continuations: tuple[dict[str, object], ...] = ()
    # Each selection whose observation group the same source's estimates continue past its last period
    # (`facets.FacetSelection.continued_by`): `axis`, the continuing `method`, and `periods`,
    # the first and last period that method's rows supply in the served frame. Omitted from
    # `to_dict()` when empty.
    origin_gaps: tuple[dict[str, object], ...] = ()
    # The places the origin reads found the answer has no data at, attached by
    # `datasets_api.serve` (`datasets_api.origin.OriginGap.as_trace_entry`): `code`
    # (`withheld_by_registry` or `un_system_unavailable`), `variable` and `provenances` for a
    # registry withholding, and `entities`. Omitted from `to_dict()` when empty.
    party_totals_left_out: tuple[dict[str, object], ...] = ()
    # The group totals `options.without_party_totals` left out of a version's frame, attached by
    # `datasets_api.serve` (`datasets_api.party_totals.PartyTotalsCut.trace_entries`): one
    # `role`, `provenance` (null for rows with none), its `entities` in dcid order and, where
    # they stayed in some cells, `kept_in`, each a `series` and its `time_periods`, per open
    # party role, provenance that lost rows and set of kept cells. Omitted from `to_dict()` when
    # empty.
    components: tuple[dict[str, object], ...] = ()
    # Each component a composite's frame was composed from
    # (`materialise.composite.ComponentSummary.as_trace_entry`), in declaration order. Empty
    # for a plain definition, and omitted from `to_dict()` then.
    stated_units: tuple[dict[str, object], ...] = ()
    # Each `StatVar` whose rows the mint wrote a unit into because their source states none
    # (`materialise.stated_unit.StatedUnit.as_trace_entry`): `stat_var`, `unit`, `reason` and
    # `stat_type`, by `stat_var`. Omitted from `to_dict()` when empty.

    @property
    def family_statement(self) -> StatedFamily:
        """The family this trace states (`family`, `stub_candidates` and
        `multi_valued_candidates`)."""
        return StatedFamily(
            members=self.family,
            stub_candidates=self.stub_candidates,
            multi_valued_candidates=self.multi_valued_candidates,
        )

    def to_dict(self) -> dict[str, object]:
        """Returns the wire shape. Optional fields are omitted when `None`.
        `graph_revision` is always present, null when unknown, `normalisations` is always present,
        including as an empty list, and
        `family_member_digest` and `family_member_count` are always present, null without a
        `family`.
        """
        result: dict[str, object] = {}
        if self.applied_window is not None:
            result["applied_window"] = self.applied_window
        result["graph_revision"] = self.graph_revision
        if self.code_index_stamp is not None:
            result["code_index_stamp"] = self.code_index_stamp
        if self.origin_catalogue_build_id is not None:
            result["origin_catalogue_build_id"] = self.origin_catalogue_build_id
        result["source_revisions"] = list(self.source_revisions)
        result["resolved_stat_vars"] = list(self.resolved_stat_vars)
        result.update(family_fields(self.family_statement))
        result["facets"] = list(self.facets)
        result["normalisations"] = list(self.normalisations)
        if self.conversion is not None:
            result["conversion"] = list(self.conversion)
        if self.coverage_gaps:
            result["coverage_gaps"] = list(self.coverage_gaps)
        if self.choices:
            result["choices"] = list(self.choices)
        if self.continuations:
            result["continuations"] = list(self.continuations)
        if self.stated_units:
            result["stated_units"] = list(self.stated_units)
        if self.origin_gaps:
            result["origin_gaps"] = list(self.origin_gaps)
        if self.party_totals_left_out:
            result["party_totals_left_out"] = list(self.party_totals_left_out)
        if self.components:
            result["components"] = list(self.components)
        result["frame_grammar_version"] = self.frame_grammar_version
        result["materialiser_build"] = self.materialiser_build
        result["capability_version"] = self.capability_version
        return result
