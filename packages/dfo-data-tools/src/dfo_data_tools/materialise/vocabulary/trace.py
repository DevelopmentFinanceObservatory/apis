"""The plain-data trace in each materialisation's manifest.

It does not import `facets`, `window` or `ceiling`; richer values arrive through `as_trace_entry()`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import cast

from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.indexes.statvar_members.types import FiveTuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolvedStatVar:
    """`observation_count` is per member, after filtering and collapse."""

    ref: str
    roles: tuple[str, ...]
    observation_count: int
    stat_type: str | None = None
    measurement_denominator: str | None = None

    def as_trace_entry(self) -> dict[str, object]:
        """`measurement_denominator` is written only when `stat_type` is set."""
        entry: dict[str, object] = {
            "ref": self.ref,
            "roles": list(self.roles),
            "observation_count": self.observation_count,
        }
        if self.stat_type is not None:
            entry["stat_type"] = self.stat_type
            entry["measurement_denominator"] = self.measurement_denominator
        return entry


def stated_five_tuples(entries: Iterable[Mapping[str, object]]) -> dict[str, FiveTuple]:
    """Entries without `stat_type`, as in older traces, are left out."""
    return {
        cast(str, entry["ref"]): FiveTuple(
            stat_type=cast(str, entry["stat_type"]),
            measurement_denominator=cast("str | None", entry.get("measurement_denominator")),
        )
        for entry in entries
        if isinstance(entry.get("stat_type"), str)
    }


@dataclass(frozen=True)
class StatedFamily:
    """What a trace states of the family an identity admits.

    `members` is `None` when the whole family could not be resolved. Only a walk that read every
    candidate names the left-out ones. Their `typeOf` is unchecked.
    """

    members: MemberFamily | None
    stub_candidates: tuple[str, ...] = ()
    multi_valued_candidates: tuple[str, ...] = ()
    multi_valued_count: int | None = None


UNKNOWN_FAMILY = StatedFamily(members=None)

MULTI_VALUED_SHOWN = 20
"""The trace names only the first of the multi-valued candidates, beside the full count."""


def family_fields(family: StatedFamily) -> dict[str, object]:
    """The candidate fields are omitted when empty."""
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


@dataclass(frozen=True)
class ManifestTrace:
    applied_window: dict[str, object] | None
    graph_revision: str | None
    source_revisions: tuple[dict[str, object], ...]
    resolved_stat_vars: tuple[dict[str, object], ...]
    facets: tuple[dict[str, object], ...]
    normalisations: tuple[dict[str, object], ...]  # Empty because this library applies zero.
    conversion: tuple[dict[str, object], ...] | None
    # One `conversion` entry per recipe and table-version pair; omitted when no conversion runs.
    frame_grammar_version: str  # Semver label, e.g. "1.0.0".
    materialiser_build: str
    capability_version: str
    code_index_stamp: dict[str, object] | None = None
    # `code_index_stamp` is attached by `assemble_manifest` and omitted when `None`, as are the
    # later optional fields when empty.
    origin_catalogue_build_id: str | None = None
    family: MemberFamily | None = None
    # `family` is `None` when the resolver could not state all of it, or the trace describes no one
    # family.
    stub_candidates: tuple[str, ...] = ()
    multi_valued_candidates: tuple[str, ...] = ()
    coverage_gaps: tuple[dict[str, object], ...] = ()
    choices: tuple[dict[str, object], ...] = ()
    continuations: tuple[dict[str, object], ...] = ()
    origin_gaps: tuple[dict[str, object], ...] = ()
    party_totals_left_out: tuple[dict[str, object], ...] = ()
    components: tuple[dict[str, object], ...] = ()
    stated_units: tuple[dict[str, object], ...] = ()

    @property
    def family_statement(self) -> StatedFamily:
        return StatedFamily(
            members=self.family,
            stub_candidates=self.stub_candidates,
            multi_valued_candidates=self.multi_valued_candidates,
        )

    def to_dict(self) -> dict[str, object]:
        """`graph_revision`, `normalisations`, `family_member_digest` and `family_member_count` are
        always present; other optional fields are omitted when `None`.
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
