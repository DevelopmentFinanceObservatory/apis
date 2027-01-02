"""The readings of one part the catalogue could serve, each admitted or refused under its frame.

The bind model elects among the admissible ones only. It also sees, unelectably, those refused only
on a pinned part, so that declining all can name the nearest as the flagged match.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.models.terms.vocab import elect_no_data_reason

if TYPE_CHECKING:
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.models.terms.vocab import NoDataReason
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis

type PinnedPart = Literal["form", "pinned_code"]
"""`form` is a named normalisation, `pinned_code` a named code on a slot property."""


@dataclass(frozen=True, slots=True)
class Interpretation:
    """One shape, admissible when `reason` is None.

    `ratio_base` is set when a ratio fails only because the question names the party on the other
    axis from the total it divides by.
    """

    shape: ShapeDraft
    reason: NoDataReason | None = None
    pinned_failure: PinnedPart | None = None
    pinned_codes: tuple[QualifierMatch, ...] = ()
    ratio_base: RoleAxis | None = None

    @property
    def admissible(self) -> bool:
        return self.reason is None


@dataclass(frozen=True, slots=True)
class InterpretationSet:
    """A part's interpretations, admissible ones in menu order.

    `admissible` can have fewer than every admissible one, since election, collapse and the menu cap
    narrow without refusing.
    """

    interpretations: tuple[Interpretation, ...] = ()
    admissible: tuple[Interpretation, ...] = ()
    refused_on_pinned: tuple[Interpretation, ...] = ()

    def refusal_reason(self) -> NoDataReason | None:
        """The reason `NO_DATA_RESOLUTION_ORDER` ranks first, or None when none was refused."""
        reasons = [i.reason for i in self.interpretations if i.reason is not None]
        if not reasons:
            return None
        return elect_no_data_reason(reasons)

    def nearest_refused(self, index: int | None) -> Interpretation | None:
        if index is None or not 0 <= index < len(self.refused_on_pinned):
            return None
        return self.refused_on_pinned[index]
