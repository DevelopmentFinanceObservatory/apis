"""The kind the code index declares for a flow party, and a role's members split by kind. Every
reader reads kinds here, so their counts agree.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.types import AnyAxis, PartyKind, PartyRow
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def party_kind_of(
    ref: str,
    *,
    axis: RoleAxis | AnyAxis,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> PartyKind | None:
    """`ref`'s declared kind on `axis` in `datasets` (empty for all), regardless of the graph's
    classification.

    `None` for a ref or axis the index does not list, or differing kinds. A coverage build with a
    party the index was not exported for leaves it with no kind until a re-export.
    """
    party = parties.get(ref)
    return None if party is None else party.kind_over(axis, datasets)


@dataclass(frozen=True, slots=True)
class PartySplit:
    """Countable `parties` and `residuals`, sorted, without totals. `member_count` matches the
    members on the frame's column.
    """

    parties: tuple[str, ...]
    residuals: tuple[str, ...]

    @property
    def member_count(self) -> int:
        return len(self.parties) + len(self.residuals)

    @property
    def party_count(self) -> int:
        return len(self.parties)

    @property
    def residual_count(self) -> int:
        return len(self.residuals)


def party_split(
    dcids: Collection[str],
    *,
    axis: RoleAxis | AnyAxis,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> PartySplit:
    """`dcids` split into parties and residual members, totals left out unless all are totals.

    A member the index does not list, or of differing kinds, is a party. Role facts, warnings,
    coverage and the heading all count through this split, so they agree.
    """
    ordered = sorted(set(dcids))
    kinds = {
        dcid: party_kind_of(dcid, axis=axis, parties=parties, datasets=datasets) for dcid in ordered
    }
    residuals = tuple(dcid for dcid in ordered if kinds[dcid] == "residual")
    kept = tuple(dcid for dcid in ordered if kinds[dcid] not in ("total", "residual"))
    if not kept and not residuals:
        kept = tuple(ordered)
    return PartySplit(parties=kept, residuals=residuals)


def party_counts(
    members: Mapping[RoleAxis, Collection[str]],
    *,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> dict[RoleAxis, int]:
    """An axis with no member is left out, so no count is 0."""
    return {
        axis: party_split(held, axis=axis, parties=parties, datasets=datasets).member_count
        for axis, held in members.items()
        if held
    }
