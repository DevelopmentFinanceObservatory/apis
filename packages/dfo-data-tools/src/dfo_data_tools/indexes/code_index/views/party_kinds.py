"""The kind the code index declares for a flow party, and a role's members split by kind.
Search, the options document, every download and the version description read kinds here,
so their counts agree."""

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
    """The kind the code index's `parties` row declares for the party `ref` on `axis`, the
    axis of the role the reader reads (`ANY_AXIS` for a reader of no role), in `datasets`, the
    provenances the reader serves (`PartyRow.kind_over`), regardless of the graph's classification
    (a group of organisations is typed `Organization` and declared `total`). A composite
    provenance among `datasets` reads as its component tables, and empty `datasets` reads every
    dataset that publishes the party on `axis`. `None` for a ref the rows do not list, for a
    party no dataset publishes on `axis`, and for a party that does not take any one kind in `datasets`.

    Search, the options document and every download read this one source, since the index
    lists every party a declared dataset publishes. A coverage build with a party the index
    was not exported for leaves that party with no kind. That is index drift, which the
    code-index drift gate reports and a re-export of the index repairs."""
    party = parties.get(ref)
    return None if party is None else party.kind_over(axis, datasets)


@dataclass(frozen=True, slots=True)
class PartySplit:
    """The members of a role on one axis, split by kind (`party_split`): `parties`, the
    countable parties, and `residuals`, the members with numbers no other party has
    ("Africa, unallocated by country"). Both are sorted and leave out the totals the Datasets
    cut of party totals leaves out (`dfo_apis.datasets.frames.party_totals`). A frame minted
    `without_party_totals` has the rows of both, so `member_count`, which counts both, is
    the number of members on the frame's column for the role."""

    parties: tuple[str, ...]
    residuals: tuple[str, ...]

    @property
    def member_count(self) -> int:
        """How many members the frame has for the role: its parties and residual members."""
        return len(self.parties) + len(self.residuals)

    @property
    def party_count(self) -> int:
        """How many countable parties the role contains."""
        return len(self.parties)

    @property
    def residual_count(self) -> int:
        """How many residual members the role contains."""
        return len(self.residuals)


def party_split(
    dcids: Collection[str],
    *,
    axis: RoleAxis | AnyAxis,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> PartySplit:
    """`dcids`, members of a role on `axis`, split by the kind the code index's `parties`
    declares for each on `axis` in `datasets` (`party_kind_of`): the `residual` members, and
    the parties, every other member except a `total`. A member the index does not list, or
    one of differing kinds in `datasets`, is a party. When every member is a total, the
    parties are all of them. The split reads no year, observation group or dataset of a row. Its parties
    leave out the totals the Datasets cut of party totals keeps in a cell that has only
    totals: the whole ones, or all of them in an observation group that has no other party.

    The role axis fact (`RoleAxisFact.member_count` and `residual_count`), the
    `role_scope_defaulted` warning, coverage's open-role dimension, a composite's scope and
    the heading all count members through this one split, so they agree."""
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
    """How many of `members` each axis has, as `party_split` counts them: without the group
    totals, or the totals where the axis has nothing else. An axis with no member is left
    out, so no count is 0."""
    return {
        axis: party_split(held, axis=axis, parties=parties, datasets=datasets).member_count
        for axis, held in members.items()
        if held
    }
