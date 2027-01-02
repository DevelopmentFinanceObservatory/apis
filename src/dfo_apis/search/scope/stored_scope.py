"""Compile a stored definition with the options that its identity selects."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import get_args

from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.models.spec.scope import Entry, PartScope
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import EntityRoleKey, ScopeAxis
from dfo_apis.search.scope.axes.basis import identity_basis_record
from dfo_apis.search.scope.axes.region import policy_members, stored_region_groups
from dfo_apis.search.scope.build import PartTables, build_part_scope, part_tables
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot


@dataclasses.dataclass(frozen=True)
class StoredScope:
    """What a stored definition's scope is built over, read once.

    A stored definition states no operation, group or excluded source.
    """

    identity: BaseIdentity
    records: dict[ScopeAxis, AxisRecord]
    facts: ScopeFacts
    tables: PartTables

    def compile(self, entries: Sequence[Entry] = ()) -> PartScope | Refusal:
        """The definition's scope under `entries`, or the refusal of one.

        Every axis takes the definition's option unless an entry settles it or conflicts with it, so
        the definition compiles to itself with no entry.
        """
        return build_part_scope(
            base=self.identity,
            entries=entries,
            records=self.records,
            facts=self.facts,
            held=self.tables.held,
            stored=True,
            prepared=self.tables,
        )


def read_stored_scope(
    identity: BaseIdentity, *, coverage: CoverageSnapshot, identity_version: IdentityVersion
) -> StoredScope:
    basis = identity_basis_record(identity, get_index(), ())
    records: dict[ScopeAxis, AxisRecord] = {} if basis is None else {"measure_basis": basis}
    dataset = identity_dataset(identity)
    facts = ScopeFacts(
        identity_version=identity_version,
        index=get_index(),
        coverage=coverage,
        part=PartFacts(
            datasets=() if dataset is None else (dataset,),
            regions_by_members=True,
        ),
    )
    tables = part_tables(base=identity, records=records, facts=facts)
    return StoredScope(identity=identity, records=records, facts=facts, tables=tables)


# A heading names up to this many entities one by one, which says more than their group does.
_NAMED_ONE_BY_ONE = 3
_ROLE_KEYS: tuple[EntityRoleKey, ...] = get_args(EntityRoleKey)


def stored_groups(identity: BaseIdentity, *, index: CodeIndex) -> dict[EntityRoleKey, EntityGroup]:
    """The group each role names by its members alone.

    Of two with the same members the one with a graph node names them.
    """
    groups = stored_region_groups(identity, index=index)
    for role in _ROLE_KEYS:
        entities = identity.entities.get(role, ())
        members = frozenset(entities)
        if role in groups or len(members) <= _NAMED_ONE_BY_ONE:
            continue
        same = [m for m in shared_membership_policy() if policy_members(m.ref) == members]
        named = [m for m in same if not _registry_only(m.ref)] or same
        if len(named) == 1:
            (group,) = named
            key = "group_id" if _registry_only(group.ref) else "ref"
            groups[role] = EntityGroup.model_validate({key: group.ref, "label": group.label})
    return groups


def _registry_only(ref: str) -> bool:
    return ref.startswith("groups/")
