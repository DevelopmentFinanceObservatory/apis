"""Describe requests over a fixture graph: a stored dataset's definition, read with no words."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from dfo_apis.search.models.request import ResolveOptions, WholeRequest
from dfo_apis.search.models.response import Part
from dfo_apis.search.models.spec.scope import Entry, PartScope
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import ScopeAxis
from dfo_apis.search.scope.axes.basis import identity_basis_record
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.stored_scope import part_scope_facts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine import core
from search.engine.entry import dataset_resubmit
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from search.scope.whole import WholeRefusal, derive_whole
from tests.apis.search.support._harness import offline_resolve


def describe_request(
    identity: BaseIdentity, options: ResolveOptions | None = None
) -> DescribeRequest:
    """The request to describe the dataset stored under `identity`, under `options`."""
    entry = DescribeEntry(dataset_id=identity_spec_id(identity), identity=identity)
    return DescribeRequest(input=DescribeInput(entry=entry), response_options=options)


def described(
    identity: BaseIdentity, options: ResolveOptions | None = None, **offline: Any
) -> Part:
    """The part a describe of `identity` answers, under the `offline_resolve` arguments
    `offline`."""
    (part,) = offline_resolve(describe_request(identity, options), **offline).parts
    return part


def edited_scope(
    base: BaseIdentity,
    entries: Sequence[Entry] = (),
    *,
    whole: WholeRequest | None = None,
    groups: dict[str, EntityGroup] | None = None,
    excluded: Collection[str] = (),
    identity_version: IdentityVersion = "spec1",
    coverage: CoverageSnapshot | None = None,
) -> PartScope | Refusal | WholeRefusal:
    """The scope `entries` compile to over `base` as the scope of a fresh part does, or its
    whole on the axis `whole` names, or the refusal of either. `coverage` defaults to the
    process's snapshot."""
    basis = identity_basis_record(base, get_index(), entries)
    records: dict[ScopeAxis, AxisRecord] = {} if basis is None else {"measure_basis": basis}
    facts = part_scope_facts(
        base,
        coverage or core.get_coverage_service().snapshot(),
        identity_version=identity_version,
        groups=groups,
        excluded=frozenset(excluded),
    )
    part = build_part_scope(base=base, entries=entries, records=records, facts=facts)
    if whole is None or isinstance(part, Refusal):
        return part
    return derive_whole(part, whole, records=records, facts=facts)


def described_edit(
    base: BaseIdentity,
    entries: Sequence[Entry] = (),
    whole: WholeRequest | None = None,
    **offline: Any,
) -> Part:
    """The part a describe answers for the dataset `edited_scope` compiles."""
    scope = edited_scope(
        base, entries, whole=whole, identity_version=offline.get("identity_version", "spec1")
    )
    assert isinstance(scope, PartScope), scope
    return described(scope.compiled.identity, **offline)


@contextmanager
def roles_asked_as(groups: Mapping[str, EntityGroup]) -> Iterator[None]:
    """Describes a dataset with its roles asked for as `groups`, in place of the regions the
    code index names for them (`resubmit_request.resubmit_named_groups` reads either)."""
    with patch.object(dataset_resubmit, "stored_region_groups", lambda *_, **__: dict(groups)):
        yield
