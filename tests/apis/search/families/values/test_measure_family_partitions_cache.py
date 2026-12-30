"""Tests measure-family partition caching against the fixture CRS index."""

from __future__ import annotations

import copy
import dataclasses

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values import measure_families
from dfo_apis.search.families.values.measure_families import (
    measure_family_cache_key,
    measure_family_partitions,
    observed_measure_family,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.views.members import DatasetScope
from tests.apis.search.families.values.test_measure_observed import members_for
from tests.apis.search.support._index_slots import crs_flow_slot_keys, query_for

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _crs_shape() -> ShapeDraft:
    index = get_index()
    flow_row = next(row for row in index.statvars if row.population_type == "FinancialFlow")
    return ShapeDraft(
        shape_id="crs-amount",
        label="crs-amount",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid=flow_row.stat_type,
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=crs_flow_slot_keys(),
    )


def test_a_cached_call_returns_the_same_partitions_as_the_uncached_one():
    index = get_index()
    axes = get_measure_index().axes
    shape = _crs_shape()

    uncached = measure_family_partitions(shape, index, axes, query_for(shape, {}))
    cache: dict = {}
    cached_first = measure_family_partitions(shape, index, axes, query_for(shape, {}), cache=cache)
    cached_second = measure_family_partitions(shape, index, axes, query_for(shape, {}), cache=cache)

    assert cached_first == uncached
    assert cached_second == uncached


def test_without_a_cache_the_index_keeps_each_family_until_an_input_differs(monkeypatch):
    """Calls with equal inputs read the family once, one with an empty cache of its own
    included. A call under another dataset scope, or over another index, reads it again."""
    # A copy of its own, so no earlier call has filled the index's memo.
    index = copy.copy(get_index())
    axes = get_measure_index().axes
    shape = _crs_shape()
    reads: list[object] = []
    uncached = measure_families.measure_family_partitions_uncached
    monkeypatch.setattr(
        measure_families,
        "measure_family_partitions_uncached",
        lambda *args: reads.append(args[3]) or uncached(*args),
    )
    query = query_for(shape, {})
    scoped = dataclasses.replace(
        query, scope=DatasetScope(allowed=frozenset({"provenance/X"}), named=False)
    )

    first = measure_family_partitions(shape, index, axes, query)
    again = measure_family_partitions(shape, index, axes, query_for(shape, {}))
    own_cache = measure_family_partitions(shape, index, axes, query, cache={})
    in_scope = measure_family_partitions(shape, index, axes, scoped)
    other_index = measure_family_partitions(shape, copy.copy(index), axes, query)

    assert first
    assert again is first
    assert own_cache is first
    assert other_index == first
    assert in_scope == uncached(shape, index, axes, scoped)
    assert reads == [query, scoped, query]


def test_a_second_call_for_the_same_key_is_served_from_the_cache_dict():
    index = get_index()
    axes = get_measure_index().axes
    shape = _crs_shape()
    cache: dict = {}

    result = measure_family_partitions(shape, index, axes, query_for(shape, {}), cache=cache)

    key = measure_family_cache_key(shape, axes, query_for(shape, {}))
    assert key in cache
    assert cache[key] == result
    # A distinct MeasurePartition tuple written into the cache under the
    # same key proves the second call reads it back rather than
    # recomputing -- the evidence this is a cache and not a no-op.
    sentinel = ()
    cache[key] = sentinel
    assert (
        measure_family_partitions(shape, index, axes, query_for(shape, {}), cache=cache) is sentinel
    )


def test_a_bound_values_entry_on_a_declared_axis_does_not_change_the_key():
    """A declared axis's bound value does not alter candidate rows or the cache key."""
    axes = get_measure_index().axes
    shape = _crs_shape()

    bare = measure_family_cache_key(shape, axes, query_for(shape, {}))
    with_measure_axis_bound = measure_family_cache_key(
        shape, axes, query_for(shape, {"nettingBasis": ["Net"]})
    )

    assert bare == with_measure_axis_bound


def test_a_bound_values_entry_on_a_non_measure_axis_changes_the_key():
    axes = get_measure_index().axes
    shape = _crs_shape()

    bare = measure_family_cache_key(shape, axes, query_for(shape, {}))
    with_other_bound = measure_family_cache_key(
        shape, axes, query_for(shape, {"crsPurpose": ["11110"]})
    )

    assert bare != with_other_bound


def test_the_key_follows_the_dataset_the_election_reads():
    """A query that names a dataset other than the five-tuple's filters the same rows as one
    that names none and reads no member, so the two keep separate cache entries."""
    index = get_index()
    axes = get_measure_index().axes
    shape = _crs_shape()
    bare = query_for(shape, {})
    (opt_in,) = (d for d in index.datasets.values() if d.opt_in and d.invariants)

    named = dataclasses.replace(bare, source=opt_in.id)
    keys = {
        measure_family_cache_key(shape, axes, dataclasses.replace(bare, source=source))
        for source in (None, *index.datasets)
    }
    assert len(keys) == 1 + len(index.datasets)

    cache: dict = {}
    default_members = {
        dcid
        for partition in measure_family_partitions(shape, index, axes, bare, cache=cache)
        for dcid in partition.members
    }
    named_members = {
        dcid
        for partition in measure_family_partitions(shape, index, axes, named, cache=cache)
        for dcid in partition.members
    }
    assert default_members
    assert not named_members


def test_observed_measure_family_forwards_its_cache_and_still_finds_siblings():
    # All partitions share one cache entry. Only `amount` partitions have siblings; the
    # `grantEquivalent` basis value has no match in the fixture index.
    index = get_index()
    axes = get_measure_index().axes
    shape = _crs_shape()
    partitions = measure_family_partitions(shape, index, axes, query_for(shape, {}))

    cache: dict = {}
    for partition in partitions:
        members = members_for(partition.members)
        observed, siblings = observed_measure_family(
            shape, index, axes, query_for(shape, {}), members, cache=cache
        )
        assert observed is not None
        assert dict(observed.values) == dict(partition.values)
        if dict(partition.values)["measuredProperty"] == "amount":
            assert siblings
        else:
            assert siblings == ()

    # Every partition shares the same (five-tuple, declared_roles,
    # non-measure bound values) key, so the whole loop above filled exactly
    # one cache entry.
    assert len(cache) == 1


def test_disagreeing_members_publish_none_without_ever_populating_the_cache():
    index = get_index()
    axes = get_measure_index().axes
    shape = _crs_shape()
    partitions = measure_family_partitions(shape, index, axes, query_for(shape, {}))
    a, b = partitions[0], partitions[1]
    members = members_for((a.members[0], b.members[0]))
    cache: dict = {}

    assert observed_measure_family(
        shape, index, axes, query_for(shape, {}), members, cache=cache
    ) == (None, ())
    # observed_measure_values already returns None for disagreeing members,
    # ahead of ever calling measure_family_partitions -- the cache stays
    # untouched.
    assert cache == {}


def test_the_index_memo_keeps_the_most_recently_read_families(monkeypatch):
    """A family read again outlives one read once before it."""
    monkeypatch.setattr(measure_families, "MEASURE_FAMILY_MEMO_ENTRIES", 2)
    index = copy.copy(get_index())
    axes = get_measure_index().axes
    shape = _crs_shape()
    reads: list[object] = []
    uncached = measure_families.measure_family_partitions_uncached
    monkeypatch.setattr(
        measure_families,
        "measure_family_partitions_uncached",
        lambda *args: reads.append(args[3]) or uncached(*args),
    )
    first, second, third = (
        dataclasses.replace(
            query_for(shape, {}), scope=DatasetScope(allowed=frozenset({name}), named=False)
        )
        for name in ("provenance/A", "provenance/B", "provenance/C")
    )

    for query in (first, second, first, third, first, second):
        measure_family_partitions(shape, index, axes, query)

    assert reads == [first, second, third, second]


def test_a_shape_of_index_rows_reads_no_members_constraint_properties(monkeypatch):
    """Whether the index carries a shape, which keys every read of the index memo, reads a
    member's constraint properties only for a member that is no index row of its family."""
    index = get_index()
    shape = _crs_shape()
    family = measure_families.shape_family(shape, index)
    assert family is not None
    members = dataclasses.replace(shape, sv_arc_facts={row.dcid: {} for row in family.rows[:500]})
    parsed: list[str] = []
    dcids_for = measure_families.dcids_for
    monkeypatch.setattr(
        measure_families,
        "dcids_for",
        lambda arcs, prop: parsed.append(prop) or dcids_for(arcs, prop),
    )

    assert measure_families.index_carries_shape(members, index)
    assert measure_families.shape_family(members, index) is family
    assert parsed == []
