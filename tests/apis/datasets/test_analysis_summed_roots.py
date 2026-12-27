"""A request root of several StatVars read summed when no step over it names `stat_var`: the
groupby the planner implies from the words its steps name, a summable axis word naming the
`stat_var_<axis>` column a groupby keeps, the count of StatVars summed in the answer and the
derived record, and the refusal that names the summed read when no sum is read."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef as EngineFrameRef
from dfo_apis.datasets.analysis.runner import (
    requests as analysis,
)
from dfo_apis.datasets.analysis.runner import verification
from dfo_apis.datasets.analysis.runner.computing import (
    merged_roots,
    plan_roots,
)
from dfo_apis.datasets.analysis.runner.planning import (
    PlannedRoot,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
    RootPin,
    SpecRoot,
    StoredHead,
)
from dfo_apis.datasets.wire.records import versions as versions_module
from tests.apis.datasets._analysis_doubles import FakeRootSource


def _aggregate(data: dict, *, group_by: list[str]) -> dict:
    return {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": group_by},
        "inputs": {"data": data},
    }


# The ids of this tree's frame at engine 0.9.2, minted from a read that states no groupby.


@pytest.mark.parametrize(
    ("verb", "arguments", "data", "other"),
    [
        pytest.param(
            "share_of",
            {"on": ["destination"]},
            {"destination", "crsPurpose"},
            {"destination"},
            id="share_of-sides-apart",
        ),
        pytest.param(
            "compare",
            {"on": {"destination": "recipient"}},
            {"destination", "crsPurpose"},
            {"recipient", "crsPurpose"},
            id="compare-inherits-the-words-above",
        ),
        pytest.param(
            "join",
            {"join_keys": ["destination"]},
            {"destination", "crsPurpose"},
            {"destination"},
            id="join-keys-name-both-sides",
        ),
        pytest.param(
            "join",
            {"join_keys": ["destination"], "right_keys": {"destination": "recipient"}},
            {"destination", "crsPurpose"},
            {"recipient"},
            id="right-keys-name-the-other-side",
        ),
    ],
)
def test_each_side_of_a_two_reading_step_gets_its_own_path_words(
    verb: str, arguments: dict, data: set[str], other: set[str]
) -> None:
    """The data side of a two-reading step reads the words above it and its own, the other side
    its own, and under `compare` and `sum_of` the words above it too. A join's `join_keys` key
    both sides unless `right_keys` names the other side's columns."""
    root = DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32)
    two_sided = {
        "verb": verb,
        "arguments": arguments,
        "inputs": {
            "data": root.model_dump(),
            "other": SpecRoot(spec_id="spec_" + "a" * 32).model_dump(),
        },
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["crsPurpose"]},
        "inputs": {"data": two_sided},
    }
    source = FakeRootSource(frames={}, newest={})

    _, roots = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}), source=source, bounds=AnalysisBounds()
    )

    assert [planned.path_words for planned in roots] == [frozenset(data), frozenset(other)]
    assert all(isinstance(planned, PlannedRoot) for planned in roots)


def test_a_merged_root_keeps_the_by_its_refused_sum_is_logged_with() -> None:
    """A root read unsummed and the same root read after the door refused its sum, merged into
    one, keep the refusal with the `by` its `datasets_analysis_root_sum_refused` line names
    (conformance C121a)."""
    root = DatasetRoot(spec_id=f"spec_{'a' * 32}", content_version=f"cv_{'b' * 32}")
    pair = EngineFrameRef(spec_id=root.spec_id, content_version=root.content_version)
    unsummed = ResolvedRoot(frame=pair, dataset=pair, record={}, rendering={})
    refused = replace(
        unsummed,
        sum_refused={"axis": "stat_var", "precondition": "no_summable_axis"},
        sum_refused_by=("time_period",),
    )
    working = {"verb": "share_of", "inputs": {"data": {"root": 0}, "other": {"root": 1}}}

    _, (merged,) = merged_roots(working, [unsummed, refused])

    assert (merged.sum_refused, merged.sum_refused_by) == (
        refused.sum_refused,
        refused.sum_refused_by,
    )


def _one_record_twice() -> tuple[ResolvedRoot, dict[str, Any]]:
    root = DatasetRoot(spec_id=f"spec_{'a' * 32}", content_version=f"cv_{'b' * 32}")
    pair = EngineFrameRef(spec_id=root.spec_id, content_version=root.content_version)
    record = {"schema_version": 1, "frame": pair.model_dump(), "dataset": pair.model_dump()}
    working = {"verb": "share_of", "inputs": {"data": {"root": 0}, "other": {"root": 1}}}
    return ResolvedRoot(frame=pair, dataset=pair, record=record, rendering={}), working


@pytest.mark.parametrize("pinned_first", [True, False], ids=["pinned-first", "unpinned-first"])
def test_a_pinned_and_an_unpinned_root_of_one_record_stay_two(pinned_first: bool) -> None:
    """The pin refuses a replaced file and keys the answer (`request_key`), so a root pinning a
    file is never folded into one of the same record that pins none, whichever comes first."""
    unpinned, working = _one_record_twice()
    pin = RootPin(
        spec_id=unpinned.dataset.spec_id,
        content_version=unpinned.dataset.content_version,
        artifact_digest="sha256:" + "c" * 64,
    )
    pinned = replace(unpinned, pinned=pin)
    roots = [pinned, unpinned] if pinned_first else [unpinned, pinned]

    _, merged = merged_roots(working, roots)

    assert [root.pinned for root in merged] == [root.pinned for root in roots]
    alike = replace(unpinned, pinned=pin, record={**unpinned.record, "read_options": {}})
    assert len(merged_roots(working, [pinned, alike])[1]) == 1


def test_a_merged_root_keeps_the_stored_head_either_resolved_to() -> None:
    """A Spec root under `latest: "stored"` beside the version it resolved to is one root that
    still names the head (`ResolvedRoot.head`)."""
    named, working = _one_record_twice()
    head = StoredHead(
        spec_id=named.dataset.spec_id,
        content_version=named.dataset.content_version,
        freshness="current",
    )

    _, (merged,) = merged_roots(working, [named, replace(named, head=head)])

    assert merged.head == head


def test_two_request_roots_needing_one_rendering_are_bounded_and_made_once() -> None:
    """Two spellings of one root whose rendering a verification makes in memory read one
    frame once merged, so the row bound counts it once and the rendering is made once."""
    spec_id, content_version = f"spec_{'a' * 32}", f"cv_{'b' * 32}"
    pair = EngineFrameRef(spec_id=spec_id, content_version=content_version)
    made = ResolvedRoot(
        frame=pair, dataset=pair, record={"dataset": pair.model_dump()}, rendering={}
    )
    reads: list[int] = []

    def read() -> ResolvedRoot:
        reads.append(1)
        return made

    def needed() -> analysis.RenderNeeded:
        return analysis.RenderNeeded(
            spec_id=spec_id,
            content_version=content_version,
            rows=60,
            options={"groupby": {"by": ["time_period"], "op": "sum"}},
            read=read,
        )

    staged = [
        (PlannedRoot(root=DatasetRoot(spec_id=spec_id, content_version=content_version)), needed()),
        (PlannedRoot(root=SpecRoot(spec_id=spec_id)), needed()),
    ]

    verification.bounded(staged, cap=100)

    class Locating:
        def locate(self, root: ResolvedRoot) -> LocatedRoot:
            return LocatedRoot.of(root)

    located = verification.made_in_memory(
        staged,
        source=cast("analysis.RootSource", Locating()),
        unavailable=verification.Unavailable(),
    )
    assert (len(located), len(reads)) == (2, 1)


@pytest.mark.parametrize(
    ("predicate", "summed"),
    [
        pytest.param(
            {"kind": "ordered_threshold", "column": "value", "op": "gt", "value": 750.0},
            False,
            id="value",
        ),
        pytest.param(
            {"kind": "category_match", "column": "status", "values": ["E"]}, False, id="status"
        ),
        pytest.param(
            {"kind": "category_match", "column": "measurementMethod", "values": ["M"]},
            False,
            id="measurement-method",
        ),
        pytest.param(
            {"kind": "category_match", "column": "recipient", "values": ["country/KEN"]},
            True,
            id="a-role",
        ),
    ],
)
def test_a_filter_on_an_observation_column_under_a_sum_reads_the_root_as_stated(
    predicate: dict, summed: bool
) -> None:
    """A predicate on a column each observation holds apart, its value, status or facets,
    keeps other rows before a sum than after it, so the root under it is read as stated. A
    predicate on a role keeps the same rows either way, and the sum stays."""
    root = SpecRoot(spec_id="spec_" + "a" * 32).model_dump()
    tree = _aggregate(
        {"verb": "filter", "arguments": {"predicates": [predicate]}, "inputs": {"data": root}},
        group_by=["recipient"],
    )

    _, (planned,) = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}),
        source=FakeRootSource(frames={}, newest={}),
        bounds=AnalysisBounds(),
    )

    assert (planned.path_words is not None) is summed


# The two members' 2020 values swapped: another dataset version whose sum is the same.


def test_every_render_format_before_the_serving_one_is_entered_as_earlier() -> None:
    """Each value `RENDER_FORMAT` held is entered in `EARLIER_RENDER_FORMATS` once it changes,
    so a file of that format is still known as one: changing the format fails this until the
    old value is entered and this list extended."""
    assert (*versions_module.EARLIER_RENDER_FORMATS, versions_module.RENDER_FORMAT) == (
        None,
        "axis_label",
        "axis_dcid",
        "axis_dcid_party_kind",
        "axis_dcid_party_kind_series_filer",
    )


def test_every_render_format_a_recipe_root_can_name_is_known() -> None:
    """A stored recipe's root names the format of the file it read, from `axis_dcid` on, so
    `KNOWN_RENDER_FORMATS` holds `RENDER_FORMAT` and every earlier format since then, newest
    first: a format left out reports every recipe recorded under it unreadable."""
    earlier = versions_module.EARLIER_RENDER_FORMATS
    since_recipes = earlier[earlier.index("axis_dcid") :]
    assert (
        versions_module.RENDER_FORMAT,
        *reversed(since_recipes),
    ) == versions_module.KNOWN_RENDER_FORMATS
