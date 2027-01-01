"""How roots that read one record or need one rendering merge, and the render formats a recipe's
root can name."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef as EngineFrameRef
from dfo_apis.datasets.analysis.recipes.root_options import RootRendering
from dfo_apis.datasets.analysis.runner import (
    requests as analysis,
)
from dfo_apis.datasets.analysis.runner import verification
from dfo_apis.datasets.analysis.runner.computing import (
    merged_roots,
)
from dfo_apis.datasets.analysis.runner.planning import (
    PlannedRoot,
)
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
)
from dfo_apis.datasets.wire.records import versions as versions_module


def _one_record_twice() -> tuple[ResolvedRoot, dict[str, Any]]:
    root = DatasetRoot(spec_id=f"spec_{'a' * 32}", content_version=f"cv_{'b' * 32}")
    pair = EngineFrameRef(spec_id=root.spec_id, content_version=root.content_version)
    record = {"schema_version": 1, "frame": pair.model_dump(), "dataset": pair.model_dump()}
    working = {"verb": "share_of", "inputs": {"data": {"root": 0}, "other": {"root": 1}}}
    return ResolvedRoot(frame=pair, dataset=pair, record=record, rendering={}), working


@pytest.mark.parametrize("named_first", [True, False], ids=["file-first", "no-file-first"])
def test_two_records_of_one_rendering_stay_two_when_one_names_a_file(named_first: bool) -> None:
    """Archived replay locates a root by the file its record names, so a record naming one is
    never folded into the same record naming none, whichever comes first."""
    plain, working = _one_record_twice()
    named = replace(plain, record={**plain.record, "artifact_digest": "sha256:" + "c" * 64})
    roots = [named, plain] if named_first else [plain, named]

    assert merged_roots(working, roots)[1] == roots
    alike = replace(named, record={**named.record, "read_options": {}})
    assert len(merged_roots(working, [named, alike])[1]) == 1


def test_two_roots_needing_one_rendering_are_bounded_and_made_once() -> None:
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
        (
            PlannedRoot(
                root=DatasetRoot(
                    spec_id=spec_id,
                    content_version=content_version,
                    rendering=RootRendering(columns=columns),
                )
            ),
            needed(),
        )
        for columns in (("origin_type", "recipient_type"), ("recipient_type", "origin_type"))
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


def test_every_render_format_a_recipe_root_can_name_is_known() -> None:
    """A stored recipe's root names the format of the file it read, from `axis_dcid` on, so
    `KNOWN_RENDER_FORMATS` holds `RENDER_FORMAT` and every earlier format since then, newest
    first: a format left out reports every recipe recorded under it unreadable."""
    assert (versions_module.RENDER_FORMAT, versions_module.KNOWN_RENDER_FORMATS) == (
        "axis_dcid_party_kind_series_filer",
        ("axis_dcid_party_kind_series_filer", "axis_dcid_party_kind", "axis_dcid"),
    )
