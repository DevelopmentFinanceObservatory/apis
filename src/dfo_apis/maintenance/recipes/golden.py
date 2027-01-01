"""Recorded recipes with their root and output frames, for a test that the runner reproduces each
output. Recording reads the stores and writes none.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.derived import root_rendering
from dfo_apis.datasets.analysis.recipes.output_digest import minted_variable_names, stat_vars
from dfo_apis.datasets.analysis.recipes.replay_verdict import recorded_roots
from dfo_apis.datasets.analysis.recipes.root_options import read_options
from dfo_apis.datasets.analysis.runner.computing import (
    compute_analysis,
    locate_roots,
    plan_roots,
    resolve_roots,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    DatasetRoot,
    DerivedRoot,
    Latest,
    LocatedRoot,
    ResolvedRoot,
    SpecRoot,
)
from dfo_apis.maintenance.recipes.replay import StoredRootSource, frame_facts
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.materialise.output.formats import read_canonical_frame, write_canonical_frame

CASE_FILE = "case.json"
OUTPUT_FILE = "output.parquet"
DEFAULT_MAX_BYTES = 2_000_000
_BOUNDS = AnalysisBounds()


def _frame_bytes(frame: Frame) -> bytes:
    sink = io.BytesIO()
    write_canonical_frame((frame,), sink=sink)
    return sink.getvalue()


class CaseOutcome(StrEnum):
    """What `record_case` did with one stored recipe, and why a skipped one was skipped."""

    WRITTEN = "written"
    # The frame has no recipe, something it needs is unavailable, or its recipe cannot be replayed.
    NOT_HELD = "not_held"
    PAST_MAX_BYTES = "past_max_bytes"
    OVER_CEILING = "over_ceiling"


def record_case(
    *,
    spec_id: str,
    content_version: str,
    source: StoredRootSource,
    out: Path,
    origin: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    permit: Callable[[], AbstractContextManager[object]] = nullcontext,
) -> CaseOutcome:
    """Write the case of one stored recipe under `out`. Roots past a bound are refused unread, and
    the frames live only inside `permit`.

    Raises:
        FrameUnavailable: A root cannot be read.
        RecipeFrozen: The recipe's verdict refuses a run storing nothing.
        AnalysisTooLarge, OverCeilingError: the roots or the output pass a bound.
    """
    recipe = source.recipe(spec_id=spec_id, content_version=content_version)
    location = source.locate_output(spec_id=spec_id, content_version=content_version)
    if recipe is None or location is None:
        return CaseOutcome.NOT_HELD
    request = AnalysisRequest(tree=DerivedRoot(spec_id=spec_id, content_version=content_version))
    _, roots = plan_roots(request, source=source, bounds=_BOUNDS, pinned_records=True)
    resolved = resolve_roots(roots, source=source, latest=False, trace_id=None)
    located = locate_roots(resolved, source=source, cap=_BOUNDS.max_root_rows)
    with permit():
        return _recorded(
            spec_id=spec_id,
            content_version=content_version,
            recipe=recipe,
            location=location,
            located=located,
            source=source,
            out=out,
            origin=origin,
            max_bytes=max_bytes,
        )


def _recorded(
    *,
    spec_id: str,
    content_version: str,
    recipe: Mapping[str, Any],
    location: StoredArtifactLocation,
    located: Sequence[LocatedRoot],
    source: StoredRootSource,
    out: Path,
    origin: str,
    max_bytes: int,
) -> CaseOutcome:
    output = source.read_output(location, spec_id=spec_id, content_version=content_version)
    if output is None:
        return CaseOutcome.NOT_HELD
    frames = [source.read(root) for root in located]
    files = [_frame_bytes(frame) for frame in frames]
    output_bytes = _frame_bytes(output)
    if sum(map(len, files)) + len(output_bytes) > max_bytes:
        return CaseOutcome.PAST_MAX_BYTES
    out.mkdir(parents=True, exist_ok=True)
    (out / "roots").mkdir(exist_ok=True)
    for index, data in enumerate(files):
        (out / "roots" / f"{index}.parquet").write_bytes(data)
    (out / OUTPUT_FILE).write_bytes(output_bytes)
    case = {
        "origin": origin,
        "spec_id": spec_id,
        "content_version": content_version,
        "recipe": recipe,
        "roots": [
            {**root.record, "file": f"roots/{index}.parquet"} for index, root in enumerate(located)
        ],
        "expected": frame_facts(
            output,
            _names(
                recipe, [(root.record, frame) for root, frame in zip(located, frames, strict=True)]
            ),
        ),
    }
    (out / CASE_FILE).write_text(json.dumps(case, indent=1, sort_keys=True) + "\n")
    return CaseOutcome.WRITTEN


def _names(
    recipe: Mapping[str, Any], roots: Sequence[tuple[Mapping[str, Any], Frame]]
) -> dict[str, str]:
    """A tree's root index is its record's place in the recipe's `roots`, which the read order need
    not follow.
    """
    variables = {
        index: next(stat_vars(frame) for held, frame in roots if held == record)
        for index, record in enumerate(recipe["roots"])
    }
    return minted_variable_names(recipe["tree"], variables)


@dataclass(kw_only=True)
class FixtureRootSource:
    case: Path
    body: Mapping[str, Any]
    _seen: list[tuple[DatasetRoot, Mapping[str, Any]]] = field(default_factory=list)

    @property
    def code_index(self) -> None:
        """None: a filter value on a breakdown column matches only the cells as the root frames have
        them written.
        """
        return None

    @classmethod
    def load(cls, case: Path) -> FixtureRootSource:
        return cls(case=case, body=json.loads((case / CASE_FILE).read_text()))

    def is_ratio(self, unit: UnitCell) -> bool:
        """False: a recorded recipe is computed with the steps it has."""
        return False

    def rules(self) -> None:
        """None: a recorded recipe is computed with the steps it has."""

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        body = self.body
        if (spec_id, content_version) != (body["spec_id"], body["content_version"]):
            return None
        recipe = body["recipe"]
        roots = recorded_roots(recipe, pinned=True)
        if isinstance(roots, tuple):
            for root, record in zip(roots, recipe["roots"], strict=True):
                held = next(held for held in body["roots"] if held["frame"] == record["frame"])
                self._seen.append((root, held))
        return recipe

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """A recipe's roots have no path words, so `path_words` and `codes` stay `None`."""
        held = next(held for seen, held in self._seen if seen == root)
        record = {key: value for key, value in held.items() if key != "file"}
        return ResolvedRoot(
            frame=FrameRef.model_validate(record["frame"]),
            dataset=FrameRef.model_validate(record["dataset"]),
            record=record,
            rendering=root_rendering(read_options(record)),
            source=held["file"],
        )

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        assert isinstance(root.source, str)
        return read_canonical_frame((self.case / root.source).read_bytes())


def recorded_facts(case: Path) -> dict[str, str]:
    body = json.loads((case / CASE_FILE).read_text())
    roots = [
        (
            {key: value for key, value in held.items() if key != "file"},
            read_canonical_frame((case / held["file"]).read_bytes()),
        )
        for held in body["roots"]
    ]
    output = read_canonical_frame((case / OUTPUT_FILE).read_bytes())
    return frame_facts(output, _names(body["recipe"], roots))


def replay_case(case: Path) -> tuple[dict[str, str], dict[str, str]]:
    source = FixtureRootSource.load(case)
    body = source.body
    computed = compute_analysis(
        AnalysisRequest(
            tree=DerivedRoot(spec_id=body["spec_id"], content_version=body["content_version"])
        ),
        source=source,
    )
    facts = {
        "frame_content_version": computed.evaluation.shape.frame_content_version,
        "output_digest": computed.output_digest,
    }
    return dict(body["expected"]), facts


def cases(directory: Path) -> Sequence[Path]:
    return sorted(path.parent for path in directory.glob(f"*/{CASE_FILE}"))
