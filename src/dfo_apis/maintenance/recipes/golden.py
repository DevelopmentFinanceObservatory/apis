"""Recorded recipes with their root and output frames, for a test that the runner reproduces
each output.

A case is one directory:

- `case.json`: `{"origin", "spec_id", "content_version", "recipe", "roots", "expected"}`.
  `origin` names where the case was recorded (`dfo-dev`, or `synthetic` for one built from the
  engine's fixture frames). `recipe` is the stored recipe body. `roots` lists each root
  record the recipe's tree names, in order, with `file`, its frame's path in the case. `expected`
  has the stored output frame's `frame_content_version` and `output_digest`
  (`recipe_replay.frame_facts`), its operations' variables named over the recorded roots.
- `roots/<i>.parquet`: each root frame as the runner read it, in the canonical frame encoding.
- `output.parquet`: the stored output frame.

`record_case` writes a case from the stores, read-only, through the same reads `diff-recipes`
makes (`recipe_replay.StoredRootSource`), and skips a recipe whose frames together pass
`max_bytes`. `FixtureRootSource` reads a case's roots back as an `analysis.RootSource`, each
with the options its frame was read with (`root_options.read_options`), and
`replay_case` computes its recipe through the runner (`analysis.compute_analysis`).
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
    # The frame has no recipe, or it, a root version or a root's frame is unavailable, the
    # recipe reads a root with options the replay does not read (`RootRenderingUnreadable`), or
    # its verdict refuses a run storing nothing (`RecipeFrozen`, `RecipeNotMigrated`).
    NOT_HELD = "not_held"
    # The frames together pass the byte limit.
    PAST_MAX_BYTES = "past_max_bytes"
    # The roots pass the root-row cap, or a root is a frame1 document past the decode bound.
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
    """Write the case of the stored recipe of `{spec_id, content_version}` under `out`, and
    return what it did (`CaseOutcome`). The recipe and the stored output's location are read,
    and the roots planned, resolved and located (`analysis.locate_roots`), with nothing, so
    roots past a bound are refused unread. The stored output and the roots are then read and
    the case files written inside one `permit`, under which no record is read or written, and
    live only in `_recorded`, so they are freed before it is given back.

    Raises:
        FrameUnavailable: A root cannot be read.
        RecipeFrozen, RecipeNotMigrated: The recipe's verdict refuses a run storing nothing
            (`replay_verdict.recorded_roots`).
        AnalysisTooLarge: `analysis_root_rows`, for roots past the root-row cap.
        OverCeilingError: `bytes`, for a root or the stored output stored as a frame1
            document past the decode bound.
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
    """`record_case` under its caller's reservation: read the stored output at `location` and
    the roots `located`, and write the case."""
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
    """The names of the variables `recipe`'s operations wrote, over `roots`, each root record
    with its frame. A tree's root index is its record's place in the recipe's `roots`, which
    the order roots are read in need not follow."""
    variables = {
        index: next(stat_vars(frame) for held, frame in roots if held == record)
        for index, record in enumerate(recipe["roots"])
    }
    return minted_variable_names(recipe["tree"], variables)


@dataclass(kw_only=True)
class FixtureRootSource:
    """`analysis.RootSource` over one recorded case's root frames."""

    case: Path
    body: Mapping[str, Any]
    _seen: list[tuple[DatasetRoot, Mapping[str, Any]]] = field(default_factory=list)

    @property
    def code_index(self) -> None:
        """None: a case computes a stored recipe's op-specs as stored, so a filter value
        on a breakdown column matches only the cells its root frames have as written."""
        return None

    @classmethod
    def load(cls, case: Path) -> FixtureRootSource:
        return cls(case=case, body=json.loads((case / CASE_FILE).read_text()))

    def is_ratio(self, unit: UnitCell) -> bool:
        """False: a recorded recipe is computed with the steps it has."""
        return False

    def rules(self) -> None:
        """None: a recorded recipe is computed with the steps it has, by the cells of its frames."""

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        """The case's recipe when it is `{spec_id, content_version}`'s, each of its roots kept
        with the case root with its frame for `resolve`, else `None`."""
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
        """`root` as its stored recipe's record names it. A recipe's roots have no path words
        (`analysis.PlannedRoot`), so `path_words` and `codes` stay `None`."""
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
        """`root` as it is. A case file identifies its frame as it resolves."""
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        assert isinstance(root.source, str)
        return read_canonical_frame((self.case / root.source).read_bytes())


def recorded_facts(case: Path) -> dict[str, str]:
    """The output facts of `case`'s recorded output frame, its variables named over its
    recorded roots."""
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
    """The recorded output facts of `case` and those the runner computes from its roots."""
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
    """Every case under `directory`, in name order."""
    return sorted(path.parent for path in directory.glob(f"*/{CASE_FILE}"))
