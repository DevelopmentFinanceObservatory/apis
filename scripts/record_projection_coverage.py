"""Record the coverage snapshot the consumer fixture projection compiles scope options over.

`scripts/project_consumer_fixtures.py` projects recorded v1 answers onto v2 answers, and a v2
scope option states its availability from the coverage it compiles over. This script writes
that coverage, `project_consumer_fixtures.PROJECTION_COVERAGE`, from one published graph
release: the release the recordings were made on, named by their `coverage_stamp`.

    uv run python scripts/record_projection_coverage.py --release-id <64 hex> \\
        --repo ai=<checkout> --repo website=<checkout> --repo sdk=<checkout>

It opens the release under `--root` (the dev release bucket by default, read with the
application default credentials) and builds its coverage view. It then projects every
consumer's recordings over that whole view, recording the variables and entities each coverage
read names, and keeps the `series` rows those reads see: a variable's rows with an entity a
read named beside it, and for a variable read over every entity or for presence alone, rows
whose periods together hold every period of its rows on each facet. It keeps the
`observationProperties` edges and the `facets` rows of the kept series. A second projection
over the kept rows must give every consumer's outputs byte for byte, or the script exits 1 and
writes nothing. `snapshot.json` holds the release's id, the time it was read, its import, its
role axes and the providers its code index leaves out of the kept variables, which the coverage
view reads besides the rows.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import project_consumer_fixtures as projector  # noqa: E402

DEV_RELEASE_ROOT = "gs://dfo-dev-graph-release-dev-fin-observatory/"
_PARTS = (*projector.COVERAGE_TABLES, "declarations", "code_index_blocks")
_WORD = (1 << 64) - 1


_PRESENCE_READS = frozenset({"covers"})
"""The `CoverageIndex` methods that read only whether a variable has a row."""


class _RecordingIndex:
    """A coverage index that records what each method call reads: the variables and entities
    of a release's series (`variables`, `entities`) its arguments name, at any depth of a
    collection or dataclass. A presence read (`_PRESENCE_READS`) adds its variables to
    `present`, a read naming entities adds its variables and entities to `placed`, and a read
    naming none adds its variables to `unplaced`, a read over every entity."""

    def __init__(self, index: Any, *, variables: frozenset[str], entities: frozenset[str]) -> None:
        self._index = index
        self._variables = variables
        self._entities = entities
        self.present: set[str] = set()
        self.placed: set[tuple[frozenset[str], frozenset[str]]] = set()
        self.unplaced: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        member = getattr(self._index, name)
        if not callable(member):
            return member

        def call(*args: Any, **kwargs: Any) -> Any:
            named = _strings((args, kwargs))
            variables, entities = named & self._variables, named & self._entities
            if name in _PRESENCE_READS:
                self.present |= variables
            elif entities:
                self.placed.add((frozenset(variables), frozenset(entities)))
            else:
                self.unplaced |= variables
            return member(*args, **kwargs)

        return call

    @property
    def variables(self) -> set[str]:
        """Every variable a read named."""
        return self.present | self.unplaced | {v for vs, _ in self.placed for v in vs}


def _strings(value: Any) -> set[str]:
    """The strings in `value`, at any depth of a collection or dataclass."""
    found: set[str] = set()
    stack, seen = [value], set()
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.add(item)
        elif id(item) in seen:
            continue
        elif isinstance(item, Mapping):
            seen.add(id(item))
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            seen.add(id(item))
            stack.extend(item)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            seen.add(id(item))
            stack.extend(getattr(item, f.name) for f in dataclasses.fields(item))
    return found


def _outputs(
    coverage: Any, *, names: Sequence[str], repos: Mapping[str, str]
) -> dict[str, dict[str, bytes]]:
    """Every consumer's outputs projected over `coverage`."""
    spec = projector.DEFAULT_MANIFEST
    with projector.bound_build(projector.DEFAULT_CATALOGUE, coverage=coverage) as build:
        return {
            name: projector._outputs(name, spec, repos=repos, refs={}, build=build)
            for name in names
        }


def _unique(table: Any, column: str) -> frozenset[str]:
    import pyarrow as pa
    import pyarrow.compute as pc

    return frozenset(v for v in pc.unique(table[column].cast(pa.string())).to_pylist() if v)


def _kept_series(series: Any, recording: _RecordingIndex) -> Any:
    """The rows of `series` the reads `recording` holds see: each row of a variable with an
    entity a read named beside it, and for each facet of a variable read over every entity or
    for presence alone, rows whose periods together hold every period of its rows."""
    import pyarrow as pa
    import pyarrow.compute as pc

    from dfo_data_tools.release.format import MASK_WORDS

    def among(column: str, values: Collection[str]) -> Any:
        found = pc.is_in(series[column].cast(pa.string()), pa.array(sorted(values), pa.string()))
        return pc.fill_null(found, False)

    placed = pa.array([False] * series.num_rows)
    for variables, entities in recording.placed:
        placed = pc.or_(
            placed,
            pc.and_(
                among("variable_measured", variables),
                pc.or_(among("entity1", entities), among("entity2", entities)),
            ),
        )
    rows = set(pc.indices_nonzero(placed).to_pylist())
    covered = among("variable_measured", recording.unplaced | recording.present)
    candidates = pc.indices_nonzero(covered)
    words = [f"period_mask_{n}" for n in range(MASK_WORDS)]
    masks = series.select(["variable_measured", "facet_id", *words]).take(candidates)
    held: dict[tuple[str, str], int] = {}
    keys = zip(
        masks["variable_measured"].cast(pa.string()).to_pylist(),
        masks["facet_id"].cast(pa.string()).to_pylist(),
        *(masks[column].to_pylist() for column in words),
        strict=True,
    )
    by_periods = sorted(
        zip(candidates.to_pylist(), keys, strict=True),
        key=lambda row: -sum(int(word).bit_count() for word in row[1][2:]),
    )
    for row, (variable, facet, *mask) in by_periods:
        periods = sum((word & _WORD) << (64 * n) for n, word in enumerate(mask))
        before = held.get((variable, facet))
        if before is None or periods & ~before:
            held[(variable, facet)] = (before or 0) | periods
            rows.add(row)
    return series.take(pa.array(sorted(rows), pa.int64()))


@contextmanager
def _opened(root: str, release_id: str, local_dir: Path | None) -> Generator[Any]:
    from dfo_data_tools.release.format import open_release

    if local_dir is not None:
        yield open_release(root, local_dir=local_dir, release_id=release_id, parts=_PARTS)
        return
    with tempfile.TemporaryDirectory() as scratch:
        yield open_release(root, local_dir=Path(scratch), release_id=release_id, parts=_PARTS)


def record(
    *,
    root: str,
    release_id: str,
    out: Path,
    repos: Mapping[str, str],
    names: Sequence[str],
    local_dir: Path | None = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Write the snapshot of release `release_id` under `root` to `out` for consumers
    `names`, or exit 1 writing nothing when the kept rows project differently."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from dfo_data_tools.indexes.code_index.views.donor_classes import provenance_exclusions
    from dfo_data_tools.release.serving.views import (
        code_indexes_view_build,
        coverage_view_build,
        declared_role_axes,
    )

    projector._engine()
    with _opened(root, release_id, local_dir) as loaded:
        code_index, _ = code_indexes_view_build(loaded)()
        whole = coverage_view_build(loaded, code_index=code_index)()
        manifest = loaded.manifest
        meta: dict[str, Any] = {
            "release_id": manifest.release_id,
            "read_timestamp": manifest.read_timestamp,
            "import_execution_id": manifest.import_execution_id,
            "import_completed_at": manifest.import_completed_at,
            "role_axes": dict(declared_role_axes(loaded.blobs["declarations"])),
        }
        series = loaded.tables["series"]
        recording = _RecordingIndex(
            whole,
            variables=_unique(series, "variable_measured"),
            entities=_unique(series, "entity1") | _unique(series, "entity2"),
        )
        expected = _outputs(projector.coverage_snapshot(recording, meta), names=names, repos=repos)
        read = pa.array(sorted(recording.variables), pa.string())
        kept = {
            "series": _kept_series(series, recording),
            "edges": (edges := loaded.tables["edges"]).filter(
                pc.and_(
                    pc.equal(edges["predicate"].cast(pa.string()), "observationProperties"),
                    pc.is_in(edges["subject_id"].cast(pa.string()), read),
                )
            ),
        }
        facet_ids = pc.unique(kept["series"]["facet_id"].cast(pa.string()))
        facets = loaded.tables["facets"]
        kept["facets"] = facets.filter(pc.is_in(facets["facet_id"].cast(pa.string()), facet_ids))
        kept = {name: table.combine_chunks() for name, table in kept.items()}
        meta["exclusions"] = {
            provenance: {"donors": held["donors"], "variables": held_variables}
            for provenance, held in provenance_exclusions(code_index).items()
            if (held_variables := [v for v in held["variables"] if v in recording.variables])
        }
        meta["rows"] = {name: table.num_rows for name, table in kept.items()}

    with tempfile.TemporaryDirectory() as scratch:
        staged = Path(scratch)
        for name, table in kept.items():
            pq.write_table(table, staged / f"{name}.parquet", compression="zstd")
        (staged / "snapshot.json").write_text(
            json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        actual = _outputs(projector.projection_coverage(staged), names=names, repos=repos)
        differing = sorted(
            f"{name}/{file}"
            for name in names
            for file in expected[name].keys() | actual[name].keys()
            if expected[name].get(file) != actual[name].get(file)
        )
        if differing:
            echo(f"{len(differing)} outputs differ over the kept rows:")
            echo("\n".join(f"  {line}" for line in differing))
            return 1
        out.mkdir(parents=True, exist_ok=True)
        for path in staged.iterdir():
            (out / path.name).write_bytes(path.read_bytes())
    echo(
        ", ".join(f"{name} {n} rows" for name, n in meta["rows"].items())
        + f" of release {meta['release_id']}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release-id", required=True, help="the release to record")
    parser.add_argument("--root", default=DEV_RELEASE_ROOT, help="the release root URI")
    parser.add_argument("--local-dir", type=Path, help="where parts are kept between runs")
    parser.add_argument("--out", type=Path, default=projector.PROJECTION_COVERAGE)
    parser.add_argument("--repo", action="append", help="NAME=PATH: a consumer repo's checkout")
    parser.add_argument("--consumer", action="append", help="consumers to read (default: all)")
    args = parser.parse_args(argv)
    repos = {"apis": str(REPO_ROOT), **projector._pairs(args.repo, "--repo")}
    names = args.consumer or sorted(projector.DEFAULT_MANIFEST["consumers"])
    return record(
        root=args.root,
        release_id=args.release_id,
        out=args.out,
        repos=repos,
        names=names,
        local_dir=args.local_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
