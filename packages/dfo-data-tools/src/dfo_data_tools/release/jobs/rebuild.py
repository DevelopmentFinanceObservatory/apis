"""`python -m dfo_data_tools.release.jobs.rebuild --source DIR --dest DIR` rebuilds a stored
release's DFO layer with the running code, never writing `--source`.

The eval gate copies this file and runs it in each checkout (`scripts/stage_eval_data.py`), so it
imports only the DFO layer, the graph client and their errors, and reads every name a tree may lack
with `getattr`.

It exits `GRAPH_UNAVAILABLE_EXIT` when the graph read fails or comes back incomplete.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.origin_catalogue.serving import graph_options as origin_graph
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from dfo_data_tools.release import format as format_module
from dfo_data_tools.release.format import (
    DFO,
    FORMAT,
    MANIFESTS_DIR,
    PARTS_DIR,
    Manifest,
    Pointer,
    ReleaseFormatError,
    open_release,
    pointer_path,
)
from dfo_data_tools.release.parts import declarations as declarations_module
from dfo_data_tools.release.parts import dfo as dfo_module
from dfo_data_tools.release.parts.declarations import DECLARATIONS, Declarations
from dfo_data_tools.release.parts.dfo import (
    MissingBaseParties,
    base_party_ids,
    build_dfo_parts,
    dfo_inputs,
    read_base_parties,
    stage_dfo_parts,
)
from dfo_data_tools.release.parts.platform import PlatformParts

if TYPE_CHECKING:
    from collections.abc import Mapping

GRAPH_UNAVAILABLE_EXIT: Final = 3
GRAPH_BASE_URL_ENV: Final = "DATASETS_GRAPH_BASE_URL"
GRAPH_TOKEN_ENV: Final = "DATASETS_GRAPH_TOKEN"
_GRAPH_TIMEOUT_SECONDS: Final = 120.0
_USER_AGENT: Final = "dfo-graph-release-rebuild"
_GRAPH_ERRORS: Final = (
    GraphReadError,
    GraphCapExceededError,
    MissingBaseParties,
    UpstreamResponseError,
    *filter(None, [getattr(dfo_module, "EntityPopulationOverCeiling", None)]),
)


class RebuildGraph(Protocol):
    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage: ...

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> dict[str, dict[str, tuple[str, ...]] | None]: ...


def rebuild_dfo_layer(
    source: Path,
    dest: Path,
    *,
    graph: RebuildGraph,
    declarations: Declarations = DECLARATIONS,
) -> Manifest:
    """Write under `dest` the release `source` points at, with its DFO layer rebuilt.

    Raises `FileExistsError` when `dest` exists and is not empty.
    """
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    parts_dir = dest / PARTS_DIR
    parts_dir.mkdir(parents=True, exist_ok=True)
    for stored in (source / PARTS_DIR).iterdir():
        if not stored.name.endswith(".partial"):
            os.link(stored, parts_dir / stored.name)

    source_format = source_release_format(source)
    if source_format == FORMAT:
        loaded = open_release(source.resolve().as_uri(), local_dir=parts_dir)
    else:
        print(
            f"dfo_data_tools.release.jobs.rebuild: upgrading the format {source_format} release under "
            f"{source} to format {FORMAT} (UPGRADES_FROM = {source_format})",
            file=sys.stderr,
        )
        loaded = open_release(
            source.resolve().as_uri(), local_dir=parts_dir, format_version=source_format
        )
    stored_manifest = loaded.manifest
    platform = PlatformParts(
        **{field.name: loaded.tables[field.name] for field in dataclasses.fields(PlatformParts)}
    )
    del loaded
    inputs = dfo_inputs(platform, declarations)
    base_parties = read_base_parties(base_party_ids(inputs), graph=graph)
    read_currencies = getattr(dfo_module, "read_national_currency_blob", None)
    if read_currencies is None:
        built = build_dfo_parts(inputs, base_parties)
    else:
        built = build_dfo_parts(inputs, base_parties, read_currencies(graph))
    del platform, inputs

    with tempfile.TemporaryDirectory(dir=dest, prefix=".staging-") as scratch:
        staged = stage_dfo_parts(
            built,
            staging_dir=Path(scratch),
            execution_id=stored_manifest.import_execution_id,
        )
        for part in staged:
            target = parts_dir / part.ref.file_name
            if not target.exists():
                # A rename, so no write reaches a file hard-linked into `source`.
                part.path.replace(target)

    manifest = dataclasses.replace(
        stored_manifest,
        format=FORMAT,
        parts=(
            *(ref for ref in stored_manifest.parts if ref.layer != DFO),
            *(part.ref for part in staged),
        ),
        declarations_hash=declarations.declarations_hash(),
    )
    kept = {ref.file_name for ref in manifest.parts}
    for linked in parts_dir.iterdir():
        if linked.name not in kept:
            linked.unlink()
    (dest / MANIFESTS_DIR).mkdir()
    (dest / MANIFESTS_DIR / f"{manifest.release_id}.json").write_bytes(manifest.to_json())
    pointer = dest / pointer_path(format_version=manifest.format)
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(Pointer(release_id=manifest.release_id).to_json())
    return manifest


def source_release_format(source: Path) -> int:
    """`FORMAT` where `source` has a pointer of it, else `UPGRADES_FROM`.

    Raises `ReleaseFormatError` when it has neither.
    """
    if (source / pointer_path(format_version=FORMAT)).exists():
        return FORMAT
    earlier = getattr(format_module, "UPGRADES_FROM", None)
    if earlier is not None and (source / pointer_path(format_version=earlier)).exists():
        return earlier
    held = sorted(path.parent.name for path in source.glob("format-*/current.json"))
    readable = f"format {FORMAT}" + (f" or, by upgrade, format {earlier}" if earlier else "")
    raise ReleaseFormatError(f"{source} holds no release of {readable}; it holds {held}")


class _GraphClientOptions(TypedDict, total=False):
    duplicate_lone_node_reads: bool


def _graph_client_options() -> _GraphClientOptions:
    from_env = getattr(origin_graph, "duplicate_lone_node_reads_from_env", None)
    if from_env is None:
        return _GraphClientOptions()
    return _GraphClientOptions(
        duplicate_lone_node_reads=from_env(origin_graph.DUPLICATE_LONE_NODE_READS_ENV)
    )


def _running_declarations() -> Declarations:
    """`DECLARATIONS` less the datasets the builder's setting withholds."""
    withhold = getattr(declarations_module, "withhold_setting", None)
    env = getattr(declarations_module, "WITHHOLD_DATASETS_ENV", None)
    if withhold is None or env is None:
        return DECLARATIONS
    return withhold(DECLARATIONS, os.environ.get(env, ""))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dfo_data_tools.release.jobs.rebuild")
    parser.add_argument("--source", type=Path, required=True, help="a local release root")
    parser.add_argument("--dest", type=Path, required=True, help="an empty or new directory")
    args = parser.parse_args(argv)
    if not (base_url := os.environ.get(GRAPH_BASE_URL_ENV)):
        parser.error(f"set {GRAPH_BASE_URL_ENV} to the graph service's API root")
    with GraphClient(
        base_url=base_url,
        token=os.environ.get(GRAPH_TOKEN_ENV) or None,
        timeout=_GRAPH_TIMEOUT_SECONDS,
        user_agent=_USER_AGENT,
        **_graph_client_options(),
    ) as graph:
        try:
            manifest = rebuild_dfo_layer(
                args.source, args.dest, graph=graph, declarations=_running_declarations()
            )
        except _GRAPH_ERRORS as exc:
            print(
                "dfo_data_tools.release.jobs.rebuild: the graph could not answer the base parties or "
                f"national currencies: {exc!r}",
                file=sys.stderr,
            )
            return GRAPH_UNAVAILABLE_EXIT
    print(manifest.release_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "GRAPH_BASE_URL_ENV",
    "GRAPH_TOKEN_ENV",
    "GRAPH_UNAVAILABLE_EXIT",
    "main",
    "rebuild_dfo_layer",
    "source_release_format",
]
