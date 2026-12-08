#!/usr/bin/env python3
"""Stage the deployed graph release and origin catalogue build for the paired eval, and rebuild
the release's DFO layer in each tree.

``--head`` and ``--base`` name dfo-apis trees with synced environments. The script asks each
tree, through its own environment, for ``dfo_data_tools.indexes.origin_catalogue.tables.schema.FORMAT_ROOT`` and
``dfo_data_tools.release.format.FORMAT``, so a base and a head on different artifact formats each get
the root and release format they read. For every distinct root it reads the deployed
``current.json``, copies the one build that pointer names, and writes the pointer beside it.
For every distinct release format it copies the release ``format-<FORMAT>/current.json``
names, with its manifest and parts, and writes that pointer beside them; a part two formats
name is copied once. Where no release of a format is deployed and a tree reading it declares
``dfo_data_tools.release.format.UPGRADES_FROM``, it copies the deployed release of that earlier format
instead, says so on stderr, and that tree's rebuild upgrades it to its own format; a format
no tree declares an upgrade for exits 3.

Each tree then rebuilds the staged release's DFO layer, writing ``graph-release-head`` and
``graph-release-base`` beside it: the deployed platform parts, hard-linked, and the DFO parts
(declarations, code index, base parties, entity records) that tree's declarations, base-party read and
code-index export build. Each tree reads its base parties from the graph at
``DATASETS_GRAPH_BASE_URL``, with ``DATASETS_GRAPH_TOKEN`` if set, as its builder does, so a
tree that reads other arcs for its base parties is measured on its own read. The rebuild runs
head's ``dfo_data_tools/release/jobs/rebuild.py``, copied to ``<dest>/rebuild-runner`` and run as a script in
each tree's own environment, so only the orchestration is head's and a base that predates
``dfo_data_tools.release.jobs.rebuild`` still rebuilds with its own DFO code. Each app so serves the code
index its own tree builds.

It prints ``GRAPH_RELEASE_URI=file://...`` (head's rebuilt release, for the head app and the
driver), ``BASE_GRAPH_RELEASE_URI=file://...`` (base's) and ``ORIGIN_CATALOGUE_URI=file://...``,
ready to append to ``$GITHUB_ENV``. The sources default to ``GRAPH_RELEASE_URI`` and
``ORIGIN_CATALOGUE_URI``, so a shell that already points at the deployed buckets stages them
with no flags. It exits 3 when a root or a release format has no pointer, when a pointer names
a build with no objects, when the graph cannot answer either tree's base parties, or when the
base tree cannot rebuild the DFO layer, and 4 when the head tree cannot for any other reason.
It exits 2 when ``DATASETS_GRAPH_BASE_URL`` is unset. A tree that cannot rebuild never falls
back to the deployed DFO layer.

Usage:
    uv run python scripts/stage_eval_data.py --head . --base ../base --dest staged
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from dfo_data_tools.indexes.binding.release import URI_ENV_VAR as RELEASE_ENV
from dfo_data_tools.platform.publication import POINTER_FILE, VERSIONS_PREFIX
from dfo_data_tools.platform.publication.uri import (
    download_uri_to_path,
    join_uri,
    list_uri_object_times,
    read_uri_bytes,
)
from dfo_data_tools.release.format import (
    MANIFESTS_DIR,
    PARTS_DIR,
    manifest_uri,
    pointer_path,
    pointer_uri,
    read_pointer,
)
from dfo_data_tools.release.jobs import rebuild as rebuild_module

CATALOGUE_ENV = "ORIGIN_CATALOGUE_URI"
BASE_RELEASE_ENV = f"BASE_{RELEASE_ENV}"

# The probes run against trees from before and after the data-tools layout, so each imports
# the data-tools layout first and the earlier top-level layout second.
_ROOT_PROGRAM = """\
try:
    from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
except ModuleNotFoundError as exc:
    if exc.name != "dfo_data_tools":
        raise
    from origin_catalogue.schema import FORMAT_ROOT
print(FORMAT_ROOT)
"""
_FORMAT_PROGRAM = """\
try:
    from dfo_data_tools.release.format import FORMAT
except ModuleNotFoundError as exc:
    if exc.name != "dfo_data_tools":
        raise
    from graph_release.format import FORMAT
print(FORMAT)
"""
_UPGRADE_PROGRAM = """\
try:
    from dfo_data_tools.release import format
except ModuleNotFoundError as exc:
    if exc.name != "dfo_data_tools":
        raise
    from graph_release import format
print(getattr(format, "UPGRADES_FROM", None) or "")
"""


class MissingRootError(Exception):
    """A deployed root or the release has no pointer, or a pointer names a build with no
    objects."""


class RebuildFailedError(Exception):
    """A tree's ``python -m dfo_data_tools.release.jobs.rebuild`` failed. ``tree`` is ``head`` or ``base``;
    ``graph_unavailable`` is true when the graph could not answer the tree's base parties."""

    def __init__(self, tree: str, message: str, *, graph_unavailable: bool) -> None:
        super().__init__(message)
        self.tree = tree
        self.graph_unavailable = graph_unavailable


def checkout_catalogue_root(checkout: Path) -> str:
    """Ask ``checkout``'s own environment which origin catalogue format root its code reads.

    Raises:
        subprocess.CalledProcessError: the checkout's environment cannot import the schema.
    """
    return subprocess.run(
        ["uv", "run", "--no-sync", "python", "-c", _ROOT_PROGRAM],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def checkout_release_format(checkout: Path) -> int:
    """Ask ``checkout``'s own environment which graph release format its code reads.

    Raises:
        subprocess.CalledProcessError: the checkout's environment cannot import the format.
    """
    return int(
        subprocess.run(
            ["uv", "run", "--no-sync", "python", "-c", _FORMAT_PROGRAM],
            cwd=checkout,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )


def checkout_release_upgrade(checkout: Path) -> int | None:
    """Ask ``checkout``'s own environment which earlier release format its rebuild upgrades
    (``dfo_data_tools.release.format.UPGRADES_FROM``), ``None`` where it declares none or its code
    predates the declaration.

    Raises:
        subprocess.CalledProcessError: the checkout's environment cannot import the format.
    """
    declared = subprocess.run(
        ["uv", "run", "--no-sync", "python", "-c", _UPGRADE_PROGRAM],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return int(declared) if declared else None


RUNNER_FILE = "graph_release_rebuild.py"


def copy_rebuild_runner(directory: Path) -> Path:
    """Copy this tree's ``dfo_data_tools/release/jobs/rebuild.py`` into ``directory``, outside every checkout,
    as ``RUNNER_FILE``, and return its path. Run as a script, it imports the DFO layer
    (``dfo_data_tools.release.parts.dfo``, the declarations and the code-index export) from whichever
    environment runs it, so a tree whose code predates ``dfo_data_tools.release.jobs.rebuild`` still
    rebuilds with its own DFO code."""
    directory.mkdir(parents=True, exist_ok=True)
    runner = directory / RUNNER_FILE
    shutil.copyfile(rebuild_module.__file__, runner)
    return runner


def checkout_rebuild(checkout: Path, source: Path, dest: Path, *, runner: Path) -> str:
    """Rebuild the DFO layer of the release under ``source`` into ``dest`` by running
    ``runner`` (``copy_rebuild_runner``) in ``checkout``'s own environment, so the DFO code is
    the checkout's own, and return the rebuilt release id. Its log reaches this process's
    stderr.

    Raises:
        subprocess.CalledProcessError: the checkout cannot rebuild the release, as when its
            DFO functions do not fit the runner, with return code
            ``rebuild_module.GRAPH_UNAVAILABLE_EXIT`` when the graph cannot answer its base
            parties.
    """
    return subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(runner.resolve()),
            "--source",
            str(source.resolve()),
            "--dest",
            str(dest.resolve()),
        ],
        cwd=checkout,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()


def stage_root(source_uri: str, root: str, dest: Path) -> str:
    """Copy the build ``<source_uri>/<root>/current.json`` names into ``dest/<root>``.

    Returns the staged build id.

    Raises:
        MissingRootError: the root has no pointer, or the build it names has no objects.
    """
    source_root = join_uri(source_uri, root)
    try:
        pointer = read_uri_bytes(join_uri(source_root, POINTER_FILE))
    except FileNotFoundError as exc:
        raise MissingRootError(f"no {POINTER_FILE} at {source_root}") from exc
    # The pointer names its build directory by `build_id`; its other fields stay as published.
    build_id = json.loads(pointer)["build_id"]
    build_uri = join_uri(source_root, VERSIONS_PREFIX, build_id)
    objects = sorted(list_uri_object_times(build_uri))
    if not objects:
        raise MissingRootError(f"{POINTER_FILE} at {source_root} names {build_id}, which is empty")
    build_dir = dest / root / VERSIONS_PREFIX / build_id
    for name in objects:
        target = build_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(read_uri_bytes(join_uri(build_uri, name)))
    (dest / root / POINTER_FILE).write_bytes(pointer)
    return build_id


def _part_file_names(manifest: bytes, pointer: str) -> list[str]:
    """The part file names, ``<sha256><suffix>``, the release ``manifest`` lists. Only those two
    fields of each entry are read, since every release format names its parts by them.

    Raises:
        MissingRootError: the manifest ``pointer`` names does not list its parts so.
    """
    try:
        return [f"{entry['sha256']}{entry['suffix']}" for entry in json.loads(manifest)["parts"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise MissingRootError(f"the manifest {pointer} names lists no readable parts") from exc


def stage_release(source_uri: str, dest: Path, *, format_version: int) -> str:
    """Copy the release ``format-<format_version>/current.json`` names under ``source_uri``,
    its manifest and every part the manifest lists into ``dest``, and the pointer beside
    them. A manifest or part already in ``dest`` is left as copied.

    The manifest is read as plain JSON, so a manifest of any release format reads, and each
    part is named by its ``sha256`` and ``suffix``.

    Returns the staged release id.

    Raises:
        MissingRootError: no release of that format is published under ``source_uri``, or its
            manifest does not name its parts.
    """
    pointer = read_pointer(source_uri, format_version=format_version)
    if pointer is None:
        raise MissingRootError(
            f"no release pointer at {pointer_uri(source_uri, format_version=format_version)}"
        )
    manifest = read_uri_bytes(manifest_uri(source_uri, pointer.release_id))
    (dest / PARTS_DIR).mkdir(parents=True, exist_ok=True)
    for file_name in _part_file_names(
        manifest, pointer_uri(source_uri, format_version=format_version)
    ):
        target = dest / PARTS_DIR / file_name
        if not target.exists():
            download_uri_to_path(join_uri(source_uri, PARTS_DIR, file_name), target)
    (dest / MANIFESTS_DIR).mkdir(parents=True, exist_ok=True)
    (dest / MANIFESTS_DIR / f"{pointer.release_id}.json").write_bytes(manifest)
    pointer_file = dest / pointer_path(format_version=format_version)
    pointer_file.parent.mkdir(parents=True, exist_ok=True)
    pointer_file.write_bytes(pointer.to_json())
    return pointer.release_id


def stage(
    *,
    head: Path,
    base: Path,
    release_uri: str,
    catalogue_uri: str,
    dest: Path,
    root_of: Callable[[Path], str],
    format_of: Callable[[Path], int],
    upgrade_of: Callable[[Path], int | None],
    rebuild: Callable[[Path, Path, Path], str],
) -> dict[str, str]:
    """Stage the graph release of every format and every catalogue root the trees read,
    rebuild the release's DFO layer in each tree, and return the environment that reads them.

    The deployed releases stage under ``dest/graph-release``, each tree's rebuild under
    ``dest/graph-release-<tree>``, and the catalogue under ``dest/origin-catalogue``. A
    format or root two trees share is copied once. Where no release of a tree's format is
    deployed, the deployed release of the earlier format the tree declares it upgrades
    (``upgrade_of``) stages in its place.

    Raises:
        MissingRootError: see ``stage_root`` and ``stage_release``, and a format with no
            deployed release that no tree reading it declares an upgrade for.
        RebuildFailedError: a tree's ``rebuild`` failed.
    """
    trees = {"head": head, "base": base}
    release_dir = dest / "graph-release"
    formats = {tree: format_of(checkout) for tree, checkout in trees.items()}
    for format_version in sorted(set(formats.values())):
        try:
            release_id = stage_release(release_uri, release_dir, format_version=format_version)
        except MissingRootError:
            readers = [tree for tree, read in formats.items() if read == format_version]
            declared = {upgrade_of(trees[tree]) for tree in readers} - {None}
            if len(declared) != 1:
                raise
            (earlier,) = declared
            release_id = stage_release(release_uri, release_dir, format_version=earlier)
            print(
                f"no format {format_version} release is deployed at {release_uri}: staged format "
                f"{earlier} release {release_id}, which {' and '.join(readers)} upgrade "
                f"(UPGRADES_FROM = {earlier})",
                file=sys.stderr,
            )
            continue
        print(f"staged {release_uri} format {format_version} release {release_id}", file=sys.stderr)

    catalogue_dir = dest / "origin-catalogue"
    for root in sorted({root_of(checkout) for checkout in trees.values()}):
        build_id = stage_root(catalogue_uri, root, catalogue_dir)
        print(f"staged {join_uri(catalogue_uri, root)} build {build_id}", file=sys.stderr)

    env: dict[str, str] = {}
    for tree, checkout in trees.items():
        rebuilt_dir = dest / f"graph-release-{tree}"
        try:
            release_id = rebuild(checkout, release_dir, rebuilt_dir)
        except subprocess.CalledProcessError as exc:
            unavailable = exc.returncode == rebuild_module.GRAPH_UNAVAILABLE_EXIT
            cause = "the graph could not answer its base parties" if unavailable else "see its log"
            raise RebuildFailedError(
                tree,
                f"the {tree} tree at {checkout} could not rebuild the DFO layer of the staged "
                f"release (exit {exc.returncode}): {cause}",
                graph_unavailable=unavailable,
            ) from exc
        print(f"rebuilt the DFO layer with {tree}'s code: release {release_id}", file=sys.stderr)
        env[RELEASE_ENV if tree == "head" else BASE_RELEASE_ENV] = rebuilt_dir.resolve().as_uri()
    env[CATALOGUE_ENV] = catalogue_dir.resolve().as_uri()
    return env


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--head", type=Path, required=True, help="the head tree")
    parser.add_argument("--base", type=Path, required=True, help="the base tree")
    parser.add_argument("--dest", type=Path, required=True, help="the local directory to fill")
    parser.add_argument(
        "--release-uri",
        default=os.environ.get(RELEASE_ENV),
        help=f"the deployed graph release URI (default: ${RELEASE_ENV})",
    )
    parser.add_argument(
        "--catalogue-uri",
        default=os.environ.get(CATALOGUE_ENV),
        help=f"the deployed origin catalogue base URI (default: ${CATALOGUE_ENV})",
    )
    args = parser.parse_args(argv)
    if not (args.release_uri and args.catalogue_uri):
        parser.error(f"set --release-uri and --catalogue-uri, or {RELEASE_ENV} and {CATALOGUE_ENV}")
    if not os.environ.get(rebuild_module.GRAPH_BASE_URL_ENV):
        parser.error(
            f"set {rebuild_module.GRAPH_BASE_URL_ENV}: each tree reads its base parties from the graph"
        )
    try:
        env = stage(
            head=args.head,
            base=args.base,
            release_uri=args.release_uri,
            catalogue_uri=args.catalogue_uri,
            dest=args.dest,
            root_of=checkout_catalogue_root,
            format_of=checkout_release_format,
            upgrade_of=checkout_release_upgrade,
            rebuild=partial(
                checkout_rebuild, runner=copy_rebuild_runner(args.dest / "rebuild-runner")
            ),
        )
    except MissingRootError as exc:
        print(f"stage_eval_data: {exc}", file=sys.stderr)
        return 3
    except RebuildFailedError as exc:
        print(f"stage_eval_data: {exc}", file=sys.stderr)
        return 4 if exc.tree == "head" and not exc.graph_unavailable else 3
    for name, uri in env.items():
        print(f"{name}={uri}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
