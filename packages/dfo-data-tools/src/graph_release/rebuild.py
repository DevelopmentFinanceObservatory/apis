"""`python -m graph_release.rebuild --source DIR --dest DIR` rebuilds a stored release's DFO layer
with the running code's declarations and code-index export.

It opens the release `DIR/format-<FORMAT>/current.json` names under `--source`, builds the DFO
parts (`build_dfo_parts`) from its platform parts, `DECLARATIONS` and its stored `base_parties`
part, and writes under `--dest` a release root whose pointer names a manifest with the stored
platform parts and the new DFO parts. It reads no mixer and no bucket. Every part file under
`--dest` is a hard link into `--source` except the DFO parts the build changed, which are new
files, so `--source` is never written. The manifest keeps the stored fields, `gates` and
`builder_code_hash` included, apart from `parts` and `declarations_hash`. With unchanged
declarations and export code it is the stored manifest byte for byte, under the stored release
id.

It prints the rebuilt release id. A release the running code cannot open or rebuild raises:
`FileNotFoundError` when `--source` has no pointer of this format, `ReleaseFormatError` for a
release this reader refuses, and `PlatformRefusal` where the declarations refuse the release.
The stored `base_parties` part is reused as it stands, so a newly declared dataset whose
parties neither the release nor that part answers refuses: answering them needs the mixer read
the builder makes (`read_base_parties`).

The eval gate copies this file outside its checkouts and runs it as a script in each tree's own
environment (`scripts/stage_eval_data.py`), so it imports only the DFO layer's functions, and
each app serves the code index its own tree builds.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from graph_release.declarations import DECLARATIONS, Declarations
from graph_release.dfo import build_dfo_parts, dfo_inputs, stage_dfo_parts
from graph_release.format import (
    DFO,
    MANIFESTS_DIR,
    PARTS_DIR,
    Manifest,
    Pointer,
    open_release,
    pointer_path,
)
from graph_release.platform import PlatformParts


def rebuild_dfo_layer(
    source: Path, dest: Path, *, declarations: Declarations = DECLARATIONS
) -> Manifest:
    """Writes under `dest` the release `source`'s pointer names, its DFO layer rebuilt under
    `declarations`, and returns its manifest. See the module docstring.

    Raises `FileExistsError` when `dest` exists and is not empty, and what `open_release`,
    `dfo_inputs` and `build_dfo_parts` raise.
    """
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    parts_dir = dest / PARTS_DIR
    parts_dir.mkdir(parents=True, exist_ok=True)
    for stored in (source / PARTS_DIR).iterdir():
        if not stored.name.endswith(".partial"):
            os.link(stored, parts_dir / stored.name)

    loaded = open_release(source.resolve().as_uri(), local_dir=parts_dir)
    stored_manifest = loaded.manifest
    platform = PlatformParts(
        **{field.name: loaded.tables[field.name] for field in dataclasses.fields(PlatformParts)}
    )
    built = build_dfo_parts(dfo_inputs(platform, declarations), loaded.blobs["base_parties"])
    del platform, loaded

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m graph_release.rebuild")
    parser.add_argument("--source", type=Path, required=True, help="a local release root")
    parser.add_argument("--dest", type=Path, required=True, help="an empty or new directory")
    args = parser.parse_args(argv)
    manifest = rebuild_dfo_layer(args.source, args.dest)
    print(manifest.release_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["main", "rebuild_dfo_layer"]
