"""Join the part files of the services' stores into the snapshot `identity_pilot.py` rehearses.

Run `python -m scripts.identity_assemble PART [PART ...] --out SNAPSHOT.json` in a private
workspace. It opens no store. `dfo_apis.maintenance.identity_parts` defines the part format, and
`datasets-maintenance admin collect-identity-references` writes the apis part.

The snapshot names the release and holds the cutover taxonomy, the working taxonomy and the
aliases packaged with this checkout, so `admin load-id-map` accepts it on an image with the same
cutover files. Each reference takes its definition from the registry, else from a definition row,
else from its own line. A reference with no definition stays in the snapshot, where the
rehearsal holds it.

A reference takes the options its own line states. One that states none takes those apis knows its
pair by: the rendering's name, the dataset version, the file the frame was read from, or a mint
record. One that names no version names the dataset, which is plain. A reference whose pair apis
does not know, or whose version was dropped, is marked `options_unknown`, and the rehearsal holds
it under that reason. The version is then dropped.

A reference to an id recorded at identity version 2 is left out, since it needs no import, and
the inventory counts what is left. The summary printed at the end counts what was left out, the
references held for unknown options, the bucket objects gone before their read, the columns not
searched, and each accepted id with the columns it was found in.

The run refuses, writes nothing and exits 1 when:

- a part does not fit the format, was cut short, or differs from its own counts,
- a source has no count, or two parts count it,
- a part names another release than the packaged cutover taxonomy,
- two references have one key,
- a column's text holds an id that no reference of any part names. Find the key it is stored
  under, and extend that collector. `--accept-unextracted ID` passes one id that is no
  reference, such as an example in a text,
- an accepted id is in no column's text, or a reference names it.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

import dfo_apis.stores.specs.runtime as identity_runtime
from dfo_apis.maintenance.identity_parts import (
    REQUIRED_SOURCES,
    Part,
    PartRefused,
    ReferenceLine,
    read_part,
)
from scripts.identity_pilot import Snapshot

TAXONOMY_DIRECTORY = Path(identity_runtime.__file__).with_name("taxonomy")
_DEFINITION_SOURCES = ("spec_definition", "definition_row")
_RENDERING_SOURCES = ("rendering_name", "version_records", "mint_records")
"""The sources that say what a pair is rendered as, in the order they are asked. A later one is
asked when the earlier ones do not name the pair or do not know its options. The computed names of
files (`Part.rendered`) come after the versions."""


def assemble(
    parts: Sequence[Part],
    *,
    taxonomy: dict[str, Any],
    working_taxonomy: dict[str, Any],
    aliases: dict[str, str],
    accept_unextracted: Collection[str] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The snapshot document of `parts` and a summary of what it holds. The taxonomies are in the
    packaged files' form.

    Raises:
        PartRefused: The parts do not make one snapshot (module docstring).
    """
    release = _one_release(parts, taxonomy["release"])
    _check_sources(parts)
    lines = [line for part in parts for line in part.references]
    if len({line.key for line in lines}) != len(lines):
        raise PartRefused("two references have one key")
    identity_v2 = frozenset().union(*(part.identity_v2 for part in parts))
    accepted = _check_unextracted(
        parts, named={line.spec_id for line in lines} | identity_v2, accepted=accept_unextracted
    )

    definitions: dict[str, dict[str, Any]] = {}
    for source in _DEFINITION_SOURCES:
        for line in lines:
            if line.source == source and line.definition is not None:
                definitions.setdefault(line.spec_id, line.definition)
    renderings: dict[tuple[str, str | None], dict[str, Any] | None] = {}
    for source in _RENDERING_SOURCES:
        for line in lines:
            if line.source == source and line.content_version is not None:
                pair = (line.spec_id, line.content_version)
                # A mint record without options says nothing of its pair.
                first = pair not in renderings and source != "mint_records"
                if first or (line.options and renderings.get(pair) is None):
                    renderings[pair] = line.options
        if source == "version_records":
            for rendered in (rendered for part in parts for rendered in part.rendered):
                pair = (rendered.spec_id, rendered.content_version)
                if renderings.get(pair) is None:
                    renderings[pair] = rendered.options
    kept = [line for line in lines if line.spec_id not in identity_v2]
    references = [_reference(line, definitions, renderings) for line in kept]
    counted = Counter(line.source for line in kept)
    document = {
        "release": release,
        "taxonomy": taxonomy,
        "working_taxonomy": working_taxonomy,
        "aliases": aliases,
        "inventory": {source: counted[source] for source in sorted(REQUIRED_SOURCES)},
        "references": references,
    }
    summary = {
        "release": release,
        "inventory": document["inventory"],
        "identity_v2_left_out": dict(
            Counter(line.source for line in lines if line.spec_id in identity_v2)
        ),
        "other_ids": {
            source: count for part in parts for source, count in part.trailer.other_ids.items()
        },
        "absent": {
            source: reason for part in parts for source, reason in part.trailer.absent.items()
        },
        "without_definition": sum(
            reference["definition"] is None and reference["spec_id"].startswith("spec_")
            for reference in references
        ),
        "options_unknown": dict(
            Counter(ref["source"] for ref in references if ref["options_unknown"])
        ),
        "versions_dropped": sum(line.version_dropped is True for line in kept),
        "accepted_unextracted": accepted,
        "objects": {
            f"{part.header.store}.{prefix}": stated.model_dump()
            for part in parts
            for prefix, stated in part.trailer.objects.items()
        },
        "columns_not_searched": sorted(
            column
            for part in parts
            for column, stated in part.trailer.columns.items()
            if stated.treatment in {"secret", "ungranted"}
        ),
        "groupbys": sum("groupby" in reference["options"] for reference in references),
        "read_at": {
            f"{part.header.store}.{store}": [moment.isoformat() for moment in interval]
            for part in parts
            for store, interval in part.trailer.read_at.items()
        },
    }
    return document, summary


def _reference(
    line: ReferenceLine,
    definitions: dict[str, dict[str, Any]],
    renderings: dict[tuple[str, str | None], dict[str, Any] | None],
) -> dict[str, Any]:
    options = line.options
    if not options and line.content_version is not None:
        # A line that states a plain pair yields to what apis knows the pair by.
        options = renderings.get((line.spec_id, line.content_version), options)
    elif options is None and not line.version_dropped:
        options = {}
    return {
        "key": line.key,
        "source": line.source,
        "spec_id": line.spec_id,
        "definition": definitions.get(line.spec_id, line.definition),
        "options": options or {},
        "options_unknown": options is None,
    }


def _one_release(parts: Sequence[Part], packaged: str) -> str:
    named = {part.header.store: part.header.release for part in parts}
    if set(named.values()) != {packaged}:
        raise PartRefused(f"the parts name releases {named}, and the cutover taxonomy {packaged!r}")
    return packaged


def _check_sources(parts: Sequence[Part]) -> None:
    counted = Counter(source for part in parts for source in part.trailer.counts)
    if missing := REQUIRED_SOURCES - counted.keys():
        raise PartRefused(f"no part counts {sorted(missing)}")
    if repeated := sorted(source for source, times in counted.items() if times > 1):
        raise PartRefused(f"two parts count {repeated}")


def _check_unextracted(
    parts: Sequence[Part], *, named: Collection[str], accepted: Collection[str]
) -> dict[str, list[str]]:
    """The columns each accepted id was found in, by id."""
    unnamed: dict[str, list[str]] = {}
    for part in parts:
        for column, ids in part.trailer.text_ids.items():
            for spec_id in set(ids.unextracted) - set(named):
                unnamed.setdefault(spec_id, []).append(f"{part.header.store}: {column}")
    if left := {spec_id: unnamed[spec_id] for spec_id in sorted(unnamed.keys() - set(accepted))}:
        raise PartRefused(f"text holds ids no reference names: {left}")
    if unused := sorted(set(accepted) - unnamed.keys()):
        raise PartRefused(f"accepted ids that are named, or in no column's text: {unused}")
    return {spec_id: sorted(unnamed[spec_id]) for spec_id in sorted(unnamed)}


def _packaged(name: str) -> Any:
    data = (TAXONOMY_DIRECTORY / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path, nargs="+", metavar="PART")
    parser.add_argument("--out", type=Path, required=True, help="the new snapshot file")
    parser.add_argument(
        "--accept-unextracted",
        action="append",
        default=[],
        metavar="ID",
        help="an id found in a column's text that is no reference; repeat per id",
    )
    args = parser.parse_args(argv)
    cutover, working = identity_runtime.TAXONOMY_FILES
    try:
        parts = []
        for path in args.parts:
            with path.open(encoding="utf-8") as lines:
                parts.append(read_part(lines, name=path.name))
        document, summary = assemble(
            parts,
            taxonomy=_packaged(cutover),
            working_taxonomy=_packaged(working),
            aliases=_packaged("aliases.json"),
            accept_unextracted=args.accept_unextracted,
        )
        Snapshot.model_validate(document)
    except PartRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        reasons = [error["msg"] for error in exc.errors(include_input=False)]
        print(f"refused: identity_pilot does not accept the snapshot: {reasons}", file=sys.stderr)
        return 1
    data = json.dumps(document, sort_keys=True).encode()
    with args.out.open("xb") as file:
        file.write(data)
    print(
        json.dumps({**summary, "snapshot_sha256": hashlib.sha256(data).hexdigest()}, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
