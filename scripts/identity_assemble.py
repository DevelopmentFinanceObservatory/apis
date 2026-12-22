"""Join the part files of the services' stores into the snapshot `identity_pilot.py` rehearses.

Run `python -m scripts.identity_assemble PART [PART ...] --out SNAPSHOT.json` in a private
workspace. It opens no store. `dfo_apis.maintenance.identity_parts` defines the part format, and
`datasets-maintenance admin collect-identity-references` writes the apis part.

The snapshot names the release and holds the cutover taxonomy, the working taxonomy and the
aliases packaged with this checkout, so `admin load-id-map` accepts it on an image with the same
cutover files. Each reference takes its definition from the registry, else from a definition row,
else from any reference's line whose document hashes to the id. `admin load-id-map` reads the
registry alone and refuses the other ids as `source_missing`, so the summary lists them. A
reference with no definition stays in the snapshot, where the rehearsal holds it.

A reference takes the options its own line states. One that states none takes those apis knows its
pair by: the rendering's name, the dataset version, the file the frame was read from, or a mint
record. One that names no version names the dataset, which is plain. A reference whose pair apis
does not know, or whose version was dropped, is marked `options_unknown`. The rehearsal neither
holds nor publishes it, and it leaves the other references to its id alone. The summary lists each
such id and version. The map proves the dataset of an old id and not the version beside it, so
whatever rewrites stored pairs must not treat the listed ones as plain. The snapshot itself has no
versions, and counts those its grouped references name (`grouped_versions`). The summary also lists each id that gets no mapping because every reference to it is
grouped, cut or of unknown options (`no_bare_reference`).

Some findings do not stop the run. The summary gives them under `reported_without_stopping`, each
with the count of its distinct ids and versions, and the run prints a line for each to stderr:

- `cached_only`: what only cached answers hold. The answers expire within 168 hours, and the
  summary gives the latest expiry.
- `unnamed_frames`: the frame objects no reference names. apis has no record of the id, or none
  of it at that version, so it cannot serve what the name states. The list is no list of files to delete, since a derived frame's object can hold
  the only copy of its op-spec. A pair whose id is recorded at identity version 2 is left out.
- `usage_log`: what no reference names in the website's usage log, and the ids the log holds,
  repeats included (`references`).
- `identity_v2_versions`: see the refusal of a version below.
- `computed_frames`: the digests of computed frames the apis collector left out of its search, by
  column. They have the form of a dataset version and name none.
- `definitions_withheld`: the ids whose definition a collector withheld, and apart from them those
  that no part defines (`undefined`), which the rehearsal holds.
- `gone_objects`: the records of `ai`'s bucket that were listed and then missing at their read,
  with the ids and versions in their names. No lifecycle rule deletes from that bucket.
- `absent`: the sources whose table the database lacks, with the known reason
  (`identity_parts.CAN_BE_ABSENT`). The snapshot has them too, beside the inventory that counts
  each as 0.
- `uncreated`: the tables the apis databases do not have yet, each with the reason. The part states
  one only when the store's record of migrations stops before the one that creates it
  (`identity_parts.CREATED_BY`). A source that also reads other tables is counted from those.
- `unlisted`: the tables the apis databases have that no migration leaves there. Their columns were
  searched.

The summary also names the stores that no collector reads (`not_read`), and the run prints a line
for each. It gives the share of each database's or bucket's ids that the Datasets database has
recorded (`store_shares`), and prints it to stderr whether or not the run is refused.

A reference to an id recorded at identity version 2 is left out, since it needs no import, and
the inventory counts what is left. The summary printed at the end counts what was left out, the
retired collections, the bucket objects, the columns not searched with the
reason of each, and each accepted id with the columns it was found in.

The run refuses, writes nothing and exits 1 when:

- a part does not fit the format, was cut short, or differs from its own counts,
- a source has no count, or two parts count it,
- a part states a source absent that is none of `identity_parts.CAN_BE_ABSENT`, or lists its table,
- a database or bucket of a part gives no reference, or the Datasets database has recorded fewer
  than half of its distinct ids. Both are what a collector pointed at the wrong one gives. Two
  environments can share an id, since it is a hash of its definition, so one known id proves
  little. `--accept-store STORE.DATABASE` passes one, named as the refusal names it. A store of
  one or two ids passes with one known id, so read its share (below),
- a part names another release than the packaged cutover taxonomy,
- two references have one key,
- a column's text holds an id that no reference of any part names. Find the key it is stored
  under, and extend that collector. `--accept-unextracted ID` passes one id that is no
  reference, such as an example in a text,
- a column's text holds a version that no reference of any part names. It is given as
  `<id>@<version>` where the text has the id before it, and a reference names it only when it has
  both. `--accept-unextracted-version VALUE` passes one, by the value the refusal gives.
  The refusal names each store and column that holds it, and the acceptance covers them all. A
  version whose id is recorded at identity version 2 passes, and so does a version of an identity
  version 2 dataset after another id. The summary lists both (`identity_v2_versions`), since the
  text can put a version after an id that is not its own,
- an accepted id or version is in no column's text, or a reference names it,
- a column is `ungranted` and is none of `identity_parts.UNGRANTED`, which hold the names and
  checksums of migration files. `--accept-ungranted STORE.COLUMN` passes one, named as the refusal names it,
- a row names something that is no `spec_`, `ops_` or `col_` id. A part holds no such value, since
  it can be any text, so `--accept-other-ids SOURCE=COUNT` passes the count of one source,
- a reference is `options_unknown`. The refusal names each pair with its sources.
  `--accept-options-unknown COUNT` passes exactly that many,
- no version 1 reference is left, so there is nothing to import. An environment whose every
  dataset is at identity version 2 ends here.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dfo_spec_kit import identity
from pydantic import ValidationError

import dfo_apis.stores.specs.runtime as identity_runtime
from dfo_apis.datasets.identities.id_map import names_bare_id
from dfo_apis.maintenance.identity_parts import (
    CAN_BE_ABSENT,
    NOT_READ,
    REQUIRED_SOURCES,
    UNGRANTED,
    Part,
    PartRefused,
    ReferenceLine,
    read_part,
    uncreated_reason,
)
from dfo_data_tools.description.records.stored import VERSION_ID_PATTERN
from scripts.identity_pilot import Reference, Snapshot

TAXONOMY_DIRECTORY = Path(identity_runtime.__file__).with_name("taxonomy")
_VERSION_ID = re.compile(VERSION_ID_PATTERN)
_MINTING = ("groupby", "without_party_totals")
"""The options that make another dataset version."""
_DEFINITION_SOURCES = ("spec_definition", "definition_row")
_RECORDING_SOURCES = frozenset({"spec_registry", "definition_row", "version_records", "v2_version"})
"""The sources of the Datasets database that record an id when apis defines or builds it."""
_RENDERING_SOURCES = ("rendering_name", "version_records", "v2_version", "mint_records")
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
    accept_unextracted_versions: Collection[str] = (),
    accept_other_ids: Mapping[str, int] | None = None,
    accept_options_unknown: int = 0,
    accept_ungranted: Collection[str] = (),
    accept_stores: Collection[str] = (),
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
    named = {line.spec_id for line in lines} | identity_v2
    accepted = _check_unextracted(parts, named=named, accepted=accept_unextracted)
    named_versions = _named_versions(lines)
    accepted_versions, identity_v2_versions = _check_versions(
        parts,
        named=named_versions,
        identity_v2=identity_v2,
        accepted=accept_unextracted_versions,
    )
    not_searched = _check_ungranted(parts, accepted=accept_ungranted)

    other_ids = {
        source: count for part in parts for source, count in part.trailer.other_ids.items()
    }
    if other_ids != (accept_other_ids or {}):
        raise PartRefused(
            f"rows that name no spec_, ops_ or col_ id: {other_ids}, "
            f"and accepted: {dict(accept_other_ids or {})}"
        )

    definitions: dict[str, dict[str, Any]] = {}
    for source in _DEFINITION_SOURCES:
        for line in lines:
            if line.source == source and line.definition is not None:
                definitions.setdefault(line.spec_id, line.definition)
    for line in lines:
        if line.spec_id not in definitions and _defines(line):
            definitions[line.spec_id] = line.definition or {}
    registered = {line.spec_id for line in lines if line.source == "spec_definition"}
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
    derived = {
        (line.spec_id, line.content_version)
        for line in lines
        if line.source == "version_records" and line.options is None
    }
    for line in lines:
        # A grouped or cut version whose own files record no option is what its named rendering is.
        pair = (line.spec_id, line.dataset_version)
        if pair in derived and renderings.get(pair) is None and line.options:
            minting = {name: line.options[name] for name in _MINTING if name in line.options}
            renderings[pair] = minting or None
    kept = [line for line in lines if line.spec_id not in identity_v2]
    references = [_reference(line, definitions, renderings) for line in kept]
    counted = Counter(line.source for line in kept)
    unknown = [line for line, ref in zip(kept, references, strict=True) if ref["options_unknown"]]
    by_pair: dict[tuple[str, str | None], Counter[str]] = {}
    for line in unknown:
        by_pair.setdefault((line.spec_id, line.content_version), Counter())[line.source] += 1
    unknown_pairs = [
        {
            "spec_id": spec_id,
            "content_version": version,
            "references": sources.total(),
            "sources": dict(sorted(sources.items())),
        }
        for (spec_id, version), sources in sorted(
            by_pair.items(), key=lambda item: (item[0][0], item[0][1] or "")
        )
    ]
    if len(unknown) != accept_options_unknown:
        raise PartRefused(
            f"{len(unknown)} references have unknown options and {accept_options_unknown} are "
            f"accepted: {unknown_pairs}. No version record, rendering name or mint record of apis "
            "states these pairs' options. Check that the apis part read this environment's "
            "databases and ai bucket, and look a pair up in the sources named. "
            f"--accept-options-unknown {len(unknown)} leaves these references out of the map"
        )
    if not references:
        raise PartRefused(
            f"no version 1 reference is left. {len(lines)} references were read, and the id of "
            "each is recorded at identity version 2, so nothing needs an import and no snapshot is "
            "written"
        )
    accepted_stores = _check_stores(parts, accepted=accept_stores)
    document = {
        "release": release,
        "taxonomy": taxonomy,
        "working_taxonomy": working_taxonomy,
        "aliases": aliases,
        "inventory": {source: counted[source] for source in sorted(REQUIRED_SOURCES)},
        "absent": _absent(parts)["sources"],
        "references": references,
        "grouped_versions": _grouped_versions(kept, references),
    }
    summary = {
        "release": release,
        "inventory": document["inventory"],
        "identity_v2_left_out": dict(
            Counter(line.source for line in lines if line.spec_id in identity_v2)
        ),
        "collections": {
            source: count for part in parts for source, count in part.trailer.collections.items()
        },
        "other_ids": other_ids,
        "defined_outside_registry": _outside_registry(kept, definitions, registered),
        "without_definition": sum(
            reference["definition"] is None and reference["spec_id"].startswith("spec_")
            for reference in references
        ),
        "options_unknown": {
            "count": len(unknown),
            "by_source": dict(Counter(line.source for line in unknown)),
            "pairs": unknown_pairs,
        },
        "no_bare_reference": _no_bare_reference(references),
        "versions_dropped": sum(line.version_dropped is True for line in kept),
        "store_shares": store_shares(parts),
        "accepted_stores": accepted_stores,
        "accepted_unextracted": accepted,
        "accepted_unextracted_versions": accepted_versions,
        "reported_without_stopping": {
            "cached_only": _cached_only(
                parts, known=named | accepted.keys() | named_versions | accepted_versions.keys()
            ),
            "unnamed_frames": _unnamed_frames(
                parts, named=named | named_versions, identity_v2=identity_v2
            ),
            "usage_log": _usage_log(parts, named=named | named_versions),
            "identity_v2_versions": {
                "count": len(identity_v2_versions),
                "versions": identity_v2_versions,
            },
            "computed_frames": _computed_frames(parts),
            "definitions_withheld": _withheld(parts, definitions, identity_v2=identity_v2),
            "gone_objects": _gone_objects(parts),
            "absent": _absent(parts),
            "uncreated": _uncreated(parts),
            "unlisted": _unlisted(parts),
        },
        "not_read": dict(NOT_READ),
        "objects": {
            f"{part.header.store}.{prefix}": stated.model_dump()
            for part in parts
            for prefix, stated in part.trailer.objects.items()
        },
        "columns_not_searched": not_searched,
        "groupbys": sum("groupby" in reference["options"] for reference in references),
        "read_at": {
            f"{part.header.store}.{store}": [moment.isoformat() for moment in interval]
            for part in parts
            for store, interval in part.trailer.read_at.items()
        },
    }
    return document, summary


def _grouped_versions(
    lines: Sequence[ReferenceLine], references: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """How many distinct versions the grouped `references` of `lines` name, each with its
    dataset, and how many those of each source name."""
    named: dict[str, set[tuple[str, str]]] = {}
    for line, reference in zip(lines, references, strict=True):
        if "groupby" in reference["options"] and line.content_version is not None:
            pair = (line.spec_id, line.content_version)
            named.setdefault(line.source, set()).add(pair)
    return {
        "distinct": len(set().union(*named.values())),
        "by_source": {source: len(pairs) for source, pairs in sorted(named.items())},
    }


def _defines(line: ReferenceLine) -> bool:
    """Whether the definition on `line` is its id's own."""
    if line.definition is None:
        return False
    try:
        return identity.spec_id_from_value(line.definition) == line.spec_id
    except identity.IdentityError:
        return False


def _outside_registry(
    lines: Sequence[ReferenceLine], definitions: Collection[str], registered: Collection[str]
) -> dict[str, Any]:
    """The ids whose only definition is outside the registry, by where it is."""
    rows = {line.spec_id for line in lines if line.source == "definition_row"}
    ids = ({line.spec_id for line in lines} & set(definitions)) - set(registered)
    return {
        "count": len(ids),
        "definition_row": sorted(ids & rows),
        "reference_line": sorted(ids - rows),
    }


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


def _named_versions(lines: Iterable[ReferenceLine]) -> set[str]:
    """Each version a line names, alone and as `<id>@<version>`."""
    return {
        entry
        for line in lines
        for version in (line.content_version, line.dataset_version)
        if version is not None
        for entry in (version, f"{line.spec_id}@{version}")
    }


def _check_versions(
    parts: Sequence[Part],
    *,
    named: Collection[str],
    identity_v2: Collection[str],
    accepted: Collection[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Where each accepted version was found, by its entry, and the same of each version that
    passes because its id or the version itself is of identity version 2. A place is a store and
    its column, or the store alone when its part does not state the columns."""
    unnamed: dict[str, list[str]] = {}
    passed: dict[str, list[str]] = {}
    for part in parts:
        store = part.header.store
        columns = part.trailer.version_columns or {}
        for entry in set(part.trailer.unextracted_versions) - set(named):
            kept = passed if entry.rpartition("@")[0] in identity_v2 else unnamed
            places = [f"{store}: {column}" for column in columns.get(entry, ())]
            kept.setdefault(entry, []).extend(places or [store])
        for entry in set(part.trailer.identity_v2_versions) - set(named):
            passed.setdefault(entry, []).append(store)
    if left := {entry: sorted(unnamed[entry]) for entry in sorted(unnamed.keys() - set(accepted))}:
        raise PartRefused(f"text holds versions no reference names: {left}")
    if unused := sorted(set(accepted) - unnamed.keys()):
        raise PartRefused(f"accepted versions that are named, or in no column's text: {unused}")
    return (
        {entry: sorted(places) for entry, places in sorted(unnamed.items())},
        {entry: sorted(places) for entry, places in sorted(passed.items())},
    )


def _listed(ids: Iterable[str], versions: Iterable[str]) -> dict[str, Any]:
    ids, versions = sorted(set(ids)), sorted(set(versions))
    return {"count": len(ids) + len(versions), "ids": ids, "versions": versions}


def _unnamed_frames(
    parts: Sequence[Part], *, named: Collection[str], identity_v2: Collection[str]
) -> dict[str, Any]:
    """The ids and versions of the frame objects no part names, but for the frames of an identity
    version 2 dataset."""
    frames = [part.trailer.unnamed_frames for part in parts if part.trailer.unnamed_frames]
    versions = {version for stated in frames for version in stated.versions} - set(named)
    return _listed(
        {spec_id for stated in frames for spec_id in stated.ids} - set(named),
        (entry for entry in versions if entry.rpartition("@")[0] not in identity_v2),
    )


def _usage_log(parts: Sequence[Part], *, named: Collection[str]) -> dict[str, Any]:
    """The ids and versions of the usage log that no part names, and all the ids it holds."""
    logs = [usage for part in parts for usage in part.trailer.usage_log.values()]
    return {
        "references": sum(usage.references for usage in logs),
        **_listed(
            {spec_id for usage in logs for spec_id in usage.ids} - set(named),
            {version for usage in logs for version in usage.versions} - set(named),
        ),
    }


def _withheld(
    parts: Sequence[Part], definitions: Collection[str], *, identity_v2: Collection[str]
) -> dict[str, Any]:
    """The version 1 ids whose definition a collector withheld, and those of them no part defines.
    A collector withholds every identity version 2 definition, which needs no import."""
    ids = {spec_id for part in parts for spec_id in part.trailer.definitions_withheld}
    ids -= set(identity_v2)
    return {"count": len(ids), "ids": sorted(ids), "undefined": sorted(ids - set(definitions))}


def _computed_frames(parts: Sequence[Part]) -> dict[str, Any]:
    """How many digests of computed frames the collectors left out of their search."""
    columns = {
        f"{part.header.store}: {column}": count
        for part in parts
        for column, count in part.trailer.computed_frames.items()
    }
    return {"count": sum(columns.values()), "columns": columns}


def _gone_objects(parts: Sequence[Part]) -> dict[str, Any]:
    """How many bucket objects were gone before their read, and the ids and versions in their
    names."""
    objects = [stated for part in parts for stated in part.trailer.objects.values()]
    return {
        "count": sum(stated.gone for stated in objects),
        "ids": sorted({spec_id for stated in objects for spec_id in stated.gone_ids}),
        "versions": sorted({version for stated in objects for version in stated.gone_versions}),
    }


def _absent(parts: Sequence[Part]) -> dict[str, Any]:
    """The absent sources, each with the reason `CAN_BE_ABSENT` knows."""
    absent = sorted(source for part in parts for source in part.trailer.absent)
    return {
        "count": len(absent),
        "sources": {source: CAN_BE_ABSENT[source][1] for source in absent},
    }


def _uncreated(parts: Sequence[Part]) -> dict[str, Any]:
    """The tables no migration has created yet, each with the reason."""
    tables = sorted(table for part in parts for table in part.trailer.uncreated)
    return {"count": len(tables), "tables": {table: uncreated_reason(table) for table in tables}}


def _unlisted(parts: Sequence[Part]) -> dict[str, Any]:
    """The tables no migration leaves in the databases that have them."""
    tables = sorted(table for part in parts for table in part.trailer.unlisted)
    return {"count": len(tables), "tables": tables}


def store_shares(parts: Sequence[Part]) -> dict[str, dict[str, int]]:
    """How many of the distinct dataset ids of each database or bucket, as `store.database`, the
    Datasets database has recorded (`known`), and how many there are (`ids`).

    An id recorded at identity version 2 counts as known, since the version of an unrecorded id
    cannot be told. An `ops_` id counts only where a store has no `spec_` id, since apis can
    lack a record of a derived frame that `ai` holds."""
    recorded = {
        line.spec_id
        for part in parts
        for line in part.references
        if line.source in _RECORDING_SOURCES
    }.union(*(part.identity_v2 for part in parts))
    shares: dict[str, dict[str, int]] = {}
    for part in parts:
        for database, sources in _databases(part).items():
            named = {line.spec_id for line in part.references if line.source in sources}
            ids = {spec_id for spec_id in named if spec_id.startswith("spec_")} or named
            shares[f"{part.header.store}.{database}"] = {
                "known": len(ids & recorded),
                "ids": len(ids),
            }
    return dict(sorted(shares.items()))


def _databases(part: Part) -> dict[str, set[str]]:
    """The sources read from each database or bucket of `part`."""
    databases: dict[str, set[str]] = {}
    for column, stated in part.trailer.columns.items():
        if stated.sources:
            databases.setdefault(column.partition(".")[0], set()).update(stated.sources)
    return databases


def _share(stated: Mapping[str, int]) -> str:
    return f"{stated['known']} of {stated['ids']} ids known"


def unmatched_stores(parts: Sequence[Part]) -> dict[str, str]:
    """Why each database or bucket of the parts, as `store.database`, could be the wrong one: no
    reference comes from it, or the Datasets database has recorded fewer than half of its ids.
    The Datasets database is what the others are compared with, so its own share refuses nothing."""
    recording = {
        f"{part.header.store}.{database}"
        for part in parts
        for database, sources in _databases(part).items()
        if sources & _RECORDING_SOURCES
    }
    unmatched: dict[str, str] = {}
    for name, stated in store_shares(parts).items():
        if not stated["ids"]:
            unmatched[name] = "no reference"
        elif name not in recording and 2 * stated["known"] < stated["ids"]:
            unmatched[name] = _share(stated)
    return unmatched


def _check_stores(parts: Sequence[Part], *, accepted: Collection[str]) -> dict[str, str]:
    """The accepted databases and buckets, each with what made it need an acceptance."""
    unmatched = unmatched_stores(parts)
    if left := {name: unmatched[name] for name in unmatched if name not in accepted}:
        raise PartRefused(
            f"databases or buckets that could be the wrong ones: {left}. Check what each collector "
            "was pointed at. --accept-store STORE.DATABASE passes one that is right"
        )
    if unused := sorted(set(accepted) - unmatched.keys()):
        raise PartRefused(f"accepted stores that need no acceptance: {unused}")
    return unmatched


def _check_ungranted(parts: Sequence[Part], *, accepted: Collection[str]) -> dict[str, str]:
    """The reason of each column a collector's role could not read, as `store.column`."""
    reasons = {
        f"{part.header.store}.{column}": stated.reason or ""
        for part in parts
        for column, stated in part.trailer.columns.items()
        if stated.treatment == "ungranted"
    }
    asked = reasons.keys() - {
        f"{store}.{column}" for store, columns in UNGRANTED.items() for column in columns
    }
    if left := {column: reasons[column] for column in sorted(asked - set(accepted))}:
        raise PartRefused(f"columns the collector had no grant to read: {left}")
    if unused := sorted(set(accepted) - asked):
        raise PartRefused(f"accepted columns that need no acceptance: {unused}")
    return dict(sorted(reasons.items()))


def _cached_only(parts: Sequence[Part], *, known: Collection[str]) -> dict[str, Any]:
    """The ids and versions that cached answers alone hold, and when the last of the answers
    expires."""
    held = [
        (ids.latest_expiry, left)
        for part in parts
        for ids in part.trailer.cached_ids.values()
        if ids.latest_expiry is not None
        and (left := {*ids.unextracted, *ids.unextracted_versions} - set(known))
    ]
    found = {entry for _, left in held for entry in left}
    ids = {entry for entry in found if _VERSION_ID.fullmatch(entry)}
    latest = max((expiry for expiry, _ in held), default=None)
    return {
        **_listed(ids, found - ids),
        "latest_expiry": None if latest is None else latest.isoformat(),
    }


_IN_WORDS = {
    "cached_only": "ids and versions that only cached answers hold",
    "unnamed_frames": "ids and versions of frame objects that no reference names",
    "usage_log": "ids and versions that no reference names in the website's usage log",
    "identity_v2_versions": "versions passed as those of identity version 2 datasets",
    "computed_frames": "digests of computed frames left out of the search for versions",
    "definitions_withheld": "ids whose definition a collector withheld",
    "gone_objects": "bucket records deleted between their listing and their read",
    "absent": "sources whose table the database lacks",
    "uncreated": "tables that no applied migration has created yet",
    "unlisted": "tables that no migration leaves in the database",
}


def _reported(classes: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """A line for each class of `reported_without_stopping`."""
    return [
        f"did not stop the run: {stated['count']} {_IN_WORDS[name]} ({name})"
        for name, stated in classes.items()
    ]


def _no_bare_reference(references: Iterable[dict[str, Any]]) -> list[str]:
    """The ids that get no mapping because no reference names them bare."""
    checked = [Reference.model_validate(reference) for reference in references]
    bare = {reference.spec_id for reference in checked if names_bare_id(reference)}
    return sorted({reference.spec_id for reference in checked} - bare)


def _packaged(name: str) -> Any:
    data = (TAXONOMY_DIRECTORY / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def _source_count(value: str) -> tuple[str, int]:
    source, _, count = value.rpartition("=")
    if source not in REQUIRED_SOURCES:
        raise argparse.ArgumentTypeError(f"no source is named {source!r}")
    return source, int(count)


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
    parser.add_argument(
        "--accept-unextracted-version",
        action="append",
        default=[],
        metavar="VALUE",
        help="a version found in a column's text that is no reference, as the refusal gives it; "
        "repeat per version",
    )
    parser.add_argument(
        "--accept-other-ids",
        action="append",
        default=[],
        type=_source_count,
        metavar="SOURCE=COUNT",
        help="the rows of a source that name no spec_, ops_ or col_ id; repeat per source",
    )
    parser.add_argument(
        "--accept-options-unknown",
        type=int,
        default=0,
        metavar="COUNT",
        help="the exact number of references whose rendering options are unknown",
    )
    parser.add_argument(
        "--accept-ungranted",
        action="append",
        default=[],
        metavar="STORE.COLUMN",
        help="a column a collector had no grant to read, as the refusal names it; repeat per column",
    )
    parser.add_argument(
        "--accept-store",
        action="append",
        default=[],
        metavar="STORE.DATABASE",
        help="a database or bucket that gives no reference, or of whose ids apis has recorded fewer "
        "than half, as the refusal names it; repeat per store",
    )
    args = parser.parse_args(argv)
    cutover, working = identity_runtime.TAXONOMY_FILES
    shares: list[str] = []
    try:
        parts = []
        for path in args.parts:
            with path.open(encoding="utf-8") as lines:
                parts.append(read_part(lines, name=path.name))
        shares = [f"{name}: {_share(stated)}" for name, stated in store_shares(parts).items()]
        document, summary = assemble(
            parts,
            taxonomy=_packaged(cutover),
            working_taxonomy=_packaged(working),
            aliases=_packaged("aliases.json"),
            accept_unextracted=args.accept_unextracted,
            accept_unextracted_versions=args.accept_unextracted_version,
            accept_other_ids=dict(args.accept_other_ids),
            accept_options_unknown=args.accept_options_unknown,
            accept_ungranted=args.accept_ungranted,
            accept_stores=args.accept_store,
        )
        Snapshot.model_validate(document)
    except PartRefused as exc:
        for line in shares:
            print(line, file=sys.stderr)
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
    for line in [*shares, *_reported(summary["reported_without_stopping"])]:
        print(line, file=sys.stderr)
    for store, holds in summary["not_read"].items():
        print(f"not read: {store}, {holds}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
