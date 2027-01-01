"""Export the families of every five-tuple a graph release serves, for review before cutover.

The code index gives the release's DFO rows with the datasets that publish them. The
origin catalogue build of the same ingestion gives every other variable the graph serves,
base and UN, with the `->*` arcs the graph answered for it, which the graph client serves
again from that build. The release's series parts give the DFO provenances observing a
variable the code index leaves out, such as OECD DAC1 on `Count_Person`. Both kinds of row
go through one family builder
(`dfo_data_tools.indexes.code_index.model.five_tuples.taxonomy_families_by_five_tuple`), so a
five-tuple reads the same families from either source.
"""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import rfc8785

from dfo_apis.stores.specs.runtime import TAXONOMY_FILES
from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS, UNRESOLVED_MEMBER, Taxonomy
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.five_tuples import taxonomy_families_by_five_tuple
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.tables.families import VariableArcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from dfo_data_tools.release.format import LoadedRelease, Manifest, open_release


def served_rows(
    arcs: Mapping[str, Sequence[UnArc]], provenances: Mapping[str, Sequence[str]]
) -> list[StatVarRow]:
    """Code-index rows of `arcs`. An unresolved denominator reads as `UNRESOLVED_MEMBER`, and a
    variable with no arcs has no row.
    """
    rows = []
    for dcid in sorted(arcs):
        if not arcs[dcid]:
            continue
        read = VariableArcs(arcs[dcid])
        rows.append(
            StatVarRow(
                dcid=dcid,
                population_type=read.value("populationType"),
                measured_property=read.value("measuredProperty") or "",
                stat_type=read.value("statType"),
                measurement_qualifier=read.qualifier(),
                measurement_denominator=UNRESOLVED_MEMBER
                if read.denominator_unresolved()
                else read.value("measurementDenominator"),
                observation_properties=tuple(
                    arc.dcid for arc in read.rows("observationProperties") if arc.dcid
                ),
                constraint_properties={
                    prop: read.value(prop) or "" for prop in read.declared_constraints()
                },
                datasets=tuple(sorted(set(provenances.get(dcid, ())))),
            )
        )
    return rows


def catalogue_rows(catalogue: CatalogueSnapshot) -> list[StatVarRow]:
    """A UN variable's datasets are the provenances of the id segment its id carries. DFO variables
    carry none here.
    """
    arcs: dict[str, Sequence[UnArc]] = {**catalogue.arcs.dfo, **catalogue.arcs.base}
    for dcid, variable in catalogue.un.mirror.variables.items():
        arcs.setdefault(dcid, variable.arcs)
    provenances: dict[str, Sequence[str]] = {
        dcid: variable.provenances for dcid, variable in catalogue.tables.base_variables.items()
    }
    for dcid, agency in _un_provenances(catalogue).items():
        provenances.setdefault(dcid, agency)
    return served_rows(arcs, provenances)


def _un_provenances(catalogue: CatalogueSnapshot) -> dict[str, tuple[str, ...]]:
    if not catalogue.un_system_enabled:
        return {}
    by_segment: dict[str, list[str]] = defaultdict(list)
    for provenance, row in catalogue.tables.provenances.items():
        if row.segment is not None and catalogue.is_admitted(provenance):
            by_segment[row.segment].append(provenance)
    return {
        dcid: tuple(sorted(by_segment.get(dcid.removeprefix(UN_ID_PREFIX).split("/", 1)[0], ())))
        for dcid in catalogue.un.mirror.variables
    }


def taxonomy_rows(index, served: Iterable[StatVarRow]) -> list[StatVarRow]:
    """A served variable the index lists takes the index's datasets."""
    rows = {row.dcid: row for row in index.statvars}
    listed = {row.dcid: row.datasets for row in index.listed_statvars}
    for row in served:
        if row.dcid in rows:
            continue
        rows[row.dcid] = replace(row, datasets=listed[row.dcid]) if row.dcid in listed else row
    return list(rows.values())


def release_observers(
    release: LoadedRelease, variables: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Raises:
    ValueError: the release has no series of one of `variables`.
    """
    wanted = sorted(variables)
    series, facets = release.tables["series"], release.tables["facets"]
    provenance: dict[Any, Any] = dict(
        zip(facets["facet_id"].to_pylist(), facets["provenance"].to_pylist(), strict=True)
    )
    observers: dict[str, set[str]] = defaultdict(set)
    for batch in series.select(["variable_measured", "facet_id"]).to_batches():
        for variable in wanted:
            held = batch.filter(pc.equal(batch["variable_measured"], pa.scalar(variable)))
            observers[variable].update(provenance[f] for f in held["facet_id"].unique().to_pylist())
    if missing := [variable for variable in wanted if not observers[variable]]:
        raise ValueError(f"Release {release.manifest.release_id} has no series of {missing}")
    return {variable: tuple(sorted(observers[variable])) for variable in wanted}


def declared_datasets(index) -> frozenset[str]:
    """Their rows split into families by property set, and others form one family per five-tuple."""
    return frozenset(index.datasets) | {
        dataset for row in index.listed_statvars for dataset in row.datasets
    }


def _key(row: StatVarRow) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(row.constraint_properties.items()))


def _expansions(index, carried: set[tuple[str, str]]) -> dict[str, list[str]]:
    """Codes that read only themselves are left out."""
    expansions = {}
    for code in index.codes:
        read = sorted(
            dcid
            for dcid in index.expansion(code.dcid)
            if dcid != code.dcid and (code.code_system, dcid) in carried
        )
        if read:
            expansions[code.dcid] = read
    return expansions


def export_taxonomy(
    payload: dict,
    release: str,
    *,
    served: Iterable[StatVarRow] = (),
    observers: Mapping[str, Collection[str]] | None = None,
    catalogue_build: str | None = None,
) -> dict:
    """Derive deterministic property and placement rules on one graph release.

    Raises:
        ValueError: `release` is blank, or a variable of `observers` has no family.
    """
    if not release.strip():
        raise ValueError("A named release is required")
    index = parse_index(payload)
    # A recipe with several tables can only be placed by a unique bilateral component.
    anchors = {}
    for ref in DECLARED_COMPOSITES:
        recipe = index.composite(ref)
        if recipe is None:
            continue
        tables = {r.dataset for r in recipe.components}
        if len(tables) > 1 and recipe.kind == "stacked":
            tables = {r.dataset for r in recipe.components if r.role == "bilateral"}
        if len(tables) == 1:
            anchors[ref] = next(iter(tables))
    unread = set(observers or {})
    families: list[dict] = []
    recorded: dict[str, set[tuple[tuple[str, str], ...]]] = {}
    declared = declared_datasets(index)
    built = taxonomy_families_by_five_tuple(
        taxonomy_rows(index, served), index.datasets, declared=declared
    )
    for shape, group in built.items():
        key = "|".join(getattr(shape, field) or "" for field in FIVE_TUPLE_FIELDS)
        for family in group:
            own = sorted(family.datasets)
            unread.difference_update(row.dcid for row in family.rows)
            observing = {
                index.dataset_of(provenance)
                for row in family.rows
                for provenance in (observers or {}).get(row.dcid, ())
            }
            datasets = sorted(observing.union(own))
            rules = {
                name: dict(decl.invariants or {}) if (decl := index.datasets.get(name)) else {}
                for name in datasets
            }
            common = next(iter(rules.values()), {})
            distinct = any(rule != common for rule in rules.values())
            families.append(
                {
                    # Names no dataset, so a base provenance joining later keeps the id.
                    "id": f"{own[0] if own and own[0] in declared else ''}@{key}",
                    "five_tuple": key,
                    "properties": sorted(family.properties),
                    "datasets": datasets,
                    "composite_sources": sorted(
                        ref for ref, table in anchors.items() if table in own
                    ),
                    "members": {
                        member: name
                        for name in datasets
                        for member in index.provenances_of(name)
                        if member != name
                    },
                    "invariants": {} if distinct else common,
                    "dataset_invariants": rules if distinct else {},
                    "key_sets": sorted(sorted(keys) for keys in family.key_sets),
                    "opt_in": bool(datasets)
                    and all(
                        (decl := index.datasets.get(name)) is not None and decl.opt_in
                        for name in datasets
                    ),
                }
            )
            if len(group) > 1:
                recorded[families[-1]["id"]] = {_key(row) for row in family.rows}
    if unread:
        raise ValueError(f"Observed variables in no family: {sorted(unread)}")
    table = sorted(set().union(*recorded.values()))
    position = {values: i for i, values in enumerate(table)}
    for family in families:
        if family["id"] in recorded:
            family["variables"] = sorted(position[values] for values in recorded[family["id"]])
    carried = {pair for values in table for pair in values}
    result = {
        "release": release,
        "content_hash": payload["stamp"]["content_hash"],
        "families": sorted(families, key=lambda item: item["id"]),
        "variables": [dict(values) for values in table],
        "expansions": _expansions(index, carried) if carried else {},
    }
    if catalogue_build is not None:
        result["catalogue_build"] = catalogue_build
    Taxonomy.model_validate(result)
    return result


def export_release(
    index: Path,
    manifest: Path,
    *,
    catalogue: str | None = None,
    catalogue_build: str | None = None,
    release_root: str | None = None,
    parts_dir: Path | None = None,
) -> dict:
    """Verify the code index against the release before export. The catalogue build must have read
    the release's ingestion.
    """
    release = Manifest.from_json(manifest.read_bytes())
    parts = [part for part in release.parts if part.name == "code_index_blocks"]
    raw = index.read_bytes()
    if len(parts) != 1 or hashlib.sha256(raw).hexdigest() != parts[0].sha256:
        raise ValueError("Code index does not match the release manifest")
    payload = json.loads(gzip.decompress(raw))
    if catalogue is None:
        return export_taxonomy(payload, release.release_id)
    if release_root is None or parts_dir is None:
        raise ValueError("An export with a catalogue reads the release's series parts")
    snapshot = load_catalogue(catalogue)
    if catalogue_build is not None and snapshot.build_id != catalogue_build:
        raise ValueError(
            f"Catalogue {catalogue} serves build {snapshot.build_id}, not {catalogue_build}"
        )
    ingestion = snapshot.ingestion
    if ingestion is None or ingestion.workflow_execution_id != release.import_execution_id:
        raise ValueError("Catalogue build did not read the release's ingestion")
    indexed = {row["dcid"] for key in ("statvars", "listed_statvars") for row in payload[key]}
    loaded = open_release(
        release_root,
        local_dir=parts_dir,
        release_id=release.release_id,
        parts={"series", "facets"},
    )
    return export_taxonomy(
        payload,
        release.release_id,
        served=catalogue_rows(snapshot),
        observers=release_observers(loaded, snapshot.tables.dfo_variables - indexed),
        catalogue_build=snapshot.build_id,
    )


def _union(left: Collection, right: Collection) -> list:
    return sorted([*left, *(item for item in right if item not in left)])


def extended(exported: dict, working: dict) -> dict:
    """Keeps what `working` states that the export lacks, such as a dropped source.

    Raises:
        ValueError: `exported` changes a binding, source table or placement.
    """
    recorded: dict[str, set[tuple[tuple[str, str], ...]]] = defaultdict(set)
    families: dict[str, dict] = {}
    for taxonomy in (working, exported):
        table = [tuple(sorted(values.items())) for values in taxonomy["variables"]]
        for family in taxonomy["families"]:
            key = family["id"]
            if "variables" in family:
                recorded[key].update(table[i] for i in family["variables"])
            if held := families.get(key):
                grown = {
                    name: _union(held[name], family[name])
                    for name in ("properties", "datasets", "key_sets")
                }
                family = {**family, **grown, "members": held["members"] | family["members"]}
            families[key] = family
    table = sorted(set().union(*recorded.values()))
    position = {values: i for i, values in enumerate(table)}
    for key, held in recorded.items():
        families[key] = {**families[key], "variables": sorted(position[v] for v in held)}
    result = {
        **exported,
        "families": sorted(families.values(), key=lambda item: item["id"]),
        "variables": [dict(values) for values in table],
        # A stated expansion never grows, or an election would read a stored id's codes anew.
        "expansions": exported["expansions"] | working["expansions"],
    }
    Taxonomy.model_validate(result).check_extension(Taxonomy.model_validate(working))
    return result


def exporter_commit(checkout: Path) -> str:
    """Raises:
    ValueError: the checkout has uncommitted changes.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(checkout), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{checkout} has uncommitted changes, so no commit names the exporter")
    return git("rev-parse", "HEAD")


def write_taxonomy(taxonomy: dict, directory: Path) -> None:
    """Canonical, timestamp-free bytes. Version 2 ids hash under these files, so the cutover file is
    frozen and the working file only grows.
    """
    directory.mkdir(parents=True, exist_ok=True)
    cutover, working = TAXONOMY_FILES
    if (directory / working).exists():
        held = json.loads(gzip.decompress((directory / working).read_bytes()))
        taxonomy = extended(taxonomy, held)
    packed = gzip.compress(rfc8785.dumps(taxonomy) + b"\n", compresslevel=9, mtime=0)
    if not (directory / cutover).exists():
        (directory / cutover).write_bytes(packed)
    (directory / working).write_bytes(packed)
    if not (directory / "aliases.json").exists():
        (directory / "aliases.json").write_text("{}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalogue", help="origin catalogue base URI of the same ingestion")
    parser.add_argument(
        "--catalogue-build", help="the build id the catalogue must serve, required with it"
    )
    parser.add_argument(
        "--release-root", help="root URI the release is published under, required with it"
    )
    parser.add_argument(
        "--parts-dir", type=Path, help="directory the release's series parts are kept in"
    )
    parser.add_argument(
        "--write",
        type=Path,
        help="extend the working taxonomy here, and write the cutover file and alias table if absent",
    )
    args = parser.parse_args()
    together = (args.catalogue, args.catalogue_build, args.release_root, args.parts_dir)
    if len({value is None for value in together}) > 1:
        parser.error("--catalogue, --catalogue-build, --release-root and --parts-dir go together")
    exported = export_release(
        args.index,
        args.manifest,
        catalogue=args.catalogue,
        catalogue_build=args.catalogue_build,
        release_root=args.release_root,
        parts_dir=args.parts_dir,
    )
    if args.write is None:
        print(json.dumps(exported, indent=2, sort_keys=True))
    else:
        exported["exporter_commit"] = exporter_commit(Path(__file__).parent)
        write_taxonomy(exported, args.write)
