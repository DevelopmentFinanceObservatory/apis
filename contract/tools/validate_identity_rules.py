"""Check the identity rules files against a baseline revision.

Version 2 ids hash definitions canonicalised under the files in
`src/dfo_apis/stores/specs/taxonomy/`, so a change to them can move or refuse a stored id:

- `cutover.json.gz` is frozen. Once the baseline has it, its decompressed content never
  changes; a recompression of the same content passes.
- `working.json.gz` only grows. It must extend the baseline's working taxonomy
  (`Taxonomy.check_extension`), keep every expansion the baseline's families read, and state
  every name the baseline's states (`taxonomy_names`), so no family, binding, expansion or
  name the baseline holds changes or goes.
- `aliases.json` maps a later node name to its first name, and a first name never changes.
  The table keeps every row it published with the same first name, no key is a first name,
  and no added key is a name the working taxonomy states (`taxonomy_names`). That list only
  grows, so it also covers a name the graph served once and has since dropped. Each added key must also
  be a name the served graph does not hold. That is a graph read the author runs
  (`src/dfo_apis/stores/specs/README.md`), and this check lists the added keys it covers.

Every file must exist at its path in the checkout. A baseline revision git cannot read
fails the check.
"""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

from dfo_spec_kit.identity import IdentityError

from dfo_apis.stores.specs.v2 import Taxonomy

ROOT = Path(__file__).resolve().parents[2]
TAXONOMY = Path("src/dfo_apis/stores/specs/taxonomy")
TABLE = TAXONOMY / "aliases.json"
CUTOVER = TAXONOMY / "cutover.json.gz"
WORKING = TAXONOMY / "working.json.gz"


def _table(text: str | bytes, where: str) -> dict[str, str]:
    table = json.loads(text)
    if not isinstance(table, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in table.items()
    ):
        raise ValueError(f"{TABLE} at {where} must map names to names")
    return table


def baseline_files(ref: str) -> dict[Path, bytes]:
    """The rules files `ref` has, by path. A missing commit is an error."""

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=ROOT)

    sha = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    files = {}
    for path in (TABLE, CUTOVER, WORKING):
        if git("ls-tree", "--name-only", sha, "--", path.as_posix()).strip():
            files[path] = git("show", f"{sha}:{path.as_posix()}")
    return files


def taxonomy_names(taxonomy: Taxonomy) -> frozenset[str]:
    """Every node name `taxonomy` states: each family's five-tuple members, properties,
    datasets, composite sources, member provenances and the datasets they map to, fixed
    binding values, and the constraint codes of its variables and their expansions."""
    names: set[str] = set()
    for family in taxonomy.families:
        names.update(part for part in family.five_tuple.split("|") if part)
        names.update(family.properties, family.datasets, family.composite_sources)
        names.update(family.members.keys(), family.members.values())
        names.update(family.invariants.values())
        for fixed in family.dataset_invariants.values():
            names.update(fixed.values())
        for variable in family.variables:
            names.update(variable.values())
        for code, codes in family.expansions.items():
            names.update((code, *codes))
    return frozenset(names)


def added_keys(
    table: dict[str, str], baseline: dict[str, str], *, held: frozenset[str] = frozenset()
) -> list[str]:
    """The keys `table` adds to `baseline`, after refusing any change that is not an addition
    and any added key in `held`, the names a packaged list states (`taxonomy_names`).

    Raises:
        ValueError: a baseline row is gone or names another first name, a key is a first
            name of some row, or an added key is in `held`.
    """
    for key, first in baseline.items():
        if key not in table:
            raise ValueError(f"the alias row {key!r} -> {first!r} was removed")
        if table[key] != first:
            raise ValueError(
                f"the alias row {key!r} changed its first name from {first!r} to {table[key]!r}"
            )
    if firsts := sorted(table.keys() & set(table.values())):
        raise ValueError(f"the alias keys {firsts} are first names of other rows")
    added = sorted(table.keys() - baseline.keys())
    if stated := [key for key in added if key in held]:
        raise ValueError(f"the alias keys {stated} are names the working taxonomy states")
    return added


def check_taxonomy(
    *, cutover: bytes, working: bytes, base_cutover: bytes | None, base_working: bytes | None
) -> None:
    """Refuse a cutover taxonomy that differs from `base_cutover` in content, and a working
    taxonomy that does not extend `base_working`. All four are gzipped JSON; a baseline file
    that is `None` did not exist yet.

    `Taxonomy.check_extension` leaves expansions out, and it also runs when every process
    loads its rules, so the expansion and name comparisons against the baseline live here.

    Raises:
        ValueError: the cutover content changed, or the working taxonomy rewrites or drops
            a family, an expansion or a name of the baseline's.
    """
    if base_cutover is not None and json.loads(gzip.decompress(cutover)) != json.loads(
        gzip.decompress(base_cutover)
    ):
        raise ValueError(f"{CUTOVER} is frozen, and its content changed")
    if base_working is not None:
        head = Taxonomy.model_validate_json(gzip.decompress(working))
        base = Taxonomy.model_validate_json(gzip.decompress(base_working))
        try:
            head.check_extension(base)
        except (IdentityError, ValueError) as error:
            raise ValueError(f"{WORKING} must extend the baseline's: {error}") from error
        by_id = {family.id: family for family in head.families}
        for old in base.families:
            if not old.expansions.items() <= by_id[old.id].expansions.items():
                raise ValueError(
                    f"{WORKING} must extend the baseline's: {old.id} drops an expansion"
                )
        if lost := sorted(taxonomy_names(base) - taxonomy_names(head)):
            raise ValueError(f"{WORKING} must extend the baseline's: it drops {lost[:5]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    try:
        base = baseline_files(args.baseline)
        table = _table((ROOT / TABLE).read_text(), "HEAD")
        working = (ROOT / WORKING).read_bytes()
        check_taxonomy(
            cutover=(ROOT / CUTOVER).read_bytes(),
            working=working,
            base_cutover=base.get(CUTOVER),
            base_working=base.get(WORKING),
        )
        added = added_keys(
            table,
            _table(base[TABLE], args.baseline) if TABLE in base else {},
            held=taxonomy_names(Taxonomy.model_validate_json(gzip.decompress(working))),
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Identity rules failed. {error}", file=sys.stderr)
        return 1
    for key in added:
        print(f"added alias key {key!r}: confirm the served graph holds no node by this name")
    print(f"{len(table)} alias rows and the taxonomy files validated, {len(added)} keys added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
