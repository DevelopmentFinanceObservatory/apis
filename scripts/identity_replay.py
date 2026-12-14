"""Compare two full offline replay manifests through the rehearsal's bare-id mappings.

Run after bank_cli replay has passed for both recordings. The private snapshot must
cover every spec id in the answers. Rendering-specific mappings cannot resolve a bare id.
"""

import argparse
import json
import re
from pathlib import Path

from dfo_apis.datasets.wire.models.mint import fold_party_totals
from scripts.identity_pilot import Snapshot, pilot


def _mapped_ids(snapshot: Snapshot) -> dict[str, str]:
    report = pilot(snapshot)
    mappings: dict[str, set[str]] = {}
    held = set()
    for ref in snapshot.references:
        options = fold_party_totals(ref.options)
        if (
            "party_totals" in options
            or options.get("without_party_totals")
            or options.get("groupby") is not None
        ):
            continue
        result = report["references"][ref.key]
        if result["status"] == "held":
            held.add(ref.spec_id)
        else:
            mappings.setdefault(ref.spec_id, set()).add(result["candidate"])
    return {
        old: next(iter(targets))
        for old, targets in mappings.items()
        if len(targets) == 1 and old not in held
    }


def _ids(value: object, mapping: dict[str, str], path: tuple[str | int, ...] = ()) -> dict:
    """Compare every occurrence in its original answer field and part."""
    found = {}
    if isinstance(value, dict):
        for key, child in value.items():
            found.update(_ids(child, mapping, (*path, key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.update(_ids(child, mapping, (*path, index)))
    elif isinstance(value, str) and re.fullmatch("spec_[a-f0-9]{32}", value):
        if value not in mapping:
            raise ValueError("Replay contains an unmapped, held or ambiguous bare id")
        found[path] = mapping[value]
    return found


def compare(first: dict, second: dict, snapshot: Snapshot) -> dict:
    """Fail closed on different corpora, incomplete evidence, or changed dataset ids."""
    if first["scope"] != "full" or second["scope"] != "full":
        raise ValueError("Both recordings must cover the full corpus")
    if (
        first["requests_sha256"] != second["requests_sha256"]
        or first["answers"].keys() != second["answers"].keys()
    ):
        raise ValueError("The eligible questions differ")
    releases = [
        {
            Path(key).stem
            for key in manifest["files"]
            if re.fullmatch(r"graph-release-head/manifests/[^/]+\.json", key)
        }
        for manifest in (first, second)
    ]
    if any(len(ids) != 1 for ids in releases) or releases[0] == releases[1]:
        raise ValueError("Two different graph release recordings are required")
    mapping = _mapped_ids(snapshot)
    total = 0
    changed = 0
    for case, response in first["answers"].items():
        old = _ids(response["answer"], mapping)
        new = _ids(second["answers"][case]["answer"], mapping)
        changed += old != new
        total += len(old)
    if changed:
        raise ValueError(f"Dataset ids changed in {changed} cases")
    if not total:
        raise ValueError("The replay contained no dataset ids")
    return {"cases": len(first["answers"]), "references": total, "changed_cases": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    snapshot = Snapshot.model_validate_json(args.snapshot.read_bytes())
    print(
        json.dumps(
            compare(
                json.loads(args.first.read_bytes()), json.loads(args.second.read_bytes()), snapshot
            )
        )
    )
