"""Repost the published identity vectors through both SDK DatasetRef codecs.

Run python -m scripts.identity_sdk SDK_ROOT --sdk-python PATH with the SDK's
Python dependencies installed. Before step 2 lands, pass --contract PATH to
the step 2 API contract directory for the one-member ref.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition

CONTRACT = Path(__file__).resolve().parents[1] / "contract"
VECTORS = CONTRACT / "identity-v2"

_PYTHON = """
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("python/src").resolve()))
from dfo._core.refs import DatasetRef

print(json.dumps([
    json.loads(DatasetRef.from_json(json.dumps(ref)).to_json())
    for ref in json.load(sys.stdin)
]))
"""
_TYPESCRIPT = """
import { readFileSync } from "node:fs";
import { DatasetRef } from "./typescript/src/core/ref.ts";

const refs = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(refs.map((ref) => DatasetRef.fromJSON(JSON.stringify(ref)))));
"""


def check(sdk: Path, python: Path, contract: Path) -> dict[str, int]:
    fixture = json.loads((contract / "client/refs/ref-one-member.json").read_bytes())["ref"]
    taxonomy = Taxonomy.model_validate_json((VECTORS / "taxonomy.fixture.json").read_bytes())
    rules = IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    vectors = json.loads((VECTORS / "vectors.json").read_bytes())
    from dfo_apis.stores.specs import runtime

    if not runtime.opens_new_definitions():
        raise ValueError("The SDK probe needs DFO_V2_IDENTITY=true")
    from dfo_apis.search.models.terms.definition import SpecDefinition

    refs = []
    for vector in vectors:
        ref = deepcopy(fixture)
        spec = ref["members"][0]["spec"]
        spec["spec_id"] = spec["definition"]["spec_id"] = vector["id"]
        public = json.loads(vector["canonical"])
        if "shape" in public:
            with patch.object(runtime, "runtime_rules", return_value=rules):
                definition = SpecDefinition.model_validate(
                    {"identity": public, "spec_id": vector["id"]}
                )
                spec["definition"] = definition.model_dump(mode="json", exclude_none=True)
        else:
            spec["definition"]["identity"] = public
        refs.append(ref)

    counts = {}
    clients = {
        "python": [str(python.absolute()), "-c", _PYTHON],
        "typescript": ["node", "--input-type=module", "-e", _TYPESCRIPT],
    }
    for client, command in clients.items():
        output = subprocess.check_output(command, cwd=sdk, input=json.dumps(refs).encode())
        for restored, vector in zip(json.loads(output), vectors, strict=True):
            spec = restored["members"][0]["spec"]
            definition = spec["definition"]
            actual = prepare_definition(
                definition["identity"], supplied_id=spec["spec_id"], rules=rules
            )
            if definition["spec_id"] != vector["id"] or actual != (
                vector["id"],
                vector["canonical"].encode(),
            ):
                raise ValueError(f"{client} changed the identity of {vector['name']}")
        counts[client] = len(vectors)
    return counts


if __name__ == "__main__":
    os.environ["DFO_V2_IDENTITY"] = "true"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("--sdk-python", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    args = parser.parse_args()
    print(json.dumps(check(args.sdk, args.sdk_python, args.contract)))
