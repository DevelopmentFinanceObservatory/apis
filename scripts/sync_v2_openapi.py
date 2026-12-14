"""Write the packaged copy of the v2 contract, `src/dfo_apis/v2/openapi.json`, from
`contract/v2/openapi.yaml`.

The runtime image installs only the wheel, so `GET /v2/openapi.json` reads the contract from
inside the package. Run this after every edit to the YAML document;
`tests/apis/v2/test_service.py` fails while the two differ.

    .venv/bin/python scripts/sync_v2_openapi.py
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "contract" / "v2" / "openapi.yaml"
PACKAGED = ROOT / "src" / "dfo_apis" / "v2" / "openapi.json"


def render(source: str) -> str:
    """The packaged JSON text of the YAML contract `source`."""
    return json.dumps(yaml.safe_load(source), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    PACKAGED.write_text(render(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
