"""Render the route policy, verify coverage of the documented problem statuses and refuse
text that names an operation by its route number."""

import argparse
import re
from collections.abc import Iterator
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
OUTPUT = ROOT / "policy.md"
# A reader of the document has no route numbers: text names an operation by method and path.
ROUTE_NUMBER = re.compile(r"[Rr]outes?\s+\d")


def compatibility(document: dict) -> str:
    """The paragraph of `info.description` that starts "Compatibility.", without that word."""
    for paragraph in document["info"]["description"].split("\n\n"):
        if paragraph.startswith("Compatibility. "):
            return paragraph.removeprefix("Compatibility. ")
    raise ValueError("info.description has no Compatibility paragraph")


def _strings(value: object, place: str) -> Iterator[tuple[str, str]]:
    """Each string under `value`, with its place as a JSON pointer."""
    if isinstance(value, str):
        yield place, value
    elif isinstance(value, dict | list):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            token = str(key).replace("~", "~0").replace("/", "~1")
            yield from _strings(item, f"{place}/{token}")


def render() -> str:
    document = yaml.safe_load((ROOT / "openapi.yaml").read_text())
    numbered = [place for place, text in _strings(document, "") if ROUTE_NUMBER.search(text)]
    if numbered:
        raise ValueError(f"name the operation, not its route number, at {numbered}")
    registry = document["x-problem-registry"]
    rows = [
        "# Route policy",
        "",
        "Generated from `openapi.yaml` by `policy.py`.",
        "",
        "| Route | Cache | Limit | Problem codes |",
        "| --- | --- | --- | --- |",
    ]
    for path, methods in document["paths"].items():
        for method, route in methods.items():
            if not isinstance(route, dict) or "responses" not in route:
                continue
            codes = route["x-problem-codes"]
            missing = {str(registry[c]["status"]) for c in codes} - route["responses"].keys()
            if missing:
                raise ValueError(f"{method} {path} lacks responses for {sorted(missing)}")
            rows.append(
                f"| `{method.upper()} {path}` | {route.get('x-cache-class', '—')} | {route.get('x-metered', '—')} | {', '.join(codes)} |"
            )
    rows.extend(["", "## Compatibility", "", compatibility(document)])
    rows.extend(["", "## Limits", "", "| Tier | Limit | Value |", "| --- | --- | --- |"])
    for tier, limits in document["x-limits"].items():
        if isinstance(limits, dict):
            for name, value in limits.items():
                if isinstance(value, dict):
                    value = ", ".join(f"{n} {v}" for n, v in value.items())
                rows.append(f"| {tier} | {name} | {value} |")
        else:
            rows.append(f"| All | {tier} | {limits} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if OUTPUT.read_text() != render():
            raise SystemExit("Regenerate policy.md with policy.py")
    else:
        OUTPUT.write_text(render())
