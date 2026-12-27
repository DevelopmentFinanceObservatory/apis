"""Check that a selected revision's parser and the evaluator's counter agree."""

from __future__ import annotations

import argparse
import http.client
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def control(store: Path, port: int) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)

    def get(path: str) -> dict:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"parser control {path} returned {response.status}")
        return json.loads(body)

    try:
        model = get("/health")["model"]
        year = datetime.now(UTC).year
        with store.open(encoding="utf-8") as source:
            line = next(
                (
                    record
                    for raw in source
                    if (record := json.loads(raw)).get("stage") == "parser"
                    and record.get("reader") == model
                    and record.get("year") == year
                ),
                None,
            )
        if line is None or not isinstance(line.get("query"), str):
            raise RuntimeError("no recorded parser control for the selected revision and year")
        request_id = uuid4().hex
        connection.request(
            "POST",
            "/parse",
            json.dumps({"query": line["query"], "year": year}),
            {"content-type": "application/json", "x-eval-request": request_id},
        )
        response = connection.getresponse()
        response.read()
        if response.status != 200 or get(f"/eval/reads/{request_id}") != {
            "count": 1,
            "unattributed": 0,
        }:
            raise RuntimeError("parser control or its counter failed")
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    control(args.store, args.port)


if __name__ == "__main__":
    main()
