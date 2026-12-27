"""Tests the parsed door's HTTP schema, refusals, status parity, and SSE events."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

import dfo_apis.search.models.capability_schema as schema_module
from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.reading.matches.entity_checks import check_entity_count
from dfo_apis.search.runtime.config import (
    SEARCH_MAX_CODE_PARTS,
    SEARCH_MAX_PART_ENTITIES,
    SEARCH_MAX_PARTS,
    settings,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.indexes.code_index.model.types import DatasetDeclaration
from dfo_data_tools.indexes.entity_resolution.types import NotFound
from search.engine.fanout import _pre_resolved
from tests.apis.search.support._interpreted import interpreted_part
from tests.fixtures import FakeGraph, _load_json

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_FERTILITY_SV = "FertilityRate_Person_Female"
_FERTILITY_KEN_KEY = f"{_FERTILITY_SV}|country/KEN"


def _fertility_kenya_graph(
    *, currency_units: dict | None = None, extra_nodes: dict | None = None
) -> FakeGraph:
    """Builds two provenance facets. `currency_units` can override the default roster, and
    `extra_nodes` adds graph nodes."""
    nodes = _load_json("graph_nodes.json")
    obs = _load_json("graph_obs.json")
    currency_kwargs = {} if currency_units is None else {"currency_units": currency_units}
    return FakeGraph(
        nodes={
            **nodes,
            "dc/base/FertilitySourceOne": {"label": "Fertility Source One"},
            "dc/base/FertilitySourceTwo": {"label": "Fertility Source Two"},
            **(extra_nodes or {}),
        },
        **currency_kwargs,
        obs={
            **obs,
            _FERTILITY_KEN_KEY: [
                {
                    "earliestDate": "2020",
                    "latestDate": "2020",
                    "obsCount": 1,
                    "dates": ["2020"],
                    "values": [4.5],
                    "provenanceId": "dc/base/FertilitySourceOne",
                    "importName": "FertilitySourceOne",
                },
                {
                    "earliestDate": "2019",
                    "latestDate": "2019",
                    "obsCount": 1,
                    "dates": ["2019"],
                    "values": [4.6],
                    "provenanceId": "dc/base/FertilitySourceTwo",
                    "importName": "FertilitySourceTwo",
                },
            ],
        },
    )


def _fertility_kenya_payload(**overrides) -> dict:
    payload = {
        "input": {
            "kind": "parsed",
            "parts": [
                {
                    "variable_text": "fertility rate",
                    "entities": [{"text": "Kenya"}],
                }
            ],
        }
    }
    payload["input"].update(overrides)
    return payload


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into [(event_type, data_dict), ...], skipping `: ping` comments."""
    frames: list[tuple[str, dict]] = []
    event_type: str | None = None
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


def _code_parts(count: int) -> list[dict]:
    return [{"variable_text": "debt service", "source_code": f"DT.CODE.{i}"} for i in range(count)]


class TestPartProvenance:
    def test_the_request_schema_lists_the_declared_datasets(self, monkeypatch):
        """Each declared dataset is one `const` value of `ParsedPart.provenance`, in rank
        order, carrying its label, description and opt-in flag from its declaration."""
        declared = [
            DatasetDeclaration(
                id=f"provenance/Table{rank}",
                label=f"Table {rank}",
                description=f"What table {rank} measures.",
                opt_in=rank == 1,
                absent_observation="zero",
                account="provider",
                rank=rank,
            )
            for rank in (1, 0)
        ]
        monkeypatch.setattr(schema_module, "DATASETS", tuple(declared))

        schema = schema_module.schema_payload()["request"]

        field = schema["$defs"]["ParsedPart"]["properties"]["provenance"]
        (named,) = [branch for branch in field["anyOf"] if branch.get("type") == "string"]
        assert named["oneOf"] == [
            {
                "const": "provenance/Table0",
                "title": "Table 0",
                "description": "What table 0 measures.",
                "x-opt-in": False,
            },
            {
                "const": "provenance/Table1",
                "title": "Table 1",
                "description": "What table 1 measures.",
                "x-opt-in": True,
            },
        ]


def _table_provenance(base_years: list[str]) -> dict:
    return {
        "label": "Conversion tables",
        "arcs": {
            "lastDataRefreshDate": {"nodes": [{"value": "2026-10-01"}]},
            "deflatorBaseYear": {"nodes": [{"value": year} for year in base_years]},
        },
    }


def _places(names: list[str], *, pinned: int = 0) -> list[dict]:
    """Entity rows for `names`, the first `pinned` of them posted with a dcid."""
    return [
        {"text": name, "dcid": f"country/{name}"} if i < pinned else {"text": name}
        for i, name in enumerate(names)
    ]


def _chunks(names: list[str], *, coded: bool) -> list[dict]:
    """Parts of at most `SEARCH_MAX_PART_ENTITIES` rows over `names`, each naming a code
    when `coded`."""
    return [
        {
            "variable_text": "debt service",
            "entities": [
                {"text": name} for name in names[start : start + SEARCH_MAX_PART_ENTITIES]
            ],
            **({"source_code": f"DT.CODE.{start}"} if coded else {}),
        }
        for start in range(0, len(names), SEARCH_MAX_PART_ENTITIES)
    ]


_COUNTRIES = [f"Country{i:02d}" for i in range(54)]


def _past_the_entity_cap() -> list[dict]:
    """Seven code parts, within the part cap, naming 98 distinct entities: 96 names to
    resolve and two pinned dcids to confirm."""
    return [
        *_chunks([f"Place{i}" for i in range(96)], coded=True),
        {
            "variable_text": "debt service",
            "source_code": "DT.CODE.PINNED",
            "entities": _places(["Pinned0", "Pinned1"], pinned=2),
        },
    ]


class TestEntityCap:
    """A request names at most `max_entities` distinct entities across its parts: the dcids
    `confirm_part_pins` reads and the names the fan-out resolves (`fanout._pre_resolved`)."""

    @pytest.mark.parametrize(
        ("parts", "refused"),
        [
            pytest.param(
                _chunks(
                    [f"Place{i}" for i in range(SEARCH_MAX_PARTS * SEARCH_MAX_PART_ENTITIES)],
                    coded=False,
                ),
                False,
                id="six-free-text-parts-of-sixteen",
            ),
            pytest.param(
                [
                    {
                        "variable_text": "debt service",
                        "source_code": f"DT.CODE.{i}",
                        "entities": [
                            {"text": _COUNTRIES[(i * 7 + k) % len(_COUNTRIES)]}
                            for k in range(SEARCH_MAX_PART_ENTITIES)
                        ],
                    }
                    for i in range(SEARCH_MAX_CODE_PARTS)
                ],
                False,
                id="code-parts-over-the-same-54-countries",
            ),
            pytest.param(
                [
                    *_chunks([f"Place{i}" for i in range(95)], coded=True),
                    *[
                        {
                            "variable_text": "debt",
                            "source_code": f"DT.X.{i}",
                            "entities": _places(["Pinned"], pinned=1),
                        }
                        for i in range(3)
                    ],
                ],
                False,
                id="one-dcid-pinned-in-three-parts-counts-once",
            ),
            pytest.param(
                [
                    *_chunks([f"Place{i}" for i in range(96)], coded=True),
                    {
                        "variable_text": "debt",
                        "source_code": "DT.X",
                        "entities": _places(["Pinned"], pinned=1),
                    },
                ],
                True,
                id="a-pinned-dcid-counts-beside-the-names",
            ),
            pytest.param(
                _chunks([f"Place{i}" for i in range(97)], coded=True), True, id="ninety-seven"
            ),
        ],
    )
    def test_the_cap_counts_pinned_dcids_and_names(self, parts, refused):
        parsed = [ParsedPart.model_validate(part) for part in parts]
        if not refused:
            check_entity_count(parsed, pointer="/input/parts")
            return
        with pytest.raises(EngineInputError) as excinfo:
            check_entity_count(parsed, pointer="/input/parts")
        assert (excinfo.value.code, excinfo.value.pointer) == ("request_invalid", "/input/parts")

    def test_pre_resolution_runs_at_most_the_leg_limit_of_batches_at_once(self):
        """Each surface an identity is posted under is its own resolver batch, and no more
        than `max_variable_concurrency` of them run at once."""
        parts = [
            interpreted_part(
                "debt service", entities=("Kenya",), entity_surfaces={"Kenya": f"Kenya {i}"}
            )
            for i in range(SEARCH_MAX_CODE_PARTS)
        ]
        running = peak = calls = 0

        class _Resolver:
            async def resolve(self, names):
                nonlocal running, peak, calls
                running += 1
                calls += 1
                peak = max(peak, running)
                await asyncio.sleep(0)
                running -= 1
                return [NotFound() for _ in names]

        asyncio.run(_pre_resolved(parts, resolver=_Resolver(), deadline=time.monotonic() + 30))

        assert calls == len(parts)
        assert peak == settings().max_variable_concurrency

    def test_pre_resolution_stops_every_batch_once_one_fails(self):
        """A failing resolver batch cancels the batches in flight, and no queued batch
        starts after the failure reaches the caller."""
        parts = [
            interpreted_part(
                "debt service", entities=("Kenya",), entity_surfaces={"Kenya": f"Kenya {i}"}
            )
            for i in range(SEARCH_MAX_CODE_PARTS)
        ]
        starts = cancelled = 0

        class _Resolver:
            async def resolve(self, names):
                nonlocal starts, cancelled
                starts += 1
                if starts == 1:
                    await asyncio.sleep(0)
                    raise RuntimeError("resolver down")
                try:
                    for _ in range(5):
                        await asyncio.sleep(0)
                except asyncio.CancelledError:
                    cancelled += 1
                    raise
                return [NotFound() for _ in names]

        async def run() -> tuple[int, int]:
            with pytest.raises(RuntimeError, match="resolver down"):
                await _pre_resolved(parts, resolver=_Resolver(), deadline=time.monotonic() + 30)
            starts_at_failure = starts
            for _ in range(20):
                await asyncio.sleep(0)
            return starts_at_failure, starts

        starts_at_failure, starts_after = asyncio.run(run())

        assert starts_at_failure < len(parts)
        assert starts_after == starts_at_failure
        assert cancelled == starts_at_failure - 1
