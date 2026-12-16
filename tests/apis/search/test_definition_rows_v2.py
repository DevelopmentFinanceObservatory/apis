"""Definition rows Search writes at identity version 2, run in a child process.

Search fixes its identity models when it imports them, from `DFO_V2_IDENTITY`, so these tests
run only in a process started with the setting on: `run_at_identity_version_2` starts one for
a test of this module, over the contract's fixture taxonomy. In any other process they skip.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import AsyncGenerator, Collection, Mapping
from pathlib import Path

import pytest

from dfo_apis.stores.database.definition_rows import DefinitionRow
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.v2 import prepare_definition

_ROOT = Path(__file__).resolve().parents[3]
_TAXONOMY = _ROOT / "contract" / "identity-v2" / "taxonomy.fixture.json"
_OUT = "DFO_TEST_DEFINITION_ROWS_OUT"

pytestmark = pytest.mark.skipif(
    identity_runtime.IdentitySettings().v2_identity is not True,
    reason="runs in a process started with DFO_V2_IDENTITY on (run_at_identity_version_2)",
)


def run_at_identity_version_2(
    test: str, out: Path, *, definition: Mapping[str, object] | None = None
) -> dict[str, DefinitionRow]:
    """Run `test` of this module in a child pytest with identity version 2 on, handing it
    `definition`, and return the rows it wrote to `out`. Starting the child costs a few
    seconds."""
    handed = {"DFO_TEST_DEFINITION": json.dumps(definition)} if definition is not None else {}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:testmon",
            "-p",
            "no:xdist",
            f"{__file__}::{test}",
        ],
        env={**os.environ, **handed, "DFO_V2_IDENTITY": "true", _OUT: str(out)},
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    return {
        key: DefinitionRow(identity_version=row["identity_version"], definition=row["definition"])
        for key, row in json.loads(out.read_text()).items()
    }


def fixture_rules() -> identity_runtime.IdentityRules:
    """The identity rules of the contract's fixture taxonomy."""
    taxonomy = identity_runtime.Taxonomy.model_validate_json(_TAXONOMY.read_bytes())
    return identity_runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})


@pytest.fixture
def rules(monkeypatch: pytest.MonkeyPatch) -> identity_runtime.IdentityRules:
    rules = fixture_rules()
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: rules)
    return rules


class _Recorder:
    """A `DefinitionWriter` that keeps what it is asked to write and knows no other id."""

    def __init__(self) -> None:
        self.rows: dict[str, DefinitionRow] = {}

    async def write(self, rows: Mapping[str, DefinitionRow]) -> None:
        self.rows |= rows

    async def confirm(self, dataset_ids: Collection[str]) -> set[str]:
        return set()


def _save(rows: Mapping[str, DefinitionRow]) -> None:
    Path(os.environ[_OUT]).write_text(
        json.dumps(
            {
                key: {"identity_version": row.identity_version, "definition": row.definition}
                for key, row in rows.items()
            }
        )
    )


def test_the_rows_of_a_minted_spec(rules):
    """The row `definitions_first` writes for the Spec Search mints from the version 1 query
    of the public definition it is handed, before the event naming the Spec."""
    from dfo_apis.search.models.spec.spec_id import mint_identity
    from search.engine.definition_rows import definitions_first
    from search.engine.events import SentenceEvent

    definition = json.loads(os.environ["DFO_TEST_DEFINITION"])
    _, canonical = prepare_definition(definition, rules=rules)
    query = identity_runtime.legacy_member_document(
        identity_runtime.registry_projection(json.loads(canonical), "2")
    )
    source = recompute_identity(query)

    async def events() -> AsyncGenerator[SentenceEvent]:
        spec_id, _ = mint_identity(identity_runtime.import_search_query(source.identity))
        yield SentenceEvent(variable_index=0, spec_id=spec_id, sentence_plan=[], slots=[])

    async def run() -> _Recorder:
        recorder = _Recorder()
        async for _ in definitions_first(events(), recorder):
            pass
        return recorder

    _save(asyncio.run(run()).rows)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)
def test_the_rows_of_a_composite_answer(monkeypatch, rules):
    """The rows of the DAC2a answer for ODA from France to every recipient."""
    from tests.apis.search import test_dac2a_destination_populations as dac2a
    from tests.apis.search.support._harness import offline_resolve

    dac2a.patched_coverage(monkeypatch, dac2a.HELD)
    recorder = _Recorder()
    offline_resolve(
        dac2a.SCENARIOS["H1"](),
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(),
        definition_rows=recorder,
    )
    _save(recorder.rows)
