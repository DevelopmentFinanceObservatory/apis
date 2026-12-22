"""The closest-match rule replayed over every reading the recorded sentence panel shows.

`tests/fixtures/sentence_panel/*.jsonl.gz` holds each panel query's parts with their Specs
(`scripts/sentence_golden.py`), each Spec with its members' sentence facts. Each Spec of a
definite or candidates part is one reading, judged as assembly judges it
(`spec_closest_match_fact`): its heading's measure noun (`heading_for`) and the inputs
`closest_match.reading_inputs` builds from the Spec. The rule runs on each at every
retrieval score, and the readings it fires on must be exactly `PANEL_FIRES`. The offline corpus asserts its own firing set beside its other invariants
(`tests/eval/test_corpus_offline.CLOSEST_MATCH_FIRES`).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from dfo_apis.search.models.doors.response import CandidatesPart, DefinitePart
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.render.heading import heading_for
from scripts.sentence_golden import golden_parts
from search.engine.closest_match import shows_measure_asked, spec_closest_match_fact

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


PANEL_DIR = Path(__file__).parents[2] / "fixtures" / "sentence_panel"

PANEL_FIRES = frozenset(
    {
        # "loans from Japan to Vietnam for transport" answered with gross ODA disbursements
        # of every finance type.
        ("crs-033", "loans"),
        # One reading of two: DAC1's contribution to regional development banks, for the
        # declared measure "imputed multilateral ODA".
        ("mls-030", "imputed multilateral ODA"),
        # The declared measure GDP answered with GNI at purchasing power parity per capita.
        ("weo-020", "GDP per capita PPP"),
        ("weo-035", "GDP per capita PPP"),
        ("weo-043", "GDP per capita PPP"),
        # An IMF indicator code answered with GDP.
        ("weo-039", "GGXWDG_NGDP"),
    }
)
"""The (query id, variable text) readings the rule fires on. "aid" answered with ODA gross
disbursements, from CRS, DAC1 or DAC2a, stays silent."""


PANEL_STAYS_MARKED = frozenset(
    {
        "PPG external debt stocks, DOD",
        "World Bank core contributions",
        "aid per capita",
        "bilateral aid",
        "debt",
        "debt service",
        "debt service as a share of exports",
        "debt service payments",
        "debt service to commercial banks",
        "debt service to official bilateral creditors",
        "debt service to private creditors",
        "external debt",
        "external debt arrears",
        "external debt stocks",
        "multilateral aid",
        "multilateral aid share",
        "net financial flows on external debt",
        "short-term external debt",
        "total debt service",
    }
)
"""The variable texts of a panel answer that would state a closest match were neither binder
sure of it, beside `PANEL_FIRES`. Each names no declared measure, and has a word that its
heading and the names of its bound codes lack."""


def _fires(spec: Spec, variable_text: str) -> bool:
    fact = spec_closest_match_fact(
        spec,
        variable_text=variable_text,
        measure_noun=heading_for(spec).heading.noun.inline_text,
    )
    return fact is not None


def test_the_rule_fires_on_the_panel_readings_it_names() -> None:
    fired: set[tuple[str, str]] = set()
    marked: set[str] = set()
    readings = 0
    for path in sorted(PANEL_DIR.glob("*.jsonl.gz")):
        for text in gzip.decompress(path.read_bytes()).splitlines():
            line = json.loads(text)
            for part in golden_parts(line["parts"]):
                if part.variable_text is None:
                    continue
                if isinstance(part, DefinitePart):
                    specs = [part.spec]
                elif isinstance(part, CandidatesPart):
                    specs = part.candidates.specs
                else:
                    continue
                fires = [_fires(spec, part.variable_text) for spec in specs]
                readings += len(fires)
                if any(fires):
                    fired.add((line["id"], part.variable_text))
                elif not any(
                    shows_measure_asked(
                        spec,
                        variable_text=part.variable_text,
                        measure_noun=heading_for(spec).heading.noun.inline_text,
                    )
                    for spec in specs
                ):
                    marked.add(part.variable_text)
    assert readings, f"no reading under {PANEL_DIR}"
    assert fired == PANEL_FIRES
    assert marked == PANEL_STAYS_MARKED
