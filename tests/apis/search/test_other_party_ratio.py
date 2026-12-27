"""A ratio asked over one party's total where every reading held divides by the other's.

DAC2a states ODA per head of the recipient's population (`DatasetDeclaration.ratio_base_axis`),
so it holds no ODA per person in Sweden. The part refuses, says what is held, and offers it
as requests that answer. Each case posts a parsed part to the composed search app over
offline doubles and reads the answer route 4 projects from it.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.reading.matches.quantity import without_ratio
from dfo_apis.search.render.parts.no_data import OtherPartyRatio, other_party_sentence
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from tests.apis.search.test_status_rule import _index_row_node

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_TOTAL = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
_PER_CAPITA = f"{_TOTAL}_AsAFractionOf_Count_Person"
_HEALTH = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance110_"
    "CRSPurposeCode120_Nominal"
)
_SWE, _KEN, _KOR = "country/SWE", "country/KEN", "country/KOR"
_YEARS = [2020, 2021, 2022]
_FLOW = RoleNames(donor="financingProvider", recipient="financingRecipient")
_PER_PERSON = {"form": "per_person"}


def _node(series: str) -> dict:
    """The graph node of the index row `series`, with no denominator arc on a total."""
    node = _index_row_node(series)
    if series != _PER_CAPITA:
        del node["arcs"]["measurementDenominator"]
    return node


class _NearestLLM:
    """Declines every reading of the menu and names the first refused one as nearest."""

    async def generate_structured(self, *, prompt, system, schema):
        reply = schema(
            chosen_shape_index=0, ask="no reading is per person", nearest_refused_index=0
        )
        return reply, None


def _ask(text: str, *entities: dict) -> dict:
    return {"parts": [{"text": text, "quantity": _PER_PERSON, "entities": list(entities)}]}


@pytest.mark.parametrize(
    ("ratio", "places", "sentence"),
    [
        (
            OtherPartyRatio(
                "origin", "other", "Gross national income", ratio_held=True, total_held=False
            ),
            ["Kenya", "Uganda"],
            "The data held is a share of the provider's gross national income, not Kenya and "
            "Uganda's.",
        ),
        (
            OtherPartyRatio("destination", "area", None, ratio_held=True, total_held=False),
            [],
            "The data held is per unit of the recipient's land area, not the provider's.",
        ),
    ],
)
def test_the_sentence_names_the_total_held(ratio, places, sentence) -> None:
    assert other_party_sentence(ratio, places=places, measure="ODA") == sentence


@pytest.mark.parametrize(
    ("text", "measure"),
    [
        ("ODA per capita", "ODA"),
        ("per-capita ODA", "ODA"),
        ("humanitarian aid (per person)", "humanitarian aid"),
        ("ODA as a share of GNI", "ODA"),
        ("ODA as % of GNI", "ODA"),
        ("ODA as a share of GNI for health", None),
        ("share of GNI", None),
        ("share of ODA per capita", None),
        ("ODA", None),
    ],
)
def test_the_measure_without_its_ratio(text: str, measure: str | None) -> None:
    assert without_ratio(text) == measure
