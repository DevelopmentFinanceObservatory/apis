"""What the figures of a definition count of a provider's aid."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.stores.specs.provider_scope import provider_scope_words

BILATERAL = "bilateral flows only"
CONTRIBUTIONS = "bilateral plus core contributions to multilaterals"


@pytest.mark.parametrize(
    ("table", "slots", "pinned", "recipients", "words"),
    [
        ("OECDDAC1", {"dac1AidType": "DAC1AidType1010"}, None, [], CONTRIBUTIONS),
        ("OECDDAC1", {"dac1AidType": {"exact": "DAC1AidType1010"}}, None, [], CONTRIBUTIONS),
        ("OECDDAC1", {"dac1AidType": {"set": ["DAC1AidType1010"]}}, None, [], None),
        ("OECDCreditorReportingSystem", {}, None, ["country/KEN"], BILATERAL),
        ("OECDDAC2A", {"dac2aAidType": "DAC2aAidType206"}, "ONEDAC2aBilateral", [], BILATERAL),
        ("OECDDAC2A", {"dac2aAidType": "DAC2aAidType206"}, None, [], CONTRIBUTIONS),
        (
            "OECDDAC2A",
            {"dac2aAidType": "DAC2aAidType206"},
            None,
            ["DACAllRecipients"],
            CONTRIBUTIONS,
        ),
        ("OECDDAC2A", {"dac2aAidType": "DAC2aAidType206"}, None, ["country/KEN"], None),
        ("WorldDevelopmentIndicators", {}, None, [], None),
    ],
)
def test_a_definition_says_what_it_counts_of_a_providers_aid(
    table: str, slots: dict[str, Any], pinned: str | None, recipients: list[str], words: str | None
) -> None:
    definition: dict[str, Any] = {
        "family": f"provenance/{table}@FinancialFlow|amount|measuredValue|Nominal|",
        "shape": {"measure": "amount", "slots": slots},
        "roles": {"recipient": recipients} if recipients else {},
        "facets": {"provenance": f"provenance/{pinned}"} if pinned else {},
    }

    assert provider_scope_words(definition) == words


@pytest.mark.parametrize(
    ("provider", "words"),
    [
        ("country/CAN", BILATERAL),
        ("EuropeanUnionInstitutions", BILATERAL),
        ("DACMultilaterals", None),
        ("GatesFoundation", None),
    ],
)
def test_aid_of_no_government_is_not_said_to_leave_out_core_contributions(
    provider: str, words: str | None
) -> None:
    definition = {
        "family": "provenance/OECDCreditorReportingSystem@FinancialFlow|amount|measuredValue|Nominal|",
        "shape": {"measure": "amount"},
        "roles": {"provider": [provider]},
    }

    assert provider_scope_words(definition) == words
