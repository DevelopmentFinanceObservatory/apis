"""The request examples the Presentation routes publish in the OpenAPI document.

The cards chart net bilateral ODA disbursements from DAC providers to Kenya, the spec the Search and
Datasets examples use (`dfo_apis.datasets.openapi_examples`). A card identifies the spec alone, so each
environment draws it on its newest version. The frame reads name the version stored in dev and
production.

Cards and shares are named by ids an earlier call returns: `POST /api/presentation/components`
returns a `cmp_` id, and `POST /api/presentation/shares` an eight-character share id. No card or
share is kept as a fixture, so their examples use ids of the right shape made of zeros, which
every environment answers 404.

`ComponentIdPath`, `RevisionPath` and `ShareIdPath` declare a path parameter with its example,
for the routes that share it.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Path

from dfo_data_tools.platform.vocabulary.sample_data import (
    KENYA_ODA_CONTENT_VERSION,
    KENYA_ODA_SPEC_ID,
)
from dfo_data_tools.platform.web.examples import openapi_example

_UNKNOWN_COMPONENT_ID = "cmp_" + "0" * 26
_UNKNOWN_SHARE_ID = "0" * 8
_KENYA_ODA_STAT_VAR = "dcid:Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"

_KENYA_ODA_LINE_CHART = {
    "type": "line_chart",
    "frame_ref": {"spec_id": KENYA_ODA_SPEC_ID},
    "select": {
        "stat_var": _KENYA_ODA_STAT_VAR,
        "financingProvider": "DACOfficialDonors",
        "financingRecipient": "country/KEN",
    },
    "window": {"start": "2000", "end": "2024"},
    "title": "Net ODA to Kenya",
}
_ONE_CARD = [{"component_id": _UNKNOWN_COMPONENT_ID, "revision": 1}]

SPEC_ID = openapi_example("Net ODA to Kenya", KENYA_ODA_SPEC_ID)
CONTENT_VERSION = openapi_example(
    "A version of net ODA to Kenya stored in dev and production", KENYA_ODA_CONTENT_VERSION
)
COMPONENT_ID = openapi_example(
    "A card's id, which POST /api/presentation/components returns", _UNKNOWN_COMPONENT_ID
)
REVISION = openapi_example("The card's first revision", 1)
SHARE_ID = openapi_example(
    "A share's id, which POST /api/presentation/shares returns", _UNKNOWN_SHARE_ID
)
SLOT = openapi_example("The share's first card", 1)
FORMAT = openapi_example("CSV", "csv")
BUNDLE = openapi_example("The bare file", False)
FRAME_DIMENSION = openapi_example("The recipients", "financingRecipient")
FRAME_QUERY = openapi_example("Recipients whose names match Ken", "Ken")
HISTORY_LIMIT = openapi_example("Ten entries", 10)
SAMPLE_LIMIT = openapi_example("Ten shares", 10)
CREATED_AFTER = openapi_example("Made in 2026 or later", "2026-01-01T00:00:00Z")
CREATED_BEFORE = openapi_example("Made before 2027", "2027-01-01T00:00:00Z")

ComponentIdPath = Annotated[str, Path(openapi_examples=COMPONENT_ID)]
RevisionPath = Annotated[int, Path(ge=1, openapi_examples=REVISION)]
ShareIdPath = Annotated[str, Path(openapi_examples=SHARE_ID)]

CREATE_COMPONENT_BODY = openapi_example(
    "A line chart of net ODA to Kenya", {"intent": _KENYA_ODA_LINE_CHART}
)
REVISE_COMPONENT_BODY = openapi_example(
    "Narrow the chart to 2010 onwards",
    {"intent": {**_KENYA_ODA_LINE_CHART, "window": {"start": "2010", "end": "2024"}}},
)
RENDER_BODY = openapi_example(
    "Draw the card on the version of net ODA to Kenya stored in dev and production",
    {"frame": {"spec_id": KENYA_ODA_SPEC_ID, "content_version": KENYA_ODA_CONTENT_VERSION}},
)
CREATE_SHARE_BODY = openapi_example(
    "Share one card live", {"cards": _ONE_CARD, "latest": True, "title": "Net ODA to Kenya"}
)
REPLACE_SHARE_BODY = openapi_example("Show one card", {"cards": _ONE_CARD})
SHARE_IMPORT_BODY = openapi_example(
    "Import a website user's live card share",
    {
        "kind": "card",
        "mode": "live",
        "owner": "user_example",
        "created_at": "2026-09-01T10:00:00Z",
        "title": "Net ODA to Kenya",
        "slots": [
            {
                "component_id": _UNKNOWN_COMPONENT_ID,
                "revision": 1,
                "frame": {
                    "spec_id": KENYA_ODA_SPEC_ID,
                    "content_version": KENYA_ODA_CONTENT_VERSION,
                },
            }
        ],
        "payload": {},
        "write_token_sha256": "0" * 64,
    },
)
