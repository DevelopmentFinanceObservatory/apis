"""The request examples the Search routes publish in the OpenAPI document.

They ask for net bilateral ODA disbursements from DAC providers to Kenya (OECD DAC2a), which
`POST /api/search/resolve` resolves to `KENYA_ODA_SPEC_ID` with the definition in `dfo_data_tools.platform.vocabulary.sample_data`, which the Datasets and
Presentation routes share for their examples.
"""

from __future__ import annotations

from dfo_data_tools.platform.vocabulary.sample_data import KENYA_ODA_IDENTITY
from dfo_data_tools.platform.web.examples import openapi_example

KENYA_ODA_QUERY = "ODA to Kenya"

RESOLVE_BODY = openapi_example(
    "Resolve a question about ODA to Kenya",
    {"schema_version": 1, "input": {"kind": "raw_text", "query": KENYA_ODA_QUERY}},
)

OPTIONS_BODY = openapi_example(
    "List the recipients the ODA to Kenya spec could name instead",
    {"schema_version": 1, "identity": KENYA_ODA_IDENTITY, "for": {"role": "destination"}},
)

STATED_SCOPE_BODY = openapi_example(
    "Read the scope a question states", {"texts": ["Net ODA disbursements to Kenya"]}
)

CATALOGUE_PLACE = openapi_example("Kenya", "country/KEN")
