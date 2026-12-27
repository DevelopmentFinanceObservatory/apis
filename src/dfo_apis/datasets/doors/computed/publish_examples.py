"""OpenAPI examples for a client-published computed frame."""

from dfo_data_tools.platform.vocabulary.sample_data import KENYA_ODA_CONTENT_VERSION
from dfo_data_tools.platform.web.examples import openapi_example

# The frame the publish example writes, apart from the all-zero pair the 404 examples name.
_PUBLISHED_SPEC_ID = "ops_" + "1" * 32
_PUBLISHED_CONTENT_VERSION = "ocv_" + "1" * 32

PUBLISHED_SPEC_ID = openapi_example(
    "The id of the frame the publish example writes", _PUBLISHED_SPEC_ID
)
PUBLISHED_CONTENT_VERSION = openapi_example(
    "The content version of the frame the publish example writes", _PUBLISHED_CONTENT_VERSION
)

_ONE_ROW_FRAME = [
    {"stat_var": "dcid:Exemplar", "time_period": "2020", "value": 1.0, "recipient": "country/KEN"}
]

PUBLISH_BODY = openapi_example(
    "Publish a one-row derived frame (changed rows need a new spec_id and content_version)",
    {
        "schema_version": 1,
        "spec_id": _PUBLISHED_SPEC_ID,
        "content_version": _PUBLISHED_CONTENT_VERSION,
        "role_keys": ["recipient"],
        "rows": _ONE_ROW_FRAME,
        "input_content_versions": [KENYA_ODA_CONTENT_VERSION],
    },
)
