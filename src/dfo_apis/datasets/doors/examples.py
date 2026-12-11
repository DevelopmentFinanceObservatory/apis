"""The request examples the Datasets routes publish in the OpenAPI document.

Most read or mint net bilateral ODA disbursements from DAC providers to Kenya, the spec
`POST /api/search/resolve` answers for "ODA to Kenya" (`dfo_data_tools.platform.vocabulary.sample_data`).
`KENYA_ODA_CONTENT_VERSION` and `KENYA_ODA_FRAME_DIGEST` name a version stored in the dev
and production environments. A content version and its artefacts' digests depend on the data an
environment read, so an environment that minted the spec later has it under other versions,
which `GET /api/datasets/{id}/versions` lists. The description routes read gross ODA
disbursements to Kenya from each provider, a version available in both environments whose providers,
cooperation modalities, purposes and types of finance each take more than one value.

A derived frame, its recipe, a background operation and an export are named by ids an earlier
call returns: `POST /api/datasets/analysis`, a background `POST /api/datasets` and
`POST /api/datasets/exports`. No such id is kept as a fixture, so the examples that read one use
ids of the right shape made of zeros, which every environment answers 404. The publish example
writes a frame under ids made of ones, and the recipe write names that frame, so the
two run in turn. The recipe is the canonical one (`schema_version` 2) the analysis route stores
for a sum of net ODA to Kenya over its observation groups, its hashes computed at import by
`recipe_store.recipe_hashes` under this build's execution identity.

`SpecIdPath`, `ContentVersionPath` and the other aliases declare a path parameter with its
example, for the routes that share it.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Path

from dfo_analysis_engine.identity.execution_identity import current_execution_identity
from dfo_apis.datasets.analysis.recipes.forms import RECIPE_FORM, recipe_hashes
from dfo_apis.datasets.analysis.recipes.root_options import canonical_options
from dfo_data_tools.platform.vocabulary.sample_data import (
    KENYA_ODA_CONTENT_VERSION,
    KENYA_ODA_DEFINITION,
    KENYA_ODA_FRAME_DIGEST,
    KENYA_ODA_SPEC_ID,
)
from dfo_data_tools.platform.web.examples import openapi_example

_KENYA_GROSS_ODA_SPEC_ID = "spec_05cb85e86ac9399a0e9ae83234b21dc4"
_KENYA_GROSS_ODA_CONTENT_VERSION = "cv_b63019af80ce6ad4c6d94ff2497c2590"

_UNKNOWN_DERIVED_SPEC_ID = "ops_" + "0" * 32
_UNKNOWN_DERIVED_CONTENT_VERSION = "ocv_" + "0" * 32
_UNKNOWN_DIGEST = "sha256:" + "0" * 64
_UNKNOWN_REPLAY_KEY = "rpk_" + "0" * 32
# The frame the publish example writes, apart from the all-zero pair the 404 examples name.
_PUBLISHED_SPEC_ID = "ops_" + "1" * 32
_PUBLISHED_CONTENT_VERSION = "ocv_" + "1" * 32

_KENYA_ODA_VERSION = {"spec_id": KENYA_ODA_SPEC_ID, "content_version": KENYA_ODA_CONTENT_VERSION}

SPEC_ID = openapi_example("Net ODA to Kenya", KENYA_ODA_SPEC_ID)
CONTENT_VERSION = openapi_example(
    "A version of net ODA to Kenya stored in dev and production", KENYA_ODA_CONTENT_VERSION
)
DIGEST = openapi_example("The frame file of that version", KENYA_ODA_FRAME_DIGEST)
DESCRIBED_ID = openapi_example(
    "Gross ODA disbursements to Kenya from each provider", _KENYA_GROSS_ODA_SPEC_ID
)
DESCRIBED_CONTENT_VERSION = openapi_example(
    "A version of it stored in dev and production", _KENYA_GROSS_ODA_CONTENT_VERSION
)
DERIVED_SPEC_ID = openapi_example(
    "A derived frame's id, which POST /api/datasets/analysis returns", _UNKNOWN_DERIVED_SPEC_ID
)
DERIVED_CONTENT_VERSION = openapi_example(
    "A derived frame's content version", _UNKNOWN_DERIVED_CONTENT_VERSION
)
DERIVED_DIGEST = openapi_example("A derived frame file's digest", _UNKNOWN_DIGEST)
PUBLISHED_SPEC_ID = openapi_example(
    "The id of the frame the publish example writes", _PUBLISHED_SPEC_ID
)
PUBLISHED_CONTENT_VERSION = openapi_example(
    "The content version of the frame the publish example writes", _PUBLISHED_CONTENT_VERSION
)

SpecIdPath = Annotated[str, Path(openapi_examples=SPEC_ID)]
ContentVersionPath = Annotated[str, Path(openapi_examples=CONTENT_VERSION)]
DigestPath = Annotated[str, Path(openapi_examples=DIGEST)]
DescribedIdPath = Annotated[str, Path(openapi_examples=DESCRIBED_ID)]
DescribedContentVersionPath = Annotated[str, Path(openapi_examples=DESCRIBED_CONTENT_VERSION)]
DerivedIdPath = Annotated[str, Path(openapi_examples=DERIVED_SPEC_ID)]
DerivedContentVersionPath = Annotated[str, Path(openapi_examples=DERIVED_CONTENT_VERSION)]
DerivedDigestPath = Annotated[str, Path(openapi_examples=DERIVED_DIGEST)]

OPERATION_ID = openapi_example(
    "A background operation's id, which a background POST /api/datasets returns",
    "op_" + "0" * 64,
)
EXPORT_ID = openapi_example(
    "An export's id, which POST /api/datasets/exports returns", "exp_" + "0" * 32
)
REPLAY_KEY = openapi_example("A recipe's replay key", _UNKNOWN_REPLAY_KEY)
HEADS_SPEC_ID = openapi_example("Net ODA to Kenya", [KENYA_ODA_SPEC_ID])
VERSIONS_LIMIT = openapi_example("Ten versions", 10)
VALUES_PROPERTY = openapi_example("The providers", "financingProvider")
VALUES_LIMIT = openapi_example("Ten values", 10)

REGISTER_BODY = openapi_example(
    "Register net ODA to Kenya", {"schema_version": 1, "definition": KENYA_ODA_DEFINITION}
)

MINT_BODY = openapi_example(
    "Mint net ODA to Kenya as Parquet",
    {
        "schema_version": 1,
        "input": {
            "kind": "spec_id",
            "spec_id": KENYA_ODA_SPEC_ID,
            "definition": KENYA_ODA_DEFINITION,
        },
        "options": {"format": "parquet"},
    },
)

DEFINITION_OPTIONS_BODY = openapi_example(
    "The options of net ODA to Kenya", {"schema_version": 1, "definition": KENYA_ODA_DEFINITION}
)

DEFINITION_MEMBERS_BODY = openapi_example(
    "The StatVars net ODA to Kenya reads",
    {"schema_version": 1, "definition": KENYA_ODA_DEFINITION},
)

REFRESH_BODY = openapi_example("Refresh the stored version of net ODA to Kenya", _KENYA_ODA_VERSION)

ANALYSIS_BODY = openapi_example(
    "Sum net ODA to Kenya over its series",
    {
        "tree": {
            "verb": "aggregate",
            "arguments": {"aggregation": "sum"},
            "inputs": {"data": _KENYA_ODA_VERSION},
        }
    },
)

ANCHOR_BODY = openapi_example(
    "The latest period net ODA to Kenya holds",
    {
        "roots": [_KENYA_ODA_VERSION],
        "populations": [{"spec_id": KENYA_ODA_SPEC_ID, "bindings": {}}],
    },
)

PIN_BODY = openapi_example(
    "Keep the frame file of that version",
    {"schema_version": 1, "artifact_digest": KENYA_ODA_FRAME_DIGEST},
)

EXPORT_BODY = openapi_example(
    "Export the newest version of net ODA to Kenya as a CSV bundle",
    {"frame": {"spec_id": KENYA_ODA_SPEC_ID}, "format": "csv", "bundle": True},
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


def _kenya_oda_sum_recipe() -> dict[str, object]:
    """The canonical recipe of a sum of net ODA to Kenya over its observation groups, as the analysis route
    stores it: one root read as the route reads a root with no columns, under the hashes
    `recipe_hashes` gives it and this build's execution identity."""
    body: dict[str, object] = {
        "schema_version": RECIPE_FORM,
        "execution_identity": current_execution_identity().canonical_string(),
        "tree": {
            "op_spec": {
                "identity_version": 1,
                "verb": "aggregate",
                "frame_ref": _KENYA_ODA_VERSION,
                "parameters": {"aggregation": "sum"},
            },
            "inputs": {"frame_ref": {"root": 0}},
        },
        "roots": [
            {
                "schema_version": 1,
                "frame": _KENYA_ODA_VERSION,
                "dataset": _KENYA_ODA_VERSION,
                "options": canonical_options({}),
                "scope": {},
            }
        ],
    }
    normal_form_hash, replay_key = recipe_hashes(body)
    return {**body, "normal_form_hash": normal_form_hash, "replay_key": replay_key}


RECIPE_BODY = openapi_example(
    "Store the recipe of the frame the publish example writes: net ODA to Kenya summed over "
    "its series",
    _kenya_oda_sum_recipe(),
)
