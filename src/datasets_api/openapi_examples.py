"""The request examples the Datasets routes publish in the OpenAPI document.

Most read or mint net bilateral ODA disbursements from DAC donors to Kenya, the spec
`POST /api/search/resolve` answers for "ODA to Kenya" (`search.engine.openapi_examples`).
`KENYA_ODA_CONTENT_VERSION` and `KENYA_ODA_FRAME_DIGEST` name a version stored in the dev
environment. A content version and its artifacts' digests depend on the data an environment
read, so another environment holds the spec under other versions, which
`GET /api/datasets/{id}/versions` lists. The description values route reads the same flows from
each DAC member, the only dimension of which more than one value is held.

A derived frame, its recipe, a background operation and an export are named by ids an earlier
call returns: `POST /api/datasets/analysis`, a background `POST /api/datasets` and
`POST /api/datasets/exports`. No such id is kept as a fixture, so their examples hold ids of the
right shape made of zeros, which every environment answers 404.

`SpecIdPath`, `ContentVersionPath` and the other aliases declare a path parameter with its
example, for the routes that share it.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Path

from dfo_platform.examples import openapi_example
from search.engine.openapi_examples import KENYA_ODA_DEFINITION, KENYA_ODA_SPEC_ID

KENYA_ODA_CONTENT_VERSION = "cv_4b548e99a2999c4d9846f0c69e0cb680"
KENYA_ODA_FRAME_DIGEST = "sha256:f106fc58e9396d1197c451d59b4ca026cd39f95e5eea459b3bfdc475645b965d"

_KENYA_ODA_BY_DONOR_SPEC_ID = "spec_13bea3b44ecfad3e82cea55daa18f97c"
_KENYA_ODA_BY_DONOR_CONTENT_VERSION = "cv_275469f8fb8351b8de0b75e43001a946"

_UNKNOWN_DERIVED_SPEC_ID = "ops_" + "0" * 32
_UNKNOWN_DERIVED_CONTENT_VERSION = "ocv_" + "0" * 32
_UNKNOWN_DIGEST = "sha256:" + "0" * 64
_UNKNOWN_REPLAY_KEY = "rpk_" + "0" * 32

_KENYA_ODA_VERSION = {"spec_id": KENYA_ODA_SPEC_ID, "content_version": KENYA_ODA_CONTENT_VERSION}

SPEC_ID = openapi_example("Net ODA to Kenya", KENYA_ODA_SPEC_ID)
CONTENT_VERSION = openapi_example(
    "A version of net ODA to Kenya stored in dev", KENYA_ODA_CONTENT_VERSION
)
DIGEST = openapi_example("The frame file of that version", KENYA_ODA_FRAME_DIGEST)
DESCRIBED_ID = openapi_example("Net ODA to Kenya from each DAC member", _KENYA_ODA_BY_DONOR_SPEC_ID)
DESCRIBED_CONTENT_VERSION = openapi_example(
    "A version of it stored in dev", _KENYA_ODA_BY_DONOR_CONTENT_VERSION
)
DERIVED_SPEC_ID = openapi_example(
    "A derived frame's id, which POST /api/datasets/analysis returns", _UNKNOWN_DERIVED_SPEC_ID
)
DERIVED_CONTENT_VERSION = openapi_example(
    "A derived frame's content version", _UNKNOWN_DERIVED_CONTENT_VERSION
)
DERIVED_DIGEST = openapi_example("A derived frame file's digest", _UNKNOWN_DIGEST)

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
    "Publish a one-row derived frame",
    {
        "schema_version": 1,
        "spec_id": _UNKNOWN_DERIVED_SPEC_ID,
        "content_version": _UNKNOWN_DERIVED_CONTENT_VERSION,
        "role_keys": ["recipient"],
        "rows": _ONE_ROW_FRAME,
        "input_content_versions": [KENYA_ODA_CONTENT_VERSION],
    },
)

RECIPE_BODY = openapi_example(
    "Store the recipe of a derived frame",
    {
        "schema_version": 1,
        "normal_form_hash": "rnf_" + "0" * 32,
        "replay_key": _UNKNOWN_REPLAY_KEY,
        "execution_identity": "engine-3|grammar-1.0.0|reduction-2",
        "tree": {"verb": "aggregate", "inputs": [{"root": 0}], "args": {"aggregation": "sum"}},
        "roots": [
            {
                "spec_id": KENYA_ODA_SPEC_ID,
                "content_version": KENYA_ODA_CONTENT_VERSION,
            }
        ],
    },
)
