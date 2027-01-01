"""Step records and descriptions: the schemas, operation list and vectors as package data, and the
structure rules beyond the schemas. `check_steps` and `check_description` raise `StepsError`.
"""

from dfo_descriptions.schemas import (
    description_schema,
    operations,
    operations_schema,
    schema_dir,
    steps_schema,
)
from dfo_descriptions.structure import (
    MAX_CITE_TEXT_LENGTH,
    MAX_STEPS,
    MAX_STEPS_BYTES,
    StepsError,
    StepsErrorReason,
    check_description,
    check_steps,
    steps_bytes,
)

__all__ = [
    "MAX_CITE_TEXT_LENGTH",
    "MAX_STEPS",
    "MAX_STEPS_BYTES",
    "StepsError",
    "StepsErrorReason",
    "check_description",
    "check_steps",
    "description_schema",
    "operations",
    "operations_schema",
    "schema_dir",
    "steps_bytes",
    "steps_schema",
]
