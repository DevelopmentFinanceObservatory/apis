"""The DFO client contract.

Ships, as package data, what the DFO Python and TypeScript clients read: the
caller action for each refusal code, the code of each error and warning a
client raises or issues itself, the website proxy's refusal codes and retired
routes, the DatasetRef, stored-versions, saved-file and provenance formats with
their examples, and the client rules with their vectors. Every accessor reads
the installed files through `importlib.resources`.
"""

from dfo_client_contract.contract import (
    RULES,
    actions,
    actions_schema,
    client_codes,
    client_codes_schema,
    contract_dir,
    dataset_ref_schema,
    provenance_examples,
    provenance_schema,
    proxy_codes,
    proxy_codes_schema,
    ref_examples,
    route_tombstones,
    route_tombstones_schema,
    rule,
    rules_schema,
    saved_file_examples,
    saved_file_schema,
    stored_versions_schema,
    warning_codes,
    warning_codes_schema,
)

__all__ = [
    "RULES",
    "actions",
    "actions_schema",
    "client_codes",
    "client_codes_schema",
    "contract_dir",
    "dataset_ref_schema",
    "provenance_examples",
    "provenance_schema",
    "proxy_codes",
    "proxy_codes_schema",
    "ref_examples",
    "route_tombstones",
    "route_tombstones_schema",
    "rule",
    "rules_schema",
    "saved_file_examples",
    "saved_file_schema",
    "stored_versions_schema",
    "warning_codes",
    "warning_codes_schema",
]
