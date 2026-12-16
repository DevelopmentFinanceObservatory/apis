"""Route 5, `POST /v2/datasets`: store a dataset definition. Part of the datasets group
(`DFO_V2_MOUNT_DATASETS`), declared only while identity version 2 is on (`DFO_V2_IDENTITY`),
since every form stores an identity version 2 id.

The route runs the body checks of `checks.json_body` without the `Content-Type` and `Origin`
checks, which the contract names for routes 4 and 8 and `/v2/mcp` only: a body over 64 KiB
answers `413 payload_too_large`, and a compressed body or JSON nested deeper than 32 levels
`400 request_invalid`. Past the body checks it takes a token of the caller's per-minute `write`
rate (`rates.CallerRates`) or answers `429 rate_limited` with `Retry-After`. Two forms store:

- `{"definition": {...}}` canonicalises the definition (`v2.prepare_definition`) and stores it
  under the id its bytes hash to. A definition that omits `party_totals` and has an open party
  role is stored with `left_out`, the canonicaliser's default. A definition that omits
  `family` where the taxonomy has its five-tuple answers `400 request_invalid` naming the
  families to choose from.
- `{"id": "spec_...", "definition": {...}}` restores: the definition is stored as written when
  its canonical bytes hash to `id`, with no family requirement, else `400 request_invalid` at
  `/id`. An old id the id map has, by the rule route 6 resolves it with
  (`known.registered_dataset`), is replaced by its identity version 2 id first, so a restore
  under an old id stores, and answers, the dataset the old id moved to.

Both store through `builds.store_definition`, the store and registry problems route 8's
promotion shares, over `registry.store_v2_definition`, the path the id-map loader also takes. A
dataset this call registered answers `201` with `Location`, one the registry already had
`200`, each with route 6's body for the stored dataset (`known.resolve_dataset`,
`datasets.dataset_body`) and `no-store`. A quarantined id, or one the registry has other bytes
under, answers `409 identity_quarantined` and quarantines the collision. A registry or store
that does not answer gives a retryable `503 service_unavailable`.

The edit form (`base`, `set`, `clear`) and the `derive` form are not served yet: each answers
`422 requested_option_unavailable`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit.identity import IdentityError, mint_spec_id
from fastapi import APIRouter, Depends, Request, Response

from dfo_apis.stores.specs.registry import V2Stored
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import canonicalize, prepare_definition
from dfo_apis.v2.builds import serving_release_read_at, store_definition
from dfo_apis.v2.callers import v2_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.datasets import dataset_body
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.known import DatasetMoved, registered_dataset, resolve_dataset
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.rates import RateClass
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_NEW = frozenset({"definition"})
_RESTORE = frozenset({"id", "definition"})
_UNSERVED = {"base": "edit", "derive": "derive"}


def definitions_router(cell: RuntimeCell) -> APIRouter:
    """Route 5, reading the runtime in `cell`."""
    router = APIRouter()
    checked_body = json_body(cross_site=False)

    @router.post("/v2/datasets")
    def post_dataset(
        request: Request,
        # A default, not `Annotated`: the module's postponed annotations cannot name this
        # function's local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        runtime.rates.admit(
            v2_caller(request, principals=runtime.principals, caller=runtime.settings.caller),
            RateClass.WRITE,
        )
        definition, supplied_id = _stored_form(body)
        if supplied_id is not None:
            supplied_id = _current_id(runtime, supplied_id)
        dataset_id, canonical = _canonical(definition, supplied_id=supplied_id)
        stored = store_definition(runtime, dataset_id=dataset_id, canonical=canonical)
        serving = serving_release_read_at(runtime)
        with runtime.store.transaction() as tx:
            content = dataset_body(
                tx, resolve_dataset(tx, dataset_id), serving_release_read_at=serving
            )
        if stored is V2Stored.NEW:
            return json_response(
                content, status_code=201, headers={"Location": f"/v2/datasets/{dataset_id}"}
            )
        return json_response(content)

    return router


def _stored_form(body: object) -> tuple[Mapping[str, Any], str | None]:
    """The definition of a new or restore body and the restore's stated id.

    Raises:
        ProblemError: `400 request_invalid` for a body of no form, and
            `422 requested_option_unavailable` for the edit and derive forms.
    """
    if not isinstance(body, dict):
        raise ProblemError("request_invalid", detail="The body is a JSON object.", pointer="")
    for key, form in _UNSERVED.items():
        if key in body:
            raise ProblemError(
                "requested_option_unavailable",
                detail=f"This server does not take the {form} form yet. Post a definition.",
            )
    keys = frozenset(body)
    if keys not in (_NEW, _RESTORE):
        extra = sorted(keys - _RESTORE)
        pointer = f"/{extra[0]}" if extra else "/definition"
        raise ProblemError(
            "request_invalid",
            detail="The body is {definition}, {id, definition}, an edit or a derive.",
            pointer=pointer,
        )
    definition = body["definition"]
    if not isinstance(definition, dict):
        raise ProblemError(
            "request_invalid", detail="The definition is a JSON object.", pointer="/definition"
        )
    if keys == _NEW:
        if "inputs" in definition or "steps" in definition:
            raise ProblemError(
                "request_invalid",
                detail="A derived definition is posted as a derive or restored with its id.",
                pointer="/definition",
            )
        return definition, None
    supplied_id = body["id"]
    if not isinstance(supplied_id, str) or not re.fullmatch(_SPEC_ID, supplied_id):
        raise ProblemError("request_invalid", detail="The id is a spec_ id.", pointer="/id")
    return definition, supplied_id


def _current_id(runtime: DatasetsRuntime, dataset_id: str) -> str:
    """`dataset_id`, or the identity version 2 id the id map moved it to, by the resolver's
    rule (`known.registered_dataset`): a registered identity version 2 id reads no map row."""
    try:
        with runtime.store.transaction() as tx:
            registered_dataset(tx, dataset_id)
    except DatasetMoved as moved:
        return moved.new_id
    return dataset_id


def _canonical(definition: Mapping[str, Any], *, supplied_id: str | None) -> tuple[str, bytes]:
    """The id and canonical bytes of `definition`. A new definition (`supplied_id` is `None`)
    runs the family requirement (`v2.prepare_definition`), and a restore checks only that its
    bytes hash to `supplied_id`.

    Raises:
        ProblemError: `400 request_invalid` at `/definition` for a definition the canonicaliser
            refuses, and at `/id` for a restore whose bytes hash to another id.
    """
    rules = enabled_rules()
    try:
        if supplied_id is None:
            return prepare_definition(definition, rules=rules)
        canonical = canonicalize(definition, rules=rules)
    except IdentityError as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer="/definition") from None
    dataset_id = mint_spec_id(canonical)
    if dataset_id != supplied_id:
        raise ProblemError(
            "request_invalid",
            detail=f"The definition hashes to {dataset_id}, not {supplied_id}.",
            pointer="/id",
        )
    return dataset_id, canonical


__all__ = ["definitions_router"]
