"""Route 5, `POST /v2/datasets`: store a dataset definition. Part of the datasets group
(`DFO_V2_MOUNT_DATASETS`), declared only while identity version 2 is on (`DFO_V2_IDENTITY`),
since every form stores an identity version 2 id.

The route runs the body checks of `checks.json_body` without the `Content-Type` and `Origin`
checks, which the contract names for routes 4 and 8 and `/v2/mcp` only: a body over 64 KiB
answers `413 payload_too_large`, and a compressed body or JSON nested deeper than 32 levels
`400 request_invalid`. Past the body checks it admits the request as `write`
(`admission.Admission.admit`): a token of the caller's per-minute rate and one of its daily
count, or `429` with `Retry-After`. Three forms store:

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
- `{"import": {...}}` imports an identity version 1 definition, one the contract's
  `DefinitionV1` schema admits (else `400 request_invalid` at the member it refuses), through
  the importer over the cutover taxonomy snapshot (`import_v1.import_publishable`, the import
  the cutover rehearsal runs), so the definition gets the id it got, or would have got, at
  cutover. The imported definition is stored as a restore under that id. The version 1 id is
  looked up first: one the id map has answers `200` with the dataset it maps to, and one the
  id-map load recorded as held (`datasets.held_id`) answers `422` with the recorded reason as
  the code, `merge_unverified` among them. A definition the importer holds answers `422` with
  its reason as the code: `no_family`, `pinned_variable` or `placement_error`.

Each form stores through `builds.store_definition`, the store and registry problems route 8's
promotion shares, over `registry.store_v2_definition`, the path the id-map loader also takes. A
dataset this call registered answers `201` with `Location`, one the registry already had
`200`, each with route 6's body for the stored dataset (`datasets.served_definition`,
`datasets.dataset_body`) and `no-store`. A quarantined id, or one the registry has other bytes
under, answers `409 identity_quarantined` and quarantines the collision. A registry or store
that does not answer gives a retryable `503 service_unavailable`.

- `{"base": "spec_...", "options": [...], "set": {...}, "clear": [...]}` edits a stored base
  dataset (`_edited`), which resolves as route 6 resolves an id, an old id the id map has
  editing the dataset it moved to. `options` are scope option ids, applied first by compiling
  the base's scope with them switched on and every other axis kept
  (`scope_edit.options_definition`), with no model call; `set` and `clear` then apply to the
  result (`datasets.identities.edit.apply_edit`). The edited definition stores as a new
  definition does. A base at either identity version edits to an identity version 2 dataset.

The `derive` form is not served yet: it answers `422 requested_option_unavailable`.
"""

from __future__ import annotations

import asyncio
import functools
import json
import re
from collections.abc import Mapping
from typing import Any

import jsonschema
from dfo_spec_kit.identity import IdentityError, mint_spec_id, spec_id_from_value
from fastapi import APIRouter, Depends, Request, Response

from dfo_apis.datasets.identities.edit import EditRefused, apply_edit
from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_publishable
from dfo_apis.stores.database.v2_versions import get_held_reason, get_id_mapping
from dfo_apis.stores.specs.registry import V2Stored
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import canonicalize, prepare_definition
from dfo_apis.v2.answer.identity_entry import NotDescribable, describe_entry
from dfo_apis.v2.builds import store_definition
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.contract import document
from dfo_apis.v2.datasets import dataset_body, served_definition
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.known import DatasetMoved, dataset_unknown, registered_dataset
from dfo_apis.v2.limits.ledger import WRITE_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.scope_edit import checked_options, options_definition
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_NEW = frozenset({"definition"})
_RESTORE = frozenset({"id", "definition"})
_IMPORT = frozenset({"import"})
_UNSERVED = {"derive": "derive"}
_EDIT = frozenset({"base", "options", "set", "clear"})


def definitions_router(cell: RuntimeCell) -> APIRouter:
    """Route 5, reading the runtime in `cell`."""
    router = APIRouter()
    checked_body = json_body(cross_site=False)

    @router.post("/v2/datasets")
    async def post_dataset(
        request: Request,
        # A default, not `Annotated`: the module's postponed annotations cannot name this
        # function's local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        await runtime.admission.admit(request, WRITE_CLASS)
        return await asyncio.to_thread(_post, runtime, body)

    return router


def _post(runtime: DatasetsRuntime, body: object) -> Response:
    """Store the definition `body` posts and answer route 6's body for it."""
    if isinstance(body, dict) and frozenset(body) == _IMPORT:
        definition, supplied_id = _imported(runtime, body["import"])
    elif isinstance(body, dict) and "base" in body:
        definition, supplied_id = _edited(runtime, body), None
    else:
        definition, supplied_id = _stored_form(body)
        if supplied_id is not None:
            supplied_id = _current_id(runtime, supplied_id)
    if definition is None:
        # A version 1 id the id map has: the load stored its dataset with the mapping.
        assert supplied_id is not None
        dataset_id, stored = supplied_id, V2Stored.EXISTING
    else:
        dataset_id, canonical = _canonical(definition, supplied_id=supplied_id)
        stored = store_definition(runtime.store, dataset_id=dataset_id, canonical=canonical)
    with runtime.store.transaction() as tx:
        content = dataset_body(tx, served_definition(tx, dataset_id))
    if stored is V2Stored.NEW:
        return json_response(
            content, status_code=201, headers={"Location": f"/v2/datasets/{dataset_id}"}
        )
    return json_response(content)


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
            detail="The body is {definition}, {id, definition}, an edit, a derive or an import.",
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


def _edited(runtime: DatasetsRuntime, body: Mapping[str, Any]) -> dict[str, Any]:
    """The definition the edit `body` gives: its base's, with its `options` applied and then
    its `set` and `clear`.

    Raises:
        ProblemError: `400 request_invalid` for a member the form does not take, an edit
            with no change, or a derived base, and each code `apply_edit` and
            `scope_edit.options_definition` refuse with. `404 dataset_unknown` and
            `409 identity_quarantined` as route 6 answers the base.
    """
    if extra := sorted(body.keys() - _EDIT):
        raise ProblemError(
            "request_invalid",
            detail="An edit is {base, options, set, clear}.",
            pointer=f"/{extra[0]}",
        )
    if not body.keys() & {"options", "set", "clear"}:
        raise ProblemError(
            "request_invalid", detail="An edit needs options, set or clear.", pointer=""
        )
    base_id = body["base"]
    if not isinstance(base_id, str) or not re.fullmatch(_SPEC_ID, base_id):
        raise ProblemError("request_invalid", detail="The base is a spec_ id.", pointer="/base")
    options = checked_options(body["options"]) if "options" in body else []
    base_id = _current_id(runtime, base_id)
    with runtime.store.transaction() as tx:
        stored = served_definition(tx, base_id).stored
    if stored is None:
        raise dataset_unknown(base_id)
    try:
        base = describe_entry(stored).identity
    except NotDescribable:
        raise ProblemError(
            "request_invalid",
            detail="A derived dataset has no scope, roles, window, unit or facets to edit.",
            pointer="/base",
        ) from None
    with runtime.request_scope():
        coverage = get_coverage_service().snapshot()
        definition = options_definition(base, options, base_id=base_id, coverage=coverage)
    if "set" not in body and "clear" not in body:
        return definition
    try:
        return apply_edit(definition, set=body.get("set"), clear=body.get("clear"))
    except EditRefused as refused:
        raise ProblemError(refused.code, detail=refused.detail, pointer=refused.pointer) from None


def _imported(runtime: DatasetsRuntime, definition: object) -> tuple[Mapping[str, Any] | None, str]:
    """The identity version 2 definition the version 1 `definition` imports to under the
    cutover taxonomy, and its id. A version 1 id the id map has gives no definition and the id
    it maps to, before any import.

    Raises:
        ProblemError: `400 request_invalid` for a definition the `DefinitionV1` schema or the
            version 1 identity core refuses, with the pointer of the member it refuses, and
            `422` with the reason as the code for a version 1 id the id-map load recorded as
            held or a definition the importer holds.
    """
    error = jsonschema.exceptions.best_match(_v1_validator().iter_errors(definition))
    if error is not None:
        pointer = "".join(f"/{step}" for step in error.absolute_path)
        raise ProblemError("request_invalid", detail=error.message, pointer=f"/import{pointer}")
    assert isinstance(definition, dict)
    try:
        old_id = spec_id_from_value(definition)
    except IdentityError as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer="/import") from None
    with runtime.store.transaction() as tx:
        mapping = get_id_mapping(tx, old_id)
        recorded = None if mapping is not None else get_held_reason(tx, old_id)
    if mapping is not None:
        return None, mapping.new_id
    if recorded is not None:
        raise ProblemError(recorded, detail=f"The importer held {old_id}: {recorded}.")
    rules = enabled_rules()
    reference = Reference(key=old_id, spec_id=old_id, definition=definition)
    try:
        canonical = import_publishable(reference, rules.baseline, dict(rules.aliases))
    except Held as held:
        raise ProblemError(str(held), detail=f"The importer holds {old_id}: {held}.") from None
    except IdentityError as exc:
        raise ProblemError("placement_error", detail=str(exc)) from None
    return json.loads(canonical), mint_spec_id(canonical)


@functools.cache
def _v1_validator() -> jsonschema.protocols.Validator:
    """The contract's `DefinitionV1` schema, the identity version 1 definition."""
    root = {"$ref": "#/components/schemas/DefinitionV1", "components": document()["components"]}
    return jsonschema.Draft202012Validator(root)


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
