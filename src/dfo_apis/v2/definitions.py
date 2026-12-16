"""Route 5, `POST /v2/datasets`: store a dataset definition. Part of the datasets group
(`DFO_V2_MOUNT_DATASETS`), declared only while identity version 2 is on (`DFO_V2_IDENTITY`),
since every form stores an identity version 2 id.

The route runs the body checks of `checks.json_body` without the `Content-Type` and `Origin`
checks, which the contract names for routes 4 and 8 and `/v2/mcp` only: a body over 64 KiB
answers `413 payload_too_large`, and a compressed body or JSON nested deeper than 32 levels
`400 request_invalid`. Past the body checks it takes a token of the caller's per-minute `write`
rate (`rates.CallerRates.meter`) or answers `429 rate_limited` with `Retry-After`, and every
response from there on has the count's `X-RateLimit-*` headers. Two forms store:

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
dataset this call stored, its registry row or its dataset row, answers `201` with `Location`, so
a definition the daily delete removed is stored again with `201`, and one already stored
`200`, each with route 6's body for the stored dataset (`known.resolve_dataset`,
`datasets.dataset_body`) and `no-store`. A quarantined id, or one the registry has other bytes
under, answers `409 identity_quarantined` and quarantines the collision. A registry or store
that does not answer, a connection borrow that times out included, gives a retryable `503
service_unavailable`.

The edit form, `{"base": "spec_...", "set": {...}, "clear": [...]}`, applies `set` and `clear`
to the base's canonical definition (`edits.apply_edit`), then stores the result as a new
definition is stored, so an edit and a posted definition with the same result answer the same
id and status. The base resolves as route 6 resolves a dataset id (`known.resolve_dataset`): an
old id the id map has is replaced by its identity version 2 id, an unknown base answers `404
dataset_unknown` (`404 not_found` for an unmapped `ops_` id), and a quarantined one `409
identity_quarantined`. A base with no identity version 2 base definition, a version 1 or a
derived dataset, answers `400 request_invalid` at `/base`. A set shape whose measure differs
from the base's answers `422 edit_changes_shape` (`edits.changes_shape`). An edited definition
the canonicaliser refuses answers `400 request_invalid` at `/set`, or at `/clear` for an edit
with no `set`. An edit whose result is the base itself answers the base with `200`. A base
stored without a `family` (a restore needs none) whose edited definition the taxonomy has
families for answers `422 edit_changes_shape` at `/base` naming them, since an edit does not set a
family: post the edited definition with one.

The derive form, `{"derive": {"inputs": {...}, "steps": [...]}}`, runs the derive checks
(`derive.derive_definition`): bounds, input existence with each old input id replaced by the
id the resolver gives, depth, the canonicaliser and the roll-up rule. It then stores the result
as a new definition is stored. A restore of a derived definition runs the same checks on the
definition as written (`derive.check_restored`). The store locks each input's row, so an input
the daily delete removes after those checks answers `404 dataset_unknown` at the input
(`registry.InputMissing`), and a fixed input withdrawn after them, itself or through its input
lineage, answers the `410` the checks give it at its `version` (`registry.InputWithdrawn`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit.identity import IdentityError, mint_spec_id
from fastapi import APIRouter, Depends, Request, Response

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.registry import InputMissing, InputWithdrawn, V2Stored
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import canonicalize, prepare_definition
from dfo_apis.v2.builds import serving_release, store_definition
from dfo_apis.v2.callers import v2_caller
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.datasets import dataset_body, stored_definition
from dfo_apis.v2.derive import check_restored, derive_definition
from dfo_apis.v2.edits import apply_edit, changes_shape
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.known import DatasetMoved, registered_dataset, resolve_dataset
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.rates import RateClass
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.versions import withdrawal_problem

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_NEW = frozenset({"definition"})
_RESTORE = frozenset({"id", "definition"})
_EDIT = frozenset({"base", "set", "clear"})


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
        count = runtime.rates.meter(
            request,
            v2_caller(request, principals=runtime.principals, caller=runtime.settings.caller),
            RateClass.WRITE,
        )
        inputs_at = "/derive" if isinstance(body, dict) and "derive" in body else "/definition"
        if isinstance(body, dict) and "base" in body:
            dataset_id, canonical = _edited(runtime, body)
        elif isinstance(body, dict) and "derive" in body:
            if extra := sorted(frozenset(body) - {"derive"}):
                raise ProblemError(
                    "request_invalid",
                    detail="A derive body has derive alone.",
                    pointer=f"/{extra[0]}",
                )
            dataset_id, canonical = derive_definition(runtime, body["derive"])
        else:
            definition, supplied_id = _stored_form(body)
            if supplied_id is not None:
                supplied_id = _current_id(runtime, supplied_id)
                if "inputs" in definition or "steps" in definition:
                    check_restored(runtime, definition)
            dataset_id, canonical = _canonical(definition, supplied_id=supplied_id)
        try:
            stored = store_definition(runtime, dataset_id=dataset_id, canonical=canonical)
        except InputWithdrawn as withdrawn:
            with runtime.store.transaction() as tx:
                raise withdrawal_problem(
                    tx, withdrawn.withdrawal, pointer=f"{inputs_at}/inputs/{withdrawn.name}/version"
                ) from None
        except InputMissing as missing:
            raise _input_missing(missing, canonical=canonical, at=inputs_at) from None
        serving = serving_release(runtime)
        with runtime.store.transaction() as tx:
            content = dataset_body(tx, resolve_dataset(tx, dataset_id), serving=serving)
        if stored is V2Stored.NEW:
            return json_response(
                content,
                status_code=201,
                headers={**count.headers, "Location": f"/v2/datasets/{dataset_id}"},
            )
        return json_response(content, headers=count.headers)

    return router


def _stored_form(body: object) -> tuple[Mapping[str, Any], str | None]:
    """The definition of a new or restore body and the restore's stated id.

    Raises:
        ProblemError: `400 request_invalid` for a body of no form.
    """
    if not isinstance(body, dict):
        raise ProblemError("request_invalid", detail="The body is a JSON object.", pointer="")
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


def _edited(runtime: DatasetsRuntime, body: Mapping[str, Any]) -> tuple[str, bytes]:
    """The id and canonical bytes of the edit `body` applied to its base's definition: the
    base's definition unchanged when the edit changes nothing.

    Raises:
        ProblemError: `400 request_invalid` for an edit of the wrong form, a base with no
            identity version 2 base definition or an edited definition the canonicaliser
            refuses, `422 edit_changes_shape` for a set shape of another measure or a changed
            edit of a familyless base the taxonomy has families for, and as `_base_definition`
            raises.
    """
    if extra := sorted(frozenset(body) - _EDIT):
        raise ProblemError(
            "request_invalid", detail="An edit has base, set and clear.", pointer=f"/{extra[0]}"
        )
    base_id = body["base"]
    if not isinstance(base_id, str) or not (
        re.fullmatch(_SPEC_ID, base_id) or re.fullmatch(_OPS_ID, base_id)
    ):
        raise ProblemError("request_invalid", detail="The base is a dataset id.", pointer="/base")
    dataset_id, base = _base_definition(runtime, base_id)
    edited = apply_edit(base, body)
    changes = body.get("set", {})
    rules = enabled_rules()
    if "shape" in changes and changes_shape(base, changes["shape"], rules=rules):
        raise ProblemError(
            "edit_changes_shape",
            detail=f"An edit keeps the measure of {dataset_id}. Post a definition to ask for "
            "another measure.",
            pointer="/set/shape",
        )
    try:
        canonical = canonicalize(edited, rules=rules)
    except IdentityError as exc:
        pointer = "/set" if "set" in body else "/clear"
        raise ProblemError("request_invalid", detail=str(exc), pointer=pointer) from None
    edited_id = mint_spec_id(canonical)
    if edited_id == dataset_id:
        return dataset_id, canonical
    if "family" not in edited:
        document = engine_definition(json.loads(canonical))
        if families := sorted(
            family.id for family in rules.working.families_for(document["shape"])
        ):
            raise ProblemError(
                "edit_changes_shape",
                detail=f"{dataset_id} has no family, and an edit sets none. Post the edited "
                f"definition with a family: {', '.join(families)}.",
                pointer="/base",
            )
    return edited_id, canonical


def _base_definition(runtime: DatasetsRuntime, base_id: str) -> tuple[str, dict[str, Any]]:
    """The identity version 2 id and canonical base definition of the edit base `base_id`,
    resolved as route 6 resolves a dataset id, with an old id the id map has replaced by its
    identity version 2 id.

    Raises:
        ProblemError: `404 not_found` for an `ops_` id the id map does not have, `404
            dataset_unknown` for an unknown id, `409 identity_quarantined` for a quarantined
            one, and `400 request_invalid` at `/base` for a version 1 or derived dataset.
    """
    with runtime.store.transaction() as tx:
        if re.fullmatch(_OPS_ID, base_id) and v2_versions.get_id_mapping(tx, base_id) is None:
            raise ProblemError("not_found", detail=f"No dataset {base_id}.")
        try:
            known = resolve_dataset(tx, base_id)
        except DatasetMoved as moved:
            known = resolve_dataset(tx, moved.new_id)
        definition = stored_definition(tx, known)
    if definition is None or "inputs" in definition or "steps" in definition:
        raise ProblemError(
            "request_invalid",
            detail=f"{known.id} has no identity version 2 base definition to edit.",
            pointer="/base",
        )
    return known.id, definition


def _input_missing(missing: InputMissing, *, canonical: bytes, at: str) -> ProblemError:
    """The `404 dataset_unknown` of an input the store found missing, at the input, or at its
    `dataset` or `version` for a fixed input, under `at`, the derive or the definition."""
    pointer = f"{at}/inputs/{missing.name}"
    value = json.loads(canonical)["inputs"][missing.name]
    if isinstance(value, dict):
        pointer += "/version" if value["version"] == missing.input_id else "/dataset"
    return ProblemError(
        "dataset_unknown", detail=f"{missing.input_id} is not stored.", pointer=pointer
    )


def _current_id(runtime: DatasetsRuntime, dataset_id: str) -> str:
    """`dataset_id`, or the identity version 2 id the id map moved it to, by the resolver's
    rule (`known.registered_dataset`): a registered identity version 2 id reads no map row."""
    try:
        with runtime.store.transaction() as tx:
            registered_dataset(tx, dataset_id)
    except DatasetMoved as moved:
        return moved.new_id
    return dataset_id


def _canonical(
    definition: Mapping[str, Any], *, supplied_id: str | None, pointer: str = "/definition"
) -> tuple[str, bytes]:
    """The id and canonical bytes of `definition`. A new definition (`supplied_id` is `None`)
    runs the family requirement (`v2.prepare_definition`), and a restore checks only that its
    bytes hash to `supplied_id`.

    Raises:
        ProblemError: `400 request_invalid` at `pointer` for a definition the canonicaliser
            refuses, and at `/id` for a restore whose bytes hash to another id.
    """
    rules = enabled_rules()
    try:
        if supplied_id is None:
            return prepare_definition(definition, rules=rules)
        canonical = canonicalize(definition, rules=rules)
    except IdentityError as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer=pointer) from None
    dataset_id = mint_spec_id(canonical)
    if dataset_id != supplied_id:
        raise ProblemError(
            "request_invalid",
            detail=f"The definition hashes to {dataset_id}, not {supplied_id}.",
            pointer="/id",
        )
    return dataset_id, canonical


__all__ = ["definitions_router"]
