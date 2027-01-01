"""Route 5, `POST /v2/datasets`: store a dataset definition as an identity version 2 id.

Any origin may post. A restore whose bytes are those the registry has under the id is trusted: it
reads no alias table, taxonomy, graph or line check, so that a later change to any of them leaves it
restorable, but a derived one still has its inputs checked. Any other restore, a new definition and
an edit are checked before anything is stored, and one that no version of which can build is
refused. An edit and a posted definition with the same result get the same id.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, cast

import jsonschema
from dfo_spec_kit.identity import IdentityError, mint_spec_id, spec_id_from_value
from dfo_spec_kit.identity import canonicalize as canonicalize_bytes
from fastapi import APIRouter, Depends, Request, Response

from dfo_apis.contract import document
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.analysis.builds.base_definitions import observed_party_axes
from dfo_apis.datasets.identities.import_v1 import (
    Held,
    Reference,
    import_publishable,
)
from dfo_apis.search.scope.edits import ScopeTableError
from dfo_apis.search.scope.stored_scope import read_stored_scope
from dfo_apis.stores.database.v2_versions import (
    HeldReason,
    get_held_id,
    get_id_mapping,
)
from dfo_apis.stores.specs.reader import held_v2_bytes
from dfo_apis.stores.specs.registry import InputMissing, InputWithdrawn, V2Stored
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import IdentityRules, canonicalize, prepare_definition
from dfo_apis.v2.builds import serving_release, store_definition
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.datasets import (
    between_parties,
    dataset_body,
    served_definition,
    stored_definition,
)
from dfo_apis.v2.derive import check_held_inputs, check_restored, derive_definition
from dfo_apis.v2.edit_checks import (
    EditChecks,
    check_buildable,
    check_graph_refs,
    check_slot_codes,
    check_stated_roles,
    checked_edit,
    edit_checks,
    shape_slots,
)
from dfo_apis.v2.edits import without_declared_unit
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.known import (
    DatasetMoved,
    KnownDefinition,
    check_moved,
    dataset_unknown,
    missing_input_code,
    registered_dataset,
)
from dfo_apis.v2.limits.ledger import WRITE_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.scope_edit import (
    checked_options,
    not_applicable,
    options_definition,
    public_v2,
)
from dfo_apis.v2.service import first_party_route_class
from dfo_apis.v2.versions import withdrawal_problem
from dfo_apis.v2.whole_edit import checked_whole, stored_base, unreadable_base, whole_definition
from dfo_apis.v2.work import blocking
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.platform.vocabulary.roles import unstated_party_axes

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_NEW = frozenset({"definition"})
_RESTORE = frozenset({"id", "definition"})
_EDIT = frozenset({"base", "options", "set", "clear"})


def definitions_router(cell: RuntimeCell) -> APIRouter:
    router = APIRouter()
    checked_body = json_body(check_origin=False)

    @router.post("/v2/datasets")
    async def post_dataset(
        request: Request,
        # A default, not `Annotated`: the module's postponed annotations cannot name this function's
        # local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        admitted = await runtime.admission.admit(request, WRITE_CLASS)
        return await blocking(
            _post, runtime, body, admitted.window.headers(), tier=admitted.caller.tier
        )

    return router


def imports_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    router = APIRouter(route_class=first_party_route_class(principals))
    checked_body = json_body(check_origin=False)

    @router.post("/internal/datasets/imports", include_in_schema=False)
    async def import_dataset(request: Request, body: object = Depends(checked_body)) -> Response:
        runtime = cell.get()
        admitted = await runtime.admission.admit(request, WRITE_CLASS)
        return await blocking(_import, runtime, body, tier=admitted.caller.tier)

    return router


def _import(runtime: DatasetsRuntime, body: object) -> Response:
    if not isinstance(body, dict) or frozenset(body) != {"import"}:
        raise ProblemError("request_invalid", detail="The body is {import}.", pointer="")
    definition, dataset_id = _imported(runtime, body["import"])
    canonical = None
    if definition is not None:
        dataset_id, canonical = _canonical(definition, supplied_id=dataset_id)
        check_buildable(canonical, pointer=lambda member: f"/import/{member}")
    return _stored(runtime, dataset_id, canonical, inputs_at="/import")


def _post(runtime: DatasetsRuntime, body: object, headers: Mapping[str, str]) -> Response:
    inputs_at = "/derive" if isinstance(body, dict) and "derive" in body else "/definition"
    whole: dict[str, Any] | None = None
    stated: Mapping[str, Any] | None = None
    held: bytes | None = None
    if isinstance(body, dict) and "whole" in body:
        dataset_id, canonical, whole = _whole_edited(runtime, body)
    elif isinstance(body, dict) and "base" in body:
        dataset_id, canonical = _with_party_totals_in_force(runtime, *_edited(runtime, body))
    elif isinstance(body, dict) and "derive" in body:
        if extra := sorted(frozenset(body) - {"derive"}):
            raise ProblemError(
                "request_invalid", detail="A derive body has derive alone.", pointer=f"/{extra[0]}"
            )
        dataset_id, canonical = derive_definition(runtime, body["derive"])
    else:
        definition, supplied_id = _stored_form(body)
        stated = definition
        if supplied_id is not None:
            supplied_id = _current_id(runtime, supplied_id)
            held, registered = _held_restore(runtime, supplied_id, definition)
            if held is not None:
                # A trusted restore reads no rule, taxonomy or graph.
                definition, stated = json.loads(held), None
                if "inputs" in definition:
                    check_held_inputs(runtime, definition)
            elif "inputs" in definition or "steps" in definition:
                check_restored(runtime, definition, registered=registered)
        if held is not None:
            assert supplied_id is not None
            dataset_id, canonical = supplied_id, held
        else:
            dataset_id, canonical = _canonical(definition, supplied_id=supplied_id)
            if supplied_id is None:
                dataset_id, canonical = _with_party_totals_in_force(runtime, dataset_id, canonical)
            check_buildable(canonical, pointer=lambda member: f"/definition/{member}")
            if isinstance(roles := definition.get("roles"), dict):
                check_stated_roles(definition, roles, at="/definition/roles")
        if stated is not None:
            with runtime.request_scope():
                checks = stored_edit_checks(runtime)
                check_slot_codes(
                    checks,
                    shape_slots(stated),
                    pointer="/definition/shape/slots",
                    rules=enabled_rules(),
                    systems_only=True,
                )
                check_graph_refs(
                    checks,
                    roles=stated.get("roles"),
                    facets=stated.get("facets"),
                    pointer="/definition",
                    aliases=enabled_rules().aliases,
                )
    return _stored(
        runtime, dataset_id, canonical, inputs_at=inputs_at, whole=whole, headers=headers
    )


def _stored(
    runtime: DatasetsRuntime,
    dataset_id: str,
    canonical: bytes | None,
    *,
    inputs_at: str,
    whole: dict[str, Any] | None = None,
    headers: Mapping[str, str] = MappingProxyType({}),
) -> Response:
    """`canonical` is `None` for a dataset stored already, that of a version 1 id the id map has."""
    stored = V2Stored.EXISTING
    if canonical is not None:
        try:
            stored = store_definition(runtime.store, dataset_id=dataset_id, canonical=canonical)
        except InputWithdrawn as withdrawn:
            with runtime.store.transaction() as tx:
                raise withdrawal_problem(
                    tx, withdrawn.withdrawal, pointer=f"{inputs_at}/inputs/{withdrawn.name}/version"
                ) from None
        except InputMissing as missing:
            raise _input_missing(missing, at=inputs_at) from None
    serving = serving_release(runtime)
    observed_between_parties = between_parties(runtime)
    with runtime.store.transaction() as tx:
        content = dataset_body(
            tx,
            served_definition(tx, dataset_id),
            serving=serving,
            observed_between_parties=observed_between_parties,
        )
    if whole is not None:
        content["whole"] = whole
    if stored is V2Stored.NEW:
        return json_response(
            content,
            status_code=201,
            headers={**headers, "Location": f"/v2/datasets/{dataset_id}"},
        )
    return json_response(content, headers=dict(headers))


def _with_party_totals_in_force(
    runtime: DatasetsRuntime, dataset_id: str, canonical: bytes
) -> tuple[str, bytes]:
    """The id and bytes without `party_totals` where the definition names a variable that the code
    index observes by no party the definition leaves unstated.
    """
    definition = json.loads(canonical)
    if "party_totals" not in definition or not (unstated := unstated_party_axes(definition)):
        return dataset_id, canonical
    with runtime.request_scope():
        index = runtime.definition_deps().code_index
        if unstated & observed_party_axes(index, definition["shape"]["variable"]):
            return dataset_id, canonical
    del definition["party_totals"]
    return _canonical(definition, supplied_id=None)


def _stored_form(body: object) -> tuple[Mapping[str, Any], str | None]:
    """Raises `ProblemError` (`400 request_invalid`)."""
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


def _imported(runtime: DatasetsRuntime, definition: object) -> tuple[Mapping[str, Any] | None, str]:
    """The version 2 definition the version 1 `definition` imports to, and its id.

    An id the id map has comes back without a definition. One recorded in `datasets.held_id` answers
    its recorded reason whatever taxonomy digest it states, and only `admin load-id-map` writes or
    clears that record. Raises `ProblemError`.
    """
    old_id = v1_id(definition)
    assert isinstance(definition, dict)
    with runtime.store.transaction() as tx:
        mapping = get_id_mapping(tx, old_id)
        recorded = None if mapping is not None else get_held_id(tx, old_id)
    if mapping is not None:
        return None, mapping.new_id
    if recorded is not None:
        raise ProblemError(
            recorded.reason, detail=f"The importer held {old_id}: {recorded.reason}."
        )
    return imported_v1(old_id, definition, rules=enabled_rules())


def v1_id(definition: object) -> str:
    """Raises `ProblemError` (`400 request_invalid`)."""
    error = jsonschema.exceptions.best_match(_v1_validator().iter_errors(definition))
    if error is not None:
        pointer = "".join(f"/{step}" for step in error.absolute_path)
        raise ProblemError("request_invalid", detail=error.message, pointer=f"/import{pointer}")
    try:
        return spec_id_from_value(definition)
    except IdentityError as exc:
        raise ProblemError("request_invalid", detail=str(exc), pointer="/import") from None


def imported_v1(
    old_id: str, definition: Mapping[str, Any], *, rules: IdentityRules
) -> tuple[Mapping[str, Any], str]:
    """Raises `ProblemError` (`422` with the importer's reason, or `placement_error`)."""
    reference = Reference(key=old_id, spec_id=old_id, definition=dict(definition))
    try:
        canonical = import_publishable(reference, rules.baseline, dict(rules.aliases))
    except (Held, IdentityError) as exc:
        # `import_publishable` raises `Held` with a `HeldReason` only.
        reason = cast("HeldReason", str(exc)) if isinstance(exc, Held) else "placement_error"
        raise ProblemError(reason, detail=f"The importer holds {old_id}: {exc}.") from None
    return json.loads(canonical), mint_spec_id(canonical)


@functools.cache
def _v1_validator() -> jsonschema.protocols.Validator:
    root = {"$ref": "#/components/schemas/DefinitionV1", "components": document()["components"]}
    return jsonschema.Draft202012Validator(root)


def _edited(runtime: DatasetsRuntime, body: Mapping[str, Any]) -> tuple[str, bytes]:
    """The id and canonical bytes of the edit `body`: `options` are applied first, then `set` and
    `clear`. Raises `ProblemError`.
    """
    if extra := sorted(frozenset(body) - _EDIT):
        raise ProblemError(
            "request_invalid",
            detail="An edit has base, options, set and clear.",
            pointer=f"/{extra[0]}",
        )
    if "options" not in body and "set" not in body and "clear" not in body:
        raise ProblemError(
            "request_invalid", detail="An edit has options, set, clear or some of them.", pointer=""
        )
    base_id = body["base"]
    if not isinstance(base_id, str) or not (
        re.fullmatch(_SPEC_ID, base_id) or re.fullmatch(_OPS_ID, base_id)
    ):
        raise ProblemError("request_invalid", detail="The base is a dataset id.", pointer="/base")
    options = checked_options(body["options"]) if "options" in body else None
    known = _edit_base(runtime, base_id)
    dataset_id = known.dataset.id
    if options is None:
        base = _base_definition(known)
    else:
        base = _options_definition(runtime, known, options)
    if "set" not in body and "clear" not in body:
        dataset_id, canonical = _canonical(base, supplied_id=None, pointer="/options")
        check_buildable(canonical, pointer=lambda _: "/base")
        return dataset_id, canonical
    with runtime.request_scope():
        return checked_edit(
            stored_edit_checks(runtime), base, body, base_id=dataset_id, rules=enabled_rules()
        )


def stored_edit_checks(runtime: DatasetsRuntime) -> EditChecks:
    """The checks route 5 judges every definition and edit by, which routes 4 and 7 also use. Call
    where a release is bound.
    """
    deps = runtime.definition_deps()
    return edit_checks(code_index=deps.code_index, graph=deps.graph)


def _whole_edited(
    runtime: DatasetsRuntime, body: Mapping[str, Any]
) -> tuple[str, bytes, dict[str, Any]]:
    if extra := sorted(frozenset(body) - {"base", "whole"}):
        raise ProblemError(
            "request_invalid",
            detail="A whole edit has base and whole alone.",
            pointer=f"/{extra[0]}",
        )
    base_id = body.get("base")
    if not isinstance(base_id, str) or not (
        re.fullmatch(_SPEC_ID, base_id) or re.fullmatch(_OPS_ID, base_id)
    ):
        raise ProblemError("request_invalid", detail="The base is a dataset id.", pointer="/base")
    request = checked_whole(body["whole"])
    definition, member = whole_definition(runtime, _edit_base(runtime, base_id), request)
    dataset_id, canonical = _canonical(definition, supplied_id=None, pointer="/whole")
    check_buildable(canonical, pointer=lambda _: "/base")
    return dataset_id, canonical, member


def _edit_base(runtime: DatasetsRuntime, base_id: str) -> KnownDefinition:
    """The edit base `base_id`, resolved as route 6 resolves a dataset id. Raises `ProblemError`
    (`404`, `410` or `409`).
    """
    with runtime.store.transaction() as tx:
        try:
            check_moved(tx, base_id)
        except DatasetMoved as moved:
            return served_definition(tx, moved.new_id)
        if re.fullmatch(_OPS_ID, base_id):
            raise dataset_unknown(base_id)
        return served_definition(tx, base_id)


def _base_definition(known: KnownDefinition) -> dict[str, Any]:
    """The identity version 2 public definition the edit base `known` gives a `set` and `clear`.

    Raises `ProblemError` (`400` at `/base` for a derived or unread dataset, `422` for a version 1
    definition the import or the identity rules refuse).
    """
    definition = stored_definition(known)
    if definition is None and known.dataset.identity_version != "2":
        definition = public_v2(stored_base(known))
    if definition is None:
        raise unreadable_base(known.dataset.id)
    if "inputs" in definition or "steps" in definition:
        raise ProblemError(
            "request_invalid",
            detail=f"{known.dataset.id} has no identity version 2 base definition to edit.",
            pointer="/base",
        )
    return definition


def _options_definition(
    runtime: DatasetsRuntime, known: KnownDefinition, options: list[str]
) -> dict[str, Any]:
    """The public definition of the edit base with the scope `options` switched on, under the bound
    release's coverage. Raises `ProblemError`.
    """
    base = stored_base(known)
    with runtime.request_scope():
        try:
            stored = read_stored_scope(
                base, coverage=get_coverage_service().snapshot(), identity_version=2
            )
        except ScopeTableError as exc:
            raise not_applicable(known.dataset.id, exc) from None
        return options_definition(stored, options, base_id=known.dataset.id)


def _input_missing(missing: InputMissing, *, at: str) -> ProblemError:
    pointer = f"{at}/inputs/{missing.name}"
    if missing.member is not None:
        pointer += f"/{missing.member}"
    return ProblemError(
        missing_input_code(missing),
        detail=f"{missing.input_id} is not stored.",
        pointer=pointer,
    )


def _current_id(runtime: DatasetsRuntime, dataset_id: str) -> str:
    """A registered identity version 2 id reads no map row."""
    try:
        with runtime.store.transaction() as tx:
            registered_dataset(tx, dataset_id)
    except DatasetMoved as moved:
        return moved.new_id
    return dataset_id


def _canonical(
    definition: Mapping[str, Any],
    *,
    supplied_id: str | None,
    pointer: str = "/definition",
    rules: IdentityRules | None = None,
) -> tuple[str, bytes]:
    """The id and canonical bytes of `definition`.

    A restore under an id the registry does not have checks only that its bytes hash to
    `supplied_id`. Raises `ProblemError` (`400`).
    """
    rules = enabled_rules() if rules is None else rules
    try:
        if supplied_id is None:
            return prepare_definition(without_declared_unit(definition), rules=rules)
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


def _held_restore(
    runtime: DatasetsRuntime, dataset_id: str, definition: Mapping[str, Any]
) -> tuple[bytes | None, bool]:
    """The bytes the registry has under `dataset_id` when they are those of `definition` as written,
    else `None`, and whether it has any under that id.

    Only restores of those bytes are trusted, since the registry row survives the daily delete.
    Raises `StoredBytesMismatch`.
    """
    with runtime.store.transaction() as tx:
        held = held_v2_bytes(tx, dataset_id)
    return held if held == _exact_bytes(definition) else None, held is not None


def _exact_bytes(definition: Mapping[str, Any]) -> bytes | None:
    """`None` for a document RFC 8785 cannot encode, such as one with a non-finite number."""
    try:
        return canonicalize_bytes(dict(definition))
    except (ValueError, TypeError, UnicodeError):
        return None


__all__ = ["definitions_router", "imports_router"]
