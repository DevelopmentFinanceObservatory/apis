"""Route 5, `POST /v2/datasets`: store a dataset definition. Part of the datasets group
(`DFO_V2_MOUNT_DATASETS`), declared only while identity version 2 is on (`DFO_V2_IDENTITY`),
since every form stores an identity version 2 id.

The route runs the checks of `checks.json_body` without the `Origin` check, so any origin may
post: a `Content-Type` other than `application/json` answers `415 unsupported_media_type` with
`Accept-Post`, a body over 64 KiB `413 payload_too_large`, and a compressed body or JSON nested
deeper than 32 levels `400 request_invalid`. Past the body checks it admits the request as `write`
(`admission.Admission.admit`), taking a token of the caller's per-minute rate and one of
its daily count, or answering `429` with `Retry-After`. Every response from there on
has the per-minute window's `X-RateLimit-*` headers. Three forms store:

- `{"definition": {...}}` canonicalises the definition (`v2.prepare_definition`) and stores it
  under the id its bytes hash to. A definition that omits `party_totals` and has an open party
  role is stored with `left_out`, the canonicaliser's default. One that names a variable opens no
  party, so its `left_out` leaves out the totals of the parties it does not name, and one that omits
  it keeps them (`roles.unstated_party_axes`). A definition that omits
  `family` where the taxonomy has its five-tuple answers `400 request_invalid` naming the
  families to choose from. One that asks for the unit its series is declared in, such as constant
  2015 US dollars, is stored without it (`edits.without_declared_unit`).
- `{"id": "spec_...", "definition": {...}}` restores. An old id the id map has, by the rule
  route 6 resolves it with (`known.registered_dataset`), is replaced by its identity version 2
  id first, so a restore under an old id stores, and answers, the dataset the old id moved to.
  A restore whose RFC 8785 bytes are the bytes the registry holds under `id` is trusted: the
  registry's bytes are stored, and no alias table, taxonomy, graph or line check is read, so
  an alias row, a graph change or the daily delete since the store leaves it restorable. A
  trusted derived restore still has its inputs resolved against the store
  (`derive.check_held_inputs`), so an unknown or quarantined input refuses it as route 6
  refuses that input. Any
  other restore is checked as a new definition is, without the family requirement: it is
  canonicalised under the current rules and its canonical bytes must hash to `id`, else `400
  request_invalid` at `/id`, and its members are checked against the graph.

A new definition, a restore the registry does not hold, and an edit's `set`, have their role
members and facet values checked against the bound release's graph before anything is stored.
The check is `edit_checks.check_graph_refs`, with the role rule the Datasets mint and route 4 refuse by.
The codes an edit's `set.slots` binds are checked against its code index
(`edit_checks.checked_edit`). A member the graph has no node for,
such as a spoken name, under any role, or a node of a kind its flow role does not take answers
`422 invalid_role_ref` at the member, such as `/set/roles/recipient/0`. A facet value the
graph has no node for answers `422 requested_option_unavailable` at its axis, such as
`/set/facets/unit`.

A definition no version of which can build is refused in every form but a trusted restore
(`edit_checks.check_buildable`): `422 requested_option_unavailable` at `open_roles` for an open
role other than provider and recipient, at `roles/<role>` for a role no data has, such as
`recipent`, and at `facets/provenance` for a null provenance. A definition or an edit that
states a graph's name for a side of a measured flow, such as `creditor`, answers the same at the
role (`edit_checks.check_stated_roles`), and a stored one keeps its edits. The
detail says what to state instead, which for `place` is nothing, since a definition that names
no place holds every place.

Every form stores through `builds.store_definition`, the store and registry problems route 8's
promotion shares, over `registry.store_v2_definition`, the path the id-map loader also takes. A
dataset this call stored, its registry row or its dataset row, answers `201` with `Location`, so
a definition the daily delete removed is stored again with `201`, and one already stored
`200`, with route 6's body for the stored dataset (`datasets.served_definition`,
`datasets.dataset_body`) and `no-store`. A quarantined id, or one the registry has other bytes
under, answers `409 identity_quarantined` and quarantines the collision. A registry or store
that does not answer, a connection borrow that times out included, gives a retryable `503
service_unavailable`.

The edit form, `{"base": "spec_...", "options": [...], "set": {...}, "clear": [...]}`, has at
least one of `options`, `set` and `clear`. The base resolves as route 6 resolves a dataset id
(`known.known_definition`). An old id the id map has is replaced by its identity version 2
id, an unknown base answers `404 dataset_unknown`, an unmapped `ops_` id among them, and a
quarantined one `409 identity_quarantined`. `options` are scope option ids, applied first by
compiling the base's scope with them switched on and every other axis kept unless it
conflicts with them (`scope_edit.options_definition`). That calls no model, so a base at
either identity version edits to an identity version 2 dataset. `set` and `clear` then apply
to that result, or, with no `options`, to the base's public definition
(`edits.edited_definition`), a version 2 base's canonical definition or a version 1 base's
import under the cutover taxonomy (`scope_edit.public_v2`). The import is the one the
options arm runs, so an edit of a version 1 base gives the identity version 2 dataset the
same edit of its import gives. A definition the importer refuses answers `422` with its
reason as the code. The result stores as a new definition is stored, so an edit and a
posted definition with the same result answer the same id and status. A derived base, and
one whose definition this process does not read, answer `400 request_invalid` at `/base` in
every form. A set shape whose measure differs from the base's answers `422
edit_changes_shape` (`edits.changes_shape`). An edited definition the canonicaliser refuses
answers `400 request_invalid` at `/set`, or at `/clear` for an edit with no `set`, or at
`/options` for an edit with neither. An edit whose result is the base itself answers the
base with `200`. A base stored without a `family` (a restore needs none) whose edited
definition the taxonomy has families for answers `422 edit_changes_shape` at `/base` naming
them. An edit does not set a family, so post the edited definition with one.

The whole form, `{"base": "spec_...", "whole": {"axis": ..., "option": ...}}`, resolves its
base as the edit form does and stores the base's whole on that axis
(`whole_edit.whole_definition`), with no model call. It has base and whole alone, else
`400 request_invalid` at the other member. Its body adds `whole`, the axis, the kind, the
whole's option and any side option it rebinds. A whole the base does not have answers 422
with the derivation's code and cause, and a ready edit for every whole it has in its place.

`POST /internal/datasets/imports` with `{"import": {...}}` imports an identity version 1
definition for the assistant, whose saved work states such definitions, one the contract's
`DefinitionV1` schema admits (else `400 request_invalid` at the member it refuses). It goes
through the importer over the cutover taxonomy snapshot (`import_v1.import_publishable`, the
import the cutover rehearsal runs), so the definition gets the id it got, or would have got, at
cutover. The imported definition is stored as a restore under that id. The version 1 id is looked
up first. One the id map has answers `200` with the dataset it maps to. One the id-map load
recorded as refused (`datasets.held_id`) answers `422` with the recorded reason as the code,
`merge_unverified` among them, whatever the taxonomy digest it was recorded under (`_imported`).
Only `admin load-id-map` writes or clears a `datasets.held_id` record. This route reads it. A
definition the importer refuses answers `422` with its reason as the code, such as `no_family`,
`pinned_variable` or `placement_error`.

The derive form, `{"derive": {"inputs": {...}, "steps": [...]}}`, runs the derive checks
(`derive.derive_definition`): bounds, input existence with each old input id replaced by the id
the resolver gives, depth, the canonicaliser and the roll-up rule. It then stores the result as
a new definition is stored. A restore of a derived definition runs the same checks on the
definition as written (`derive.check_restored`), and a trusted one the input checks alone
(`derive.check_held_inputs`). The store locks each input's row, so an input the daily delete
removes after those checks answers `404 dataset_unknown` at the input, or `404 version_unknown`
at its `version` (`registry.InputMissing`), and a fixed input withdrawn after them answers the
`410` the checks give it at its `version` (`registry.InputWithdrawn`).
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
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.vocabulary.roles import unstated_party_axes

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_NEW = frozenset({"definition"})
_RESTORE = frozenset({"id", "definition"})
_EDIT = frozenset({"base", "options", "set", "clear"})


def definitions_router(cell: RuntimeCell) -> APIRouter:
    """Route 5, reading the runtime in `cell`."""
    router = APIRouter()
    checked_body = json_body(check_origin=False)

    @router.post("/v2/datasets")
    async def post_dataset(
        request: Request,
        # A default, not `Annotated`: the module's postponed annotations cannot name this
        # function's local `checked_body`.
        body: object = Depends(checked_body),
    ) -> Response:
        runtime = cell.get()
        admitted = await runtime.admission.admit(request, WRITE_CLASS)
        return await blocking(
            _post, runtime, body, admitted.window.headers(), tier=admitted.caller.tier
        )

    return router


def imports_router(cell: RuntimeCell, *, principals: Callable[[], Principals]) -> APIRouter:
    """The first-party import of an identity version 1 definition, reading the runtime in
    `cell`."""
    router = APIRouter(route_class=first_party_route_class(principals))
    checked_body = json_body(check_origin=False)

    @router.post("/internal/datasets/imports", include_in_schema=False)
    async def import_dataset(request: Request, body: object = Depends(checked_body)) -> Response:
        runtime = cell.get()
        admitted = await runtime.admission.admit(request, WRITE_CLASS)
        return await blocking(_import, runtime, body, tier=admitted.caller.tier)

    return router


def _import(runtime: DatasetsRuntime, body: object) -> Response:
    """Store the dataset that the version 1 definition of `body` imports to, and answer route 6's
    body for it."""
    if not isinstance(body, dict) or frozenset(body) != {"import"}:
        raise ProblemError("request_invalid", detail="The body is {import}.", pointer="")
    definition, dataset_id = _imported(runtime, body["import"])
    canonical = None
    if definition is not None:
        dataset_id, canonical = _canonical(definition, supplied_id=dataset_id)
        check_buildable(canonical, pointer=lambda member: f"/import/{member}")
    return _stored(runtime, dataset_id, canonical, inputs_at="/import")


def _post(runtime: DatasetsRuntime, body: object, headers: Mapping[str, str]) -> Response:
    """Store the definition `body` posts and answer route 6's body for it, with `headers`, the
    admission's `X-RateLimit-*` headers."""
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
            held = _held_restore(runtime, supplied_id, definition)
            if held is not None:
                # A trusted restore reads no rule, taxonomy or graph.
                definition, stated = json.loads(held), None
                if "inputs" in definition:
                    check_held_inputs(runtime, definition)
            elif "inputs" in definition or "steps" in definition:
                check_restored(runtime, definition)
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
    """Store `canonical` as `dataset_id` and answer route 6's body for it, with `whole` and
    `headers`. `canonical` is `None` for a dataset that is stored already: that of a version 1 id
    the id map has, which the load stored with the mapping."""
    stored = V2Stored.EXISTING
    if canonical is not None:
        try:
            stored = store_definition(runtime.store, dataset_id=dataset_id, canonical=canonical)
        except InputWithdrawn as withdrawn:
            with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
                raise withdrawal_problem(
                    tx, withdrawn.withdrawal, pointer=f"{inputs_at}/inputs/{withdrawn.name}/version"
                ) from None
        except InputMissing as missing:
            raise _input_missing(missing, at=inputs_at) from None
    serving = serving_release(runtime)
    observed_between_parties = between_parties(runtime)
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    index observes by no party the definition leaves unstated."""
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


def _imported(runtime: DatasetsRuntime, definition: object) -> tuple[Mapping[str, Any] | None, str]:
    """The identity version 2 definition the version 1 `definition` imports to under the
    cutover taxonomy, and its id. A version 1 id the id map has comes back as the id
    it maps to, without a definition, before any import.

    A version 1 id recorded as refused (`datasets.held_id`) answers its recorded reason whatever
    the taxonomy digest the record states. Only `admin load-id-map` writes or clears a `datasets.held_id` record, so
    this function writes no record and reads no digest.

    Raises:
        ProblemError: as `v1_id` and `imported_v1` raise, and `422` with the recorded reason as
            the code for a version 1 id in `datasets.held_id`.
    """
    old_id = v1_id(definition)
    assert isinstance(definition, dict)
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    """The version 1 id of the identity version 1 `definition` an import posts.

    Raises:
        ProblemError: `400 request_invalid` for a definition the `DefinitionV1` schema or the
            version 1 identity core refuses, with the pointer of the member it refuses.
    """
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
    """The identity version 2 definition the version 1 `definition`, whose id is `old_id`,
    imports to through the importer over the cutover taxonomy snapshot of `rules`
    (`import_v1.import_publishable`), and its id.

    Raises:
        ProblemError: `422` with the importer's reason as the code for a definition it
            refuses, `placement_error` for one the identity core refuses on the way.
    """
    reference = Reference(key=old_id, spec_id=old_id, definition=dict(definition))
    try:
        canonical = import_publishable(reference, rules.baseline, dict(rules.aliases))
    except (Held, IdentityError) as exc:
        # `import_publishable` raises `Held` with a `HeldReason` only.
        reason = cast("HeldReason", str(exc)) if isinstance(exc, Held) else "placement_error"
        raise ProblemError(reason, detail=f"The importer holds {old_id}: {exc}.") from None
    return json.loads(canonical), mint_spec_id(canonical)


def imported_definition(definition: object, *, rules: IdentityRules) -> tuple[str, str, bytes]:
    """The version 1 id of `definition` and the id and canonical bytes of the identity
    version 2 dataset route 5's import form stores for it under `rules`. The id map and the refusal records have no entry for
    that id. It runs `v1_id`, `imported_v1`, then the restore canonicaliser `_post`.

    Raises:
        ProblemError: the problem route 5 answers the import with.
    """
    old_id = v1_id(definition)
    assert isinstance(definition, dict)
    imported, dataset_id = imported_v1(old_id, definition, rules=rules)
    return (old_id, *_canonical(imported, supplied_id=dataset_id, rules=rules))


@functools.cache
def _v1_validator() -> jsonschema.protocols.Validator:
    """The contract's `DefinitionV1` schema, the identity version 1 definition."""
    root = {"$ref": "#/components/schemas/DefinitionV1", "components": document()["components"]}
    return jsonschema.Draft202012Validator(root)


def _edited(runtime: DatasetsRuntime, body: Mapping[str, Any]) -> tuple[str, bytes]:
    """The id and canonical bytes of the edit `body`: its base's definition with its `options`
    applied (`scope_edit.options_definition`), then its `set` and `clear`, checked as
    `edit_checks.checked_edit` checks every edit routes 4, 5 and 7 offer or store.

    Raises:
        ProblemError: `400 request_invalid` for an edit of the wrong form, an edit with no
            change, or a base it cannot edit, `422 edit_changes_shape` for a set shape of
            another measure, every code `options_definition` refuses with, and as
            `_edit_base`, `_canonical` and `checked_edit` raise.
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
    """The checks route 5 judges every definition and edit it stores by, over the bound
    release's code index and the Datasets graph (`edit_checks.edit_checks`). Routes 4 and 7
    check the edits they offer by the same checks (`mount.build_v2_app`). Call where a
    release is bound: inside `runtime.request_scope()` or Search's request scope."""
    deps = runtime.definition_deps()
    return edit_checks(code_index=deps.code_index, graph=deps.graph)


def _whole_edited(
    runtime: DatasetsRuntime, body: Mapping[str, Any]
) -> tuple[str, bytes, dict[str, Any]]:
    """The id and canonical bytes of the whole edit `body`, the whole of its base on one axis
    (`whole_edit.whole_definition`), and the response's `whole` member.

    Raises:
        ProblemError: `400 request_invalid` for a body with a member other than base and
            whole, a base that is no dataset id, or a whole of the wrong form, and as
            `_edit_base`, `whole_definition` and `_canonical` raise.
    """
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
    """The edit base `base_id`, resolved as route 6 resolves a dataset id, with an old id the
    id map has replaced by its identity version 2 id.

    Raises:
        ProblemError: `404 dataset_unknown` for an unknown id, an `ops_` id the id map does
            not have among them, and `409 identity_quarantined` for a quarantined one.
    """
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        if re.fullmatch(_OPS_ID, base_id) and get_id_mapping(tx, base_id) is None:
            raise dataset_unknown(base_id)
        try:
            return served_definition(tx, base_id)
        except DatasetMoved as moved:
            return served_definition(tx, moved.new_id)


def _base_definition(known: KnownDefinition) -> dict[str, Any]:
    """The identity version 2 public definition the edit base `known` gives a `set` and
    `clear`, a version 2 base's canonical definition or a version 1 base's import under the
    cutover taxonomy (`scope_edit.public_v2`) of its identity as stored. The options arm
    reads it too (`whole_edit.stored_base`).

    Raises:
        ProblemError: `400 request_invalid` at `/base` for a derived dataset or a dataset
            this process does not read (`whole_edit.unreadable_base`). It is `422` with the
            importer's reason as the code for a version 1 definition the import refuses, and
            `422 placement_error` for one the identity rules do not read.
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
    """The identity version 2 public definition of the edit base `known`, at either identity
    version, with the scope `options` switched on (`scope_edit.options_definition`), compiled
    under the bound release's coverage.

    Raises:
        ProblemError: as `whole_edit.stored_base` raises for the base, every code
            `options_definition` refuses with, and `scope_edit.not_applicable` where reading
            the base's stored scope finds an option in a record of it that its identity
            cannot take.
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
    """The `404` of an input the store found missing (`known.missing_input_code`), at the
    input, or at its `dataset` or `version` for a fixed input, under `at`, the derive or the
    definition."""
    pointer = f"{at}/inputs/{missing.name}"
    if missing.member is not None:
        pointer += f"/{missing.member}"
    return ProblemError(
        missing_input_code(missing),
        detail=f"{missing.input_id} is not stored.",
        pointer=pointer,
    )


def _current_id(runtime: DatasetsRuntime, dataset_id: str) -> str:
    """`dataset_id`, or the identity version 2 id the id map moved it to, by the resolver's
    rule (`known.registered_dataset`): a registered identity version 2 id reads no map row."""
    try:
        with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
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
    """The id and canonical bytes of `definition` under `rules`, `enabled_rules` by default.
    A new definition (`supplied_id` is `None`) loses a unit its series is in already
    (`edits.without_declared_unit`) and runs the family requirement (`v2.prepare_definition`),
    and a restore the registry does not hold checks only that its canonical bytes hash to `supplied_id`.

    Raises:
        ProblemError: `400 request_invalid` at `pointer` for a definition the canonicaliser
            refuses, and at `/id` for a restore whose bytes hash to another id.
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
) -> bytes | None:
    """The bytes the registry holds under `dataset_id` when they are the RFC 8785 bytes of
    `definition` as written (`reader.held_v2_bytes`), else `None`. Only these restores are
    trusted: the registry row survives the daily delete, so the server stored these bytes
    under this id once.

    Raises:
        StoredBytesMismatch: the registry's bytes do not hash to `dataset_id`.
    """
    written = _exact_bytes(definition)
    if written is None:
        return None
    with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        held = held_v2_bytes(tx, dataset_id)
    return held if held == written else None


def _exact_bytes(definition: Mapping[str, Any]) -> bytes | None:
    """The RFC 8785 bytes of `definition` as written, or `None` for a document RFC 8785 cannot
    encode, such as one with a non-finite number."""
    try:
        return canonicalize_bytes(dict(definition))
    except (ValueError, TypeError, UnicodeError):
        return None


__all__ = ["definitions_router", "imported_definition", "imports_router"]
