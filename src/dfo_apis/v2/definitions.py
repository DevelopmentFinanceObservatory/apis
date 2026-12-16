"""Route 5, `POST /v2/datasets`: store a dataset definition. Part of the datasets group
(`DFO_V2_MOUNT_DATASETS`), declared only while identity version 2 is on (`DFO_V2_IDENTITY`),
since every form stores an identity version 2 id.

The route runs the body checks of `checks.json_body` without the `Content-Type` and `Origin`
checks, which the contract names for routes 4 and 8 and `/v2/mcp` only: a body over 64 KiB
answers `413 payload_too_large`, and a compressed body or JSON nested deeper than 32 levels
`400 request_invalid`. Past the body checks it admits the request as `write`
(`admission.Admission.admit`), taking a token of the caller's per-minute rate and one of
its daily count, or answering `429` with `Retry-After`, and every response from there on
has the per-minute window's `X-RateLimit-*` headers. Three forms store:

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
  id-map load recorded as refused (`datasets.held_id`) under the taxonomy this process imports
  under answers `422` with the recorded reason as the code, `merge_unverified` among them.
  One recorded under another taxonomy is imported again (`_imported`). A definition the importer
  refuses answers `422` with its reason as the code, such as `no_family`, `pinned_variable`
  or `placement_error`.

A new or restored definition, and an edit's `set`, have their role members and facet values
checked against the bound release's graph before anything is stored (`check_graph_refs`, with
the role rule the Datasets mint and route 4 refuse by): a member the graph has no node for,
such as a spoken name, under any role, or a node of a kind its flow role does not take answers
`422 invalid_role_ref` at the member, such as `/set/roles/recipient/0`, and a facet value the
graph has no node for answers `422 requested_option_unavailable` at its axis, such as
`/set/facets/unit`.

Each form stores through `builds.store_definition`, the store and registry problems route 8's
promotion shares, over `registry.store_v2_definition`, the path the id-map loader also takes. A
dataset this call stored, its registry row or its dataset row, answers `201` with `Location`, so
a definition the daily delete removed is stored again with `201`, and one already stored
`200`, each with route 6's body for the stored dataset (`datasets.served_definition`,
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
conflicts with them (`scope_edit.options_definition`), with no model call, so a base at
either identity version edits to an identity version 2 dataset. `set` and `clear` then apply
to that result, or, with no `options`, to the base's public definition
(`edits.edited_definition`), a version 2 base's canonical definition or a version 1 base's
import under the cutover taxonomy (`scope_edit.public_v2`). The import is the one the
options arm runs, so an edit of a version 1 base gives the identity version 2 dataset the
same edit of its import gives, and a definition the importer refuses answers `422` with its
reason as the code. The result stores as a new definition is stored, so an edit and a
posted definition with the same result answer the same id and status. A derived base, and
one whose definition this process does not read, answer `400 request_invalid` at `/base` in
every form. A set shape whose measure differs from the base's answers `422
edit_changes_shape` (`edits.changes_shape`). An edited definition the canonicaliser refuses
answers `400 request_invalid` at `/set`, or at `/clear` for an edit with no `set`, or at
`/options` for an edit with neither. An edit whose result is the base itself answers the
base with `200`. A base stored without a `family` (a restore needs none) whose edited
definition the taxonomy has families for answers `422 edit_changes_shape` at `/base` naming
them, since an edit does not set a family: post the edited definition with one.

The whole form, `{"base": "spec_...", "whole": {"axis": ..., "option": ...}}`, resolves its
base as the edit form does and stores the base's whole on that axis
(`whole_edit.whole_definition`), with no model call. It has base and whole alone, else
`400 request_invalid` at the other member. Its body adds `whole`, the axis, the kind, the
whole's option and any side option it rebinds. A whole the base does not have answers 422
with the derivation's code and cause, and a ready edit for each whole it has in its place.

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

import asyncio
import functools
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

import jsonschema
from dfo_spec_kit.identity import IdentityError, mint_spec_id, spec_id_from_value
from fastapi import APIRouter, Depends, Request, Response

from dfo_apis.datasets.identities.import_v1 import (
    Held,
    Reference,
    import_digest,
    import_publishable,
)
from dfo_apis.search.models.terms.role_kinds import (
    RoleKindRefused,
    TypesRead,
    check_role_kinds,
    graph_types,
)
from dfo_apis.search.scope.edits import ScopeTableError
from dfo_apis.stores.database.v2_versions import (
    HeldId,
    HeldReason,
    delete_held_id,
    get_held_id,
    get_id_mapping,
    put_held_id,
)
from dfo_apis.stores.specs.registry import InputMissing, InputWithdrawn, V2Stored
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import IdentityRules, canonicalize, prepare_definition
from dfo_apis.v2.builds import CAPACITY_RETRY_AFTER_SECONDS, serving_release, store_definition
from dfo_apis.v2.checks import json_body
from dfo_apis.v2.contract import document
from dfo_apis.v2.datasets import dataset_body, served_definition, stored_definition
from dfo_apis.v2.derive import check_restored, derive_definition
from dfo_apis.v2.edits import edited_definition
from dfo_apis.v2.jobs import json_response
from dfo_apis.v2.known import DatasetMoved, KnownDefinition, dataset_unknown, registered_dataset
from dfo_apis.v2.limits.ledger import WRITE_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.scope_edit import (
    checked_options,
    not_applicable,
    options_definition,
    public_v2,
)
from dfo_apis.v2.versions import withdrawal_problem
from dfo_apis.v2.whole_edit import checked_whole, stored_base, unreadable_base, whole_definition
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from search.engine.entry.dataset_resubmit import read_stored_scope

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_NEW = frozenset({"definition"})
_RESTORE = frozenset({"id", "definition"})
_IMPORT = frozenset({"import"})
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
        admitted = await runtime.admission.admit(request, WRITE_CLASS)
        return await asyncio.to_thread(_post, runtime, body, admitted.window.headers())

    return router


def _post(runtime: DatasetsRuntime, body: object, headers: Mapping[str, str]) -> Response:
    """Store the definition `body` posts and answer route 6's body for it, with `headers`, the
    admission's `X-RateLimit-*` headers."""
    inputs_at = "/derive" if isinstance(body, dict) and "derive" in body else "/definition"
    canonical: bytes | None
    whole: dict[str, Any] | None = None
    stated: Mapping[str, Any] | None = None
    if isinstance(body, dict) and "whole" in body:
        dataset_id, canonical, whole = _whole_edited(runtime, body)
    elif isinstance(body, dict) and "base" in body:
        dataset_id, canonical = _edited(runtime, body)
    elif isinstance(body, dict) and "derive" in body:
        if extra := sorted(frozenset(body) - {"derive"}):
            raise ProblemError(
                "request_invalid", detail="A derive body has derive alone.", pointer=f"/{extra[0]}"
            )
        dataset_id, canonical = derive_definition(runtime, body["derive"])
    else:
        if isinstance(body, dict) and frozenset(body) == _IMPORT:
            definition, supplied_id = _imported(runtime, body["import"])
        else:
            definition, supplied_id = _stored_form(body)
            stated = definition
            if supplied_id is not None:
                supplied_id = _current_id(runtime, supplied_id)
                if "inputs" in definition or "steps" in definition:
                    check_restored(runtime, definition)
        if definition is None:
            # A version 1 id the id map has. The load stored its dataset with the mapping.
            assert supplied_id is not None
            dataset_id, canonical = supplied_id, None
        else:
            dataset_id, canonical = _canonical(definition, supplied_id=supplied_id)
        if stated is not None:
            check_graph_refs(
                runtime,
                roles=stated.get("roles"),
                facets=stated.get("facets"),
                pointer="/definition",
            )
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
            raise _input_missing(missing, canonical=canonical, at=inputs_at) from None
    serving = serving_release(runtime)
    with runtime.store.transaction() as tx:
        content = dataset_body(tx, served_definition(tx, dataset_id), serving=serving)
    if whole is not None:
        content["whole"] = whole
    if stored is V2Stored.NEW:
        return json_response(
            content,
            status_code=201,
            headers={**headers, "Location": f"/v2/datasets/{dataset_id}"},
        )
    return json_response(content, headers=dict(headers))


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


def _imported(runtime: DatasetsRuntime, definition: object) -> tuple[Mapping[str, Any] | None, str]:
    """The identity version 2 definition the version 1 `definition` imports to under the
    cutover taxonomy, and its id. A version 1 id the id map has comes back as the id
    it maps to, without a definition, before any import.

    A version 1 id recorded as refused (`datasets.held_id`) under the taxonomy and aliases this
    process imports under (`import_v1.import_digest`) answers its recorded reason. One recorded
    under another taxonomy is imported again. A refusal replaces the record with its reason under
    this taxonomy, and an import removes the record, so the id-map load can map the id.

    Raises:
        ProblemError: as `v1_id` and `imported_v1` raise, and `422` with the recorded reason as
            the code for a version 1 id refused under this taxonomy.
    """
    old_id = v1_id(definition)
    assert isinstance(definition, dict)
    with runtime.store.transaction() as tx:
        mapping = get_id_mapping(tx, old_id)
        recorded = None if mapping is not None else get_held_id(tx, old_id)
    if mapping is not None:
        return None, mapping.new_id
    rules = enabled_rules()
    digest = None if recorded is None else import_digest(rules.baseline, rules.aliases)
    if recorded is not None and recorded.taxonomy_digest == digest:
        raise ProblemError(
            recorded.reason, detail=f"The importer held {old_id}: {recorded.reason}."
        )
    try:
        imported = imported_v1(old_id, definition, rules=rules)
    except ProblemError as exc:
        if digest is not None:
            reason = cast("HeldReason", exc.code)
            with runtime.store.transaction() as tx:
                put_held_id(tx, old_id, HeldId(reason=reason, taxonomy_digest=digest))
        raise
    if digest is not None:
        with runtime.store.transaction() as tx:
            delete_held_id(tx, old_id)
    return imported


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
    version 2 dataset route 5's import form stores for it under `rules` (`enabled_rules`
    while identity version 2 is on) where the id map and the refusal records have no entry for
    that id: `v1_id`, `imported_v1`, then the restore canonicaliser `_post` runs.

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
    applied (`scope_edit.options_definition`), then its `set` and `clear`
    (`edits.edited_definition`).

    Raises:
        ProblemError: `400 request_invalid` for an edit of the wrong form, an edit with no
            change, or a base it cannot edit, `422 edit_changes_shape` for a set shape of
            another measure, each code `options_definition` refuses with, and as
            `_edit_base` and `_canonical` raise.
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
        return _canonical(base, supplied_id=None, pointer="/options")
    changes = body.get("set", {})
    check_slot_codes(runtime, changes.get("slots") if isinstance(changes, dict) else None)
    edited = edited_definition(base, body, base_id=dataset_id, rules=enabled_rules())
    check_graph_refs(
        runtime,
        roles=changes.get("roles"),
        facets=changes.get("facets"),
        pointer="/set",
        kept=base.get("facets"),
    )
    return edited


def check_graph_refs(
    runtime: DatasetsRuntime,
    *,
    roles: object,
    facets: object,
    pointer: str,
    kept: object = None,
) -> None:
    """Refuse the first role member or facet value of `roles` and `facets`, the bindings a
    request states under `pointer` (`/definition` or `/set`), that is no graph node, and the
    first role member the role rule refuses (`role_kinds.check_role_kinds`, the rule the
    Datasets mint and route 4 refuse by). A member of any role, `place` included, that the graph
    has no node for, such as a spoken name, is refused, and so is a node of a kind its flow
    role does not take. A facet value, each of a `set` included, that the graph has no node
    for, such as a frame's unit label `USD/constant/2024/donor`, is refused: no observation is
    published under it, so the engine cannot describe the dataset. A provenance the code index
    declares (a dataset, a member of one or a composite, such as the DFO layer's
    `provenance/ONEDAC2aBilateral`, which has no graph node) is accepted, and so is a value the
    edit base already binds on that axis, among the facets `kept`. Refs are read under their
    node aliases, as the canonicaliser stores them, in one `typeOf` read of the bound release's
    graph, which holds the members `check_role_kinds` asks for beside the route's own: a party
    the code index lists on another axis than its role's is read, and a party listed on the
    role's axis or a group the membership policy knows is not.

    Raises:
        ProblemError: `422 invalid_role_ref` at `{pointer}/roles/<role>/<index>` for a
            refused member, `422 requested_option_unavailable` at `{pointer}/facets/<axis>`
            for a facet value that is no node, and a retryable `503 service_unavailable` when
            the graph does not answer.
    """
    aliases = enabled_rules().aliases
    members = {
        role: [aliases.get(ref, ref) for ref in refs]
        for role, refs in (roles.items() if isinstance(roles, dict) else ())
        if isinstance(refs, list) and all(isinstance(ref, str) for ref in refs)
    }
    held = kept if isinstance(kept, dict) else {}
    values = {
        axis: [aliases.get(ref, ref) for ref in refs if ref not in _facet_refs(held.get(axis))]
        for axis, binding in (facets.items() if isinstance(facets, dict) else ())
        if (refs := _facet_refs(binding))
    }
    dcids = list(dict.fromkeys(dcid for refs in members.values() for dcid in refs))
    if not dcids and not any(values.values()):
        return
    # Imported where used, as `role_kinds` imports it, so importing the route loads no resolvekit.
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    with runtime.request_scope():
        deps = runtime.definition_deps()
        policy = shared_membership_policy()
        values = {
            axis: [
                dcid
                for dcid in refs
                if axis != "provenance" or not _declared_provenance(deps.code_index, dcid)
            ]
            for axis, refs in values.items()
        }
        facet_dcids = [dcid for refs in values.values() for dcid in refs]
        unknown = [
            dcid
            for dcid in dcids
            if dcid not in deps.code_index.parties and policy.kind_of(dcid) is None
        ]
        read_types = _types_once(graph_types(deps.graph), also=[*unknown, *facet_dcids])
        try:
            check_role_kinds(
                members, read_types=read_types, code_index=deps.code_index, family=None
            )
            types = read_types([])
        except RoleKindRefused as refused:
            index = members[refused.role].index(refused.dcid)
            raise ProblemError(
                "invalid_role_ref",
                detail=str(refused),
                pointer=f"{pointer}/roles/{refused.role}/{index}",
            ) from None
        except GraphReadError:
            raise ProblemError(
                "service_unavailable",
                detail="The graph did not answer.",
                retry_after=CAPACITY_RETRY_AFTER_SECONDS,
            ) from None
    for role, refs in members.items():
        for index, dcid in enumerate(refs):
            if dcid in unknown and types[dcid] is None:
                raise ProblemError(
                    "invalid_role_ref",
                    detail=f"{dcid} is not in the graph.",
                    pointer=f"{pointer}/roles/{role}/{index}",
                )
    for axis, refs in values.items():
        for dcid in refs:
            if types[dcid] is None:
                raise ProblemError(
                    "requested_option_unavailable",
                    detail=(
                        f"{dcid} is not in the graph, so no {axis} facet holds it. "
                        f"GET /v2/datasets/{{id}}/options lists the {axis} facets a dataset holds."
                    ),
                    pointer=f"{pointer}/facets/{axis}",
                )


def check_slot_codes(runtime: DatasetsRuntime, slots: object) -> None:
    """Refuse the first code an edit's `set.slots` binds to a constraint slot whose property
    is a code system the bound release's code index holds, where the index has no code of
    that system by that id. A slot of a property the index holds no system for is left to
    the canonicaliser, which checks every slot against the definition's family.

    Raises:
        ProblemError: `422 requested_option_unavailable` at `/set/slots/<property>`.
    """
    if not isinstance(slots, dict) or not slots:
        return
    with runtime.request_scope():
        code_index = runtime.definition_deps().code_index
        for prop, binding in slots.items():
            if prop not in code_index.declarations:
                continue
            for code in _slot_codes(binding):
                row = code_index.code_by_dcid(code)
                if row is None or row.code_system != prop:
                    raise ProblemError(
                        "requested_option_unavailable",
                        detail=(
                            f"{code} is no {prop} code. GET /v2/datasets/{{id}}/options?role="
                            f"{prop} lists the codes the dataset offers."
                        ),
                        pointer=f"/set/slots/{prop}",
                    )


def _slot_codes(binding: object) -> list[str]:
    """The codes the public slot binding `binding` names: its node, each of its `set`, or its
    `exact` node. `null` and `{"absent": true}` name none."""
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict):
        if isinstance(refs := binding.get("set"), list):
            return [ref for ref in refs if isinstance(ref, str)]
        if isinstance(exact := binding.get("exact"), str):
            return [exact]
    return []


def _types_once(read: TypesRead, *, also: list[str]) -> TypesRead:
    """`read`, memoised, with the dcids `also` read in the first call, so the role validator
    asks for the dcids it needs and the route's own checks add theirs to the same batch. A
    later call reads only what no earlier call read."""
    held: dict[str, Sequence[str] | None] = {}

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        wanted = list(dict.fromkeys([*dcids, *also]))
        if missing := [dcid for dcid in wanted if dcid not in held]:
            held.update(read(missing))
        return {dcid: held[dcid] for dcid in wanted}

    return types


def _declared_provenance(code_index: CodeIndex, ref: str) -> bool:
    """Whether the code index declares the provenance `ref`: a dataset, a member provenance of
    one or a composite."""
    return (
        ref in code_index.datasets
        or code_index.dataset_of(ref) != ref
        or code_index.composite(ref) is not None
    )


def _facet_refs(binding: object) -> list[str]:
    """The node refs of the public facet binding `binding`: its value, or each of its `set`.
    `null` and a national currency name no node."""
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict) and isinstance(refs := binding.get("set"), list):
        return [ref for ref in refs if isinstance(ref, str)]
    return []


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
    return dataset_id, canonical, member


def _edit_base(runtime: DatasetsRuntime, base_id: str) -> KnownDefinition:
    """The edit base `base_id`, resolved as route 6 resolves a dataset id, with an old id the
    id map has replaced by its identity version 2 id.

    Raises:
        ProblemError: `404 dataset_unknown` for an unknown id, an `ops_` id the id map does
            not have among them, and `409 identity_quarantined` for a quarantined one.
    """
    with runtime.store.transaction() as tx:
        if re.fullmatch(_OPS_ID, base_id) and get_id_mapping(tx, base_id) is None:
            raise dataset_unknown(base_id)
        try:
            return served_definition(tx, base_id)
        except DatasetMoved as moved:
            return served_definition(tx, moved.new_id)


def _base_definition(known: KnownDefinition) -> dict[str, Any]:
    """The identity version 2 public definition the edit base `known` gives a `set` and
    `clear`, a version 2 base's canonical definition or a version 1 base's import under the
    cutover taxonomy (`scope_edit.public_v2`) of its identity as stored, which the options arm
    reads too (`whole_edit.stored_base`).

    Raises:
        ProblemError: `400 request_invalid` at `/base` for a derived dataset or a dataset
            this process does not read (`whole_edit.unreadable_base`), `422` with the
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
        ProblemError: as `whole_edit.stored_base` raises for the base, each code
            `options_definition` refuses with, and `scope_edit.not_applicable` where reading
            the base's stored scope finds an option in a record of it that its identity
            cannot take.
    """
    base = stored_base(known)
    with runtime.request_scope():
        try:
            stored = read_stored_scope(base, coverage=get_coverage_service().snapshot())
        except ScopeTableError as exc:
            raise not_applicable(known.dataset.id, exc) from None
        return options_definition(stored, options, base_id=known.dataset.id)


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
    definition: Mapping[str, Any],
    *,
    supplied_id: str | None,
    pointer: str = "/definition",
    rules: IdentityRules | None = None,
) -> tuple[str, bytes]:
    """The id and canonical bytes of `definition` under `rules`, `enabled_rules` by default.
    A new definition (`supplied_id` is `None`) runs the family requirement
    (`v2.prepare_definition`), and a restore checks only that its bytes hash to
    `supplied_id`.

    Raises:
        ProblemError: `400 request_invalid` at `pointer` for a definition the canonicaliser
            refuses, and at `/id` for a restore whose bytes hash to another id.
    """
    rules = enabled_rules() if rules is None else rules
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


__all__ = ["definitions_router", "imported_definition"]
