"""Resolves one `StatVar` and mints its fully pinned spec.

The shape resolves before any write. An unresolved `StatVar` refuses `member_not_resolvable`.
"""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.datasets.identities.adapter import (
    build_identity_document,
    require_legacy_data_path,
    to_materialisation_request,
)
from dfo_apis.datasets.identities.shape import resolve_shape
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import MintOptions, Scope
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.heads.kinds.spec_id import (
    check_entity_kinds,
    check_served_window,
    resolve_served_definition,
    serve_mint,
)
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.code_index.views.members import MemberQuery


def mint_statvar_set(
    statvars: Sequence[str],
    *,
    scope: Scope | None,
    options: MintOptions,
    deps: MintDeps,
    trace_id: str | None = None,
) -> Manifest:
    """Mints the pinned spec of the one `StatVar` in `statvars`, which `StatVarSetInput` caps at
    one. The identity is the document the registration stores, so the mint materialises what
    the registry reads back, and `kinds.spec_id.serve_mint` serves it.
    Resolution can raise `MemberNotResolvable`, a role-bearing `StatVar`'s window
    `WindowOverCap` (`kinds.spec_id.check_served_window`), and a flow-role entity of a kind its
    role does not take `EntityKindRefused` (`kinds.spec_id.check_entity_kinds`), all before the
    registry write."""
    (stat_var,) = statvars
    with phase("resolve"):
        shape = resolve_shape(stat_var, graph=deps.graph)
        # Legacy pins lack an identity selector, so the mint pins identity version spec1
        # and keeps them on the legacy data path.
        recomputed = recompute_identity(
            build_identity_document(shape, scope=scope, graph=deps.graph)
        )
        require_legacy_data_path(MemberQuery(recomputed.identity), spec_id=recomputed.spec_id)
        check_served_window(
            recomputed.identity,
            scope=scope,
            shapes=(shape,),
            coverage=deps.coverage,
            identity_pointer="/input/scope/window",
        )
        check_entity_kinds(
            recomputed.identity,
            scope=scope,
            shapes=(shape,),
            deps=deps,
            entities_pointer="/input/scope/entities",
        )
        deps.registry.register_definition(
            identity_definition=recomputed.identity,
            schema_version=1,
            supplied_spec_id=recomputed.spec_id,
            trace_id=trace_id,
        )
        # No manifest returns before the registry write is read back.
        stored = deps.spec_reader.read_definition(recomputed.spec_id)
        assert stored is not None, "definition missing immediately after its own registration"
        stored = resolve_served_definition(
            stored,
            code_index=deps.code_index,
            registry=deps.registry,
            trace_id=trace_id,
        )
        request = to_materialisation_request(
            MemberQuery(stored.identity), shape=shape, code_index=deps.code_index
        )

    return serve_mint(stored, requests=(request,), options=options, deps=deps, trace_id=trace_id)
