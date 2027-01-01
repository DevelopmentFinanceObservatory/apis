"""Applies a mint request's `scope` to a stored identity-core document. A supplied member replaces
the stored value whole. A scope binding a role on an open axis closes it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import cast

from dfo_apis.datasets.identities.adapter import facets_to_identity, window_to_identity
from dfo_apis.datasets.models.options import Scope
from dfo_data_tools.platform.vocabulary.roles import role_key_axis


def open_roles_left_open(identity: Mapping[str, object], bound_roles: Collection[str]) -> list[str]:
    bound_axes = {role_key_axis(role) for role in bound_roles}
    open_roles = cast("Sequence[str]", identity.get("open_roles", ()))
    return [role for role in open_roles if role not in bound_axes]


def apply_scope_surgery(identity: Mapping[str, object], *, scope: Scope) -> dict[str, object]:
    """Empty entities clear all bound roles and leave open roles open. Empty facets remove the key,
    as in fresh identity documents.
    """
    document = dict(identity)

    if scope.entities is not None:
        document["entities"] = {role: list(refs) for role, refs in scope.entities.items()}
        open_roles = open_roles_left_open(identity, scope.entities)
        if open_roles:
            document["open_roles"] = open_roles
        else:
            document.pop("open_roles", None)

    if scope.window is not None:
        document["requested_window"] = window_to_identity(scope.window)

    if scope.facets is not None:
        if scope.facets:
            document["facets"] = facets_to_identity(scope.facets)
        else:
            document.pop("facets", None)

    return document
