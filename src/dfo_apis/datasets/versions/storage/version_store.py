"""The keys version 1's files are linked under, and the lock a pin of one takes. Version 1 wrote the
links, and nothing here writes one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from dfo_apis.datasets.wire.records.versions import (
    NO_PARTY_ROLE,
    RENDER_FORMAT,
    SUM_RULE,
    carries_party_kind,
    holds_frame_cells,
    party_role_names,
    sums,
)
from dfo_apis.stores.database.store import Transaction


def rendering_key(rendering: Mapping[str, object]) -> str:
    """The key a file of `rendering` is linked under. The frame format and the sum rule are part of
    it, so a file that an earlier format or rule wrote matches no request.
    """
    return rendering_key_under(
        rendering,
        None,
        render_format=RENDER_FORMAT,
        sum_rule=SUM_RULE,
        party_roles=party_role_names(),
    )


def json_key(keyed: Mapping[str, object]) -> str:
    canonical = json.dumps(dict(keyed), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def enriched_rendering_key(rendering: Mapping[str, object], enrichment_digest: str | None) -> str:
    """`rendering_key`, salted with `enrichment_digest` where a changed party kind must re-render."""
    return rendering_key_under(
        rendering,
        enrichment_digest,
        render_format=RENDER_FORMAT,
        sum_rule=SUM_RULE,
        party_roles=party_role_names(),
    )


def rendering_key_under(
    rendering: Mapping[str, object],
    enrichment_digest: str | None,
    *,
    render_format: str | None,
    sum_rule: str | None,
    party_roles: Sequence[str] | None,
) -> str:
    """The key under earlier formats. `None` for an argument gives the key from before keys included
    it.
    """
    salted: dict[str, object] = {"rendering": dict(rendering)}
    if enrichment_digest is not None and carries_party_kind(rendering):
        salted["enrichment_digest"] = enrichment_digest
        if enrichment_digest == NO_PARTY_ROLE and party_roles is not None:
            salted["party_roles"] = list(party_roles)
    if render_format is not None and holds_frame_cells(rendering):
        salted["render_format"] = render_format
    if sum_rule is not None and sums(rendering):
        salted["sum_rule"] = sum_rule
    if len(salted) == 1:
        return json_key(dict(rendering))
    return json_key(salted)


def current_rendering_keys(
    rendering: Mapping[str, object], enrichment_digest: str | None
) -> tuple[str, ...]:
    """The keys a current file can be linked under, salted with the digest or `NO_PARTY_ROLE`."""
    key = enriched_rendering_key(rendering, enrichment_digest)
    if enrichment_digest is None or not carries_party_kind(rendering):
        return (key,)
    return (key, enriched_rendering_key(rendering, NO_PARTY_ROLE))


# Two-key advisory locks are kept apart from the classes that `definition_rows` and `v2_versions`
# use.
_VERSION_LINK_LOCK_CLASS = 0x4446_4F4C  # "DFOL" packed into an int4


def lock_version_links(tx: Transaction, *, subject_id: str, content_version: str) -> None:
    """Serialise this transaction with every other pin reference write for one version.

    Take the lock in a separate statement before the guarded write. Under READ COMMITTED the next
    statement then sees every row that a previous holder committed.
    """
    tx.execute(
        "SELECT pg_advisory_xact_lock(%s, hashtext(%s))",
        (_VERSION_LINK_LOCK_CLASS, json.dumps([subject_id, content_version])),
    )


# The protection that `verify-compatible` asks of an image before a rollback to it: no `/api` write
# of it passes a takedown's block on a dataset. This image has no `/api` writes.
HONOURS = "dataset_blocks_in_api"
