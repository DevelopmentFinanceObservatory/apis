"""The keys version 1's files are linked under, and the lock a pin of one takes.

`rendering_key` hashes sorted JSON options, so equivalent mappings have one key. A reader selects
a stored file by it (`render.renditions`), and a recipe replay by the keys of earlier formats
(`rendering_key_under`). Version 1 wrote the links. Nothing here writes one.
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
    """The key a file of `rendering` is linked under: the SHA-256 of its sorted JSON, with a
    frame-layout file's keyed beside `RENDER_FORMAT` (`holds_frame_cells`) and a summing
    rendering's beside `SUM_RULE` (`sums`), so a file whose cells an earlier format wrote, or
    whose sums an earlier rule added, matches no request."""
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
    """The key a file of `rendering` is linked under when it was rendered under
    `enrichment_digest` (`versions.link_digest`).

    A rendering that `carries_party_kind` is keyed by the rendering and the digest, so a change
    to a party's kind or whole markers leaves its old link matching no request, and the next
    request re-renders. Any other rendering, and any call with no digest, keys as
    `rendering_key` does. The digest salts the key only. `rendering` itself, which a caller
    selects an artefact by, never has it.
    """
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
    """The key a file of `rendering` rendered under `enrichment_digest` is linked under when
    frame-layout files are written in `render_format` (`versions.RENDER_FORMAT`), sums are
    added by `sum_rule` (`versions.SUM_RULE`) and the flow's party roles are `party_roles`
    (`versions.party_role_names`), as `enriched_rendering_key` keys it. `None` for any of them
    is the key a file had before keys included it: no `render_format`, `sum_rule` or
    `party_roles` member. Only a frame-layout file's key (`holds_frame_cells`) depends on
    `render_format`, only a summing rendering's (`sums`) on `sum_rule`, and only a key salted
    with `NO_PARTY_ROLE` on `party_roles`."""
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
    """The keys a current file of `rendering` can be linked under while the code index has
    `enrichment_digest`: salted with the digest for a frame with a party role, and with
    `NO_PARTY_ROLE` for one without. A lookup does not need any fact about the frame, since a file is
    linked under one of the two only. A rendering `carries_party_kind` rejects, and a call
    with no digest, have the one unsalted key."""
    key = enriched_rendering_key(rendering, enrichment_digest)
    if enrichment_digest is None or not carries_party_kind(rendering):
        return (key,)
    return (key, enriched_rendering_key(rendering, NO_PARTY_ROLE))


# Two-key advisory locks live apart from the classes `definition_rows` and `v2_versions` use.
_VERSION_LINK_LOCK_CLASS = 0x4446_4F4C  # "DFOL" packed into an int4


def lock_version_links(tx: Transaction, *, subject_id: str, content_version: str) -> None:
    """Serialise this transaction with every other pin reference write for one version, until it
    ends.

    Run the advisory lock in a separate statement before the guarded write. Under READ COMMITTED the next
    statement then takes its snapshot after the lock, so it sees every row a previous holder
    committed.
    """
    tx.execute(
        "SELECT pg_advisory_xact_lock(%s, hashtext(%s))",
        (_VERSION_LINK_LOCK_CLASS, json.dumps([subject_id, content_version])),
    )


# The protection `verify-compatible` asks an image for before a rollback to it: no `/api`
# write of it passes the block a takedown puts on a dataset. This image has no `/api` writes.
HONOURS = "dataset_blocks_in_api"
