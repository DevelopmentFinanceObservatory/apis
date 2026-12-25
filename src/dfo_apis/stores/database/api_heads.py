"""SQL for the current version of a dataset behind `/api`, whose versions are in no v2 table, and for
the datasets a takedown left without a clean one.

`v2_versions.read_withdrawn_datasets` and the rollback check of `migrate` build their queries from
it, so Search and a deploy agree on which datasets are withheld. This module imports nothing of the
package, since the migration jobs load `migrate`."""

from __future__ import annotations


def api_latest(column: str) -> str:
    """A SQL expression for the current version behind `/api` of the dataset whose id is in
    `column`: the one its head names, and without a head the newest stored one that groups or cuts
    no other. NULL for a dataset with no such version."""
    return f"""coalesce(
        (SELECT h.content_version FROM datasets.subject_head h WHERE h.subject_id = {column}),
        (SELECT v.content_version FROM datasets.version_record v
          WHERE v.subject_id = {column} AND v.base_content_version IS NULL
          ORDER BY v.recorded_at DESC, v.content_version DESC LIMIT 1)
    )"""


REVOKED_BEHIND_API = f"""
    SELECT DISTINCT b.dataset_id FROM datasets.dataset_block b
      JOIN datasets.version_revocation r ON r.subject_id = b.dataset_id
     WHERE r.content_version = {api_latest("b.dataset_id")}
       AND NOT EXISTS (
           SELECT 1 FROM (
               SELECT a.served_spec_id AS id FROM datasets.spec_alias a
                WHERE a.posted_spec_id = b.dataset_id
               UNION ALL
               SELECT a.posted_spec_id FROM datasets.spec_alias a
                WHERE a.served_spec_id = b.dataset_id
               UNION ALL
               SELECT other.served_spec_id FROM datasets.spec_alias a
                 JOIN datasets.spec_alias other ON other.posted_spec_id = a.posted_spec_id
                WHERE a.served_spec_id = b.dataset_id
           ) AS bound
             JOIN datasets.subject_head h ON h.subject_id = bound.id
            WHERE h.materialised_at > r.revoked_at
              AND NOT EXISTS (
                  SELECT 1 FROM datasets.version_revocation x
                   WHERE x.subject_id = h.subject_id AND x.content_version = h.content_version
              )
       )
"""
"""The datasets with a block, standing or lifted, whose current version behind `/api` is revoked.

One whose served id has moved is left out once another id of it has a head that is not revoked and
was built after the revocation. A build moves the head of the id served today, and an export of the
code index can change that id, so nothing writes the head of the earlier one again. The other ids
are those `spec_alias` binds to it, directly or through the id both were posted as. An id that
`id_map` pairs with it is of `/v2` and has its own current version.

A standing block is the caller's to add. It withholds the content of its dataset whatever this
leaves out."""
