"""SQL for the current `/api` version of a dataset and for datasets a takedown left with no clean
one.

Search and the deploy rollback check both build from it, so they agree. It imports nothing from the
package, since the migration jobs load `migrate`.
"""

from __future__ import annotations


def api_latest(column: str) -> str:
    """SQL for the current `/api` version of the dataset in `column`: its head, else the newest
    stored version that does not group or cut another. NULL for none.
    """
    return f"""coalesce(
        (SELECT h.content_version FROM datasets.subject_head h WHERE h.subject_id = {column}),
        (SELECT v.content_version FROM datasets.version_record v
          WHERE v.subject_id = {column} AND v.base_content_version IS NULL
          ORDER BY v.recorded_at DESC, v.content_version DESC LIMIT 1)
    )"""


OTHER_IDS = """
    SELECT m.old_id FROM datasets.id_map m WHERE m.new_id = {of}
    UNION ALL SELECT m.new_id FROM datasets.id_map m WHERE m.old_id = {of}
    UNION ALL SELECT a.served_spec_id FROM datasets.spec_alias a WHERE a.posted_spec_id = {of}
    UNION ALL SELECT a.posted_spec_id FROM datasets.spec_alias a WHERE a.served_spec_id = {of}
"""
"""The dataset's other ids: a posted id and its canonical one build the same rows."""


def v1_version(rows_sha256: str) -> str:
    """A `/v2` version id includes the dataset, so the same rows have another id there."""
    return f"""'cv_' || left(encode(sha256(convert_to(
        '{{"frame_sha256":"' || ({rows_sha256}) || '","identity_version":"cv2"}}', 'UTF8'
    )), 'hex'), 32)"""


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
       AND NOT EXISTS (
           WITH RECURSIVE own(id) AS (
               SELECT b.dataset_id
               UNION
               SELECT other.id FROM own CROSS JOIN LATERAL ({OTHER_IDS.format(of="own.id")}) AS other(id)
           ), block AS (
               SELECT t.* FROM datasets.dataset_block t JOIN own ON own.id = t.dataset_id
           )
           SELECT 1 FROM own
             JOIN datasets.v2_dataset d ON d.dataset_id = own.id
             JOIN datasets.v2_version v ON v.id = d.latest_version
            WHERE d.head_read_at > greatest(r.revoked_at, (
                  SELECT max(greatest(t.set_at, coalesce(t.lifted_at, 'infinity'))) FROM block t
              ))
              AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)
              AND v.facts ->> 'rows_sha256' IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM own o
                    JOIN datasets.version_revocation x ON x.subject_id = o.id
                    LEFT JOIN datasets.version_record y
                      ON y.subject_id = x.subject_id AND y.content_version = x.content_version
                   WHERE v.facts ->> 'rows_sha256' = y.frame_sha256
                      OR x.content_version = {v1_version("v.facts ->> 'rows_sha256'")}
              )
       )
"""
"""Datasets with a block, standing or lifted, whose current `/api` version is revoked.

A dataset is left out once another of its ids has a newer unrevoked head, or `/v2` has a sound
version: not withdrawn, read after every takedown and lift, and without the rows of a still revoked
v1 version, which would mean the source was not corrected. One such `/v2` dataset is enough. Rows
are matched by digest and by id; a `cv1` version with no digest matches neither.

A standing block is the caller's to add.
"""
