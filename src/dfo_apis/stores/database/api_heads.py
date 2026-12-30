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


OTHER_IDS = """
    SELECT m.old_id FROM datasets.id_map m WHERE m.new_id = {of}
    UNION ALL SELECT m.new_id FROM datasets.id_map m WHERE m.old_id = {of}
    UNION ALL SELECT a.served_spec_id FROM datasets.spec_alias a WHERE a.posted_spec_id = {of}
    UNION ALL SELECT a.posted_spec_id FROM datasets.spec_alias a WHERE a.served_spec_id = {of}
"""
"""The other ids of the dataset `{of}`: the one the id map moved it to or from, and those
`spec_alias` binds it to, since a posted id and its canonical one build the same rows."""


def v1_version(rows_sha256: str) -> str:
    """A SQL expression for the id version 1 gives the rows with the digest `rows_sha256`
    (`dfo_frame_grammar.mint_content_version`). A `/v2` id has the dataset in it too, so the same
    rows have another one there."""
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
"""The datasets with a block, standing or lifted, whose current version behind `/api` is revoked.

One whose served id has moved is left out once another id of it has a head that is not revoked and
was built after the revocation. A build moves the head of the id served today, and an export of the
code index can change that id, so nothing writes the head of the earlier one again. The other ids
are those `spec_alias` binds to it, directly or through the id both were posted as.

One is left out too once `/v2` has a sound version of it, since no build moves a head behind
`/api` once version 1 is gone. That is the latest version of a `/v2` dataset that `id_map` and
`spec_alias` lead to (`OTHER_IDS`), when it is not withdrawn, its build began reading after every
takedown and lift of the dataset, and it does not have the rows of a v1 version of it that is
still revoked. A build that finds those read a source that was not corrected, and no withdrawal has
its `/v2` id. Rows are told by their digest and by the id it gives. A version named under the
earlier rule (`cv1`) and stored without a digest is told by neither.
One such dataset is enough where there are several: an export of the code index can move a
`/v2` id as well, and nothing builds the earlier one again. An id from which no row leads to a
`/v2` dataset stays.

A standing block is the caller's to add. It withholds the content of its dataset whatever this
leaves out."""
