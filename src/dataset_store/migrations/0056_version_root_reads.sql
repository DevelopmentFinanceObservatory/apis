-- What an analysis root's first read of a dataset version found that its records did not say.
--
-- `version_stat_vars` holds the StatVars with rows in a version's stored frame, as bare dcids,
-- sorted. A version minted before traces counted each StatVar's observations names only the
-- StatVars it resolved, so the first analysis read that infers a sum over it reads the
-- distinct `stat_var` cells of its stored frame and records them here
-- (`datasets_api.analysis_roots.LiveRootSource._stored_stat_vars`). Every later read, keying
-- included, reads the row in place of the frame. A stored frame never changes under its
-- version, so a row is written once and never updated.
--
-- `version_sum_refusal` holds a sum the datasets door refused (`rollup_not_summable`) for an
-- analysis root that implied it: the version, the SHA-256 of the root's mint options with that
-- groupby as RFC 8785 JSON (`options_sha256`, hex), the code index and render format it was
-- folded under (`rendered_under`, `datasets_api.versions.rendering_stamp`), the version of the
-- sum's fold (`fold_version`, `materialise.reshape.SUM_FOLD_VERSION`), the digest of the
-- measurement-method classification the fold reads (`method_status`,
-- `materialise.method_status.method_status_classes_digest`), and the refusal's `axis` and
-- `precondition`. The read that folds the sum records it
-- (`datasets_api.analysis_roots.LiveRootSource._record_refusal`), and keying a later request
-- under the same stamp, fold and classification, which finds no version recorded for the sum,
-- reads the root unsummed from the row with no fold. A read under another stamp, fold or
-- classification folds again, since the summable axes follow the code index, the
-- preconditions follow the fold, and which methods a total may mix follows the
-- classification. The key holds the options' hash, since their JSON grows with the codes a sum
-- keeps and a B-tree index entry holds at most about 2,700 bytes.
--
-- A refusal row lives `WORKING_TIER_RETENTION` (30 days) from `recorded_at`: the daily
-- `datasets-maintenance age-operations` deletes older rows
-- (`datasets_api.version_store.delete_aged_sum_refusals`), using the index on `recorded_at`.
-- Each distinct code selection a sum keeps adds a row, and a row under a superseded stamp,
-- fold or classification is never read again, so age alone bounds the table. A read after its
-- row is deleted folds the sum once more and records it again.
--
-- A version read before these tables has no row, so its first read on an analysis thread
-- after this migration writes it. Nothing backfills them. A verification writes neither.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers these tables for the runtime role, and
-- 0012_worker_role.sql makes the worker role a member of it, so this migration needs no GRANT
-- statements of its own. Each foreign key takes SHARE ROW EXCLUSIVE on `version_record` for the
-- moment its empty table is created; `lock_timeout` fails it after five seconds, so later writes
-- do not queue behind it. The previous image never reads or writes the tables.
-- Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.version_stat_vars (
    subject_id text NOT NULL,
    content_version text NOT NULL,
    stat_vars jsonb NOT NULL,
    recorded_at timestamptz NOT NULL,
    PRIMARY KEY (subject_id, content_version),
    FOREIGN KEY (subject_id, content_version)
        REFERENCES datasets.version_record (subject_id, content_version)
);

CREATE TABLE IF NOT EXISTS datasets.version_sum_refusal (
    subject_id text NOT NULL,
    content_version text NOT NULL,
    options_sha256 text NOT NULL,
    rendered_under text NOT NULL,
    fold_version integer NOT NULL,
    method_status text NOT NULL,
    axis text NOT NULL,
    precondition text NOT NULL,
    recorded_at timestamptz NOT NULL,
    PRIMARY KEY (
        subject_id, content_version, options_sha256, rendered_under, fold_version, method_status
    ),
    FOREIGN KEY (subject_id, content_version)
        REFERENCES datasets.version_record (subject_id, content_version)
);

CREATE INDEX IF NOT EXISTS version_sum_refusal_recorded_at
    ON datasets.version_sum_refusal (recorded_at);
