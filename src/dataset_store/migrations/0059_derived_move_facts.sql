-- The move facts record of a derived frame, one row for each derived stamp it was written under.
--
-- An analysis run that computes a derived pair writes the move facts of its frame
-- (`datasets_api.analysis._recorded_facts`) under the derived stamp the instance serves
-- (`datasets_api.analysis.derived_facts_stamp`), and a later request of the stored answer, the
-- derived manifest route and the answer's embedded manifest read the record under their own
-- stamp. While a graph-index reload rolls out, instances serve two stamps at once, so the
-- record is keyed by stamp: each stamp's record stands beside the other's, and neither
-- generation's write evicts the other's. `datasets_api.version_store.LiveVersionRecordWriter`
-- upserts the row of its own stamp, keyed by the version and the digest of the frame file it
-- links, and in the same transaction deletes every other row of the version but the newest
-- one, so a version holds at most two rows.
--
-- `version_artifact.move_facts` held the record before this table, on the frame file's link.
-- This migration copies none of it: a request whose stamp finds no row computes the pair once
-- and writes its row. The previous image reads and writes that column and never this table,
-- so a rollback reads the records it last wrote there, which a request checks against its
-- roots before it serves them.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the runtime role, and
-- 0012_worker_role.sql makes the worker role a member of it, so this migration needs no GRANT
-- statements of its own. Creating an empty table locks no other table. Re-running this
-- migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.derived_move_facts (
    subject_id text NOT NULL,
    content_version text NOT NULL,
    artifact_digest text NOT NULL,
    stamp text NOT NULL,
    move_facts jsonb NOT NULL,
    written_at timestamptz NOT NULL,
    PRIMARY KEY (subject_id, content_version, artifact_digest, stamp)
);
