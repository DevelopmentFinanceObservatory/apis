-- The move facts of a version's files, one row for each file and key they were read under.
--
-- A row holds the move facts of the frame-layout file of `artifact_digest` linked under the
-- version `(subject_id, content_version)` (`datasets_api.manifest_models.facts_row`): the
-- digest, the key and the facts, a null `facts` member when the file states none. The key is
-- `stamp`, the facts stamp of the code index and release coverage they were read under
-- (`datasets_api.move_facts.facts_stamp`), and `judged`, the digest of the version's judged
-- inputs they read (`datasets_api.move_facts.judged_digest`). Every input of the facts is in
-- the key, so a row is final: a render and the worker's refill insert it and keep a row
-- already there (`ON CONFLICT DO NOTHING`), and a read under another code index or a re-judged
-- version finds no row, states none and queues the refill
-- (`datasets_api.operations.move_facts_refill`). Two stamps a graph-index reload serves at
-- once each find their own row.
--
-- A derived frame's record, which the analysis run that computed the frame writes from its
-- roots' facts (`datasets_api.analysis._recorded_facts`), is the row of the derived stamp
-- (`datasets_api.analysis.derived_facts_stamp`) with an empty `judged`
-- (`datasets_api.manifest_models.DERIVED_JUDGED`); the last run to write under a stamp
-- replaces it.
--
-- No row is deleted while its version stands. A row takes a few kilobytes, one for each file,
-- key and version read.
--
-- The table starts empty. `version_artifact.move_facts` holds the records of the previous
-- image, read under facts format 4, which no read of this image's format 6 stamp finds, so
-- this migration copies none of them. This image never writes that column, so a rollback reads
-- the records it last wrote there.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the runtime role, and
-- 0012_worker_role.sql makes the worker role a member of it. `datasets-maintenance
-- reference-gate` reads the table too, as `read_servable_version` lists each linked file with
-- its rows (`dataset_store.snapshot`), so this migration grants SELECT on it to
-- `reference_gate_reader`, as 0054_reference_gate_reader.sql grants the gate's other reads.
-- Creating an empty table locks no other table. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.move_facts (
    subject_id text NOT NULL,
    content_version text NOT NULL,
    artifact_digest text NOT NULL,
    stamp text NOT NULL,
    judged text NOT NULL,
    move_facts jsonb NOT NULL,
    written_at timestamptz NOT NULL,
    PRIMARY KEY (subject_id, content_version, artifact_digest, stamp, judged)
);

GRANT SELECT ON datasets.move_facts TO reference_gate_reader;
