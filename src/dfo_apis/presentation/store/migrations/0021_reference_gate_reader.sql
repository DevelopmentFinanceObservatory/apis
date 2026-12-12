-- Read access for `datasets-maintenance reference-gate` (`datasets_api.maintenance.
-- run_reference_gate`), granted to the NOLOGIN role `reference_gate_reader`. dfo-infra creates
-- that role in every tier, grants it CONNECT on the datasets and presentation databases, and
-- makes the gate Job's IAM user a member of it, so the Job reads with these grants alone. The
-- role must exist before this migration runs: a missing role fails the GRANT, and the migration
-- runs again once it exists. dataset_store's 0054_reference_gate_reader.sql grants the Dataset
-- Store tables the gate reads.
--
-- The tables are exactly the ones the gate's reads of this database name:
-- `presentation_store.store.frame_heads` reads `component_revision`, and
-- `presentation_store.shares.live_share_frames` reads `share`, `share_revision`, `share_slot`
-- and `share_slot_check`. A new read in the gate needs a new migration granting its table.
-- Re-running this migration changes nothing.

GRANT USAGE ON SCHEMA presentation TO reference_gate_reader;

GRANT SELECT ON
    presentation.component_revision,
    presentation.share,
    presentation.share_revision,
    presentation.share_slot,
    presentation.share_slot_check
TO reference_gate_reader;
