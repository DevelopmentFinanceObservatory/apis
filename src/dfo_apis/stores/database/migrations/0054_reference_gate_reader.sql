-- Read access for `datasets-maintenance reference-gate` (`datasets_api.maintenance.
-- run_reference_gate`), granted to the NOLOGIN role `reference_gate_reader`. dfo-infra creates
-- that role in every tier, grants it CONNECT on the datasets and presentation databases, and
-- makes the gate Job's IAM user a member of it, so the Job reads with these grants alone. The
-- role must exist before this migration runs: a missing role fails the GRANT, and the migration
-- runs again once it exists. presentation_store's 0021_reference_gate_reader.sql grants the
-- Presentation tables the gate reads.
--
-- The tables are exactly the ones the gate's reads of this database name:
-- `unswept_recipes` and `LiveRecipeStore.read_recipe` read `frame_recipe`;
-- `served_subject_ids` reads `spec_definition`, `spec_alias` and `identity_quarantine`;
-- `read_servable_version` reads `version_record`, `version_revocation`, `version_artifact`,
-- `artifact_inventory` and `artifact_location`; 0059_move_facts.sql grants `move_facts`, which
-- it creates. A new read in the gate needs a new migration granting its table. Re-running this migration changes nothing.

GRANT USAGE ON SCHEMA datasets TO reference_gate_reader;

GRANT SELECT ON
    datasets.artifact_inventory,
    datasets.artifact_location,
    datasets.frame_recipe,
    datasets.identity_quarantine,
    datasets.spec_alias,
    datasets.spec_definition,
    datasets.version_artifact,
    datasets.version_record,
    datasets.version_revocation
TO reference_gate_reader;
