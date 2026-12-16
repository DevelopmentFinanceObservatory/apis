-- Proof that a legacy derived recipe computes a v2 dataset. A legacy `ops_` id names one
-- computation over the versions it read, and many `ops_` ids share one recipe, whose identity
-- across versions is its `normal_form_hash` (`datasets.frame_recipe`). One row proves one normal
-- form: the recipe compiled as a v2 definition has the legacy tree's normal form with each root
-- pointed at its v2 dataset, and both trees, run over the stored v2 versions `input_versions`
-- names (each input of the definition to the `cv_` it read) under `release`, gave the output
-- digest `out_digest`. `dataset_id` is the v2 dataset of that definition.
--
-- An `ops` row of `datasets.id_map` is written only by one statement that selects from this
-- table joined to `frame_recipe` on `normal_form_hash`, where the recipe's `subject_id` is the
-- old id and the proof's `dataset_id` the new one, so no `ops_` id maps without a proof.
--
-- Rows are kept as written: the runtime role inserts and reads, and cannot update or delete
-- them. 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. An image without this migration
-- never names the table.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.ops_proof (
    normal_form_hash text PRIMARY KEY CHECK (normal_form_hash ~ '^rnf_[0-9a-f]{32}$'),
    dataset_id text NOT NULL REFERENCES datasets.spec_registry (spec_id)
        CHECK (dataset_id LIKE 'spec\_%'),
    release text NOT NULL CHECK (release <> ''),
    out_digest text NOT NULL CHECK (out_digest ~ '^out_[0-9a-f]{32}$'),
    input_versions jsonb NOT NULL CHECK (jsonb_typeof(input_versions) = 'object'),
    proved_at timestamptz NOT NULL DEFAULT now()
);

-- The proofs of a dataset, which its foreign key's deletes read.
CREATE INDEX IF NOT EXISTS ops_proof_dataset ON datasets.ops_proof (dataset_id);

REVOKE UPDATE, DELETE, TRUNCATE ON datasets.ops_proof FROM "{{RUNTIME_DB_USER}}";
