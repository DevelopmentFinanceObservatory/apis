-- The warnings an Analysis run of a derived frame raised, keyed by the frame's pair and the
-- overlap policy the run evaluated under. One row per (subject_id, content_version,
-- policy_key), written by the run that raised a warning and replaced by a later run under
-- the same policy, so the row holds the latest run's warning text
-- (`datasets_api.recipe_store.LiveRecipeStore.write_recipe`). A run that raises no warning
-- writes no row.
--
-- `policy_key` is the sha256 of the sorted `overlapping_reporters`
-- (`datasets_api.analysis.overlap_policy_key`), the reporting organisations the code index
-- declares overlapping and the engine counts when one value adds them. The same function keys
-- the run's stored answer, so an answer and its warning row name one policy.
-- `overlapping_reporters` stores the set itself. `summed_reporters` holds the evidence the
-- warning rests on, a JSON array of distinct sorted arrays: the sets of those reporters the
-- values of the frame adding two or more of them add together, where a value adding two or
-- more rows adds every reporter those rows read in the steps below it. It is empty when only a root version's own stored warning raised
-- the warning, which reads no policy (`datasets_api.analysis.summed_evidence`). A reader
-- serving another policy keeps the row while that policy names two members of one array, and
-- keeps a row of an empty array under every policy (`datasets_api.derived.frame_warnings`),
-- so a release dropping a reporter the frame never summed leaves the warning in place. The
-- arrays are exact while their JSON text takes at most 64 KiB
-- (`datasets_api.recipe_store.MAX_SUMMED_REPORTER_BYTES`); past that the row holds one array,
-- their union (`datasets_api.recipe_store.stored_summed_reporters`), which warns under every
-- policy the arrays warn under, and also under a policy naming two reporters no single value
-- added together. It is no larger than `overlapping_reporters`. No CHECK bounds the column,
-- since the union's size follows the policy's.
--
-- The warnings live here, outside `datasets.frame_recipe.recipe`, so the recipe body is the
-- first writer's for good and its size is the size checked when it was written
-- (`publish_models.MAX_RECIPE_BYTES`). The two CHECKs bound what one row holds: between 1 and
-- 16 warnings, in at most 16 KiB of JSON text as Postgres prints the JSONB (`warnings::text`),
-- the measure `recipe_store.run_warnings_breach` takes before anything is stored. A row past either is refused, and the
-- transaction writing the run's recipe with it rolls back.
--
-- `(subject_id, content_version)` FK-references `datasets.frame_recipe`, so a warning row
-- only ever names a frame holding a recipe. 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES
-- covers this table for the runtime role, and 0012_worker_role.sql makes the worker role a
-- member of it, so this migration needs no GRANT statements of its own.
--
-- No revision writes `warnings` into a recipe body, and a body holding one fails the recipe
-- model's `extra="forbid"` on read, so the UPDATE strips any a branch build stored. It
-- matches no row where none was. Re-running this migration changes nothing.
CREATE TABLE IF NOT EXISTS datasets.frame_run_warning (
    subject_id text NOT NULL,
    content_version text NOT NULL,
    policy_key text NOT NULL,
    overlapping_reporters jsonb NOT NULL,
    summed_reporters jsonb NOT NULL,
    warnings jsonb NOT NULL,
    recorded_at timestamptz NOT NULL,
    PRIMARY KEY (subject_id, content_version, policy_key),
    FOREIGN KEY (subject_id, content_version)
        REFERENCES datasets.frame_recipe (subject_id, content_version),
    CONSTRAINT frame_run_warning_count CHECK (jsonb_array_length(warnings) BETWEEN 1 AND 16),
    CONSTRAINT frame_run_warning_bytes CHECK (octet_length(warnings::text) <= 16384)
);

UPDATE datasets.frame_recipe SET recipe = recipe - 'warnings' WHERE recipe ? 'warnings';
