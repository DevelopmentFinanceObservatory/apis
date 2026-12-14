-- The row each run of `datasets-maintenance normalise-recipes` rewrote, as it stood before the
-- run and as the run left it, so `datasets-maintenance restore-recipes` can put it back
-- (`datasets_api.maintenance.run_normalise_recipes`, `run_restore_recipes`).
--
-- The sweep rewrites a `datasets.frame_recipe` row's `recipe`, `normal_form_hash` and
-- `replay_key` in place, and sets `superseded_at` on a row it retires. In the same savepoint as
-- each rewrite it inserts one row here: the run's `run_id` and `run_at`, the pair, the
-- `schema_version` the old body states (NULL when it states no integer), the old `recipe`,
-- hashes and `superseded_at` copied from the row in the database, and the `swept_` columns the
-- rewrite writes. A row whose rewrite rolls back leaves none, and a dry run, rolled back whole,
-- leaves none. A restore puts the old columns back on a row whose live columns still equal the
-- `swept_` ones, and refuses any other unless forced.
--
-- `(subject_id, content_version)` FK-references `datasets.frame_recipe`, whose rows are never
-- deleted. 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the runtime role,
-- and 0012_worker_role.sql makes the worker role a member of it, so this migration needs no
-- GRANT statements of its own. The foreign key takes a SHARE ROW EXCLUSIVE lock on
-- `datasets.frame_recipe` while the table is created, which waits on an open recipe write and
-- holds back later ones, so `lock_timeout` fails the migration after five seconds rather than
-- queue every recipe write behind it. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.frame_recipe_preimage (
    run_id text NOT NULL,
    run_at timestamptz NOT NULL,
    subject_id text NOT NULL,
    content_version text NOT NULL,
    schema_version integer,
    recipe jsonb NOT NULL,
    normal_form_hash text NOT NULL,
    replay_key text NOT NULL,
    superseded_at timestamptz,
    swept_recipe jsonb NOT NULL,
    swept_normal_form_hash text NOT NULL,
    swept_replay_key text NOT NULL,
    swept_superseded_at timestamptz,
    PRIMARY KEY (run_id, subject_id, content_version),
    FOREIGN KEY (subject_id, content_version)
        REFERENCES datasets.frame_recipe (subject_id, content_version)
);
