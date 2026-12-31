-- The takedowns whose search for the wrong source rows has not ended.
--
-- A takedown closes the version an operator names, then searches the stored versions for its
-- rows, and closes those once the operator has read them. A run can stop between the two, and
-- until a later one ends the search, other versions can show the wrong rows in public. A row here
-- is written with the withdrawal and deleted when a search leaves nothing to decide. `recover`
-- names the ones that stay, and `admin lift-block` warns of them.
--
-- `root` is the version named, a `cv_` or a v1 `DATASET@VERSION`. `since` is when the first run
-- that did not end began, and `started_at` when the last one did, so a run deletes only its own row.
-- The other columns are the options that its command needs again.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

CREATE TABLE IF NOT EXISTS datasets.takedown_search (
    root text PRIMARY KEY CHECK (root ~ '^(spec_[0-9a-f]{32}@)?cv_[0-9a-f]{32}$'),
    reason text NOT NULL CHECK (reason <> ''),
    set_by text NOT NULL CHECK (set_by <> ''),
    replaced_by text CHECK (replaced_by ~ '^cv_[0-9a-f]{32}$'),
    source_corrected boolean NOT NULL,
    since timestamptz NOT NULL DEFAULT clock_timestamp(),
    started_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
