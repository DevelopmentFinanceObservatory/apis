-- Version 2 datasets, versions and retention, in tables of their own. A v2 `cv_` hashes the
-- dataset id and the canonical rows, a v1 content version hashes the frame alone, and v1
-- readers parse `version_record.immutable_body` with the v1 model, so the two never share a
-- row. `dfo_apis.stores.database.v2_versions` reads and writes these tables.
--
-- The runtime and worker roles inherit access from 0001 and 0012. The migration only creates
-- tables and indexes, so an image without it runs against the migrated schema.
SET LOCAL lock_timeout = '5s';

-- One row per v2 dataset. The definition stays in `spec_registry` and `spec_definition`.
-- `latest_version` is the version a plain read serves, and it moves forward only.
-- `checked_at` is the last build of the latest version, `stale_at` the moment a source of
-- the latest version moved, and `last_used_at` starts the definition's 12 months.
-- `head_release_read_at` and `head_read_at` are the observation that established
-- `latest_version`: when the release it was read under read the graph, and when the read
-- began. They are NULL until a build records one.
CREATE TABLE IF NOT EXISTS datasets.v2_dataset (
    dataset_id text PRIMARY KEY REFERENCES datasets.spec_registry (spec_id),
    identity_version text NOT NULL CHECK (identity_version <> ''),
    latest_version text,
    head_read_at timestamptz,
    head_release_read_at timestamptz,
    checked_at timestamptz,
    last_used_at timestamptz NOT NULL DEFAULT now(),
    stale_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (dataset_id LIKE 'spec\_%')
);

-- One row per `cv_`, written once by the publication transaction. `facts` are frozen at
-- build. `files` maps a format to the object name, bytes and SHA-256 the winning attempt
-- wrote, and every read resolves files through it. `read_at` is when the build began
-- reading its sources under its one release, and `release_read_at` when that release read the
-- graph (its manifest's `read_timestamp`). The pair `(release_read_at, read_at)` orders two
-- builds' reads for `latest_version`, so a build under an older release never moves it back. `window_end` and `resolved_periods` are what `rebuild=cv_` reads under.
-- `inputs` maps a derived version's input names to the `cv_` each read, and is `{}` for a
-- base version. `manifest` holds the v1 manifest facts the build described, keyed by the fact
-- columns of `version_record`, from which Presentation's v1 doors load the version; it sits
-- outside the `cv_` and the facts, and is NULL on a version published without one. A cited
-- version is permanent and has no `expires_at`.
CREATE TABLE IF NOT EXISTS datasets.v2_version (
    id text PRIMARY KEY CHECK (id ~ '^cv_[0-9a-f]{32}$'),
    dataset_id text NOT NULL REFERENCES datasets.v2_dataset (dataset_id),
    built_at timestamptz NOT NULL,
    read_at timestamptz NOT NULL,
    release text NOT NULL,
    release_read_at timestamptz NOT NULL,
    facts jsonb NOT NULL CHECK (jsonb_typeof(facts) = 'object'),
    files jsonb NOT NULL CHECK (jsonb_typeof(files) = 'object'),
    window_end jsonb,
    resolved_periods jsonb,
    inputs jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(inputs) = 'object'),
    manifest jsonb CHECK (manifest IS NULL OR jsonb_typeof(manifest) = 'object'),
    expires_at timestamptz,
    kept_at timestamptz,
    released_at timestamptz,
    cited_at timestamptz,
    delete_marked_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (dataset_id, id),
    CHECK (cited_at IS NULL OR expires_at IS NULL)
);

-- A dataset's latest version is one of its own versions.
ALTER TABLE datasets.v2_dataset
    ADD CONSTRAINT v2_dataset_latest_version_fkey
    FOREIGN KEY (dataset_id, latest_version) REFERENCES datasets.v2_version (dataset_id, id);

-- The versions list, newest first.
CREATE INDEX IF NOT EXISTS v2_version_dataset_built
    ON datasets.v2_version (dataset_id, built_at DESC, id DESC);
-- The daily delete's expired versions.
CREATE INDEX IF NOT EXISTS v2_version_expiry
    ON datasets.v2_version (expires_at) WHERE expires_at IS NOT NULL;

-- What keeps a version. A hold is live until `released_at`, and a holder has at most one
-- live hold on a version; released rows stay as history.
CREATE TABLE IF NOT EXISTS datasets.hold (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version_id text NOT NULL REFERENCES datasets.v2_version (id),
    -- `pin` is the v1 pin route's caller (its principal label or caller key) and goes with that route.
    holder_kind text NOT NULL
        CHECK (holder_kind IN ('component', 'page', 'share', 'version', 'pin')),
    holder_id text NOT NULL CHECK (holder_id <> ''),
    created_at timestamptz NOT NULL DEFAULT now(),
    released_at timestamptz,
    CHECK (released_at IS NULL OR released_at >= created_at)
);

-- One live hold per (version, holder), and the live holds of a version.
CREATE UNIQUE INDEX IF NOT EXISTS hold_live
    ON datasets.hold (version_id, holder_kind, holder_id) WHERE released_at IS NULL;
-- A holder's live holds, which a switch and the repair release.
CREATE INDEX IF NOT EXISTS hold_live_holder
    ON datasets.hold (holder_kind, holder_id) WHERE released_at IS NULL;

-- A withdrawn or replaced `cv_`. The row has no foreign key, so it outlives the version row
-- and its definition, and a rebuild of identical bytes still finds it. Rows are kept for
-- good and as written: the runtime role cannot delete or update them.
CREATE TABLE IF NOT EXISTS datasets.withdrawal (
    version_id text PRIMARY KEY CHECK (version_id ~ '^cv_[0-9a-f]{32}$'),
    withdrawn_by text NOT NULL CHECK (withdrawn_by <> ''),
    reason text NOT NULL CHECK (reason <> ''),
    withdrawn_at timestamptz NOT NULL DEFAULT now(),
    replaced_by text CHECK (replaced_by ~ '^cv_[0-9a-f]{32}$' AND replaced_by <> version_id)
);

REVOKE UPDATE, DELETE, TRUNCATE ON datasets.withdrawal FROM "{{RUNTIME_DB_USER}}";

-- Each source revision a version read, and how the revision was known. Stale marking joins
-- a release's moved sources on `source`.
CREATE TABLE IF NOT EXISTS datasets.version_source (
    version_id text NOT NULL REFERENCES datasets.v2_version (id),
    source text NOT NULL CHECK (source <> ''),
    revision text NOT NULL,
    known_by text NOT NULL CHECK (known_by IN ('release', 'refresh_date', 'age')),
    PRIMARY KEY (version_id, source)
);

CREATE INDEX IF NOT EXISTS version_source_source ON datasets.version_source (source, revision);

-- Publishable mappings from an old id to its v2 id: a v1 `spec_` or an `ops_` to a v2
-- `spec_`, and a pinned version's old `cv_` to its kept `cv_`. Held importer records never
-- reach this table. The daily delete keeps every definition a row points to.
CREATE TABLE IF NOT EXISTS datasets.id_map (
    old_id text PRIMARY KEY,
    new_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('spec_v1', 'ops', 'pinned_cv')),
    support text NOT NULL CHECK (support IN ('single', 'bytes_equal', 'rows_equal')),
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (old_id <> new_id),
    CHECK (
        (kind = 'spec_v1' AND old_id LIKE 'spec\_%' AND new_id LIKE 'spec\_%')
        OR (kind = 'ops' AND old_id LIKE 'ops\_%' AND new_id LIKE 'spec\_%')
        OR (kind = 'pinned_cv' AND old_id LIKE 'cv\_%' AND new_id LIKE 'cv\_%')
    )
);

CREATE INDEX IF NOT EXISTS id_map_new_id ON datasets.id_map (new_id);

-- The reference gate (`datasets-maintenance reference-gate`) reads every referenced pair's v2
-- version row and its withdrawal, as `list-frame-references` judges a pair a v2 version holds.
-- It reads with the grants of `reference_gate_reader` alone (0054_reference_gate_reader.sql).
GRANT SELECT ON datasets.v2_version, datasets.withdrawal TO reference_gate_reader;
