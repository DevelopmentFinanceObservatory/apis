-- The frame name of each data artifact a mint's manifest lists.
--
-- dfo-ai holds a frame read from a manifest's artifact under a pair it derives from the
-- manifest's `content_version`, the artifact's rendering, its digest and its enrichment stamp
-- (`datasets_api.rendering_names.frame_version_for`). A row maps that pair,
-- `(spec_id, frame_version)`, back to the dataset version `content_version` the manifest named,
-- the `rendering` members the name was computed from (`columns`, `groupby` and a true
-- `without_party_totals`, each left out when unset), and the `artifact_digest` and
-- `enrichment_stamp` the name holds, null where it holds none. A rendering named by the version's
-- own pair has `frame_version` equal to `content_version`, an empty `rendering` and both nulls.
--
-- Every input of the name is in the name, so a row is final: a mint inserts a row for every data
-- artifact its manifest lists before it answers and keeps a row already there
-- (`ON CONFLICT DO NOTHING`, `datasets_api.version_store.LiveVersionRecordWriter
-- .record_rendering_names`). `created_at` is when the first mint to list the rendering under the
-- name wrote it. `GET /api/datasets/{spec_id}/renderings/{frame_version}` reads a row
-- (`datasets_api.doors.versions`). No code path deletes a row. A row takes a few hundred bytes.
--
-- The table starts empty: a rendering linked before this migration gains its row on the next
-- mint that lists it. 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES covers this table for the
-- runtime role, and 0012_worker_role.sql makes the worker role a member of it, so this migration
-- needs no GRANT statements of its own. Creating an empty table locks no other table. The previous
-- image never reads or writes it. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.rendering_name (
    spec_id text NOT NULL,
    frame_version text NOT NULL,
    content_version text NOT NULL,
    rendering jsonb NOT NULL,
    artifact_digest text,
    enrichment_stamp text,
    created_at timestamptz NOT NULL,
    PRIMARY KEY (spec_id, frame_version)
);
