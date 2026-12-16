-- Old ids the identity importer held, one row per old id, beside the publishable mappings of
-- `datasets.id_map`. `reason` is the importer's: `no_family`, `placement_error`,
-- `merge_unverified` or `pinned_variable`. `taxonomy_digest` names the taxonomy and aliases
-- the import that held it ran under (`import_v1.import_digest`): an import under another
-- taxonomy imports the old id again, and replaces the row with the new reason, or removes it
-- when the import succeeds. An old id has a row here or in `id_map`, never both: the id-map
-- load (`maintenance.upkeep.load_id_map`) replaces a held row with the mapping it writes, and
-- route 5's import form answers a held old id with its reason while the taxonomy is the one
-- that held it.
--
-- The runtime and worker roles inherit access from 0001 and 0012. The migration only creates
-- a table, so an image without it runs against the migrated schema.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.held_id (
    old_id text PRIMARY KEY CHECK (old_id LIKE 'spec\_%' OR old_id LIKE 'ops\_%'),
    reason text NOT NULL
        CHECK (reason IN ('no_family', 'placement_error', 'merge_unverified', 'pinned_variable')),
    taxonomy_digest text NOT NULL CHECK (taxonomy_digest ~ '^[0-9a-f]{64}$'),
    created_at timestamptz NOT NULL DEFAULT now()
);
