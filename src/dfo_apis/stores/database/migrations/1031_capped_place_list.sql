-- The series whose list of places is too long to read: the graph's availability answer for the
-- series passed the cap of places or bytes a default place scope reads under
-- (`dfo_data_tools.materialise.reads.default_presence.every_place`). A request that names no
-- place looks its series up here and answers a listed one with its countries, without the read.
--
-- `backend` is the API root the list was read from. `last_seen` is the last read that passed the
-- cap: the lookup ignores a row more than 60 days old, and the daily `datasets-maintenance
-- age-operations` run reads a list again after 30 (`dfo_apis.stores.database.capped_place_lists`).
-- `failed_at` is the daily run's last failed read since then: the run reads such a row after the
-- others. The row holds under every graph release and source scope. A failed read adds no row.
--
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives the runtime role its access, and
-- 0012_worker_role.sql makes the worker role a member of it. The migration only creates a table,
-- so an image without it runs against the migrated schema.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.capped_place_list (
    stat_var text NOT NULL CHECK (stat_var <> ''),
    backend text NOT NULL CHECK (backend <> ''),
    first_seen timestamptz NOT NULL DEFAULT now(),
    last_seen timestamptz NOT NULL DEFAULT now() CHECK (last_seen >= first_seen),
    failed_at timestamptz,
    PRIMARY KEY (stat_var, backend)
);
