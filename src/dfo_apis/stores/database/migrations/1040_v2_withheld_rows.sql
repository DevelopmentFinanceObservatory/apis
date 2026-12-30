-- The source rows that an operator names as wrong when a version is taken down.
--
-- `dataset_block` refuses the builds of a dataset and of its content, so a question with another
-- year or place reads the same wrong row and publishes it. A row here names what no build may read,
-- whatever dataset asks: a statistical variable, the nodes that one row has in its role columns,
-- the periods and the source. It counts while a block of `version_id` stands, and for a build that
-- began before the lift, so `admin lift-block` ends both together.
--
-- `source` NULL means any, `nodes` empty means any row of the variable, and a NULL period leaves
-- that end open. `admin withhold-rows` replaces all the rows of a version at once, under the
-- retention lock held exclusive, so the runtime role keeps the DELETE that
-- 0001_bootstrap.sql's ALTER DEFAULT PRIVILEGES gives it. The table holds no figures.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

CREATE TABLE IF NOT EXISTS datasets.withheld_rows (
    version_id text NOT NULL CHECK (version_id ~ '^cv_[0-9a-f]{32}$'),
    stat_var text NOT NULL CHECK (stat_var <> ''),
    source text CHECK (source <> ''),
    nodes text[] NOT NULL,
    first_period text CHECK (first_period <> ''),
    last_period text CHECK (last_period <> ''),
    set_by text NOT NULL CHECK (set_by <> ''),
    set_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE NULLS NOT DISTINCT (version_id, stat_var, source, nodes, first_period, last_period)
);
