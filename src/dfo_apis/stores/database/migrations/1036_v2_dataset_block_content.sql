-- The names of what a blocked dataset holds, as they were when it was taken down.
--
-- One content has several ids, and no table links them. `search.families.dataset_content` gives
-- names to a content from its definition, and two datasets with a name in common have the same
-- content. Search withholds the figures of a content while a dataset of it is taken down, and a
-- build of `/api` is refused by the block of a dataset that reads the same content. A block is kept
-- for good while a definition can go, and a graph release can move a content to another family, so
-- the row keeps the names, which are compared beside those the definition has now.
--
-- NULL on a row written by an image without this file, and empty where the content could not be
-- told. Such a dataset is compared by its definition, and by its ids where that is gone.
--
-- A takedown of an id issued again writes the row anew, so the runtime role may set the column.
--
-- Rows are never deleted, and every build and every deploy asks which blocks stand. The index holds
-- those alone. Building it blocks takedowns, not reads, for `statement_timeout` at most.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '10s';

ALTER TABLE datasets.dataset_block ADD COLUMN IF NOT EXISTS content_names text[];

CREATE INDEX IF NOT EXISTS dataset_block_standing ON datasets.dataset_block (dataset_id)
    WHERE lifted_at IS NULL;

GRANT UPDATE (content_names) ON datasets.dataset_block TO "{{RUNTIME_DB_USER}}";
