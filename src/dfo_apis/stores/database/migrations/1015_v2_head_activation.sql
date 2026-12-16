-- The release epoch of a v2 dataset's head. The release pointer object
-- (`format-<FORMAT>/current.json`) is written conditionally, so its storage generation rises on
-- every move, a hold to an older release included: a lagging replica reads a lower generation,
-- and a deliberate rollback a higher one. `head_activation` is the generation of the pointer
-- the head's build read its release through, and observations of a head are ordered by
-- (`head_activation`, `head_read_at`).
--
-- `head_activation_read_at` is the `head_read_at` of the observation that recorded
-- `head_activation`. An image without this migration moves the head and leaves both columns as
-- they were, so the pair then differs, and a head whose `head_activation_read_at` is not its
-- `head_read_at`, or is NULL, reads as unobserved and is rebuilt once. Both columns are set
-- together.
--
-- `migrate` runs the file in one transaction. Neither column has a default, so the ALTER
-- rewrites no row; the check reads every `v2_dataset` row once under its lock.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.v2_dataset
    ADD COLUMN IF NOT EXISTS head_activation bigint CHECK (head_activation > 0),
    ADD COLUMN IF NOT EXISTS head_activation_read_at timestamptz,
    ADD CONSTRAINT v2_dataset_head_activation_paired
        CHECK ((head_activation IS NULL) = (head_activation_read_at IS NULL));
