-- The short code of a page's public address, `/s/<code>`, in the form of a v1 share id. A page made
-- from a v1 share has that share's id, so its link stays the one it was shared by. Other pages stored
-- before this column have none and keep the address of their component id.
SET LOCAL lock_timeout = '5s';

ALTER TABLE presentation.v2_component
    ADD COLUMN share_code text CHECK (share_code ~ '^[A-Za-z0-9]{8}$');

UPDATE presentation.v2_component AS c
SET share_code = m.old_id
FROM presentation.v2_component_map AS m
WHERE m.comp_id = c.id
  AND m.kind = 'share'
  AND c.kind = 'page'
  AND m.old_id ~ '^[A-Za-z0-9]{8}$';

CREATE UNIQUE INDEX v2_component_share_code ON presentation.v2_component (share_code);
