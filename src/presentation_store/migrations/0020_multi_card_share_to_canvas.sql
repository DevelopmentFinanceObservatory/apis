-- Makes every card share that shows more than one card a canvas share (`presentation_store.shares`).
-- A card share holds one card, and a replace refuses a card share more. A share whose latest
-- revision fills two or more slots (`share_slot.component_id` set) becomes `canvas`, which takes
-- any number, so each of its cards stays visible and its owner can keep replacing it. `kind`
-- lives on the share row alone, so no revision or slot row changes. A share taken down keeps its
-- kind. The update matches no row once it has run, so a second run changes nothing. It takes
-- the row lock a replace takes on each share it changes, so a replace running beside it waits
-- for the migration to commit.

UPDATE presentation.share AS s
SET kind = 'canvas'
WHERE s.kind = 'card'
    AND s.deleted_at IS NULL
    AND (
        SELECT count(*)
        FROM presentation.share_slot AS slot
        WHERE slot.share_id = s.id
            AND slot.component_id IS NOT NULL
            AND slot.revision = (
                SELECT max(r.revision)
                FROM presentation.share_revision AS r
                WHERE r.share_id = s.id
            )
    ) > 1;
