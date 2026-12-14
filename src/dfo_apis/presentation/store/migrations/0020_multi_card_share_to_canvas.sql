-- Holds every card share to one card per revision by making a card share with a revision that
-- fills more than one slot (`share_slot.component_id` set) a canvas share, which takes any
-- number (`presentation_store.shares`). Each of its cards stays visible, and its owner can keep
-- replacing it. `kind` lives on the share row alone, so no revision or slot row changes.
--
-- The trigger `share_slot_card_to_canvas` makes a card share a canvas whenever any writer,
-- including an import, inserts a slot that leaves its revision filling two or more slots, in the
-- transaction that writes the slot. A replace that gives a card share several cards sets the kind
-- itself first, so the trigger finds a canvas and changes nothing. The function runs with the
-- privileges of the role writing the slot, and the runtime role holds UPDATE on `share` through
-- 0001_bootstrap.sql's default privileges. A create or replace holds the share row already, so
-- the UPDATE waits on no other writer of that share.
--
-- The UPDATE makes the card shares stored before this migration canvas shares by the same
-- rule, over every revision and taken down or not, so a share's kind agrees with the kind a
-- re-run import of it places (`presentation_store.share_import`). Every writer of `share_slot`
-- first inserts or locks the share's row (`FOR UPDATE`, a ROW SHARE table lock), so the migration
-- takes its locks in the same order: EXCLUSIVE on `share` first, which waits for every open
-- writer of a share row and admits plain reads alone, then CREATE TRIGGER's SHARE ROW EXCLUSIVE
-- on `share_slot`. SHARE ROW EXCLUSIVE on `share` would admit a `FOR UPDATE` replace, whose slot
-- insert would then wait on the trigger's lock while the UPDATE waited on its row. Both locks hold
-- until this migration's transaction commits, and a write queued meanwhile runs after it with the
-- trigger in place. While a lock waits behind a long write, every later write of the table queues
-- behind it, so `lock_timeout` fails the migration after five seconds instead. Re-running this
-- migration changes nothing: the function and trigger are replaced by themselves, and the UPDATE
-- matches no row once it has run.

SET LOCAL lock_timeout = '5s';

LOCK TABLE presentation.share IN EXCLUSIVE MODE;

CREATE OR REPLACE FUNCTION presentation.share_slot_card_to_canvas() RETURNS trigger
LANGUAGE plpgsql AS $card_to_canvas$
BEGIN
    UPDATE presentation.share AS s
    SET kind = 'canvas'
    WHERE s.id = NEW.share_id
        AND s.kind = 'card'
        AND (
            SELECT count(*)
            FROM presentation.share_slot AS slot
            WHERE slot.share_id = NEW.share_id
                AND slot.revision = NEW.revision
                AND slot.component_id IS NOT NULL
        ) > 1;
    RETURN NULL;
END;
$card_to_canvas$;

CREATE OR REPLACE TRIGGER share_slot_card_to_canvas
    AFTER INSERT ON presentation.share_slot
    FOR EACH ROW
    WHEN (NEW.component_id IS NOT NULL)
    EXECUTE FUNCTION presentation.share_slot_card_to_canvas();

UPDATE presentation.share AS s
SET kind = 'canvas'
WHERE s.kind = 'card'
    AND EXISTS (
        SELECT 1
        FROM presentation.share_slot AS slot
        WHERE slot.share_id = s.id
            AND slot.component_id IS NOT NULL
        GROUP BY slot.revision
        HAVING count(*) > 1
    );
