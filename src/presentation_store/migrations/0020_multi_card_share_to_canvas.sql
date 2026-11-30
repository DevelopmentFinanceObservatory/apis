-- Holds every card share to one card per revision by making a card share with a revision that
-- fills more than one slot (`share_slot.component_id` set) a canvas share, which takes any
-- number (`presentation_store.shares`). Each of its cards stays visible, and its owner can keep
-- replacing it. `kind` lives on the share row alone, so no revision or slot row changes.
--
-- The trigger `share_slot_card_to_canvas` applies the rule to every slot written from here on.
-- The create and replace doors refuse a card share of more than one card, but the previous
-- image accepts one until the services move, and an import places a card share with several
-- slots as it held them. A slot insert that leaves its revision filling two or more slots makes
-- the share a canvas, in the transaction that writes the slot. The function runs with the
-- privileges of the role writing the slot, and the runtime role holds UPDATE on `share` through
-- 0001_bootstrap.sql's default privileges. A create or replace holds the share row already, so
-- the UPDATE waits on no other writer of that share.
--
-- The UPDATE makes the card shares stored before this migration canvas shares by the same
-- rule, over every revision and taken down or not, so a share's kind agrees with the kind a
-- re-run import of it places (`presentation_store.share_import`). CREATE TRIGGER takes SHARE ROW
-- EXCLUSIVE on `share_slot` and holds it until this migration's transaction commits, so a slot
-- written meanwhile waits and then passes through the trigger. While the lock waits behind a
-- long write, every later write of the table queues behind it, so `lock_timeout` fails it after
-- five seconds instead. Re-running this migration changes nothing: the function and trigger are
-- replaced by themselves, and the UPDATE matches no row once it has run.

SET LOCAL lock_timeout = '5s';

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
