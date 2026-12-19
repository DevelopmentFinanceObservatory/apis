-- Model spend reserved and not yet settled, kept apart from spend settled on each spend row of
-- `datasets.daily_count`. `dfo_apis.v2.limits.ledger` reads and writes the columns.
--
-- `spend_micros` is what settled calls cost. `reserved_micros` is what reservations made in
-- the slot `reserved_slot` hold, and `prior_reserved_micros` what those made in the slot
-- before it hold. A slot is `RESERVATION_SLOT_S` seconds of the Unix epoch. A reservation
-- counts against the row's ceiling while it sits in either slot, so one never settled is
-- counted out between one and two slots, two to four minutes, after it was made. A
-- reservation moves the row to its slot, and a settlement takes its amount from the slot it
-- was made in.
--
-- The columns are added with constant defaults, so no row is rewritten. An image that never
-- names them reserves in `spend_micros` and admits on it alone, so it does not see this
-- image's open reservations. While the previous image serves beside this one, and for 240 s
-- after a rollback, a row's committed spend stays within twice its ceiling: each image admits
-- up to the ceiling over what the other holds. This image reads the previous image's open
-- reservations as spent, so a refusal they cause answers `spend_share_spent` where
-- `spend_in_flight` applies, until they settle.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.daily_count
    ADD COLUMN IF NOT EXISTS reserved_micros bigint NOT NULL DEFAULT 0
        CHECK (reserved_micros >= 0),
    ADD COLUMN IF NOT EXISTS prior_reserved_micros bigint NOT NULL DEFAULT 0
        CHECK (prior_reserved_micros >= 0),
    ADD COLUMN IF NOT EXISTS reserved_slot bigint NOT NULL DEFAULT 0;
