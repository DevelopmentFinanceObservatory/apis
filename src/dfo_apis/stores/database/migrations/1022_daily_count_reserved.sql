-- Model spend reserved and not yet settled, kept apart from spend settled on each spend row of
-- `datasets.daily_count`. `dfo_apis.v2.limits.ledger` reads and writes the columns.
--
-- `spend_micros` is what settled calls cost. `reserved_micros` is what reservations made in
-- the slot `reserved_slot` hold, and `prior_reserved_micros` what those made in the slot
-- before it hold. A slot is `RESERVATION_SLOT_S` seconds of the Unix epoch. A reservation
-- counts against the row's ceiling while it sits in either slot, so one never settled is
-- counted out between one and two slots after it was made. A reservation moves the row to
-- its slot, and a settlement takes its amount from the slot it was made in.
--
-- The columns are added with constant defaults, so no row is rewritten, and an image that
-- never names them writes rows with nothing reserved and stays correct beside this one.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.daily_count
    ADD COLUMN IF NOT EXISTS reserved_micros bigint NOT NULL DEFAULT 0
        CHECK (reserved_micros >= 0),
    ADD COLUMN IF NOT EXISTS prior_reserved_micros bigint NOT NULL DEFAULT 0
        CHECK (prior_reserved_micros >= 0),
    ADD COLUMN IF NOT EXISTS reserved_slot bigint NOT NULL DEFAULT 0;
