-- The units a keep spent, on the `hold` row its first transaction inserted. `charge` maps each
-- `AllowanceKind` spent to the key it is kept under, and `charged_at` names their UTC day, as
-- `copy_claim.spends` and `copy_claim.spent_at` do. Both are set in the transaction that spends
-- the units and inserts the row, so the charge commits with the hold. The transaction that ends
-- an unkept hold refunds its charge, whichever process runs it, so a refund survives the
-- process that spent it. A hold with no charge paid nothing.
--
-- An image without this migration names neither column. Its holds carry no charge, and its
-- keep refunds in the request that spent, as it did before.
--
-- `migrate` runs the file in one transaction. Neither column has a default, so the ALTER
-- rewrites no row; the checks read every `hold` row once under its lock.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.hold
    ADD COLUMN IF NOT EXISTS charge jsonb
        CHECK (charge IS NULL OR jsonb_typeof(charge) = 'object'),
    ADD COLUMN IF NOT EXISTS charged_at timestamptz,
    ADD CONSTRAINT hold_charge_paired CHECK ((charge IS NULL) = (charged_at IS NULL));
