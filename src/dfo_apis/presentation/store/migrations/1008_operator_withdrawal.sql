-- Lets an operator's withdrawal take over one that an owner, a takedown or v1 made first.
--
-- `component_withdrawal.cause` decides what a withdrawal hides: stored shares withhold a card
-- for an operator's cause alone (`admin:` and the reason). 1003_component_withdrawal.sql lets
-- the runtime role update `released_at` and nothing else, so the first cause stood for good.
--
-- `raise_withdrawal_to_operator` is the one way to change a cause. It builds the new cause from
-- the reason, so it can write no other kind, and it leaves an operator's cause alone, so a
-- second call changes nothing. It keeps the first cause and who made it in `earlier_cause` and
-- `earlier_withdrawn_by`. `withdrawn_at` stays the time of the first withdrawal, and `raised_at`
-- is the time an operator took it over. It runs as its owner, and the runtime role, which
-- `admin withdraw` signs in as, may execute it. That role gets no new grant on the table.
--
-- An image without this file ignores the new columns and reads the new cause as an operator's.
SET LOCAL lock_timeout = '5s';

ALTER TABLE presentation.component_withdrawal
    ADD COLUMN earlier_cause text,
    ADD COLUMN earlier_withdrawn_by text,
    ADD COLUMN raised_at timestamptz,
    ADD CONSTRAINT component_withdrawal_raised CHECK (
        num_nulls(earlier_cause, earlier_withdrawn_by, raised_at) IN (0, 3)
        AND (raised_at IS NULL OR starts_with(cause, 'admin:'))
    );

CREATE FUNCTION presentation.raise_withdrawal_to_operator(
    withdrawn_component text, reason text, operator text
) RETURNS boolean
LANGUAGE plpgsql VOLATILE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    IF btrim(coalesce(reason, '')) = '' OR btrim(coalesce(operator, '')) = '' THEN
        RAISE EXCEPTION 'an operator withdrawal needs a reason and an operator'
            USING ERRCODE = 'invalid_parameter_value';
    END IF;
    UPDATE presentation.component_withdrawal AS w
    SET earlier_cause = w.cause,
        earlier_withdrawn_by = w.withdrawn_by,
        raised_at = now(),
        cause = 'admin:' || reason,
        withdrawn_by = operator
    WHERE w.component_id = withdrawn_component AND NOT starts_with(w.cause, 'admin:');
    RETURN FOUND;
END;
$$;

REVOKE EXECUTE ON FUNCTION presentation.raise_withdrawal_to_operator(text, text, text)
    FROM PUBLIC;
GRANT EXECUTE ON FUNCTION presentation.raise_withdrawal_to_operator(text, text, text)
    TO "{{RUNTIME_DB_USER}}";
