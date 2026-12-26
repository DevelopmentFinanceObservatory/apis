-- Stops while a stored version has facts in another form than 2 (`stored_facts.FACTS_FORMAT`),
-- which the image of this file refuses to read: the routes that serve such a version, a rebuild
-- of it and a calculation over it would fail. It writes nothing. The deploy ends here, before the
-- service moves, the earlier image goes on serving, and the next deploy runs the file again.
--
-- A deploy's log states the names of an error and leaves its message out, so the error names the
-- table and, as its constraint, the rule. No such constraint exists on the table: an earlier image
-- writes form 1 and has to go on doing so where it serves again.
--
-- The check runs once. A row that the earlier image writes between this file and the move of the
-- service passes unseen.
DO $check$
DECLARE
    others bigint;
BEGIN
    SELECT count(*) INTO others
    FROM datasets.v2_version
    WHERE facts -> 'facts_format' IS DISTINCT FROM '2'::jsonb;
    IF others > 0 THEN
        RAISE EXCEPTION '% row(s) of datasets.v2_version have facts in another form than 2', others
            USING ERRCODE = 'object_not_in_prerequisite_state',
                SCHEMA = 'datasets',
                TABLE = 'v2_version',
                CONSTRAINT = 'every_version_has_facts_in_form_2';
    END IF;
END;
$check$;
