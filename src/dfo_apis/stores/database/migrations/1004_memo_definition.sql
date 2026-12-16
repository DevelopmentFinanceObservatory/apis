-- Definition rows in `datasets.memo`: one row of kind `definition` per dataset an answer
-- names, keyed by the dataset's `spec_` id. `dfo_apis.stores.database.definition_rows` writes
-- and reads them. A definition row has no question, so the question check exempts it as it
-- exempts `model` rows. Its `datasets` array is empty, so a purge by dataset never matches it.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.memo
    DROP CONSTRAINT memo_kind_check,
    ADD CONSTRAINT memo_kind_check
        CHECK (kind IN ('answer', 'extraction', 'model', 'definition')),
    DROP CONSTRAINT memo_check,
    ADD CONSTRAINT memo_check
        CHECK ((kind IN ('model', 'definition')) = (question_hash IS NULL));
