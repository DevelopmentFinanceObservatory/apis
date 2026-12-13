-- The runtime and worker inherit access from 0001 and 0012. The payload
-- belongs to Search. A digest lets an operator purge a question across
-- keys without a second copy of the text. Reads never extend retention.
SET LOCAL lock_timeout = '5s';

CREATE TABLE IF NOT EXISTS datasets.memo (
    key_hash text PRIMARY KEY,
    kind text NOT NULL CHECK (kind IN ('answer', 'extraction', 'model')),
    versions_hash text NOT NULL,
    payload bytea NOT NULL,
    question_hash text CHECK ((kind = 'model') = (question_hash IS NULL)),
    datasets text[] NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL DEFAULT now() + interval '168 hours'
);

CREATE INDEX IF NOT EXISTS memo_expiry ON datasets.memo (expires_at);

-- Even a purge matching only a process-local entry advances this sequence.
-- The runtime role inherits SELECT and USAGE from 0001 for reads and nextval.
CREATE SEQUENCE IF NOT EXISTS datasets.memo_purges CACHE 1 OWNED BY datasets.memo.key_hash;
