-- The record of how a v2 version was made (`dfo_apis.datasets.versions.manifests.stored_description`),
-- from which the description of a card drawn from the version is composed.
--
-- `description` is one JSON document with a `format` of its own. It is null on a version stored
-- without one and on a withdrawn version, since it states names, figures and sources of the version
-- and of the versions under it. No id, file or fact is made from it.
--
-- The runtime and worker roles inherit access from 0001 and 0012. The column is nullable with no
-- default, so no row is rewritten, and an image without the migration never names it and runs
-- unchanged. A version that image builds has none, and one it withdraws keeps its document, which
-- `v2_versions.get_descriptions` reads for no withdrawn version.
SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.v2_version
    ADD COLUMN IF NOT EXISTS description jsonb;
