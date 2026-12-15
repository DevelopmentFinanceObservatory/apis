-- The `reporting_organisation_count` of a run warning row's `reporters_summed` warning: the
-- most reporting organisations one value of the run's top step adds
-- (`datasets_api.analysis.analysis_warnings`), null when the warning states none.
--
-- The count lives in this column, outside `warnings`, so the row's `warnings` hold only the
-- fields an image without the count reads: that image's `WarningModel` refuses any other
-- (`extra="forbid"`), so a rollback to it serves the row and leaves the count unread.
-- `reporting_organisation_count_of` holds the digest of the `warnings` the count was written
-- with (`datasets_api.recipe_store.warnings_digest`). An image without the count replaces
-- `warnings` under the row's key and leaves both columns as they were, so a read gives the
-- count back to the warning only while the digest matches the row's `warnings`
-- (`datasets_api.recipe_store.LiveRecipeStore`).
--
-- Adding nullable columns with no default rewrites no row and takes the table's lock only
-- for the catalogue change. Re-running this migration changes nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.frame_run_warning
    ADD COLUMN IF NOT EXISTS reporting_organisation_count integer,
    ADD COLUMN IF NOT EXISTS reporting_organisation_count_of text;
