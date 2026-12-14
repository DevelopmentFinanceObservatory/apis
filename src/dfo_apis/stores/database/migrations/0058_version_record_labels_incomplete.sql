-- Why a dataset version's output profile holds no graph fields.
--
-- `labels_incomplete` names the failure of the graph read that labels a version's output
-- profile once its frame and statistics are stored (`datasets_api.serve.labelled_profile`):
-- `deadline` when the read ran past the call's deadline, `graph_error` when the graph failed
-- it. The call still records the version, with a profile in which every ref counts as missing
-- each graph field (`materialise.profile.MeasuredProfile.unlabelled`), so its output options
-- list those fields as partial with nothing covered. A later write of the same version whose
-- labels were read replaces the profile, in the `output_profile` column and in the
-- `output_profile` of `immutable_body`, and sets this column back to NULL
-- (`datasets_api.version_store._refresh_labelled_profile`). A row whose column is NULL keeps
-- its profile.
--
-- NULL on a profile whose labels were read, on a row recorded before this column, on a
-- published frame, which stores no profile, and on a row the previous image wrote. The
-- previous image names its columns and leaves this one out, and it fails a call whose label
-- read fails, so every profile it records is labelled. `immutable_body` does not hold the
-- marker, so a body stays one the previous image decodes.
--
-- Adding a nullable column with no default or check rewrites and scans no row. ALTER TABLE
-- takes ACCESS EXCLUSIVE on `version_record`, and `lock_timeout` fails it after five seconds
-- so that it does not queue every later write behind it. Re-running this migration changes
-- nothing.

SET LOCAL lock_timeout = '5s';

ALTER TABLE datasets.version_record
    ADD COLUMN IF NOT EXISTS labels_incomplete text;
