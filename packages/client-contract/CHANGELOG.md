# Changelog

The entry for version 0.2.0 of the `dfo-spec-kit-client-contract` Python package. Git has the older ones. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The contract of `/api/v1`: `served/`, `scenarios/`, `scenarios-v2/`, `scenario-source.json`, `scenario.schema.json`, `strict-fields.json`, `strict-fields.schema.json` and their accessors. This breaks a reader of those files, hence 0.2.0.
- The `scenario` member of each example in `refs/`.
- The rules `cache-dir`, `cache-layout`, `publication`, `file-selector`, `series-left-out`, `rolling-composition` and `analysis-summary`, with their vectors, and the warning `series_left_out`.
- The rows of `actions.json` whose code `/v2` does not send.

### Changed

- `gap_kind` is in `actions.schema.json#/$defs/gap_kind`, and the error classes are in `client-codes.schema.json#/$defs/error_class`.
- The `base-url` rule defaults to `https://developmentfinance.org/v2` and refuses `/api` paths.
- The `DatasetRef` format is 3, the saved file format 4 and the `stored-versions` format 2.

### Added

- The optional saved-file key `dfo.version_parts` and the action `extend_deadline`.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python
