# Changelog

The entry for version 0.3.0 of the `dfo-spec-kit` Python package. Git has the older ones. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The version 1 part of the code registry, with `format_version` 3 of `registries/codes.json` and its schema. This breaks a reader of format 2, hence 0.3.0:
  - a mapping is `{endpoint, channel, http_status?}`, without `doors`, `operations` or `documents`, and an entry has no `lifecycle`;
  - the entries that had no mapping left are gone, as an entry may be deleted once nothing sends its code;
  - `CodeMapping.doors`, `CodeMapping.operations`, `CodeMapping.documents`, `CodeEntry.lifecycle` and `Lifecycle` are gone.
- `registries/operation-corrections.json`.

### Changed

- `CodeEntry.permits` takes `endpoint` and `channel`, and `load_registry` raises `ValueError` on another format.

### Added

- The channel `warning` with the codes `/v2` sends in `warnings`, and the code `version_unknown`.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python
