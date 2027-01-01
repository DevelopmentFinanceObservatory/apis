# Changelog

The entry for version 0.1.0 of the `dfo-spec-kit-frame-grammar` Python package. Git has the older ones. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Frame grammar 1.3.0: the optional `reporting_organisation` column. A frame without it keeps its bytes and `content_version`, and a reader on 1.2.0 refuses a frame that has it.
- `dfo_frame_grammar.periods`, with `period_sequence` and `count_periods`.

### Changed

- Breaking. A `content_version` is computed from the frame alone (`identity_version` `cv2`). Collections have none.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python
