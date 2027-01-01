# Changelog

The entry for version 0.1.0 of the `dfo-spec-kit-provenance-docs` Python package. Git has the older ones. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `decode_mcf_text`, the parsers `parse_transformations`, `parse_changelog`, `parse_prose` and `parse_notes`, and the vector suite.
- The limits `MAX_DOCUMENT_BYTES` (65,536 bytes) and `MAX_CONTAINER_DEPTH` (8).

### Security

- The size limit bounds the quadratic time markdown-it-py 4.2.0 takes on long runs of `&` (executablebooks/markdown-it-py#423). Raise the `markdown-it-py` floor in `pyproject.toml` to the first release with that fix.

[unreleased]: https://github.com/DevelopmentFinanceObservatory/spec-kit/commits/main/python
