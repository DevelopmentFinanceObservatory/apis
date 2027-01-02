# policies

Each file states, for one artifact family, which change to which artifact requires which version bump, and what never changes after a release.

- `dataset-spec.toml`: the exports of `packages/spec-kit`, `schemas/spec/`, `vectors/identity/` and `registries/codes.json`.
- `component-spec.toml`: the presentation catalogue in `packages/dfo-spec-kit-components/`, and the schemas and operation list in `packages/descriptions/`, since the envelope references the description schema by `$id`.
