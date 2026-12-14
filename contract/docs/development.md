# Maintainer notes

Background on how the repository fits together. Contributors do not need it to open a pull request (see [CONTRIBUTING.md](../CONTRIBUTING.md)).

## Two schema families

The kit carries two schema families, each authored in the language where its behaviour lives. Committed JSON Schema is the neutral centre between them, held together by cross-language conformance vectors.

The dataset-spec family (spec models, identity projection, JCS canonicalisation, SHA-256 hashing) is Python-first. The behaviour lives in `packages/spec-kit`, and `schemas/spec/` is the place for JSON Schema exported from its pydantic models. It holds only a README today, because `dfo_spec_kit.models` has no code yet.

The component-spec family (the presentation catalogue, composition schema, operation union) is TypeScript-first: Zod v4 authors and validates, and generated artifacts (TypeScript prop types, Pydantic models, tool metadata) are checked for drift. The family's artifact in this repository is the catalogue bundle in `packages/dfo-spec-kit-components/`. The repository has no TypeScript package.

[policies/dataset-spec.toml](../policies/dataset-spec.toml) and [policies/component-spec.toml](../policies/component-spec.toml) state the compatibility rules for each family.

## Dependencies between packages

`dfo-spec-kit-frame-grammar` depends on `dfo-spec-kit` through the apis workspace. The two packages develop together here, so a change to identity canonicalisation and a change in the frame grammar that depends on it land in the same commit.

`dfo-spec-kit-components` depends on `dfo-spec-kit-descriptions` the same way, because the envelope's `description` references `description.schema.json` by its `$id`. The catalogue bundle is static data plus one accessor function, `bundle_dir()`.

`dfo-spec-kit-provenance-docs` depends on `markdown-it-py` only. `dfo-spec-kit-descriptions` depends on `rfc8785` only. `dfo-spec-kit-client-contract` depends on the standard library only.

A package's published metadata names its kit dependency by distribution name alone, and no index serves these distributions. Standalone installs use local sibling paths supplied by `contract/tools/standalone.py`. Every other installer reads the bare name and fails, which is why the README shows pip installs that name both distributions at one commit. A consumer pins both at one revision.

## Releases

During the fold, `contract/SOURCE` names the imported spec-kit revision. Keep its commits in the API history. Each merge needs to preserve both that history and any consumer pins. The registry check verifies the source against the previous source or the pre-fold spec-kit pin.

CI checks registry compatibility against the PR base or previous push tip, including on a cached tree. A new branch uses `origin/main`. Run `just contract-test` locally. See [Contributing](../CONTRIBUTING.md) for a baseline override.

## Ownership

[CODEOWNERS](../../.github/CODEOWNERS) lists the maintainers for the contract and its six distributions.
