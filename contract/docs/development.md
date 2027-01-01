# Maintainer notes

The dataset and component contracts are developed in the `apis` repository and published to `spec-kit` with each `apis` release. Change them in `apis`. In the published copy, `APIS_REVISION` names the commit it was made from.

## Two schema families

Each family is written in the language where its behaviour lives. Committed JSON Schema and conformance vectors join them, so that an implementation in any language can be checked.

- The dataset family (identity, canonical form and hashing) is written in Python, in the `dfo-spec-kit` package.
- The component family (the presentation catalogue) is written in TypeScript with Zod. This repository has its output, the catalogue bundle in `dfo-spec-kit-components`.

[dataset-spec.toml](../policies/dataset-spec.toml) and [component-spec.toml](../policies/component-spec.toml) say which change needs which version.

## Installing the packages together

`dfo-spec-kit-frame-grammar` depends on `dfo-spec-kit`, and `dfo-spec-kit-components` on `dfo-spec-kit-descriptions`. Their metadata names these by distribution name alone, and no index serves them. An installer therefore fails unless it is given both, so a consumer pins both at the same commit.
