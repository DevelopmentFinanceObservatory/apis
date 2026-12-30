# Preview contract

[openapi.json](../openapi.json) is the v1 document. The app does not serve it. The
SDK's contract sync copies it.

[openapi.yaml](openapi.yaml) defines the preview routes, schemas and
limits. Run these commands from this directory after an edit.

```sh
python gen_identity_schemas.py
python strict.py
python policy.py
python ../../scripts/sync_v2_openapi.py
```

`gen_identity_schemas.py` rewrites part of `openapi.yaml`, so it comes first. `strict.py` writes
`openapi.strict.json`, the closed form the service's tests validate against. `sync_v2_openapi.py`
writes the packaged copy the service serves, `src/dfo_apis/v2/openapi.json`. The first three
commands accept `--check` to detect stale generated files.

The service serves the packaged copy without the operations under `/internal/` and the schemas
only they use, so `GET /v2/openapi.json` lists public operations alone. `openapi.yaml`, the
packaged copy and the strict form keep those operations for tests, each with its
callers in `x-called-by`: the public repositories `website` and `ai`, `evaluation` for this
repository's answer evaluation, and `analytics jobs`.

`python scripts/contract_examples.py --write`, from the repository root, rewrites the answer
examples from the app's own answers over the offline fixtures. `--check` compares them.

## Breaking changes

`contract/v2/check_breaking.sh <earlier openapi.yaml>` lists the changes that break a client of
the earlier document, by the rules in `.oasdiff.yaml` and `oasdiff-levels.txt`. It needs Docker.
The `v2-breaking-changes` workflow runs it on each pull request that changes this directory,
against the contract on `main`, or on the target branch while `main` has none. A breaking change
is a warning while the service's stability is `preview`.

## Design references

Section numbers in comments refer to the [contract design](https://github.com/DevelopmentFinanceObservatory/apis/blob/6eb790a431499ad90ce1093e3b84aeb150b373a1/docs/design-review/05-target-contract.md).
The [code register](https://github.com/DevelopmentFinanceObservatory/apis/blob/6f9e217299c9d69e009b317f5533014b36f2381a/docs/design-review/appendix-c-codes.md) records the original problem and warning codes.
The preview itself is defined in [openapi.yaml](openapi.yaml).
