# Preview contract

[openapi.yaml](openapi.yaml) defines the routes, schemas and limits. Run these commands from this directory after an edit, in this order, since the first rewrites part of `openapi.yaml`:

```sh
python gen_identity_schemas.py
python strict.py
python policy.py
python ../../scripts/sync_v2_openapi.py
```

`strict.py` writes `openapi.strict.json`, the closed form the service's tests validate against. `sync_v2_openapi.py` writes the copy the service serves, `src/dfo_apis/v2/openapi.json`. The first three accept `--check` to find stale files.

`python scripts/contract_examples.py --write`, from the repository root, rewrites the answer examples from the app's answers over the offline fixtures. `--check` compares them.

`GET /v2/openapi.json` leaves out the operations under `/internal/` and the schemas only they use. The files here keep them for the tests, each with its callers in `x-called-by`.

## Breaking changes

`contract/v2/check_breaking.sh <earlier openapi.yaml>` lists the changes that break a client of the earlier document, by the rules in `.oasdiff.yaml` and `oasdiff-levels.txt`. It needs Docker. The `v2-breaking-changes` workflow runs it on each pull request that changes this directory, against the contract on `main`, or on the target branch while `main` has none. A breaking change is a warning while the service's stability is `preview`.

## Design references

Section numbers in comments refer to the [contract design](https://github.com/DevelopmentFinanceObservatory/apis/blob/6eb790a431499ad90ce1093e3b84aeb150b373a1/docs/design-review/05-target-contract.md).
