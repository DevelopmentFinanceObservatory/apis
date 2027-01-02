# Local stack

Runs dfo-apis on your machine with no Google Cloud: Postgres 18 and fake-gcs-server in Docker, both stores migrated, and the Datasets and Presentation surfaces on `http://127.0.0.1:58083`. It needs Docker, `uv` and `curl`.

```bash
just local-stack up        # containers, migrations, release and catalogue, dfo-apis
just local-stack seed      # register the five fixture definitions (safe to repeat)
just local-stack smoke-v2  # check the /v2 data path against the contract
just local-stack status    # what is running
just local-stack down      # stop dfo-apis, remove the containers and runs/local-stack/
```

| Service         | Address                  |
| --------------- | ------------------------ |
| dfo-apis        | `http://127.0.0.1:58083` |
| Postgres 18     | `127.0.0.1:55418`        |
| fake-gcs-server | `http://127.0.0.1:54443` |

The server log is `runs/local-stack/server.log`, and `seed` writes the dataset ids to `runs/local-stack/seeded.json`. The containers keep no volume, so `down` discards every row and object.

`smoke-v2` ends with a permanent takedown of a local version, so run it once after each `up` and `seed`. It does not cover the live slot pass or derived datasets (route 5).

## Stuck jobs

The stack runs no `recover` task, and tasks wait in the memory of the dfo-apis process. A job whose task was still waiting when dfo-apis stopped stays queued, and a repeated request joins it without dispatching it again. Run `just local-stack down`, `up` and `seed`.

## Calling it

`local.env` has every setting, with comments. The seeded graph, SDMX observations and coverage index are test doubles with synthesised values.

A first-party call sends a test service account's token in `x-dfo-service-token`, as `service_headers` in `tests/service_accounts.py` writes it, for example `service_headers("refresh")` for the search-share operations. `local_app.py` accepts these unsigned tokens, so never expose the server beyond your machine. A caller standing in for the website sends `x-dfo-caller-principal: local-caller-principal` and its client in `x-dfo-caller`.

## What is left out

- Search and the Graph surface are not mounted, and nothing calls an LLM.
- Readings other than the seeded ones find nothing.
- Download links are unsigned, so IAM signing and URL expiry are not exercised.
- The stores connect over TCP with passwords, without the Cloud SQL connector or IAM database authentication.

## Decisions

- **Search is left out.** Its startup checks the Gemini key with Gemini and reads the live graph.
- **Download links are served by dfo-apis.** With `DFO_LOCAL_STACK=1` and `STORAGE_EMULATOR_HOST` set, a files route redirects to an unsigned link on the API's origin, which streams the object from the emulator. A client that follows redirects only to the API or `storage.googleapis.com` therefore works unchanged.
