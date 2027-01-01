# Take a wrong figure off the public API

Use this guide when the API, a share, or a chart shows a figure that must not be public. To remove one drawing and leave its data public, use [component withdrawal](withdraw.md).

A takedown closes each stored table that has the wrong row of the source, with everything made from it, and refuses every build that reads the row. **No command puts a table back at once** ([If the takedown was a mistake](#if-the-takedown-was-a-mistake)), and a chart that it withdraws stays withdrawn.

- A **dataset** (`spec_...`) is a question, and a **version** (`cv_...`) one stored answer to it. A version made on `/api`, the address before `/v2`, is written `spec_...@cv_...`. One table can have an id of each kind.
- An **analysis** (`ops_...@ocv_...`) is a table computed from versions.
- A **chart** is `comp_...`, or `cmp_...` when it is old. A **share** is a public page of charts, `/s/...`.
- A **block** stops new builds of a dataset and keeps the wrong rows refused, until an operator lifts it.

## Take the figure down

### 1. Set up the terminal

You need `gcloud` (signed in with `gcloud auth login`), `python3`, `curl`, `git`, a checkout of this repository, and this access. If you lack some of it, find a person who has it now.

| To do this                                                        | You need                                                                                                                |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Run the takedown job                                              | `roles/run.jobsExecutorWithOverrides` on `...-datasets-takedown`                                                        |
| Read the API                                                      | `roles/run.invoker` on `...-apis`                                                                                       |
| Read the job's output                                             | `roles/logging.viewer` on the project                                                                                   |
| Point the job at another image (step 3)                           | `run.jobs.get` and `run.jobs.update` on the job, and `iam.serviceAccounts.actAs` on its account, as a project owner has |
| Afterwards: lift a block, move old charts, list excluded versions | `roles/run.jobsExecutorWithOverrides` on `...-datasets-maintenance`                                                     |
| Afterwards: read a figure from the graph                          | `roles/run.invoker` on the graph's service                                                                              |

The host of the reported link gives the environment. For any other host, ask the person who sent the link.

| Host                                            | `PROJECT_ID`           | `REGION`                  | `NAMESPACE` |
| ----------------------------------------------- | ---------------------- | ------------------------- | ----------- |
| `developmentfinance.org`, `dfo-prod-...run.app` | `prod-fin-observatory` | `europe-west1`            | `dfo-prod`  |
| `dfo-dev-...run.app`                            | `dev-fin-observatory`  | `northamerica-northeast1` | `dfo-dev`   |
| `dfo-v2-...run.app`                             | `v2-fin-observatory`   | `northamerica-northeast1` | `dfo-v2`    |

Open the terminal at the root of the checkout, and set these. The example is for v2:

```sh
export PROJECT_ID=v2-fin-observatory
export REGION=northamerica-northeast1
export NAMESPACE=dfo-v2
export OPERATOR='Ada Example'
export JOB="$NAMESPACE-datasets-takedown"
export API_URL=$(gcloud run services describe "$NAMESPACE-apis" --project="$PROJECT_ID" --region="$REGION" --format='value(status.url)')
export INCIDENT="$HOME/takedown-$(date +%Y%m%d-%H%M)"
mkdir -p "$INCIDENT" && echo "API ${API_URL:?} incident folder $INCIDENT"
```

Then paste these functions. `datasets-maintenance` runs a command in the takedown job, prints its output and exit code, and saves the output in the incident folder. With `JOB=` in front it uses the maintenance job for that run. Commands that a run prints can be pasted as they are.

```sh
api() {
  local address="$API_URL$1"; shift
  curl -sSL -H "X-Serverless-Authorization: Bearer $(gcloud auth print-identity-token)" "$@" "$address"
}

ids() {
  local line pair code
  api "$@" | python3 -I -c '
import json, re, sys
found = set()
def walk(value, key=""):
    if isinstance(value, dict):
        if "spec_id" in value and "content_version" in value:
            found.add("%s@%s" % (value["spec_id"], value["content_version"]))
        for name, each in value.items():
            if not ("spec_id" in value and name == "content_version"):
                walk(each, name)
    elif isinstance(value, list):
        for each in value:
            walk(each, key)
    elif isinstance(value, str) and re.fullmatch("o?cv_[0-9a-f]+", value):
        found.add("%s  (%s)" % (value, key))
body = json.load(sys.stdin)
walk(body)
print("\n".join(sorted(found)) or "no version named: " + json.dumps(body)[:600])' |
  while IFS= read -r line; do
    case "$line" in
      spec_*@cv_*)
        pair=$line
        code=$(api "/v2/datasets/${pair%@*}/versions/${pair#*@}" -o /dev/null -w '%{http_code}' </dev/null)
        case "$code" in
          200 | 410) line="${pair#*@}  (of ${pair%@*})" ;;
          404) ;;
          *) line="$pair  (not checked, HTTP $code: run ids again)" ;;
        esac ;;
    esac
    printf '%s\n' "$line"
  done
}

ask() {
  python3 -I -c 'import json, sys; print(json.dumps({"question": sys.argv[1]}))' "$1" |
    api /v2/search/resolve -H 'Content-Type: application/json' -d @- | python3 -I -c '
import json, sys
body = json.load(sys.stdin)
for part in body.get("parts", []):
    dataset = (part.get("dataset") or {}).get("id")
    print(part["status"], dataset, [each["code"] for each in part.get("warnings", [])], part.get("sentence", ""))
if not body.get("parts"):
    print("no answer: " + json.dumps(body)[:600])'
}

setting() {
  gcloud run services describe "$NAMESPACE-apis" --project="$PROJECT_ID" --region="$REGION" --format=json |
    python3 -I -c '
import json, sys
env = json.load(sys.stdin)["spec"]["template"]["spec"]["containers"][0].get("env", [])
found = [each["value"] for each in env if each["name"] == sys.argv[1] and each.get("value")]
print(found[0]) if found else sys.exit("the API has no setting " + sys.argv[1])' "$1"
}

rows() {
  local address from reply="$INCIDENT/reply.txt"
  case "$1" in
    *@*) address="$API_URL/v2/datasets/${1%@*}/versions/${1#*@}/data" ;;
    *) address="$API_URL/v/$1/data" ;;
  esac
  while [ "${address#"$API_URL"/}" != "$address" ]; do
    from=$address
    address=$(curl -sS -o "$reply" -w '%{redirect_url}' \
      -H "X-Serverless-Authorization: Bearer $(gcloud auth print-identity-token)" "$from") || return 1
  done
  if [ -n "$address" ]; then curl -sS "$address"; else cat "$reply"; fi
}

show() {
  local size=0 before=-1
  while [ "$size" != "$before" ]; do
    before=$size
    sleep 20
    gcloud logging read "labels.\"run.googleapis.com/execution_name\"=\"$1\"" --project="$PROJECT_ID" \
      --freshness=7d --order=asc --format=json > "$INCIDENT/$1.json" || return 1
    size=$(wc -c < "$INCIDENT/$1.json")
  done
  python3 -I -c '
import json, sys
for entry in json.load(open(sys.argv[1])):
    line = entry.get("jsonPayload") or {"message": entry.get("textPayload")}
    if "event" not in line and not line.get("message"):
        continue
    print("\n== " + line.pop("event", "message"))
    for name, value in sorted(line.items()):
        if isinstance(value, list) and value:
            print("  %s:" % name)
            for each in value:
                print("    - %s" % (each if isinstance(each, str) else json.dumps(each)))
        elif isinstance(value, dict) and value:
            print("  %s:" % name)
            for key, each in value.items():
                print("    %s: %s" % (key, each if isinstance(each, str) else json.dumps(each)))
        else:
            print("  %s: %s" % (name, value if isinstance(value, str) else json.dumps(value)))' "$INCIDENT/$1.json"
}

protections() {
  local name
  for name in withdrawn_versions_in_shares withdrawn_versions_in_components withdrawn_components_and_inputs_in_shares withdrawn_inputs_at_computed_addresses dataset_blocks_in_api withdrawn_rows_in_api withdrawn_contents_in_every_unit; do
    git grep -q "^HONOURS = \"$name\"\$" "${1:?}" -- src && echo "ok $name" || echo "MISSING $name"
  done
}

datasets-maintenance() {
  local run code
  run=$(gcloud run jobs execute "${JOB:?}" --project="$PROJECT_ID" --region="$REGION" --async \
    --format='value(metadata.name)' --args="^|^$(IFS='|'; printf '%s' "$*")") && [ -n "$run" ] ||
    { echo "the job did not start" >&2; return 1; }
  echo "running $run"
  until [ -n "$(gcloud run jobs executions describe "$run" --project="$PROJECT_ID" --region="$REGION" \
    --format='value(status.completionTime)')" ]; do sleep 5; done
  show "$run"
  if [ "$(gcloud run jobs executions describe "$run" --project="$PROJECT_ID" --region="$REGION" \
    --format='value(status.succeededCount)')" = 1 ]; then code=0
  else code=$(gcloud run jobs executions tasks list --execution="$run" --project="$PROJECT_ID" \
    --region="$REGION" --format='value(status.lastAttemptResult.exitCode)'); fi
  printf '\n%s exit %s\n' "$run" "${code:-unknown}"
}
```

If a run prints an exit code and no `== ` line, its log is late: read it again with `show` and the name after `running`.

### 2. Find the version that has the figure

| You have | Do this | The version is |
| --- | --- | --- |
| `/v2/datasets/spec_.../versions/cv_...` or `/v/cv_...` | Nothing | The `cv_...` |
| `/api/datasets/spec_.../cv_...` | Nothing | `spec_...@cv_...` |
| `/v2/datasets/spec_...` | `ids /v2/datasets/spec_...` | The `cv_...` printed, the latest. `ids /v2/datasets/spec_.../versions` lists the older ones |
| `/api/datasets/spec_...` | `ids /v2/datasets/spec_.../versions` | The `cv_...` of the period in which the link was public. Versions that only `/api` had are missing: have them read from `datasets.version_record` |
| A share, `/s/SHARE_ID` or `/embed/SHARE_ID` | `ids "/v2/components/SHARE_ID?expand=items"` | The first id on each line. If it prints `not_found`, try it as a page |
| A chart, `comp_...` or `cmp_...` | `ids /v2/components/comp_...` | The `cv_...` marked `(version)` |
| A page, `/s/comp_...`, `/embed/comp_...`, or `/s/CODE` with 8 characters | `ids /v2/components/comp_...`, or the code in place of the id | Run `ids` on each chart listed under `items` |
| An analysis, `ops_...@ocv_...` | The command below, after step 3 | Each name in `computed_from` |

A private chart answers 404 to everyone but its owner, so ask the owner for a link to the data. A share or `cmp_...` chart that stays `not_found` is private or was never moved to `/v2`, though its page can be open. Have its versions read from the `presentation` schema, and write each as `spec_...@cv_...`:

- a chart: the `frame_ref` of `stored_intent` in `component_revision`
- a `live` share: `share_slot_check`, in the row of the slot's current card and revision
- a `snapshot` share, or a slot with no such row: `share_slot`
- what a slot showed earlier: `served_frame`

An analysis closes only with a version it was computed from. This command is refused with `exit 1`, writes nothing, and names those versions:

```sh
datasets-maintenance admin takedown ops_7c1e5a902b3d4f68@ocv_5d2f8b417a6c9e03 --by "$OPERATOR" --reason 'Find what it was computed from' --serving "${SERVING:?}" --dry-run
```

Take down each that has the wrong figure. If none has it, which can happen when `computed_from_in_full` is `false`, and the share or chart shows it, remove the share (step 8) or the [chart](withdraw.md), give the analysis to the people who maintain the API, and keep the incident open.

Read each version, and take them down one at a time, the one from your link first:

```sh
VERSION=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b@cv_9b7e61d2c4f84a30b5d6e7f8091a2b3c
rows "$VERSION" > "$INCIDENT/rows-$VERSION.txt"; head -c 1500 "$INCIDENT/rows-$VERSION.txt"
grep country/KEN "$INCIDENT/rows-$VERSION.txt" | grep ,2021,
```

Write down the variable, place, period, source, and value. Keep the file, since the API does not give these rows after the takedown.

- The figure is right: this is the wrong version. Go through the table again.
- `file_pending`: wait as long as `retry_after` says, and repeat.
- The version expired or was withdrawn: there are no rows to save. Go on with the same id.
- `dataset_unknown` or `version_unknown` for a `spec_...@cv_...`: only `/api` had it. Look at the share or chart that shows it, and go on with the same id.

### 3. Point the job at the image that serves

No deploy moves the takedown job, so its image can be old. This block moves it and reads the commit that serves:

```sh
unset REVISION IMAGE SERVING
REVISION=$(gcloud run services describe "$NAMESPACE-apis" --project="$PROJECT_ID" --region="$REGION" --format=json |
  python3 -I -c 'import json, sys; t = [x["revisionName"] for x in json.load(sys.stdin)["status"]["traffic"] if x.get("percent")]; assert len(t) == 1, t; print(t[0])') &&
IMAGE=$(gcloud run revisions describe "${REVISION:?}" --project="$PROJECT_ID" --region="$REGION" --format='value(status.imageDigest)') &&
SERVING=$(curl -s -D - -o /dev/null -H "X-Serverless-Authorization: Bearer $(gcloud auth print-identity-token)" "$API_URL/v2/openapi.json" |
  tr -d '\r' | awk 'tolower($1) == "x-dfo-commit:" { print $2 }') &&
gcloud run jobs update "$JOB" --project="$PROJECT_ID" --region="$REGION" --image="${IMAGE:?}" &&
echo "serving ${SERVING:?} on $IMAGE"
```

It ends with `serving`, a commit of 40 characters, and an image. Otherwise:

- `AssertionError` with two names: a rollout is in progress. Wait for it to end, and repeat.
- The job does not exist: the infra repository creates it only while `DFO_TAKEDOWN_COMPONENTS` is on. Have that turned on.
- A permission error: ask the person from step 1 to run the block, and set `SERVING` to the commit they get.
- `SERVING` is empty: the API did not answer. [Read the commit from the job](#read-the-commit-when-the-api-does-not-answer).

Then check that this image keeps withdrawn figures hidden, and read the job's settings:

```sh
git fetch --quiet origin; protections "$SERVING"
gcloud run jobs describe "$JOB" --project="$PROJECT_ID" --region="$REGION" --format=json | python3 -I -c '
import json, sys
job = json.load(sys.stdin)["spec"]["template"]["spec"]["template"]["spec"]
for each in job["containers"][0]["env"]:
    if each["name"] in ("DFO_TAKEDOWN_COMPONENTS", "DFO_EDGE_PURGE_DATASET_FILES"):
        print(each["name"], each.get("value"))'
```

Seven `ok` lines and `DFO_TAKEDOWN_COMPONENTS true` are right. `DFO_EDGE_PURGE_DATASET_FILES` is `true` in production, and on v2 once its public address is on. Elsewhere it is `false`.

- A `MISSING` line: go to [The serving image lacks a protection](#the-serving-image-lacks-a-protection).
- Nobody has taken anything down in production yet: check the [way back](#a-way-back-before-the-first-takedown) first.
- `DFO_TAKEDOWN_COMPONENTS` is `false` or absent: go on. The run leaves the charts for [later](#exit-4-something-is-left-for-you).

If a deploy happens before you finish, do this step again, and put the new commit after `--serving` in any command that an earlier run printed.

### 4. Name the wrong rows

Take the names from the saved rows: `stat_var`, the place or the two parties, the period, and the source in `provenance`.

```sh
ROWS='variable=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal;nodes=AfricanDevelopmentBank+country/KEN;periods=2021'
```

- `variable` is required. Each other part left out means every place, period, or source, which closes and refuses sound tables too.
- `nodes` joins names with `+`. A row has to have all of them, in any column, so `country/FRA+country/KEN` covers both directions.
- `periods` is one year, month, or day, or a range such as `2019..2021`. `2019..` has no end.
- `source` is an id as `provenance` shows it. The id of a table put together from others names all of those.

For more rows, add `"--rows=$ROWS2"`. Write each option as one word with `=`, since the job refuses a line in which one word comes twice.

**A wrong row that no stored version has yet**, such as next year's figure, is published by the first question that needs it. Give it beside `--rows`, in the same form, as `"--rows-in-advance=$AHEAD"`, also in a repeat. The run asks for `--accept-unchecked=CODE`, since a mistyped row refuses nothing and only you can check it. It does not go with `--source-corrected`.

The comparison has limits:

- A total that the source publishes for a region or group, and the same figure under another variable, are other rows. Name each that is wrong, in the takedown of a version that has it.
- Values are not compared, so a version built after a correction closes too, until [a lift](#lift-the-block). Nor are the exchange rates and price indices of a conversion.
- A calculation from a version whose rows are not stored is refused while a row of its variable and source is named.
- `admin migrate-pins` and `admin backfill-cited-frames` compare no rows, and can copy an old table with the row to `/v2` unless its dataset has a block. Take down every such table before you run either.

Within 30 seconds, Search leaves out all figures, with the code `observations_withdrawn`, in every answer that serves the variable and can include the places you named. It ignores `periods` and `source`. Without `nodes`, every answer with the variable loses its figures. What Search says about data for which it names no dataset can still count the row.

### 5. Do a dry run

The dry run writes nothing. Readers can see the reason, so leave out names and internal details. Do not use the character `|`.

```sh
REASON='The 2021 figure for Kenya is wrong at the source'
datasets-maintenance admin takedown "$VERSION" "--rows=$ROWS" --by "$OPERATOR" --reason "$REASON" --serving "${SERVING:?}" --dry-run
```

It should print `== datasets_takedown_planned` and end with `exit 0` or `exit 4`. For any other exit, go to [its section](#what-each-exit-status-means). Nothing but your check here stops a takedown of the wrong version or rows:

1. `versions`, or `would_revoke` for an `/api` version: what closes with the version you named. `blocked_datasets` cannot be built again until the lift. If something there must stay public, settle that first.
2. `matches`: the other versions with one of the rows, each on a `datasets_takedown_match` line. `versions_with_matches` adds what is made from them. A long list is normal. If one should stay, narrow the rows and repeat, with `--again` if an earlier run put wider rows in force. `matches_revoked_before` needs nothing from you.
3. `versions_unread`: versions that could not be compared (step 6).
4. `live_slots_lost`: live charts that the takedown withdraws for good. To keep them, a corrected version has to be public first. When the figure must go now, accept the loss. If `live_slots_unread` names an error, correct it and repeat.
5. `live_slots_waiting`: charts that an earlier takedown left waiting for a version that this one withdraws. Lift the block and let the dataset build before you repeat that earlier takedown, or it withdraws them for good.
6. `old_cards`: when above 0, old charts draw on the versions. Move them, then repeat the dry run:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin map-components --drain
   ```

   This moves every old chart and share of the environment to `/v2`, and `--dry-run` shows what it would do. Leave it for later if you may not run the maintenance job, or if the environment has not had its [first move](README.md#map-old-cards-and-shares-to-components): the API refuses an old chart once its version is down.

A line with `left_public` names a version that stays public for `--replaced-by`: [check it](#a-version-stays-public-for-the-replacement).

### 6. Settle the versions that could not be compared

Skip this when `versions_unread` is 0, or when the figure must go now: the rest can close first, and the run then ends with exit 4. On each `datasets_takedown_unread` line, `why` gives the cause:

- Its file is gone, cannot be read, or has more than 32 MiB: read it with `rows` (step 2). The place can have another code there.
- What it was made from is gone: none of its rows is one you named, but it is computed from rows that are not stored. Look at its figures.
- No record of it is stored: look at the shares or charts named (step 8). Closing the id leaves what a share stored.

If `rows` has nothing for a `spec_...@cv_...`, run `api /v2/datasets/spec_...`. In its `definition`, `family` and `shape` say what it measures, `roles` which places, and `window` which years. A missing role covers every place, and `all` or `latest` any year. A `cv_...` alone is then one that you cannot tell.

Add one option to the command of step 7, with the code from `next` on the last line. It applies to the whole list:

- `--unread=leave:CODE` when none has the figure. They stay public.
- `--unread=withdraw:CODE` when all have it, or when you cannot tell and the sound ones can go.

If only some have it, take down each of those by its name, from step 5, then repeat the dry run and leave the rest. A line with `revoked` is an `/api` version that an earlier takedown closed: `withdraw` keeps it closed when that one is lifted.

### 7. Take the version down

Paste the `command` of the last `datasets_takedown_planned` line, with the option of step 6. Its `--matches=CODE` stands for the versions you have read. If the run finds another list, it closes the version you named, leaves the matches public, and names them again.

Most takedowns need neither of these, which cannot be added later:

- `--replaced-by=cv_...` sends readers of a `cv_...` to another version. That one has to be public, with the right figure, of the same dataset, places, and periods. Every repeat has to give the same one.
- `--source-corrected` sets no block, so the rows are not refused after the run, and most of the closed versions can be built again at once. Use it only when the API already serves the graph release with the correction. Search hides the figures until you [build each dataset](#build-the-datasets-again) in `open_datasets` and `stale_datasets`.

`== datasets_version_taken_down` means that the version you named is closed, whatever the exit status. `state` is `purged` when nothing is left, `withdrawing` when a file is left (exit 3), and `unfinished` when something else is. Check the version:

```sh
rows "$VERSION"
```

The reply names `version_withdrawn` or `version_replaced`. For a version that only `/api` had it is `version_unknown`, as before the takedown, so go by `state` and step 8. If figures still show, or the line is missing, go to [exit 1](#exit-1-refused-or-partly-done).

Until the run ends with `exit 0`, do what `next` on the `datasets_takedown_unfinished` line says, and paste its `command`. A repeat is safe and searches again. The rows stay in force without `--rows`, and rows that a repeat gives are added. To replace a wrong row, give all the right ones with `--again`.

### 8. Look at the public pages

The `share_ids` on the `datasets_takedown_shares` lines name the shares to look at:

```sh
SITE_URL=$(setting DFO_PUBLIC_SITE_URL) && echo "$SITE_URL"
SHARE_ID=aB3dE6gH
echo "$SITE_URL/s/$SHARE_ID $SITE_URL/embed/$SHARE_ID"
curl -sL "$SITE_URL/s/$SHARE_ID" | grep -oE 'citeAs[^,]*' | sort -u
```

If `setting` finds nothing, set `SITE_URL` to `https://` and the host of the reported share. The v2 website is private: run `gcloud run services proxy dfo-v2-website --project="$PROJECT_ID" --region="$REGION"` in a second terminal, which needs `roles/run.invoker` on it, and use `SITE_URL=http://localhost:8080`.

1. Open both addresses of each share. A card that says its data is not available is right. If you see the figure, wait as long as [copies last](#how-long-copies-last), and look again.
2. Read the title, the questions a person typed, and their text cards, which a takedown leaves. If one states the figure, remove the share. The command refuses the code of a v2 page and names its `comp_` id: [withdraw that](withdraw.md).

   ```sh
   datasets-maintenance take-down-share "$SHARE_ID"
   ```

3. If the `curl` line printed an address with `/library/`, ask a [Library admin](#library-pages) to correct or delete that page.
4. Open `$SITE_URL/s/comp_...` for each page in `pages_affected`, and read its text. [Withdraw](withdraw.md) one that states the figure.
5. Ask Search the question behind the link:

   ```sh
   ask 'German food aid to Kenya in 2021'
   ```

   `observations_withdrawn` is a good answer, and can take 30 seconds. `no answer:` says nothing of the figure, so ask again later. Without the code, Search shows figures from the dataset it prints: list its versions with `ids "/v2/datasets/spec_.../versions"`, read them with `rows`, and start at step 2 with one that has the figure.

6. Do the search in [What exit 0 does not prove](#what-exit-0-does-not-prove).

### 9. Hand over the source

[Have the source corrected](#have-the-source-corrected), and lift the block when the API serves the correction. Until then the deploy refuses a rollback to an image without `HONOURS = "withdrawn_contents_in_every_unit"`, as `withheld_contents_present`, and no override passes that. Tell the people who deploy the API.

Keep the incident folder, with the versions you took down, those you left and why, and the shares you removed.

**Answer the person who reported it.** Their card stays hidden after the correction too, unless the version itself comes back, and only live charts in `components_moving` move to the corrected version. If the card's words are wrong, remove the share. Once the dataset is built again, put the question to `/data` on the website, check the figure, press Share, and copy the `/s/...` link. For a chart, do it in Studio. Open the link before you send it:

> The figure was wrong and we have removed it. The link you sent will keep saying that the data is not available. The corrected figure is at [new link].

Before the correction is served, say that the source is being corrected. Do not send a `/v/...` or `/api/...` address.

## What each exit status means

When causes combine, 1 comes before 3, and 3 before 4.

| Exit | Meaning |
| --- | --- |
| 0 | Nothing is left that the run knows of. Go to step 8 |
| 1 | Refused, or a part failed |
| 2 | The command has a mistake, and nothing was written |
| 3 | A file was written again after the run overwrote it. The API refuses the version. Repeat the `command` until the status changes |
| 4 | Something is left for you |

### Exit 1: refused or partly done

**With `datasets_version_taken_down`**, the version is closed and a later part failed, which `not_done` names. Correct the cause and repeat the last `command`. Until then:

- `these rows failed`: other versions with the rows can be public.
- `shares_unread`, `old_cards_unread`, or `api_files_left_unread`: nothing in that list was checked. A message about `PRESENTATION_STORE_RUNTIME_DB_USER` means that the job lacks that setting.
- `what shares and charts show could not be read`: an expired version that a share still shows was not compared.
- `failed_component_withdrawals` or `datasets_component_takedown_failed`: some charts are not withdrawn.
- `dataset_file_purge_failed`: the website's cache can still give a file.
- `failed_writes`: a file was not overwritten, and the API refuses it.

**With `datasets_takedown_planned`**, `not_done` says what could not be read.

**With neither**, the version can still be public. Check it with `rows`. For one that answers `version_unknown`, repeat the dry run, which lists it in `would_revoke` while it is public. Then follow `error` on the `datasets_maintenance_failed` line. These need more than it says:

| `error` says | Do this |
| --- | --- |
| `this image is commit ...`, `this image gives its own commit ...`, `--serving takes ...` | Do step 3 again |
| `no version behind /api is recorded as ...` | Give the `cv_...` alone. If that fails too, check the id and the environment |
| `... has no version row and no withdrawal` | Check the id and the environment. For an id from an `/api` link, give `spec_...@cv_...` |
| `the places and periods of ... were not checked` | The version's file is gone, or it lacks a row given in advance. Compare each part with the wrong figure, then paste the `command` of the line, which has `--accept-unchecked=CODE` |
| `... passed its time limit` | Repeat. If the search is cut short again, give `--search-time-limit` more than 2700 seconds. The job ends after an hour, so have its timeout raised first if you need longer |
| `the block of ... was lifted`, `... was taken down before and issued again`, `a lift freed ...` | Read the version. If it is wrong, add `--again` to the dry run, and then to the run. If it is sound, do nothing |
| `the takedown of ... took more than ...`, with `waited_on` | Repeat. If it fails again, add `--time-limit=60`. New versions of every dataset wait meanwhile, and some requests answer 503 |
| `... was withdrawn with replaced_by=...` | Repeat with the `--replaced-by` named, or without the option if it says `None` |
| `the replacement ... with the same value` | If that value is wrong, take the replacement down first, with the same rows, and repeat without it. If it is right, the rows are too wide. If this version was closed before, keep the option as it is |
| `the replacement ... their values were not compared` | If each of these rows is right in the replacement, paste the `command` of the line, which has `--accept-replacement=CODE`. If not, give another, or none |
| `CLOUDFLARE_ZONE_ID ...`, `CLOUDFLARE_PURGE_API_TOKEN ...` | Have the [purge settings](purge.md) corrected in production, and on v2 once its public address is on. Elsewhere `DFO_EDGE_PURGE_DATASET_FILES` has to be `false` |

A `job_failed` line that says `datasets.takedown_search` does not exist means that the image is newer than the database: have the Datasets migrations of the release applied. For any other `job_failed`, repeat once, then give the line to the people who maintain the API.

### Exit 4: something is left for you

The version is closed. Do each step in `next`, then paste the `command`. After a dry run, `not_done` says what the run would leave. Beyond what `next` says:

- **Versions with the rows are public.** To let one stay, do a dry run with narrower `--rows` and `--again`, then the run. It asks for `--accept-unchecked=CODE`, since the version's files are overwritten: check the places and periods first.
- **The block is lifted**, or **`not_closed` names versions.** A repeat closes nothing of these without `--again`. If all of them are sound, the incident is over, though the status stays 4.
- **No source row is named.** An earlier release closed this version, so nothing else was compared and no build is refused. Name the rows (step 4).
- **Shares under `unnamed`** have a card that does not say which version it shows. Open each, and remove it with `take-down-share` if it shows the figure. If the rest can stay, repeat with `--accept-unnamed=N`, the exact `shares_unnamed` of the new run. Read the ids of that run first.
- **Old cards are left.** Run `map-components` as in step 5. It exits 1 when any chart of the environment was not moved, and `legacy_component_stays_on_v1` lines say why. A live share with `version_withdrawn` moves once its dataset is built again and the slot pass has moved the card. A share on a version or calculation of `/api` stays until its owner deletes it. Until then `old_cards` can stay above 0, and the API refuses the figures.
- **Repeat after components are on.** `DFO_TAKEDOWN_COMPONENTS` is off in the job's Terraform configuration, as after a [rollback](README.md#roll-back). No chart was withdrawn, and in production the website's cache can have the figures. Keep the `command`, and repeat it when the setting is `true`.

#### A version stays public for the replacement

A version in `left_public_for_replacement` has the rows, is made from one that has them, or could not be read, and closing it would close the version of `--replaced-by`. Read each with `rows`, and check computed numbers with care, since a total hides the wrong row in it.

- If one is wrong, take it down by its name, from step 5. That closes what is made from it, the replacement included when it is. Then repeat the `command`.
- If none is wrong, add the `--accept-public=CODE` from `next`, to every repeat. Another version made from them changes the code.

## If the takedown was a mistake

You free the id, and a build then has to find the same rows. If the source has changed since, the build publishes another version, and the old id stays closed.

1. List the ids that had right figures: the version you took down, and each in `stays_closed` below that you want back. **Read the saved rows of each first**, since a build publishes them without another check.
2. Do the dry run in [Lift the block](#lift-the-block) with one `--reissue=ID` for each. The `/v2` id and the `/api` id of one table are two ids:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" \
     --reissue=cv_8d0b6f1e2a3c4d5e6f708192a3b4c5d6 --reissue="$DATASET@cv_1f2e3d4c5b6a798897a6b5c4d3e2f101"
   ```

3. `stays_closed` names the ids that stay closed, each with the version that keeps it so. If one you want is closed for a version of another dataset, lift that dataset too, with the same `--reissue`. If `figures_withheld_by` names other ids, repeat step 2 for each, with its version.
4. Check the ids in `freed` and `issued_again`, and the rows in `rows_allowed`. Paste the `command`, and [build the datasets again](#build-the-datasets-again), those the version was made from first.

What is made from the version is freed without being named. If a build still refuses it with a 410, because it cannot tell which table its rows were cut from, name it with `--reissue` too. If the 410 stays, name every id in `stays_closed` with the rows it was cut from, which frees every selection of those rows, now and later. `--reissue` also works after the lift.

Cards in shares show the version again with their old words, so remove a share whose words are wrong. Shares you removed stay removed. Charts stay withdrawn if `DFO_TAKEDOWN_COMPONENTS` was on when the takedown ran: make new ones.

To close a freed version again, add `--again` to its takedown, which also puts its rows back in force. `--rows` in the same command replaces them all. The takedown of another version with one of those rows closes it too.

## Correct the source and lift the block

A takedown blocks the dataset of the version you named, under each id in `blocked_datasets`, and requests there that need a build answer 410. The datasets in `stale_datasets` are refused only while they read a row you named. If the run printed `release_unread`, the block can miss other ids of the dataset: repeat the command when the API answers, and `names_added` names each block it completed.

### Have the source corrected

`provenance` in the saved rows names the source. If [`docs/` of the pipelines repository](https://github.com/DevelopmentFinanceObservatory/pipelines/tree/main/docs) has no page for it, Data Commons loads it: report the figure to the publisher, and keep the block until the graph has the right figure. If the variable is wrong for many places or years, [exclude the series](#exclude-a-series-that-dfo-cannot-correct) as well.

If it has a page, note the release that the API serves, and open an issue there with the variable, place, period, wrong value, and right value:

```sh
api /v2 | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["release"])'
```

1. A pipeline maintainer has the publisher correct the file, or corrects the pipeline and [deploys it](https://github.com/DevelopmentFinanceObservatory/pipelines#deploying).
2. They import it, by materialising the source's `..._dc_ingestion` asset in Dagster. No schedule does this, so ask for it.
3. A job looks for an import every 10 minutes and builds a graph release. If none appears, read its [outcome](graph-release.md#gate-outcomes).
4. The API serves the correction when the command above prints another release and the [graph has the right figure](#print-the-figure-from-the-graph).

### Exclude a series that DFO cannot correct

An exclusion takes away **every place and year of a variable from one source**, the right figures too. Use it only when the variable is wrong as a whole and its provenance starts with `dc/base/`. DFO's data is corrected in its pipeline, and a series under `undata/p/` cannot be excluded: keep to takedowns, and tell the people who maintain the API.

1. In [`registry.toml`](../packages/dfo-data-tools/src/dfo_data_tools/indexes/origin_catalogue/tables/data/registry.toml), under the source's `[[base]]` entry, add the variable to the list for its provenance, or add a list. `cause` is one sentence with a full stop, and is public, so name no person:

   ```toml
   [[base.series_exclusions]]
   provenance = "dc/base/WorldBankDatasets"
   reason = "wrong_at_source"
   cause = "The publisher's file gives thousands of people where the unit says people."
   series = [
     "worldBank/EXAMPLE_SERIES",
   ]
   ```

2. Merge and deploy. Search then does not offer the variable from that source, and a build that finds no other data for it is refused with `excluded_by_registry`.
3. Do step 3 of the takedown again. **Stored versions stay public**, so list them:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin list-excluded-versions
   ```

4. Take down each that must end, by the `version` of its `datasets_excluded_version_found` line, or by `kept_as` where it has one. First read those with `judgement: provenance_unknown`, which can be sound, and those on a `datasets_version_not_judged` line.

To undo it once the graph is right, remove the variable, deploy, and lift the blocks of what you took down. A rollback to an image from before the exclusion serves the wrong figures again.

### Print the figure from the graph

Take the variable and places from the saved rows, without a `dcid:`. Data with a donor has `financingProvider` and `financingRecipient`, as here, and other data has `observationAbout`:

```sh
GRAPH_URL=$(setting DATASETS_GRAPH_BASE_URL) &&
curl -sSG -H "X-Serverless-Authorization: Bearer $(gcloud auth print-identity-token)" \
  "$GRAPH_URL/sdmx/v3/data/dataflow/DC/DF_OBS/1.0.0/*" \
  --data-urlencode 'c[variableMeasured]=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal' \
  --data-urlencode 'c[financingProvider]=AfricanDevelopmentBank' \
  --data-urlencode 'c[financingRecipient]=country/KEN' \
  --data-urlencode 'c[TIME_PERIOD]=2021'
```

If `setting` finds nothing, ask the people who maintain the API for the graph's address. The figure is in `OBS_VALUE`, before any change of currency or price year. A header with no row means that the graph has no figure for these names, so check each. For a total or a value per person, print the figures it is made from.

### Lift the block

Lift it when the API serves the graph release with the correction, or when the takedown was a mistake. After a lift that comes too early, a build can publish the wrong figure, also under another dataset or a new id. **When the figure was wrong, do not use `--reissue`**, which lets the withdrawn rows be public again.

Finish every takedown with `exit 0` first, since a lift ends the search for versions with the rows, and one left open stays public. `search_unfinished` names those that have not finished. Only when every match left is sound is the lift the way to end the search.

Work through the ids in `blocked_datasets` of all your takedowns, one at a time. This is a dry run:

```sh
DATASET=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b
REASON='The source was corrected and the new release is served'
JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON"
```

| Field of `datasets_block_lift_planned` | What it means for you |
| --- | --- |
| `next_build` in `blocks` | `same_withdrawn_version`: the source has not changed, so wait for the correction. `source_changed` or `not_known`: print the figure, and lift if it is right |
| `still_refused_by` | This dataset is made from that one, or reads the same rows. Lift that one first |
| `freed`, with `closed_for` | Versions of any dataset that a build can publish again, and why each was closed. If the source is still wrong, each comes back wrong |
| `issued_again` | `/api` versions of `--reissue` that are public at once |
| `rows_allowed` | Source rows that builds may read again. [Print the figure](#print-the-figure-from-the-graph) for each |
| `rows_still_withheld` | Rows that another block of the same version keeps refused. Lift the datasets in `blocked` too |
| `release_unread` | The graph release could not be read. Repeat when the API answers |

When all the rows are right, paste the `command` with `JOB="$NAMESPACE-datasets-maintenance"` in front. It has `--apply` and, when something is freed, `--frees=CODE` for exactly what you read. If the lift would free something else, it writes nothing and exits 1 with new lists and a new `command`. `datasets_block_lifted` confirms the lift. Then:

1. Cross off every id in `blocks` and `derived_blocks`. Exit 1 with `has no block` or `was lifted at` means that nothing is left to lift there. A block that another takedown set on the same id stands: lift that id by itself, or name its version with `--reissue` if its rows are right.
2. Add every id in `figures_withheld_by`, since Search shows a table only when all its ids are clear. `lift` beside an id means that its block stands, and `build` that it needs a build. Lift one that `figures_of_other_sources` names too only when its source is right. For an id in `figures_not_told`, check Search after the builds.
3. Where `blocked_by` names an id, another takedown's block still refuses it. Wait until that source is right.
4. Go on until no id is left to lift, then build them all.

Every currency, price basis, and choice of party totals counts as the same table, so a sound one stays hidden and refused until the block of the wrong one is lifted. A region and the list of its members count as two: the builds of both are refused, but Search can offer the other without its figures.

`REASON` is now that of the lift, so set it again before another takedown.

### Build the datasets again

Do this for every id on your list and in `figures_withheld_by`, and for those in `stale_datasets` of the takedown:

```sh
api "/v2/datasets/$DATASET/versions" -H 'Content-Type: application/json' -d '{}'
```

It names a `cv_...` in `id` that is not withdrawn. Read it with `rows`, and check the figure. While the build runs, repeat the command. An id from an `/api` link can answer as its `/v2` dataset, and a version computed from others can get a new id.

If it answers `version_withdrawn` after the lift:

1. Wait 15 minutes and repeat, since `/v2` can keep an answer from between two lifts.
2. Repeat the dry run of the lift with `--reissue` for the id you expect. If `blocked_by` names it, wait for the lift of that dataset. If a block stands on another id of the dataset, or the 410 names another version whose rows are withdrawn, lift that.
3. Otherwise the build found the withdrawn rows, so the source is not corrected. Correct it, wait 15 minutes, and repeat.

If the graph has lost the variable or the place, have it loaded again, or leave the dataset.

When every id is built, run the lift once more for one of them. It exits 1, and its line has `figures_withheld_by`. Build each id that it names until it is empty. Search shows the figures within a minute, and you can [answer the person who reported it](#9-hand-over-the-source).

**An `/api` id that stays there** waits for its dataset on `/v2`. Look for the cause in this order:

- The build gave the withdrawn rows a new `/v2` id. Read the new version. If it is wrong, take it down. If it is right, free the `/api` version with `--reissue=spec_...@cv_...`, as `stays_closed` names it.
- The `/v2` version is from before the lift. The next build comes within 7 days, when someone asks for the dataset.
- The id is not in the API's id map. It stays withheld until the people who maintain the API add it with `admin load-id-map` and `/v2` builds it. An id that the import holds back stays withheld for good, unless its rows were right and `--reissue` frees its version.

Do not change the database by hand, since Search hides the figures under every id with the same content. Send readers the address of the `/v2` version. While a dataset is withheld, one of an excluded series too, the limit on rollbacks in step 9 stands.

## What exit 0 does not prove

Exit 0 means that every stored version with a row you named is closed, apart from those you left with `--unread=leave` or `--accept-public`. It cannot find:

- a row mistyped under `--accept-unchecked`, or a wrong figure in a replacement under `--accept-replacement`
- a total that the source publishes for a region or group that includes the place
- the figure under another variable, code for the place, or spelling of the period
- a version whose record leaves out a variable that its rows have
- a page that states the figure in words a person typed

So put to Search, with `ask`, the questions that show the figure: more years, more places, a total, a share of a total, a value per person. List the versions of each dataset it prints with `ids`, read them with `rows`, and take down each that has the figure, from step 4. While the source is wrong, a new question publishes the figure unless you named its row.

## Recover an interrupted run

If you closed the terminal, do steps 1 and 3 again. List the last runs, and print one with `show` and its name:

```sh
gcloud run jobs executions list --job="$JOB" --project="$PROJECT_ID" --region="$REGION" --limit=10
```

If the run has `datasets_version_taken_down`, go on from step 7. If not, check the version with `rows`. If it is public, start at step 4. If it is closed, other versions with the rows can be public: run the command that `recover` names.

`recover` runs every five minutes in the maintenance job where it is scheduled, and reports unfinished takedowns without finishing them. In each `command`, put the commit from step 3 after `--serving`. A repeat needs the same `--replaced-by`, and no `--rows`.

| Line                                    | What to do                                                                                                                                                                                                                         |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `datasets_withdrawals_unpurged`         | The versions are closed, and their files are not overwritten. Repeat the takedown of each in `takedowns`                                                                                                                           |
| `datasets_withdrawn_objects_found`      | A file appeared after the takedown. Repeat the takedown of each in `takedowns`, and find the instance of an older image that wrote it                                                                                              |
| `datasets_takedowns_unfinished`         | Charts are left. Where a live chart waits for a dataset's next version, let that build first, or the run withdraws the chart for good. With `DFO_TAKEDOWN_COMPONENTS` on, run each `command`. It asks for `--accept-unnamed` again |
| `datasets_takedown_searches_unfinished` | Other versions with the rows can be public. Run each `command`, and follow step 7 until `exit 0`                                                                                                                                   |
| `datasets_revoked_pins_unwithdrawn`     | The version is closed on `/api` and open on `/v2`. Take down each `cv_...` named, from step 4, with `--rows`                                                                                                                       |

## Reference

### Read the commit when the API does not answer

Step 3 has set `IMAGE`. Ask for a takedown with a commit of zeros, which the job refuses:

```sh
gcloud run jobs update "$JOB" --project="$PROJECT_ID" --region="$REGION" --image="${IMAGE:?}" &&
datasets-maintenance admin takedown "$VERSION" --reason 'Read the commit' --serving 0000000000000000000000000000000000000000 --dry-run
```

Set `SERVING` to the `image_commit` of its `datasets_maintenance_failed` line, and go on with step 3.

### A way back before the first takedown

The first takedown ends the way back to images without the protections of step 3, for some of them for good. So in production two releases with all seven must have served without fault before it: the one that serves, and an older one. With one, a fault in the API can be mended only by a new commit.

List the deployed commits, the newest first. The first one serves, unless a deploy failed since or the API was rolled back:

```sh
gcloud run revisions list --service="$NAMESPACE-apis" --project="$PROJECT_ID" --region="$REGION" \
  --sort-by='~metadata.creationTimestamp' --format='value(spec.containers[0].image)' | awk '!seen[$0]++'
```

Ask the people who deploy the API which older one served well, and check it with `protections` and its commit. If a line says `MISSING`, have the next release deployed before the takedown. When the figure must go now, take it down all the same, and tell them that they can only roll forward until the next release has served.

### The serving image lacks a protection

Deploy the newest commit of the environment's branch, do step 3 again, and go on when all seven lines say `ok`. A build that the old image started can run for 25 more minutes, so look for new versions of the dataset 30 minutes after the deploy.

If no deploy can run, take the version down all the same:

1. Set `IMAGE` to the newest image of the branch, and run the last two lines of the block in step 3. Leave `SERVING` as it is.
2. Add `--accept-other-image` to the takedown command.
3. Remove each share that the dry run names with `take-down-share`, since the old image still shows their figures.

### Alerts

These errors in the API's log say that it cannot tell which figures are withdrawn. The infra repository has an alert for the first. Set one up for each of the others, on any count above 0 in 5 minutes of `severity=ERROR AND jsonPayload.event="EVENT"` in the logs of the `...-apis` service.

| `EVENT` | What it means |
| --- | --- |
| `withdrawn_datasets_stale` | The list of withdrawn datasets has not been read for 2 minutes, so a new takedown is not applied. When the last list is 10 minutes old, Search shows no figure |
| `withdrawn_datasets_unnamed` | What the datasets hold could not be worked out. Search shows no figure |
| `withdrawn_contents_unknown` | The figures of `datasets` can show under another id. Look at Search, and take down each other dataset that shows them |
| `dataset_definition_unread` | A build of the figures of `dataset` under another id is not refused. If it has a block, look at Search as above. If not, look for its figures among those taken down |

The warning `withdrawn_subjects_unknown` needs no alert: Search hides at least the same figures, and is slower. If Search shows figures more than 30 seconds after a takedown, look for `withdrawn_datasets_read_failed`.

### Library pages

A Library page shows a share under `/library/`. Only an account whose email is in the website's `ADMIN_EMAILS` can change one, with Edit, or Edit and then "Delete from Library". Step 8 finds a page only while the Library is public. If `$SITE_URL/library` answers 404, ask an admin to look for the share's title, or a person who can read the website's database to run this:

```sql
SELECT slug, title FROM library_artifact WHERE share_id = 'aB3dE6gH' AND withdrawn_at IS NULL;
```

### How long copies last

| Copy                                                                       | Lasts                                                                                                    |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| Cards on shares, embeds, and Library pages                                 | Checked on every view. Up to 1 hour while the API does not answer                                        |
| Preview picture of a Library page                                          | 5 minutes in a browser                                                                                   |
| File of a version                                                          | Up to 1 hour in a browser. In production, up to 1 year in the website's cache, which the takedown clears |
| Current data of a dataset, and its options                                 | 1 minute                                                                                                 |
| List of a dataset's versions, and a download link made before the takedown | 5 minutes                                                                                                |

### Files that stay in the buckets

A takedown overwrites the files of `/v2` versions. Soft delete keeps the old bytes for 90 days, for people with access to the bucket. Files of `/api` versions stay, because another version can use the same file, and no address gives them. To remove them, delete only objects from a `datasets_takedown_files_left` line with `linked_elsewhere: false`, which needs `storage.objects.delete`:

```sh
gcloud storage rm "gs://BUCKET/OBJECT"
```

Soft delete keeps these for 90 days too in the pinned bucket. The working bucket has none.

### Erase the words of an old card

The title, sentence, and caveats of an old card (`cmp_...`) stay in the presentation database, where no route gives them out, so that the card can come back. Erase them only when the law or a person's private data requires it. **This cannot be undone**, and covers every revision of the card, those on other versions too.

1. Finish the takedown, with `old_cards` at 0.
2. Remove each share that shows the card with `take-down-share`, which also erases its title and its copy of the card. If an account owns the share, withdraw its `/v2` page too, as in step 4.
3. Have the card's `/v2` id read: `SELECT comp_id FROM presentation.v2_component_map WHERE old_id = 'cmp_...' AND kind = 'component';`.
4. Withdraw it with its text, and check that `datasets_component_withdrawn` has `text_erased` `true`:

   ```sh
   datasets-maintenance admin withdraw "$COMPONENT" --by "$OPERATOR" --reason "$REASON" --erase-text
   ```

5. Delete the files of the `/api` version, as above.

Shares removed before the store had this erasure keep their text: `admin erase-taken-down-shares` counts them, and `--apply` erases it.

Backups and point-in-time logs keep the text until they expire or are deleted, so erase it again after a restore. These commands list them:

```sh
gcloud sql instances describe "$NAMESPACE-platform-postgres" --project="$PROJECT_ID" --format='yaml(settings.backupConfiguration)'
gcloud sql backups list --instance="$NAMESPACE-platform-postgres" --project="$PROJECT_ID"
```

The facts behind the first sentence also stay in `datasets.description_record`. A Studio conversation with the card stays in `ai`'s database, where the website hides the figures of a withdrawn card.

### Import an old table of a blocked dataset

`admin migrate-pins` and `admin backfill-cited-frames` leave out a table whose dataset, or another with the same content, has or had a block, and name it with `dataset_blocked`. A corrected source does not correct an old table. Run the command with `--dry-run`, and compare the table with each version in `blocked_by`. If it has none of the withdrawn figures, repeat with this option, from the `subject_id` and `content_version` of its line. If it has one, leave it out. Compare again after another takedown.

```text
--accept-blocked SUBJECT_ID@CONTENT_VERSION=REASON
```
