# Take a wrong figure off the public API

Use this guide when the API, a share, or a chart shows a figure that must not be public.

A takedown removes a whole stored table, called a version. **No command puts it back at once.** The version can return only when an operator frees it and a build then finds the same rows, as in [If the takedown was a mistake](#if-the-takedown-was-a-mistake). A chart that the takedown withdraws stays withdrawn. To remove one drawing and leave its data public, use [component withdrawal](withdraw.md).

These words appear throughout:

- A **dataset** (`spec_...`) is a question, such as aid to Kenya by year. A **version** (`cv_...`) is one stored answer to it. One dataset can have many versions, and each can hold the wrong figure.
- **`/api`** and **`/v2`** are the older and the newer address of the same API. One table can have an id on each. This guide writes an `/api` version with its dataset, `spec_...@cv_...`, and a `/v2` version as `cv_...` alone.
- An **analysis** (`ops_...`, with versions `ocv_...`) is a table computed from versions.
- A **chart** has the id `comp_...`, or `cmp_...` when it is old. A **share** is a public page of charts, `/s/...`.
- The **graph** is the database that the API reads its figures from. A **graph release** is the state of it that the API serves.
- A **block** stops new builds of a dataset. A takedown sets one, and an operator [lifts it](#correct-the-source-and-lift-the-block) when the source is right.

## From a link to exit 0

### 1. Set up the terminal

You need `gcloud`, signed in with `gcloud auth login`, and `python3`, `curl`, `git`, a checkout of this repository, and this access:

| To do this | You need |
| --- | --- |
| Run the takedown job | `roles/run.jobsExecutorWithOverrides` on `...-datasets-takedown`, which takedown operators have |
| Read the API, which refuses anonymous callers | `roles/run.invoker` on `...-apis` |
| Read the job's output | `roles/logging.viewer` on the project |
| Point the job at another image (step 3) | `run.jobs.get` and `run.jobs.update` on the job, and `iam.serviceAccounts.actAs` on its account. A project owner has these |
| Run the maintenance job: name the wrong rows, lift a block, move old charts, list excluded versions | `roles/run.jobsExecutorWithOverrides` on `...-datasets-maintenance` |
| Read a figure from the graph, before a block is lifted | `roles/run.invoker` on the graph's service |

The first four are for the takedown itself. The maintenance job is for step 6 and the work after the takedown, and the last one for that work alone. If you lack any of these, find a person who has it now. Nothing but your own check in steps 2 and 4 stops a takedown of the wrong version.

Open the terminal at the root of the checkout. Take the values for your environment from this table. The host of the link that was reported tells you which one:

| Host of the link | `PROJECT_ID` | `REGION` | `NAMESPACE` |
| --- | --- | --- | --- |
| `developmentfinance.org` or `dfo-prod-...run.app` (production) | `prod-fin-observatory` | `europe-west1` | `dfo-prod` |
| `dfo-dev-...run.app` (development) | `dev-fin-observatory` | `northamerica-northeast1` | `dfo-dev` |
| `dfo-v2-...run.app` (v2) | `v2-fin-observatory` | `northamerica-northeast1` | `dfo-v2` |

For any other host, such as `localhost`, ask the person who sent the link.

Put them in the first three lines, and your name in `OPERATOR`. This example is for v2:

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

Then paste these functions, which the steps below use. `datasets-maintenance` runs a command in the job, prints its output and exit code, and saves the output in the incident folder. It uses the takedown job. A command in this guide that starts with `JOB=` uses the maintenance job for that one run. `rows` prints the rows of a version, and sends your identity token to the API alone: the storage host that has the file gets the request without it. Commands that a run prints can be pasted as they are.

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

ask-api() {
  python3 -I -c 'import json, sys; print(json.dumps({"input": {"kind": "raw_text", "query": sys.argv[1]}}))' "$1" |
    api /api/search/resolve -H 'Content-Type: application/json' -d @- | python3 -I -c '
import json, sys
body = json.load(sys.stdin)
for part in body.get("parts", []):
    specs = [part["spec"]] if part.get("spec") else (part.get("candidates") or {}).get("specs", [])
    print(part["status"], [each["spec_id"] for each in specs], [each["code"] for each in part.get("warnings", [])], part.get("rendered_sentence") or "")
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
    *@*) address="$API_URL/api/datasets/${1%@*}/${1#*@}/file?format=csv&bundle=false" ;;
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

Each command takes a minute or more, since the log arrives late. If a run prints an exit code and no `== ` line, read it again with `show` and the name after `running`.

`ask` puts a question to Search on `/v2`, and `ask-api` puts it to Search on `/api`. While the setting `DFO_V2_IDENTITY` is off, `/v2` takes no new question and `ask` prints `no answer:` with `New questions are not answered now`. That says nothing of the figure. Use `ask-api` then: both hide a withdrawn figure by the same list.

### 2. Find the version that has the figure

Find your link in this table:

| You have | Do this | The version is |
| --- | --- | --- |
| `/v2/datasets/spec_.../versions/cv_...`, or `/v/cv_...` | Nothing | The `cv_...` |
| `/api/datasets/spec_.../cv_...` | Nothing | `spec_...@cv_...`, both ids joined by `@` |
| `/v2/datasets/spec_...`, with no version | `ids /v2/datasets/spec_...` | The `cv_...` printed. It is the latest. List the older ones with `ids /v2/datasets/spec_.../versions` |
| `/api/datasets/spec_...`, with no version | `ids /api/datasets/spec_.../versions` | `spec_...@cv_...`, with the dataset from your link |
| A share, `/s/SHARE_ID` or `/embed/SHARE_ID` | `ids /api/presentation/shares/SHARE_ID`. If it answers not found, try the 8 characters as a page of charts, below | The first id on each line. `ids` prints a `cv_...` alone for a `/v2` version, and `spec_...@cv_...` for an `/api` one |
| A chart, `comp_...` or `cmp_...` | `ids /v2/components/comp_...` | The `cv_...` marked `(version)` |
| A page of charts, `/s/comp_...` or `/embed/comp_...`, or `/s/CODE` with 8 characters that are no share's id: a card shared from Studio is one | `ids /v2/components/comp_...`, which takes the code in place of the id | None yet. The reply names no version and lists the charts under `items`. Run `ids /v2/components/comp_...` for each of them |
| An analysis, `ops_...@ocv_...`, from any row above | [Ask the job](#ask-the-job-what-an-analysis-was-computed-from), after step 3 | Each name in `computed_from`. An analysis has no takedown of its own. It closes with a version it was computed from |

A private chart answers 404 to everyone but its owner, so ask the owner for a link to the data.

#### Ask the job what an analysis was computed from

Do [step 3](#3-point-the-job-at-the-image-that-serves) first, since the job has to run the image that serves. Then give the analysis as the version, with the two ids of yours in place of the example:

```sh
datasets-maintenance admin takedown ops_7c1e5a902b3d4f68@ocv_5d2f8b417a6c9e03 --by "$OPERATOR" --reason 'Find what it was computed from' --serving "${SERVING:?}" --dry-run
```

A good answer has the line `== datasets_maintenance_failed` with `computed_from`, and ends with `exit 1`. The job refuses an analysis and writes nothing. Do the rest of this step for each version in `computed_from`, and take down each that has the wrong figure. If `computed_from_in_full` is `false`, the list can lack some: [read the analysis itself](#name-is-an-analysis--and-has-no-takedown-of-its-own) too.

#### Read the version

If the table gives several versions, do this step for each. Take down one version at a time, the one from your link first.

Put the version in `VERSION`. This example is from an `/api` link. For a `/v2` link give the `cv_...` alone:

```sh
VERSION=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b@cv_9b7e61d2c4f84a30b5d6e7f8091a2b3c
rows "$VERSION" > "$INCIDENT/rows-$VERSION.txt"; head -c 1500 "$INCIDENT/rows-$VERSION.txt"
```

The command shows the start of the table. The first line names the columns. Find the place and the period in the saved file, with the code of the place as the table has it:

```sh
grep country/KEN "$INCIDENT/rows-$VERSION.txt" | grep ,2021,
```

Write down the variable, place, period, and value, since step 7 looks for them in other versions. Keep the file: after the takedown the API no longer gives these rows.

- If the figure is right in this version, you have the wrong one. Go through the table again.
- If the reply has `file_pending`, wait as long as `retry_after` says and repeat.
- If the reply says that the version expired or was withdrawn, there are no rows to save. Go on with the same id.

### 3. Point the job at the image that serves

No deploy moves the takedown job, so its image can be old. This block moves it to the image that serves traffic and reads that image's commit:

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

A good answer ends with `serving`, a commit of 40 characters, and an image. Otherwise:

- `AssertionError` with two names: a rollout is in progress. Wait for it to end and run the block again.
- `SERVING` is empty or not set: the API did not answer. [Read the commit from the revision](#read-the-commit-when-the-api-does-not-answer).
- A permission error: ask the person from step 1 to run the block, and set `SERVING` to the commit they get.

Then check the image and the job. The first part looks in the commit that serves for each protection that keeps withdrawn figures hidden. The second prints the job's settings:

```sh
git fetch --quiet origin
for name in withdrawn_versions_in_shares withdrawn_versions_in_components withdrawn_components_and_inputs_in_shares withdrawn_inputs_at_computed_addresses dataset_blocks_in_api withdrawn_rows_in_api withdrawn_contents_in_every_unit; do
  git grep -q "^HONOURS = \"$name\"\$" "${SERVING:?}" -- src && echo "ok $name" || echo "MISSING $name"
done
gcloud run jobs describe "$JOB" --project="$PROJECT_ID" --region="$REGION" --format=json | python3 -I -c '
import json, sys
job = json.load(sys.stdin)["spec"]["template"]["spec"]["template"]["spec"]
for each in job["containers"][0]["env"]:
    if each["name"] in ("DFO_TAKEDOWN_COMPONENTS", "DFO_EDGE_PURGE_DATASET_FILES", "DFO_V2_COMPONENT_WRITES"):
        print(each["name"], each.get("value"))'
```

A good answer is seven `ok` lines, `DFO_TAKEDOWN_COMPONENTS true`, and `DFO_EDGE_PURGE_DATASET_FILES` `true` in production, and on v2 once its public address is on. Elsewhere it is `false`.

- A `MISSING` line: go to [The serving image lacks a protection](#the-serving-image-lacks-a-protection).
- Seven `ok` lines, and nobody has taken anything down in production yet: check the [way back](#a-way-back-before-the-first-takedown) before you go on.
- `DFO_TAKEDOWN_COMPONENTS false`, or no such line: go on. The run takes the version down and leaves the charts. [Finish it later](#repeat-this-command-after-components-are-on).

The command refuses to run when its image is not the one that serves. If a deploy happens before you finish, do this step again, and put the new commit after `--serving` in any command that an earlier run printed.

### 4. Do a dry run

The dry run writes nothing. In `REASON`, say why the figure goes. **The reason is public**, since `/api` quotes it to anyone who asks for the version, so leave out names and internal details. Do not use the character `|`.

```sh
REASON='The 2021 figure for Kenya is wrong at the source'
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON" --serving "${SERVING:?}" --dry-run
```

A good answer has the line `== datasets_takedown_planned` and ends with `exit 0` or `exit 4`. Exit 4 is common: the run lists other versions for you to read in step 7, or something in `not_done` will be left after the run. Exit 0 means that the reports found nothing that the run would leave, though a write that fails during the run can still change its exit. Exit 1 with `live charts` in `not_done` means that the run would refuse until you [choose](#live-charts-that-a-takedown-withdraws). For any other exit, go to [its section](#what-each-exit-status-means).

Read these fields of `datasets_takedown_planned`, in this order:

1. What goes. For a `cv_...`, `versions` lists it and each version made from it. For a `spec_...@cv_...`, `would_revoke` lists them, and a sum closes with the version it was made from. `would_block` names the datasets that cannot be rebuilt until you [lift the block](#correct-the-source-and-lift-the-block). If something there must stay public, stop and settle that first.
2. Where the figure came from. If a `datasets_takedown_other_version` line has `why: input`, your version was made from the `other_version` it names. Read that one with `rows`. If the figure is wrong there too, start again at step 2 with it. Your version closes with it.
3. `versions_not_reached`. When it is above 0, the run stopped before it had compared every version. Paste the `command` of the same line, which is the dry run again. Add `--accept-standing=NAME` for each version in `standing_versions` that you have read as step 7 describes and that can stay. Repeat until it is 0, or go on if the figure cannot wait.
4. `live_slots_unscheduled` and `live_slots_lost`, for a `cv_...` only. These count live charts that the takedown withdraws for good. If the first is above 0, the run refuses until you [choose](#live-charts-that-a-takedown-withdraws). To keep those in `live_slots_lost`, a corrected version has to be public first. When the figure must go now, accept the loss and go on.
5. `old_cards`. When it is above 0, old charts (`cmp_...`) draw on the version. Run this now, so that the takedown withdraws them and you need no extra repeat. Then do the dry run again, since its lists can change:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin map-components --drain
   ```

   It moves every old chart and share of the environment to `/v2`, and `--dry-run` shows what it would do. Skip it if you may not run the maintenance job, or if the environment has not had its [first move](README.md#map-old-cards-and-shares-to-components). Ask if you do not know. The figure goes all the same, because the API refuses an old chart once its version is down. [Do the rest later](#run-datasets-maintenance-admin-map-components---drain).

### 5. Take the version down

Paste the `command` of the last `datasets_takedown_planned` line. An `--accept-standing` in it names a version that the run read and found sound, or one made only of versions that it found sound.

Two options cannot be added later. Most takedowns need neither:

- `--replaced-by cv_...` sends readers of a `cv_...` on to another version. Use it when that one is public, `rows` shows the right figure in it, and it is the same dataset for the same places and periods. A repeat has to give the same one.
- `--source-corrected` leaves the datasets open for rebuilding. Use it only when the API already serves the graph release with the correction. **The figures stay hidden in Search until each dataset is built again**, and nothing starts the `/api` builds: `figures_hidden_until_built` on the `datasets_takedown_planned` and `datasets_version_taken_down` lines names them, so [build each one](#build-the-datasets-again) after the run. The next build may also publish again each selection of your version and each version made from it. The run accepts those, lists them in `not_closed_accepted`, and can end with exit 0. Three kinds still need [your decision](#read-each-version-that-is-not-closed): one that is public already, one that holds the same rows as yours, and one that a lift freed. A repeat without the option asks about all of them.

`next` on the dry run's line tells you to settle the other versions first. When the figure must go now, take this one down first all the same.

A good answer has the line `== datasets_version_taken_down` in it. The version you named is closed, whatever the exit status is, and `state` says how far the run came:

| `state` | Meaning |
| --- | --- |
| `purged` for a `cv_...`, `revoked` for a `spec_...@cv_...` | Every version of this takedown is closed, and nothing is left. Only a run that ends with exit 0 says this |
| `accepted` | Exit 0 too, but a version that you accepted, by name or with `--source-corrected`, is public or can come back. `not_closed_accepted` names it and says why |
| `public`, `freed` | A version of this takedown is public again, or the next build can publish it. [Read each one](#read-each-version-that-is-not-closed) |
| `withdrawing` | A file is left. See [Exit 3](#exit-3-a-file-was-written-during-the-run) |
| `unfinished` | Something else is left. Your exit status says [where to look](#what-each-exit-status-means) |

Three fields need nothing from you: `refused_in_v2` (ids of the same rows that `/v2` now refuses), `stale_datasets` (marked to be built again), and `soft_deleted_pinned` (old files, kept for 90 days with no public address). Check the version:

```sh
rows "$VERSION"
```

The reply names `version_withdrawn`, `version_replaced`, or `snapshot_revoked`. If it still shows figures, or the run printed no `datasets_version_taken_down` line, go to [Exit 1](#exit-1-refused-or-partly-done).

Whatever the exit status is, name the wrong rows next. If the version is not closed, do [Exit 1](#exit-1-refused-or-partly-done) first.

### 6. Name the wrong rows

The block covers what the taken down datasets hold. Another question can read the same wrong row for another list of places or other years, and publish it. So name the row now, before you read other versions. From then on every build that reads it is refused, on `/api` and on `/v2`, whatever its dataset, unit, or price basis. The request answers 410. A dataset that is not a calculation gives its stored version instead, where that one can still be served. On `/v2` that is so only where nothing but newer data are due and the stored version does not have the row. A calculation made from a table with that row, or from a dataset whose build is refused, answers 410.

Do this once, for the first version you take down. Do it again for another version only if that one has a wrong row that you have not named. If you may not run the maintenance job, ask a person who can, and go on with step 7.

Take the names from the rows you saved in step 2: `stat_var`, the place or the two parties, the period, and the source in `provenance`. Leave out a `dcid:` in front of a name. The first command changes nothing:

```sh
ROWS='variable=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal;nodes=AfricanDevelopmentBank+country/KEN;periods=2021'
JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin withhold-rows "${VERSION#*@}" "--rows=$ROWS" --by "$OPERATOR"
```

- `variable` is required. Leave out `nodes`, `periods`, or `source` to name every place, every period, or every source of it. Each part left out refuses more builds, the sound ones too.
- `nodes` joins names with `+`, and a row has to have all of them. They match in any column, so `country/FRA+country/KEN` names what France gave Kenya and what Kenya gave France. One name alone matches the place as giver and as receiver.
- `periods` is one year, month, or day, or a range such as `2019..2021`. `2019..` has no end.
- `source` is an id as `provenance` shows it. Some tables are put together from others and show an id of their own. That id names every table they are made from.

To name more rows, such as the same figure for another place, give one `--rows=` for each in the same command:

```sh
ROWS2='variable=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal;nodes=AfricanDevelopmentBank+country/UGA;periods=2021'
JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin withhold-rows "${VERSION#*@}" "--rows=$ROWS" "--rows=$ROWS2" --by "$OPERATOR"
```

Write each as one word, with `=`, since the job refuses a line in which the same word comes twice. Each run replaces the rows named for this version before, so give all of them in one command.

Read `rows` on the `datasets_rows_withhold_planned` line. A name in `variables_not_read` or `sources_not_read` is not in the version you took down, so look for a spelling mistake. If `release_unread` is on the line, the run could not read which tables a source is made of, and can list a right name in `sources_not_read`. Then run the same command with `--apply` at the end. The line `datasets_rows_withheld` confirms it.

The rows count while the version's block stands, and [lifting the block](#lift-the-block) ends them. `--clear` in place of the `--rows=` words removes them. The command exits 1 when no block of the version stands, as after a takedown with `--source-corrected`. Then name no rows, since the source is right. It also exits 1 when it waited 25 seconds for another job: its line has `waited_on`, and nothing was written, so run it again.

A question can have published the row between your takedown and this command. If step 5 ended with `exit 0`, run the takedown command of step 5 once more, so that it looks for such a version. If it ends with `exit 0` again, go to step 9. In every other case go on with step 7: the repeat in step 8 finds it.

The rows are compared as the source publishes them, which has these limits:

- A total that the source publishes for a region or a group is a row of its own, and so is the same figure under another variable. Name each of them that is wrong.
- An exchange rate or a price index that a conversion uses is not compared.
- A calculation from a version whose rows are no longer stored is refused while a row of its variable and source is named, since the rows cannot be compared.
- Versions already stored stay public. Take down each one that has the figure, as in [step 7](#7-read-the-versions-that-the-run-lists).
- `admin migrate-pins` and `admin backfill-cited-frames` compare no rows. They can copy an old `/api` table that has the row to a `/v2` address, unless its dataset has a block. That table was public on `/api` before. Until the block is lifted, take down each table with the row before you run either command.
- Within 30 seconds of the command, Search leaves out the figures of every answer that serves the variable and can include the places you named, with the code `observations_withdrawn`. The same holds for a suggestion, a candidate, and an equivalent reading, which is another dataset for the same measure, given beside an answer. They show no value, and no count or year read from the data. Where Search cannot tell, the figures go too.
- Search does not look at `periods` or `source`. An answer for the same places loses its figures for every year and from every source, the sound ones too. Its builds are still compared with the periods and the source you gave.
- Answers for other places keep their figures. With `nodes=AfricanDevelopmentBank+country/KEN`, the aid of every provider to Kenya loses its figures, and the aid of Germany to Kenya keeps them. If you leave out `nodes`, every answer with the variable loses its figures, so name the places where you can.
- Lists of options, sources, and other measures in Search leave out the rows, series, and years of each entry that can include the row, and keep its name. So do the years that a total shares with the narrower answer it was made from, and the year in which the source's own total for a list of parties starts or ends. Search does not know which variables such an entry has, so an entry for the places you named loses its counts and years when it is of the same kind of measure, such as any amount of aid. Entries for other places keep theirs.
- An answer for other places or another measure keeps its figures. What it says about data for which it names no dataset can still count the row: the number of measures with data, the number of private donors left out, and the last year of a source that the answer did not use. A refusal can still say which years the data covers.

### 7. Read the versions that the run lists

`standing_versions` lists each version that can hold the wrong figure and is still public, with a word that says why. A long list is normal, and corrected versions are in it too.

Take the names in `standing_versions` one by one, the bare `cv_...` ones first, since the takedown of a `cv_...` closes the `/api` version with the same rows. Skip those in `standing_accepted`:

1. If the word is `same_rows`, `cut`, or `uncut_base`, the version has the withdrawn figures. Take it down.
2. Otherwise read it. Set `NAME` to the name as the run prints it, and look for the place and period from step 2. If nothing is printed, open the saved file, since it can have another code for the place:

   ```sh
   NAME=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b@cv_1d2e3f405162738495a6b7c8d9e0f1a2
   rows "$NAME" > "$INCIDENT/rows-$NAME.txt"; grep country/KEN "$INCIDENT/rows-$NAME.txt" | grep ,2021,
   ```

   If the reply is `version_expired`, there are no rows to read. Read what its dataset covers instead. The `dataset` of its `datasets_takedown_overlap` or `datasets_takedown_other_version` line is the id:

   ```sh
   api /v2/datasets/spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b
   ```

   In `definition`, `family` and `shape` say what it measures, `roles` which places, and `window` which years. A role that is missing covers every place, and a `window` of `all` or `latest` can cover any year. If the definition leaves out the wrong figure, accept the version in step 8. If it can include the figure, take the version down, since a rebuild would publish its rows again. If the reply is `service_unavailable`, repeat.
3. If it has the wrong figure, take it down. That includes the figure rounded, in another unit or currency, or inside a total.
4. If it does not, write down its name and your reason, and accept it in step 8.

To take one down, set `VERSION` to its name and do steps 4 and 5 for it. If it is a sum or a total, take down the version it was made from. Where the run could judge a `/v2` one by the versions it was made from, its `datasets_takedown_overlap` or `datasets_takedown_other_version` line names the first that it could not clear, and why, in `input_not_cleared`. If that is empty, `not_compared` on the line says why the run could not judge. Then come back to this list.

Some names cannot be read with `rows`. Their entries in `next` say what to do, and [Exit 4](#exit-4-something-is-left-for-you) explains each. The [list of words](#words-in-standing_versions) says what each one means.

> [!WARNING]
> `--accept-standing` with the id of a dataset (`spec_...` with no `@`) accepts every listed version of it that can be sound, **also those that nobody has looked at**. Read each version first.

### 8. Repeat until exit 0

Go back to the first version. Paste the `command` of its last `datasets_takedown_unfinished` line, and add one `--accept-standing=NAME` for each version that you have read and that can stay. Write it as one word, with `=`, since the job refuses a line in which the same word comes twice. The end of the line then looks like this:

```text
--accept-standing=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b@cv_1d2e3f405162738495a6b7c8d9e0f1a2
```

A repeat is safe: it changes nothing that is already done. It does not close a version that a lift freed or a build published again since. It names each one and ends with [exit 4](#read-each-version-that-is-not-closed).

Three things can look new after a repeat:

- A version that a question published after the first run and before you [named the rows](#6-name-the-wrong-rows). Read it as in step 7.
- A sound `/v2` version, listed for the first time as `not_compared:rows`. The repeat cannot read the withdrawn rows any more, so it cannot tell. To save another repeat, read the versions in `versions_cleared` of your other takedowns now, and accept them here too.
- A version named as `freed`, if a block was lifted before the repeat. It is a sum or a selection that `/api` made after the lift from a version that came back. Nobody had taken it down before, so the repeat closes it, and it answers 410 until the next question for it builds it again.

A version is done when its last run ends with `exit 0`. Check each version you took down. A run that leaves anything undone writes `datasets_takedown_unfinished` as its last line and ends with another status.

Logs can be late, so read the last run once more with `show` and its name. If it is not done, find your exit status and `next` entry [below](#what-each-exit-status-means).

### 9. Look at the public pages

The shares to look at are those on `datasets_takedown_shares` lines, in `share_ids`. Skip those on `..._draws` lines, which show another version. Print the website's address, then set `SHARE_ID` to one share at a time:

```sh
SITE_URL=$(setting DFO_PUBLIC_SITE_URL) && echo "$SITE_URL"
SHARE_ID=aB3dE6gH
echo "$SITE_URL/s/$SHARE_ID $SITE_URL/embed/$SHARE_ID"
curl -sL "$SITE_URL/s/$SHARE_ID" | grep -oE 'citeAs[^,]*' | sort -u
```

If `setting` finds nothing, set `SITE_URL` to the start of the share link that was reported, `https://` and the host. The v2 website is private. For it, run `gcloud run services proxy dfo-v2-website --project="$PROJECT_ID" --region="$REGION"` in a second terminal, which needs `roles/run.invoker` on it, and use `SITE_URL=http://localhost:8080`.

1. Open both addresses. Neither may show the figure. A card that says its data is not available is right, and stays so [while the version is closed](#answer-the-person-who-reported-it). If you see the figure, wait for the [time that copies last](#how-long-copies-last) and look again.
2. Read the title, the questions a person typed, and their own text cards, which a takedown leaves as they are. If one states the figure, remove the share:

   ```sh
   datasets-maintenance take-down-share "$SHARE_ID"
   ```

   The command refuses the code of a v2 page and names the page's `comp_` id. Withdraw that page as [component withdrawal](withdraw.md) describes.

3. If the last command printed an address with `/library/` in it, the share is a [Library page](#library-pages). Ask a Library admin to correct or delete it.

Each `comp_...` in `pages_affected` is a page with a withdrawn chart. Open `$SITE_URL/s/comp_...` for it and read its text in the same way. Remove one that states the figure by [component withdrawal](withdraw.md).

Then ask Search the question behind your link:

```sh
ask 'German food aid to Kenya in 2021'
```

If it prints `New questions are not answered now`, put the same question to `ask-api`. Each line has a status, a dataset, warnings, and a sentence. `observations_withdrawn` is a good answer, and can take 30 seconds to appear. Without it, Search shows figures from that dataset, so list its versions with `ids "/v2/datasets/spec_.../versions"`, or `ids "/api/datasets/spec_.../versions"` after `ask-api`, and read them with `rows`. If one has the figure, start at step 2 with it.

### 10. Hand over the source

The figure is still wrong in the graph, and a question with another period or set of places can publish it again unless you [named the rows](#6-name-the-wrong-rows). [Have the source corrected](#have-the-source-corrected), [look for new versions by hand](#what-exit-0-does-not-prove), and [lift the block](#correct-the-source-and-lift-the-block) when the API serves the correction. If DFO cannot correct the source and the whole series is wrong, [exclude the series](#exclude-a-series-that-dfo-cannot-correct).

Until then an API image from before `HONOURS = "withdrawn_contents_in_every_unit"` is no way back. It can show a withdrawn figure again under another id or in another unit, so the deploy refuses a rollback to one (`withheld_contents_present`), and no override passes that. If the API has a fault meanwhile, roll back to a release that has the protection, or roll forward. Without such a release, the only other way is to correct the source, lift every block, and build the datasets first. The refusal names the datasets and the next step for each.

Keep the incident folder, with the versions you took down, those you accepted and why, and the shares you removed.

### Answer the person who reported it

The card stays hidden while its version is closed, after the correction too, and no command puts the right figure on it. It shows again, with its old title and words, if the version itself [comes back](#if-the-takedown-was-a-mistake). That can also happen without `--reissue` to a card on a sound selection of the withdrawn rows, once a build makes it from the corrected source. If the title or the words are wrong, remove the share for good with `take-down-share`, as in step 9. Only a live chart named in `components_moving` on the `datasets_version_taken_down` line moves to the corrected version by itself.

Once the dataset is built again, make a new link on the website. Anyone can do it: put the question to the search page, `/data`, check the figure, press Share, and copy the link, which has the form `/s/...`. For a chart, make it in Studio and press Share there. Open the link before you send it:

> The figure was wrong and we have removed it. The link you sent will keep saying that the data is not available. The corrected figure is at [new link].

If nobody makes a link, leave out the last sentence and give the right figure in words. Before the correction is served, say that the source is being corrected. Do not send a `/v/...` or `/api/...` address: it gives raw data and no page.

## What each exit status means

When causes combine, 1 comes before 3, and 3 before 4.

### Exit 0: nothing left that the run knows of

[Name the wrong rows](#6-name-the-wrong-rows) if you have not, and go to step 9. Exit 0 has [limits](#what-exit-0-does-not-prove).

### Exit 1: refused or partly done

Look for the line `datasets_version_taken_down`. If it is there, the version is closed and a later part failed. If the line is not there, the version can still be public, so check it with `rows "$VERSION"`.

After a dry run that wrote `datasets_takedown_planned`, read `not_done` on that line instead: it names what could not be read, or the live charts for which the run would refuse.

Without either line, read `error` on the `datasets_maintenance_failed` line:

| `error` says | Do this |
| --- | --- |
| `this image is commit ...`, `this image gives its own commit ...`, or `--serving takes the full 40-character commit` | Do step 3 again |
| `no version behind /api is recorded as ...` | Run it with the `cv_...` alone. If that fails too, check the id and the environment |
| `no analysis is recorded as ...` | Check both ids of the name and the environment |
| `... is an analysis and has no takedown of its own` | Take down the version in `computed_from` that has the wrong figure, as in [step 2](#ask-the-job-what-an-analysis-was-computed-from) |
| `... has no version row and no withdrawal` | No such version is stored. Check the id and the environment. For an id from an `/api` link, give `spec_...@cv_...` |
| `... holds the rows of cv_..., which stands in /v2` | Paste the command in `next`. It is the dry run for the `/v2` version, and that takedown closes yours too |
| `... was taken down before and issued again after a lift`, or `a lift freed ...` | Nothing was written, and the version is public or can be soon. Read it with `rows`. If it has the wrong figure, add `--again` to the dry run, and then to the run. If it is sound, do nothing |
| `these versions of /v2 with the withdrawn rows stand: ...` | Take down each version named, by its `cv_...`, then repeat |
| `the takedown of ... took more than ...`, with `waited_on` | Nothing was written. Repeat. If it fails again, add `--time-limit 60`. While it runs, new versions of every dataset wait, and some requests to `/api` answer 503 until it ends |
| `a takedown would withdraw these live charts for good ...`, or `... could not be counted` | [Choose what happens to live charts](#live-charts-that-a-takedown-withdraws) |
| `... was withdrawn with replaced_by=...` | Repeat with the `--replaced-by` that the message names, or without the option if it says `None` |
| `replacement cv_... has no version row`, `is withdrawn`, or `is derived from` | Give another replacement, or none |
| `--replaced-by names no replacement for a version behind /api` | Leave the option out |
| `CLOUDFLARE_ZONE_ID ...` or `CLOUDFLARE_PURGE_API_TOKEN ...` | The job cannot clear the website's cache. In production, and on v2 once its public address is on, have the [purge settings](purge.md) corrected. Elsewhere `DFO_EDGE_PURGE_DATASET_FILES` has to be `false` |

A `job_failed` line is a fault of the run itself. Repeat the command once, then give the line to the people who maintain the API.

With the line `datasets_version_taken_down`, these fields name what failed. Correct the cause if you can see it, and repeat the `command` of the last line:

| Field or line | What failed |
| --- | --- |
| `failed_writes` | A file of the version could not be overwritten. The API refuses it all the same |
| `shares_unread`, `old_cards_unread`, `other_versions_unread`, `other_version_draws_unread`, `overlaps_unread`, `api_files_left_unread` | A list could not be read, so nothing in it was checked. A message about `PRESENTATION_STORE_RUNTIME_DB_USER` means that the job lacks that setting |
| `failed_component_withdrawals`, or `datasets_component_takedown_failed` | Charts that could not be withdrawn |
| `dataset_file_purge_failed` | The website's cache was not cleared, so it can still give a file |

### Exit 2: the command has a mistake

The output gives the usage and names the option. Nothing was written. Correct the command.

### Exit 3: a file was written during the run

The API refuses the version, but one of its files was written again after the run overwrote it. `withdrawing` names the version. Repeat the `command` until the exit status changes.

### Exit 4: something is left for you

The version is closed. The last line, `datasets_takedown_unfinished`, has `not_done` with what is left, `next` with the steps, and `command` to repeat after them. Find each `next` entry here by its words. After a dry run nothing is closed and there is no such line: `not_done` on the `datasets_takedown_planned` line says what the run would leave.

#### `--accept-standing=DATASET accepts the N versions of it`

The run lists several versions of one dataset. Do step 7 for each.

#### `take down NAME as well`

Do step 7 for that version. The entry offers `accept it with` only when the version can be sound.

#### `read each version that is not closed`

Some versions of this takedown are open. The `datasets_takedown_not_closed` line and `not_closed` name each one, with a word:

- `public`: a build published it again after a lift.
- `freed`: it still answers 410, but the next build that finds its rows publishes it. A lift frees it. `--source-corrected` frees and accepts one made from yours, and a repeat without that option names it here.

The run left them as they are, because it cannot tell a mistake from a version that comes back from a corrected source. Read a `public` one with `rows`, and the saved rows of a `freed` one:

- If one has the wrong figure, paste each entry in `commands` of the `datasets_takedown_not_closed` line. Each is a dry run with `--again`. The run after it closes **every** version of that takedown, the sound ones too, and blocks the datasets again.
- If all are sound, repeat the `command` of the last line with `--accept-standing=NAME` for each. The id of the dataset does not accept them, and the `command` of a line leaves out each one that you have not named. A name that you add settles its entry in `standing_versions` too, also one listed there as `cut`.

#### `NAME is an analysis (...) and has no takedown of its own`

An analysis is a table computed from versions. The entry names them, and so does `computed_from` on the `datasets_takedown_overlap` or `datasets_takedown_other_version` line of the analysis. Read each one as in step 7, and take down any with the wrong figure. The analysis closes with it. If none has the figure, accept the analysis by its name.

If the entry says that they `cannot be named in full`, a version that it does not name can have the figure. Read the analysis itself too, with its two ids in place of the example:

```sh
api "/api/datasets/derived/ops_7c1e5a902b3d4f68/ocv_5d2f8b417a6c9e03/file?format=csv&bundle=false"
```

- If the rows are right, accept the analysis.
- If they have the wrong figure and no version named has it, look at what shows the analysis, as below. Then give its name to the people who maintain the API, and keep the incident open.
- If the reply is `snapshot_not_found`, `artifact_expired`, or `snapshot_revoked`, the API gives no rows of it to read. A share can still show a copy of them, so look at what shows the analysis, as below. Then accept it.
- If the reply is `service_unavailable`, repeat.

These lines name what shows an analysis. Open each page they give:

- `datasets_takedown_other_version_draws` and `datasets_takedown_overlap_draws`, with its `ocv_...` in `other_version`: shares and charts.
- `datasets_takedown_share_still_public`, with its name in `frames`: a share that no takedown can hide.

Remove a share that shows the figure with `take-down-share`, as in step 9, and a chart as [component withdrawal](withdraw.md) describes. If you started from the analysis, there are no such lines: do this for the share or chart that you have.

#### `no digest of the rows of NAME is recorded`

This entry stands for a version that you took down. It is an old record, so the run could not look for other datasets with the same figures. [Look by hand](#look-by-hand), then accept the name in the entry. The id of the dataset does not accept it.

#### `no row names the dataset of NAME`

The run does not know which dataset the version belonged to, so it looked for no `/api` version. If your link or the incident notes name the dataset, list its versions with `ids /api/datasets/spec_.../versions`, and take down each with the figure. Then accept the name.

#### `no record has the rows of NAME`

A share or a chart shows a version that is no longer stored. The `datasets_takedown_other_version_draws` or `datasets_takedown_overlap_draws` line with that name gives the ids that show it. Open each page. Remove a share that shows the figure with `take-down-share`, as in step 9, and a chart as [component withdrawal](withdraw.md) describes. Then accept the name.

#### `no block covers spec_... on /v2`

The same question can be asked on `/v2`, and the run cannot work out its dataset there, so it cannot stop a build:

1. Have the source corrected first if you can. A question that has no version yet publishes one when somebody asks it, with the wrong figure while the source has it.
2. Get the question. For `placement_error`, `api /api/datasets/spec_...` shows the definition. For `no_definition`, take it from the report, or from the page that shows the version.
3. Put it to Search with `ask`, and take the `spec_...` it prints. Only `ask` gives the id on `/v2`. If it prints `New questions are not answered now`, no question can build the dataset on `/v2` either. Leave the entry open, do not accept it, and come back to it when `DFO_V2_IDENTITY` is on.
4. List its versions with `ids /v2/datasets/spec_.../versions`. Read every one, since the latest can be right and an older one wrong. Take down each with the figure.
5. Repeat the `command` with `--accept-uncovered=spec_...`, the id of the entry.

#### `read each share named under unnamed`

These shares have a card that does not say which version it shows, so the API cannot hide it. Their ids are on the `datasets_takedown_shares` line with `shown_in: unnamed`. Open each one. Remove it with `take-down-share` if it shows the figure. If the rest can stay, repeat the `command` with `--accept-unnamed` and their exact number, `shares_unnamed` on the new run. The option takes only a number, so read the ids of that run before you give it.

#### `run datasets-maintenance admin map-components --drain`

Run the command of step 4, point 5, then repeat the `command` of the takedown. `old_cards` is then 0. If it is not, `legacy_component_stays_on_v1` lines say why a chart was not moved. The command exits 1 when any chart of the environment was not moved, which need not be yours. A live share with the code `version_withdrawn` waits, and repeating the command alone does not move it. It moves once its dataset is built again and the share was opened on v1, or once its owner takes the card off. Until then `old_cards` can stay above 0, and the API refuses the withdrawn figures.

#### `repeat this command after components are on`

`DFO_TAKEDOWN_COMPONENTS` is off, so the run withdrew no charts and cleared no cache. The setting is part of the job's Terraform configuration, and a [rollback](README.md#roll-back) can turn it off. Keep the `command`, and repeat it when the setting is `true`. Until then the withdrawn figures can stay in the website's cache in production.

#### `a search for other versions was cut short`

`other_versions_incomplete` names the search and why. For `timed_out`, repeat the `command` with `--search-limit=120`. The limit is 20 seconds when you give none. For `ReleaseNotBound`, the run could not read the graph release: repeat the `command` when the API answers. If the field stays, [look by hand](#look-by-hand) and keep the incident open.

#### `correct the cause and repeat this command`

The run has no better advice. Read `not_done`, and use the second table under [Exit 1](#exit-1-refused-or-partly-done).

### Live charts that a takedown withdraws

A live chart moves to new data by itself, and one that already shows a corrected version stays as it is. Its earlier drawings on the withdrawn version answer 410. A title or text that its author wrote stays too, so read it if it can state the figure. Moving needs `DFO_V2_COMPONENT_WRITES` to be on. While it is off, a takedown withdraws such charts for good, so the run refuses until you choose:

- When the figure must go now, add `--withdraw-live-slots`. The charts in `live_slots_unscheduled` are lost. The `command` on the refusal has the option in it.
- When it can wait, have the setting turned on, do the dry run again, and check that `live_slots_unscheduled` is 0.

`live_slots_waiting` names charts that an earlier takedown left waiting for a version that this one withdraws. [Lift the block](#correct-the-source-and-lift-the-block) and let the dataset build before you repeat that earlier takedown, or it withdraws them for good.

## If the takedown was a mistake

A version comes back under its old id in two steps: you free the id, and then a build finds the same rows in the source. A lift alone brings nothing back, and until the build the address answers 410. If the source has changed since, the build publishes another version, and the old id stays closed.

1. List the ids that held right figures: the version you took down, and each other `cv_...` and `spec_...@cv_...` in `stays_closed` below that you want back. **Read the saved rows of each one first.** A freed id publishes its rows again without another check.
2. Do the dry run in [Lift the block](#lift-the-block) with one `--reissue=ID` for each id, written as one word, with `=`, since the job refuses a line in which the same word comes twice. The `/v2` id and the `/api` id of one table are two ids, so name both when both were public:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" \
     --reissue=cv_8d0b6f1e2a3c4d5e6f708192a3b4c5d6 --reissue="$DATASET@cv_1f2e3d4c5b6a798897a6b5c4d3e2f101"
   ```

3. Read the line. If `figures_withheld_by` names other ids, Search needs those clear too: repeat step 2 for each of them, with its own version. `freed` names the ids that a build can issue again. `stays_closed` names the others, each with the versions that keep it closed, such as `rows: spec_...@cv_...`. Free only what you listed. If an id you want stays closed for a version of another dataset, run the lift on that dataset too, with the same `--reissue`. For a bare `cv_...`, `ids` in step 2 or your notes name its dataset.
4. Run it again with `--apply`, and [build the datasets again](#build-the-datasets-again), those the version was made from first.

A version that was cut or made from the one you took down is in `freed` without being named. A build can still refuse it with a 410 when it cannot tell which table its rows were cut from. Name it with `--reissue` if its rows are right. If the 410 stays, name every id in `stays_closed` with the rows it was cut from too: those rows can be closed under several ids. Naming them says that they are right, so it frees each selection of them as well, now and later. `--reissue` also works after the blocks are lifted.

If a freed version must stay closed, or one that came back must go again, add `--again` to the takedown command. Without it a run that names the version refuses, so that an old command from a log cannot close it by accident. It also puts the [rows you named](#6-name-the-wrong-rows) for that version back in force. `rows_in_force_again` has them, in the dry run too: if they are right in the source now, [clear them](#6-name-the-wrong-rows) after the run. A run that names another version leaves this one as it is, names it in `not_closed`, and ends with [exit 4](#read-each-version-that-is-not-closed).

| | After the lift and the build |
| --- | --- |
| The version, its files, and its links | Public again if you freed its id and the source gives the same rows. Otherwise they stay withdrawn |
| Charts drawn on it, their later revisions too | Stay withdrawn if `DFO_TAKEDOWN_COMPONENTS` was on when the takedown ran. Make a new chart from a public version. With the setting off no chart was withdrawn, so they show again |
| Cards on it in shares | Show again, with their old titles and words. Remove a share whose words are wrong with `take-down-share`, as in step 9 |
| Shares you removed | Stay removed |
| The dataset | Builds again. While the rows are those of a version that is still closed, it answers 410 |
| Search | Shows figures again when a public version is the latest under every id of the dataset. `figures_withheld_by` on the line of the lift [names the ids left](#build-the-datasets-again) |

## Correct the source and lift the block

A takedown blocks the dataset of each version it closes, named in `blocked_datasets` on the `datasets_version_taken_down` line. Requests that need a build answer 410 until you lift the block, and so does a build of the same content from the same source under another id. If `release_unread` is on that line, the run could not read the graph release, so the block does not say what the dataset holds. Run the same command again when the API answers: `names_added` then names each dataset whose block it completed. Until then the block of a dataset that names no source can miss the one that names it. If the takedown was a mistake, go to [the section above](#if-the-takedown-was-a-mistake).

### Have the source corrected

The `provenance` column of the rows you saved names the source. The [pipelines repository](https://github.com/DevelopmentFinanceObservatory/pipelines) has a page for each dataset that DFO loads, in [`docs/`](https://github.com/DevelopmentFinanceObservatory/pipelines/tree/main/docs).

If the source has no page there, Data Commons loads it from the publisher, and DFO cannot correct it. Report the figure to the publisher, keep the block, and lift it when the graph has the right figure. The block covers what the datasets you took down hold. For a question with another place or year, [name the wrong rows](#6-name-the-wrong-rows). If the variable is wrong for many places or years, [exclude the series](#exclude-a-series-that-dfo-cannot-correct) as well.

If it has a page, first note the release that the API serves now:

```sh
api /v2 | python3 -I -c 'import json, sys; print(json.load(sys.stdin)["release"])'
```

Then open an issue in that repository with the variable, place, period, wrong value, and right value. A pipeline maintainer then does the first two steps:

1. Correct the data. If the publisher's file is wrong, the publisher has to correct it, and the pipeline loads the new file by itself. If the pipeline is wrong, its code is corrected and [deployed](https://github.com/DevelopmentFinanceObservatory/pipelines#deploying).
2. Import it into the graph, by materialising the source's `..._dc_ingestion` asset in Dagster. No schedule does this, so ask for it.
3. A job builds a graph release after each import. It looks for one every 2 minutes. If none appears, a person who can read the job's logs looks for its [outcome](graph-release.md#gate-outcomes).
4. The API takes the new release by itself. It serves the correction when the command above prints another release than the one you noted, and the graph has the right figure.

### Exclude a series that DFO cannot correct

A takedown closes stored tables, one at a time, and [naming the rows](#6-name-the-wrong-rows) refuses every build that reads them. An exclusion closes the series itself. Use it when both of these hold:

- Data Commons loads the variable, not DFO: the provenance's id starts with `dc/base/`. Data that DFO loads is corrected in its pipeline. A series of the UN System Data Commons, whose provenance starts with `undata/p/`, cannot go on this list. For one of those, keep to takedowns and tell the people who maintain the API.
- The variable is wrong as a whole. **An exclusion takes away every place and every year of it from that source**, the right figures too. For one wrong figure in a sound series, keep to takedowns.

The list is `series_exclusions` in [`registry.toml`](../packages/dfo-data-tools/src/dfo_data_tools/indexes/origin_catalogue/tables/data/registry.toml), which is part of the API's image. So an exclusion takes a pull request and a deploy:

1. Under the `[[base]]` entry that holds the source, add the variable to the `series` list for its provenance, or add such a list:

   ```toml
   [[base.series_exclusions]]
   provenance = "dc/base/WorldBankDatasets"
   reason = "wrong_at_source"
   cause = "The publisher's file gives thousands of people where the unit says people."
   series = [
     "worldBank/EXAMPLE_SERIES",
   ]
   ```

   Use `wrong_at_source`, and state in `cause` what is wrong, in one sentence that ends with a full stop. The tests refuse an entry without it. No answer shows the sentence, but the repository is public, so name no person in it. The other reason, `archive_copies_summed`, takes no `cause`: it is for a World Bank file that adds up several copies of each figure.

2. Merge and deploy. From then on Search offers the variable from that source nowhere, and a build that finds no other data for it is refused with `excluded_by_registry`. The same variable from another admitted source is still served. A stored version is no longer its dataset's current answer.
3. Do step 3 of this guide again, since another image serves. Then list the stored versions that still have the figures. The command changes nothing:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin list-excluded-versions
   ```

4. **Stored versions stay public at their own addresses**, with their files, charts, and shares. Take down each one that must end, by the `version` of its `datasets_excluded_version_found` line, or by `kept_as` where the line names a `cv_...` there. Read a line with `judgement: provenance_unknown` first, since its figures can be sound. A `datasets_version_not_judged` line names a version that the command could not check, so read that one too.

To undo it, remove the variable from `series` and deploy, once the graph has the right figures. The next question builds the dataset again. Versions that you took down stay closed, and their datasets stay blocked until you [lift the block](#lift-the-block). A rollback to an image from before the exclusion undoes it too, and serves the wrong figures again.

The [origin catalogue guide](origin-catalogue.md) says how the API applies the list.

### Print the figure from the graph

You need `roles/run.invoker` on the graph's Cloud Run service. Take the variable from `stat_var` in the saved rows, and the places from their columns. Leave out a `dcid:` in front of a name. Data with a donor has `financingProvider` and `financingRecipient`, as here. Other data has one place column, `observationAbout`:

```sh
GRAPH_URL=$(setting DATASETS_GRAPH_BASE_URL) &&
curl -sSG -H "X-Serverless-Authorization: Bearer $(gcloud auth print-identity-token)" \
  "$GRAPH_URL/sdmx/v3/data/dataflow/DC/DF_OBS/1.0.0/*" \
  --data-urlencode 'c[variableMeasured]=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal' \
  --data-urlencode 'c[financingProvider]=AfricanDevelopmentBank' \
  --data-urlencode 'c[financingRecipient]=country/KEN' \
  --data-urlencode 'c[TIME_PERIOD]=2021'
```

If `setting` finds nothing, ask the people who maintain the API for the address of its graph, and set `GRAPH_URL` to it.

The figure is in `OBS_VALUE`, before any change of currency or price year. Compare it with the right value from the report. A header with no row under it means that the graph has no figure for these names, so check each one. For a total or a value per person, print the figures it is made from.

### Lift the block

Lift it when the source is correct and the API serves the graph release with the correction, or when the takedown was a mistake. When the figure was wrong, do not use `--reissue`: it lets the withdrawn rows be public again. If a takedown printed `no digest of the rows of NAME is recorded`, only the block keeps the old figure off `/v2`, so be sure of the release first.

Write down the ids in `blocked_datasets` of all your takedowns, and work through them one at a time:

1. Set `DATASET` to the first id left, and do the dry run and the lift below.
2. Cross off every id that the lift names in `blocks` and `derived_blocks`. One lift can end the blocks of several, and a second lift of the same id exits 1. A block that another takedown set on one of those ids stands, so lift that id by itself, or name its version with `--reissue` if its rows are right.
3. Add every id in `figures_withheld_by` that is not on your list. One table can have several ids, on `/api` and on `/v2` and in several units, and Search shows its figures only when all of them are clear. `lift` beside an id means that its block still stands, so lift that one too. `build` means that it only needs a build. First check the ids that `figures_of_other_sources` names too: their block is for another source of the same figure, which can still be wrong. Lift one of those only when its own source is right.
4. Go on until no id is left to lift. Then build them all.

If `figures_not_told` names an id, the run could not work out its other ids. The others may still keep the figures away, so check Search after the builds. `release_unread` on the line means that the run could not read the graph release, and compared the datasets by their ids alone: run it again when the API answers.

Search and the builds of both APIs compare what two datasets say, and this comparison has three limits:

- It does not tell party totals kept from party totals left out, since a wrong total can come from a wrong figure in either. So Search also hides a sound dataset without the totals while the one with a wrong total is taken down, and shows it again with it. A build of the sound one answers 410 until the other's block is lifted.
- It does not tell one unit or price basis from another, since a figure that is wrong in the source is wrong in each. So Search hides the table in every currency and in current and constant prices, and no build makes one of them, until the block is lifted. This holds also when the conversion alone was wrong.
- It sees two definitions that say the same thing in different words as two datasets: a region beside the list of its members. Only the search of the rows in the takedown finds such a dataset, so take down each version that it names.

Lifting the block also ends the refusal of the [rows named for its version](#6-name-the-wrong-rows), unless another block of that version stands. `rows_still_withheld` on the line of the lift then has those rows, and `blocked` in it the datasets to lift too. Rows named for another version still refuse a build, with a 410 that names that version. So does a `/v2` version under a standing block whose rows are the same as those built. A version that only `/api` has is not compared this way.

The reason of a lift is stored and not public. It replaces the public one in `REASON`, so set that again before another takedown. The first command changes nothing:

```sh
DATASET=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b
REASON='The source was corrected and the new release is served'
JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON"
```

You need the right to run the maintenance job. On the `datasets_block_lift_planned` line, `next_build` in `blocks` says what a build does now:

| `next_build` | Do this |
| --- | --- |
| `source_changed` | The source has another revision. [Print the figure from the graph](#print-the-figure-from-the-graph), and lift if it is right |
| `same_withdrawn_version` | The source has not changed. A build makes the withdrawn rows again and is refused, unless `--reissue` names the version. Wait for the correction |
| `not_known` | The run cannot tell. [Print the figure from the graph](#print-the-figure-from-the-graph), and lift if it is right |

If `still_refused_by` names a dataset, yours is made from that one, or reads the same rows. Lift that one first. Exit 1 with `has no block` or `was lifted at` means that there is nothing left to lift. Then apply it:

```sh
JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" --apply
```

The line `datasets_block_lifted` confirms it. If `blocked_by` names an id, no build can publish that id yet: a block on the dataset beside it stands, set by the takedown of another version. Wait until that source is right too, and lift that block then. `freed` on it names versions made from the withdrawn one, such as a selection of its rows. A selection stays closed until a build makes the same rows from a corrected table. A `/v2` version computed from other versions has their ids in its own, so when the correction gives an input a new id, the result gets a new id too, and the old one stays closed. Do not wait for it.

### Build the datasets again

Do this for every id on your list, those from `figures_withheld_by` too. **Always send this `/api` command first**, because the `/v2` one makes a new public dataset out of an `/api` id:

```sh
DATASET=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b
api /api/datasets -H 'Content-Type: application/json' \
  -d "{\"input\": {\"kind\": \"spec_id\", \"spec_id\": \"$DATASET\"}}"
```

Only if the answer is a 409 `spec_not_exportable` with the detail `Version 2 requires the v2 data path`, send this one:

```sh
api "/v2/datasets/$DATASET/versions" -H 'Content-Type: application/json' -d '{}'
```

A good answer names a `cv_...` that is not withdrawn: `content_version` on `/api`, `id` on `/v2`. Read it with `rows` and check the figure. For an `/api` build give `rows` both ids, `"$DATASET@cv_..."`. If the build is still running, send the same command again.

A 410 has two possible causes:

- On `/api`, `snapshot_revoked` can mean that no build has run. `/api` checks the source again only after 15 minutes. Wait that long and send the command again. If the second answer is a 410 too, a build ran and found the withdrawn rows again.
- On `/v2`, the lift makes the next request build. `version_withdrawn` after a lift means that the build found the withdrawn rows again, or that a block on another dataset still refuses them. If you lifted several blocks and someone asked between two lifts, `/v2` can also keep its answer for up to 15 minutes: wait that long and send the command again. If it is still a 410, repeat the dry run of the lift with `--reissue` for the id you expect. If `blocked_by` names that id, its rows can be sound: wait for the lift of the dataset it gives.

When `blocked_by` is empty and a build found the withdrawn rows, the source that the API serves is not corrected. Correct it, wait 15 minutes, and send the command again.

When every id is built, run the lift command once more for one of them. It exits 1, since no block is left, and its line has `figures_withheld_by`. Build each id that it still names, and repeat until it is empty: only then does Search show the figures again, up to a minute later. An id of `/api` that was blocked itself, so that a takedown named it in `blocked_datasets`, stays on that line until `/api` has built it, even when `/v2` has a clean version of the same table. One exception is an `/api` id that the API's id map ties to a `/v2` dataset, when the takedown named the `/v2` version. It has no block of its own, and leaves the line as soon as `/v2` has built the dataset. `/api` can go on answering 410 for it until its own build, so send the `/api` command for it too.

### When `/api` can no longer build a dataset

A build can fail for good, for example when the graph has lost the variable or the place. The answer is then an error other than the 410 and the 409 above, or a 410 each time. No command shows the figures without that build, and a change to the database by hand is no way out. Read `code` and `detail` in the answer, and choose:

- The graph has lost something that it should have: ask a pipeline maintainer to load it again. When the API serves a release that has it, build the dataset.
- It is gone for good: leave the dataset as it is. Search keeps its figures hidden on `/api` and on `/v2`, under every id with the same content. If `/v2` has a clean version, its own address still gives the table, so send readers that link. Another period or set of places is another dataset, and Search shows the figures of that one. Another unit is not.

In the second case, tell the people who deploy the API: the dataset stays in `withheld_contents_present`, so no rollback goes below `HONOURS = "withdrawn_contents_in_every_unit"` again. The same holds for a series that you exclude while a dataset of it is taken down.

When the new version has the right figure, [answer the person who reported it](#answer-the-person-who-reported-it).

## What exit 0 does not prove

Exit 0 means that the run knows of no other version that can hold the figure, apart from those you accepted. It cannot find:

- a version of a dataset with other content, such as more years, more places, or a total, when no share, chart, or page uses the version. The same table in another unit, or under another id, is in the list as `same_content`
- a total that the source itself publishes for a region or group that includes the place
- the figure under another variable, another code for the place, or another spelling of the period. The run can count such a version in `versions_compared_clean`
- a public version whose record names only other variables. `overlaps_other_variables` counts these
- some old records: one stored with no digest of its rows (a fingerprint that lets the run match tables), or in another form

### Look by hand

1. Think of the questions that show the figure: the same variable and place with more years, more places, a total, a share of a total, or a per-person value.
2. Put each to Search with `ask`, or with `ask-api` while `/v2` takes no new question. Take the dataset it prints, and list its versions with `ids`, as in step 2 of the takedown.
3. Read each version with `rows`, and look for the place and period.
4. Take down each version that has the figure, from step 4.

While the source is wrong, a question that nobody has asked before publishes the figure when you ask it, unless you [named its row](#6-name-the-wrong-rows). Then take that version down too, or do this after the correction.

## Recover an interrupted run

Repeating a takedown command is safe. It finishes what is left, but it does not close a version that a lift freed or a build published again. It names each one in `not_closed` and ends with [exit 4](#read-each-version-that-is-not-closed).

If you closed the terminal, do steps 1 and 3 again. List the last runs, and print one with `show` and its name:

```sh
gcloud run jobs executions list --job="$JOB" --project="$PROJECT_ID" --region="$REGION" --limit=10
```

- If the run has a `datasets_version_taken_down` line, go on from step 6 with it.
- If it has none, check the version with `rows`. If the version is still public, start at step 4. If it is closed, the run stopped partway: repeat its command, with the same `--replaced-by` if it had one.

The `recover` task of the maintenance job reports unfinished takedowns. Where it is scheduled it runs every five minutes. It overwrites no file and withdraws no version:

| Line | Meaning |
| --- | --- |
| `datasets_withdrawals_unpurged` | These versions are closed, but their files are not overwritten. Repeat the takedown of each |
| `datasets_takedowns_unfinished` | Charts are left. Run each `command`, with the commit from step 3 in place of the one after `--serving` |
| `datasets_withdrawn_objects_found` | A file appeared after the takedown. Repeat the takedown of each version |
| `datasets_revoked_pins_unwithdrawn` | The version is closed on `/api` and open on `/v2`. Take down each `cv_...` named |

## Reference

### Words in `standing_versions`

| Word | The version |
| --- | --- |
| `same_rows`, `cut`, `uncut_base` | Has the withdrawn rows, a selection of them, or the table they were cut from. It cannot be accepted |
| `some_rows` | Has at least one of the withdrawn rows. That row can be a right one, so look for the wrong figure |
| `not_compared:rows` | Has other values for the same variable, place, and period, has the same variable in a table with other place columns (`different_columns`), has a row that names no variable, or was compared with one (`no_variable`), or could not have its rows compared. `not_compared` on its own line says which. A table whose variables are all others is not listed for its columns |
| `not_compared:sums` | Is made of other versions, or the withdrawn one was. A total can contain the figure without showing it. The run lists a `/v2` one only when it could not clear every version it is made from. `input_not_cleared` names the first of those, when the run could judge by them |
| `equal_digest` | Has the same fingerprint as a withdrawn table, which does not prove the same source |
| `other_party_totals` | Is the same question with or without totals by party |
| `same_content` | Is the same table from the same source under another dataset, such as one in another unit. A figure that is wrong in the source is wrong in it too. If only a conversion was wrong, it can be right. No comparison of rows clears it, so read it, and take it down or accept it |
| `not_compared:digest`, `not_compared:base`, `not_compared:version` | Is of the same dataset, and an old record on one side lacks the fingerprint to compare |
| `not_compared:record`, `not_compared:dataset`, `not_searched:digest` | See [Exit 4](#exit-4-something-is-left-for-you): `no record has the rows`, `no row names the dataset`, and `no digest of the rows` |

### Read the commit when the API does not answer

The block in step 3 has set `IMAGE`. This moves the job to it and asks for a takedown with a commit of zeros. The job refuses it, writes nothing, and prints its own commit:

```sh
gcloud run jobs update "$JOB" --project="$PROJECT_ID" --region="$REGION" --image="${IMAGE:?}" &&
datasets-maintenance admin takedown "$VERSION" --reason 'Read the commit' --serving 0000000000000000000000000000000000000000 --dry-run
```

The run ends with `exit 1`. Put the `image_commit` of its `datasets_maintenance_failed` line in `SERVING`, in place of this example, and go on with step 3:

```sh
SERVING=3f9d2c7a1b5e8046d2c1a9f7e3b4d5c60718293a
```

### A way back before the first takedown

A takedown ends the way back to older images. While a dataset is blocked, or its latest version is withdrawn, the deploy refuses every image whose commit does not state `HONOURS = "withdrawn_contents_in_every_unit"`, and no override passes that. For a source that DFO cannot correct, this can last for good. The first takedown ends the way back to images without the other protections of step 3 for good.

So in production two releases with all seven protections must have served without fault before the first takedown: the one that serves, and an older one to go back to. The first `/v2` release there has to state them, and the release after it completes the pair. With one such release, a fault in the API can be mended only by a new commit.

List the commits that have been deployed, the newest first:

```sh
gcloud run revisions list --service="$NAMESPACE-apis" --project="$PROJECT_ID" --region="$REGION" \
  --sort-by='~metadata.creationTimestamp' --format='value(spec.containers[0].image)' | awk '!seen[$0]++'
```

Each line ends in the commit. The first is the one that serves, unless a deploy failed since or the API was rolled back. Ask the people who deploy the API which older one served well, put its commit in `PREVIOUS`, and check it:

```sh
PREVIOUS=8c1f0a7d2e5b4963a1d8f7c6b5e4d3a29180f7e6
for name in withdrawn_versions_in_shares withdrawn_versions_in_components withdrawn_components_and_inputs_in_shares withdrawn_inputs_at_computed_addresses dataset_blocks_in_api withdrawn_rows_in_api withdrawn_contents_in_every_unit; do
  git grep -q "^HONOURS = \"$name\"\$" "${PREVIOUS:?}" -- src && echo "ok $name" || echo "MISSING $name"
done
```

Seven `ok` lines are a good answer. Otherwise have the next release deployed first, so that the one that serves today becomes the way back. When the figure must go now, take it down all the same, and tell the people who deploy the API that until the next release has served they can only roll forward.

### The serving image lacks a protection

Deploy the newest commit of the environment's branch first, do step 3 again, and go on when all seven lines say `ok`. A build that the old image started can run for 25 more minutes, so look for new versions of the dataset 30 minutes after the deploy.

If no deploy can run, take the version down all the same:

1. Set `IMAGE` to the newest image of the branch and run the last two lines of the block in step 3. Leave `SERVING` as it is.
2. Add `--accept-other-image` to the takedown command. The printed commands then have it too.
3. Remove each share that the dry run names, with `take-down-share`, since the old image still shows their figures.

### Alerts to set up

Four events in the log of the API say that it cannot tell which figures are withdrawn, or which builds hold them. None has an alert until you set one up. Count each with a log-based metric on this filter, and alert on any count above 0 in 5 minutes. Put the event's name in place of `EVENT`, and the API's service, such as `dfo-prod-apis`, in place of `SERVICE_APIS`:

```text
resource.type="cloud_run_revision" AND resource.labels.service_name="SERVICE_APIS" AND severity=ERROR AND jsonPayload.event="EVENT"
```

| `EVENT` | What it says | What a reader sees |
| --- | --- | --- |
| `withdrawn_datasets_stale` | The list of withdrawn datasets has not been read for 2 minutes. `figures_shown` says whether the last list still serves, which it does for 10 minutes | A takedown made since the last read is not applied yet. After the 10 minutes Search shows no figure |
| `withdrawn_datasets_unnamed` | The list was read, and what the datasets hold could not be worked out | Search shows no figure |
| `withdrawn_contents_unknown` | The datasets that `datasets` names have neither a definition that can be read nor names on their block | Their figures can show under another id. Look at Search, and take down each other dataset that shows them |
| `dataset_definition_unread` | The definition of `dataset` cannot be read, for the `reason` given. The line comes once from each process | A build of its figures under another id is not refused. If the dataset has a block, look at Search as above. If it has none, look for its figures among those taken down |

A fifth event, `withdrawn_subjects_unknown`, has severity WARNING and needs no alert. Search then hides at least the same figures, but takes longer over each answer with many options, because it cannot tell from the measure, places and years of the datasets in `datasets` which options they concern. This lasts until Search can tell what they concern, or no longer counts them as withdrawn: the lift of any block and, where a version was taken down, a build that is not withdrawn. The log has the line only when the list of withdrawn datasets or the graph release changes, or a process starts, so its absence does not say that the state is over.

### Library pages

A Library page shows a share under the website's `/library/`. Only a Library admin can change one, an account whose email is in the website's `ADMIN_EMAILS` setting. On the page, the admin uses Edit to correct its text, or Edit and then "Delete from Library" when its data is gone.

The command in step 9 finds a page only while the Library is public. If `$SITE_URL/library` answers 404, ask an admin, who sees it all the same, to look there for the share's title. A person who can read the website's database can also run this:

```sql
SELECT slug, title FROM library_artifact WHERE share_id = 'aB3dE6gH' AND withdrawn_at IS NULL;
```

### How long copies last

| Copy | Lasts |
| --- | --- |
| Cards on share pages, embeds, and Library pages | Checked on every view. Up to 1 hour while the API does not answer |
| Preview picture of a Library page | 5 minutes in a browser |
| File of a version | Up to 1 hour in a browser. In production, up to 1 year in the website's cache, which the takedown clears |
| Current data of a dataset, and its options | 1 minute |
| List of a dataset's versions | 5 minutes |
| A download link made before the takedown | 5 minutes |

If Search still shows figures after 30 seconds, look for `withdrawn_datasets_read_failed` in the logs of the API service. Search could not read the list of withdrawn datasets, and it hides the figures after 10 minutes at the latest.

### Files that stay in the buckets

A takedown overwrites the files of `/v2` versions. Soft delete keeps the old bytes for 90 days, where only people with access to the bucket can reach them. Files of `/api` versions stay, because another version can use the same file. No address of the API gives them. To remove them, find the `datasets_takedown_files_left` lines and delete only objects from a line with `linked_elsewhere: false`. Put the names in place of `BUCKET/OBJECT`:

```sh
gcloud storage rm "gs://BUCKET/OBJECT"
```

This needs `storage.objects.delete` on the bucket, which a project owner can grant. In the pinned bucket soft delete still keeps the bytes for 90 days. The working bucket has no soft delete.

### Text that stays in the database

A takedown leaves the words of an `/api` card (`cmp_...`) in the presentation database: its title, its first sentence with the figures, and its caveats. They are in `resolved_payload` and `stored_intent` of `presentation.component_revision`, and a copy is in `legacy_payload` of the chart's `/v2` revisions. No route gives them out while the version is closed. They stay so that the cards in shares can come back [if the takedown was a mistake](#if-the-takedown-was-a-mistake).

Erase them only when the law or a person's private data requires it. **This ends the way back for the card**, and for each removed share that showed it. Do not free the version with `--reissue` afterwards, because the card would then open empty.

1. Finish the takedown first, with `old_cards` at 0. Then remove each share in `share_ids` that shows the card, with `take-down-share` as in step 9. The API hides a share's copy of a card's title by comparing the two, so a share that stays would show the title again. The statements skip what a public share still shows.
2. Ask a project owner to run the statements. They need the owner of the tables, the database user `$NAMESPACE-presentation-migrator`. Its password is the secret `$NAMESPACE-presentation-migrator-password`, and the instance has no public address, so the session must come from inside the project's network. The takedown job's own user is refused.
3. In the `presentation` database, list the cards that drew the version, and how many of their revisions did:

   ```sql
   SELECT component_id, count(*) FROM presentation.component_revision
   WHERE stored_intent -> 'frame_ref' ->> 'content_version' = 'cv_VERSION' GROUP BY component_id;
   ```

4. Run this for each card, with its id in place of `cmp_CARD` and the closed version in place of `cv_VERSION`. A card that is still open is left as it is. It clears:
   - the card's revisions on that version. Its revisions on other versions stay, with their titles, because shares can still show them
   - the chart's copy on `/v2`, with all its revisions, because the takedown closed that copy as a whole
   - the title and content of each removed share that showed one of the cleared revisions

   ```sql
   BEGIN;
   CREATE TEMP TABLE erased ON COMMIT DROP AS
   SELECT r.component_id, r.revision FROM presentation.component_revision r
   WHERE r.component_id = 'cmp_CARD'
     AND r.stored_intent -> 'frame_ref' ->> 'content_version' = 'cv_VERSION'
     AND EXISTS (
         SELECT 1 FROM presentation.v2_component_map m
         JOIN presentation.v2_component c ON c.id = m.comp_id
         WHERE m.old_id = r.component_id AND c.withdrawn_at IS NOT NULL)
     AND NOT EXISTS (
         SELECT 1 FROM presentation.share_slot s
         JOIN presentation.share h ON h.id = s.share_id AND h.deleted_at IS NULL
         WHERE s.component_id = r.component_id AND s.component_revision = r.revision
           AND s.revision = (SELECT max(revision) FROM presentation.share_revision WHERE share_id = h.id));
   CREATE TEMP TABLE erased_share ON COMMIT DROP AS
   SELECT DISTINCT h.id FROM presentation.share h
   JOIN presentation.share_slot s ON s.share_id = h.id
   JOIN erased e ON e.component_id = s.component_id AND e.revision = s.component_revision
   WHERE h.deleted_at IS NOT NULL;
   CREATE TEMP TABLE erased_copy ON COMMIT DROP AS
   SELECT c.id FROM presentation.v2_component c
   WHERE c.withdrawn_at IS NOT NULL AND (
       c.id IN (SELECT comp_id FROM presentation.v2_component_map
                WHERE old_id IN (SELECT component_id FROM erased UNION SELECT id FROM erased_share))
       OR c.id IN (SELECT r.component_id FROM presentation.v2_component_revision r JOIN erased e
                   ON r.editing_state ->> 'legacy_component_id' = e.component_id
                   AND r.editing_state ->> 'legacy_revision' = e.revision::text));
   UPDATE presentation.component_revision r
   SET stored_intent = jsonb_strip_nulls(jsonb_build_object(
           'type', stored_intent -> 'type', 'frame_ref', stored_intent -> 'frame_ref')),
       resolved_payload = '{}', series_coordinates = NULL
   FROM erased e WHERE r.component_id = e.component_id AND r.revision = e.revision;
   UPDATE presentation.v2_component_revision
   SET editing_state = jsonb_strip_nulls(jsonb_build_object(
           'kind', editing_state -> 'kind', 'legacy_component_id', editing_state -> 'legacy_component_id',
           'legacy_revision', editing_state -> 'legacy_revision'))
   WHERE component_id IN (SELECT id FROM erased_copy);
   UPDATE presentation.share SET title = NULL, payload = NULL
   WHERE id IN (SELECT id FROM erased_share);
   DELETE FROM presentation.component_write
   WHERE component_id IN (SELECT id FROM erased_copy)
     AND state IN ('settled', 'refunded', 'withdrawn');
   ```

   Nothing is final yet. Compare the four counts, in this order:
   - the first `UPDATE`: the card's count from point 3. If it is lower, an id is wrong, the card is still open, or a public share still shows a revision
   - the second `UPDATE`: at least 1
   - the third `UPDATE`: the number of removed shares that showed the card on that version, which can be 0
   - the `DELETE`: any number, because these records expire after 35 days

   If they are right, make it final. This cannot be undone:

   ```sql
   COMMIT;
   ```

   If one is wrong, or a statement failed, leave everything as it was:

   ```sql
   ROLLBACK;
   ```

5. Delete the files of the `/api` version, [as above](#files-that-stay-in-the-buckets).

Copies remain in three places. Automated backups, and the logs that restore the database to a point in time, keep the text until they expire, and a backup made by hand keeps it until somebody deletes it. These commands show how long, and which backups exist:

```sh
gcloud sql instances describe "$NAMESPACE-platform-postgres" --project="$PROJECT_ID" --format='yaml(settings.backupConfiguration)'
gcloud sql backups list --instance="$NAMESPACE-platform-postgres" --project="$PROJECT_ID"
```

After a restore from such a backup, erase the text again. The facts behind the first sentence stay in `datasets.description_record`, in the datasets database. A Studio conversation that made or showed the card keeps its own record in `ai`'s database. The statements above reach neither. When the conversation is opened again, the website checks each card and hides the figures of a withdrawn one, with the answers written from it.

### Import an old table of a blocked dataset

`admin migrate-pins` and `admin backfill-cited-frames` refuse to import a table of a dataset that has a block, or of another dataset with the same content as one that has, a lifted block too, because a corrected source does not correct an old table. They name it with `dataset_blocked`. Run the command with `--dry-run`, and compare the table with each version in `blocked_by`. If it has none of the withdrawn figures, repeat the command with this option, and give the `subject_id` and `content_version` of its line:

```text
--accept-blocked SUBJECT_ID@CONTENT_VERSION=REASON
```

After another takedown, compare again. If the table has a withdrawn figure, leave it out.
