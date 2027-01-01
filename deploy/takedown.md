# Take a wrong figure off the public API

Use this guide when the API, a share, or a chart shows a figure that must not be public.

A takedown removes each stored table, called a version, that has the wrong row of the source. **No command puts it back at once.** A version can return only when an operator frees it and a build then finds the same rows, as in [If the takedown was a mistake](#if-the-takedown-was-a-mistake). A chart that the takedown withdraws stays withdrawn. To remove one drawing and leave its data public, use [component withdrawal](withdraw.md).

These words appear throughout:

- A **dataset** (`spec_...`) is a question, such as aid to Kenya by year. A **version** (`cv_...`) is one stored answer to it. One dataset can have many versions, and each can hold the wrong figure.
- **`/v2`** is the address of the API. **`/api`** is its older address, which answers nothing. Versions made on `/api` are still stored, and shares and charts show them. One table can have an id from each. This guide writes an `/api` version with its dataset, `spec_...@cv_...`, and a `/v2` version as `cv_...` alone.
- An **analysis** (`ops_...`, with versions `ocv_...`) is a table computed from versions.
- A **chart** has the id `comp_...`, or `cmp_...` when it is old. A **share** is a public page of charts, `/s/...`.
- The **graph** is the database that the API reads its figures from. A **graph release** is the state of it that the API serves.
- A **source row** is one figure as the source publishes it: a variable, places, a period, and a source.
- A **block** stops new builds of a dataset and keeps the wrong rows refused. A takedown sets one, and an operator [lifts it](#correct-the-source-and-lift-the-block) when the source is right.

## From a link to exit 0

### 1. Set up the terminal

You need `gcloud`, signed in with `gcloud auth login`, and `python3`, `curl`, `git`, a checkout of this repository, and this access:

| To do this | You need |
| --- | --- |
| Run the takedown job | `roles/run.jobsExecutorWithOverrides` on `...-datasets-takedown`, which takedown operators have |
| Read the API, which refuses anonymous callers | `roles/run.invoker` on `...-apis` |
| Read the job's output | `roles/logging.viewer` on the project |
| Point the job at another image (step 3) | `run.jobs.get` and `run.jobs.update` on the job, and `iam.serviceAccounts.actAs` on its account. A project owner has these |
| Run the maintenance job: lift a block, move old charts, list excluded versions | `roles/run.jobsExecutorWithOverrides` on `...-datasets-maintenance` |
| Read a figure from the graph, before a block is lifted | `roles/run.invoker` on the graph's service |

The first four are for the takedown itself, and the last two for the work after it. If you lack any of these, find a person who has it now. Nothing but your own check in steps 2 and 5 stops a takedown of the wrong version or the wrong rows.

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

`ask` puts a question to Search. When Search cannot answer it, `ask` prints `no answer:` with the reason. That says nothing of the figure.

### 2. Find the version that has the figure

Find your link in this table:

| You have | Do this | The version is |
| --- | --- | --- |
| `/v2/datasets/spec_.../versions/cv_...`, or `/v/cv_...` | Nothing | The `cv_...` |
| `/api/datasets/spec_.../cv_...` | Nothing | `spec_...@cv_...`, both ids joined by `@` |
| `/v2/datasets/spec_...`, with no version | `ids /v2/datasets/spec_...` | The `cv_...` printed. It is the latest. List the older ones with `ids /v2/datasets/spec_.../versions` |
| `/api/datasets/spec_...`, with no version | `ids /v2/datasets/spec_.../versions` | The `cv_...` of the period your link was public. The list leaves out each version that only `/api` had, so it can be empty or lack yours. Ask the people who maintain the API to read those from `datasets.version_record`, and write each as `spec_...@cv_...` |
| A share, `/s/SHARE_ID` or `/embed/SHARE_ID` | `ids "/v2/components/SHARE_ID?expand=items"`. If it answers not found, try the 8 characters as a page of charts, below | The first id on each line. `ids` prints a `cv_...` alone for a `/v2` version, and `spec_...@cv_...` for an `/api` one. If it prints `not_found`, the share was never moved to `/v2`, or is private, though its page can be open. Ask the people who maintain the API to read the versions its cards show, and write each as `spec_...@cv_...`. For a `live` share they are in `presentation.share_slot_check`, in the row of the slot's current card and revision. For a `snapshot`, or a slot with no such row, they are in `presentation.share_slot`. What a slot showed on an earlier date is in `presentation.served_frame` |
| A chart, `comp_...` or `cmp_...` | `ids /v2/components/comp_...` | The `cv_...` marked `(version)`. If it prints `not_found` for a `cmp_...`, the chart was never moved to `/v2`, or is private: ask for the `frame_ref` in its `stored_intent`, in `presentation.component_revision` |
| A page of charts, `/s/comp_...` or `/embed/comp_...`, or `/s/CODE` with 8 characters that are no share's id: a card shared from Studio is one | `ids /v2/components/comp_...`, which takes the code in place of the id | None yet. The reply names no version and lists the charts under `items`. Run `ids /v2/components/comp_...` for each of them |
| An analysis, `ops_...@ocv_...`, from any row above | [Ask the job](#ask-the-job-what-an-analysis-was-computed-from), after step 3 | Each name in `computed_from`. An analysis has no takedown of its own. It closes with a version it was computed from |

A private chart answers 404 to everyone but its owner, so ask the owner for a link to the data.

#### Ask the job what an analysis was computed from

Do [step 3](#3-point-the-job-at-the-image-that-serves) first, since the job has to run the image that serves. Then give the analysis as the version, with the two ids of yours in place of the example:

```sh
datasets-maintenance admin takedown ops_7c1e5a902b3d4f68@ocv_5d2f8b417a6c9e03 --by "$OPERATOR" --reason 'Find what it was computed from' --serving "${SERVING:?}" --dry-run
```

A good answer has the line `== datasets_maintenance_failed` with `computed_from`, and ends with `exit 1`. The job refuses an analysis and writes nothing. Do the rest of this step for each version in `computed_from`, and take down each that has the wrong figure. If `computed_from_in_full` is `false`, the list can lack some, and a version that it does not name can have the figure. No address gives the rows of an analysis, so go by the share or chart that shows it. If that shows the wrong figure and no version named has it, remove a share with `take-down-share`, as in step 8, or a chart as [component withdrawal](withdraw.md) describes. Then give the name of the analysis to the people who maintain the API, and keep the incident open.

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

Write down the variable, place, period, source, and value, since step 4 names the row by them. Keep the file: after the takedown the API no longer gives these rows.

- If the figure is right in this version, you have the wrong one. Go through the table again.
- If the reply has `file_pending`, wait as long as `retry_after` says and repeat.
- If the reply says that the version expired or was withdrawn, there are no rows to save. Go on with the same id.
- If the reply for a `spec_...@cv_...` is `dataset_unknown` or `version_unknown`, the version was made on `/api` and has no address. Look at the share or chart that shows it in place of its rows, and go on with the same id.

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
    if each["name"] in ("DFO_TAKEDOWN_COMPONENTS", "DFO_EDGE_PURGE_DATASET_FILES"):
        print(each["name"], each.get("value"))'
```

A good answer is seven `ok` lines, `DFO_TAKEDOWN_COMPONENTS true`, and `DFO_EDGE_PURGE_DATASET_FILES` `true` in production, and on v2 once its public address is on. Elsewhere it is `false`.

- A `MISSING` line: go to [The serving image lacks a protection](#the-serving-image-lacks-a-protection).
- Seven `ok` lines, and nobody has taken anything down in production yet: check the [way back](#a-way-back-before-the-first-takedown) before you go on.
- `DFO_TAKEDOWN_COMPONENTS false`, or no such line: go on. The run takes the version down and leaves the charts. [Finish it later](#repeat-this-command-after-components-are-on).

The command refuses to run when its image is not the one that serves. If a deploy happens before you finish, do this step again, and put the new commit after `--serving` in any command that an earlier run printed.

### 4. Name the wrong rows

A takedown works on source rows. You name the wrong ones, and the run closes each stored version that has one of them, with everything made from it. From then on every build that reads such a row is refused, whatever its dataset, unit, or price basis. The request answers 410. A dataset that is not a calculation gives its stored version instead, where nothing but newer data are due and that version does not have the row.

Take the names from the rows you saved in step 2: `stat_var`, the place or the two parties, the period, and the source in `provenance`. Leave out a `dcid:` in front of a name:

```sh
ROWS='variable=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal;nodes=AfricanDevelopmentBank+country/KEN;periods=2021'
```

- `variable` is required. Leave out `nodes`, `periods`, or `source` to name every place, every period, or every source of it. Each part left out closes more versions and refuses more builds, the sound ones too.
- `nodes` joins names with `+`, and a row has to have all of them. They match in any column, so `country/FRA+country/KEN` names what France gave Kenya and what Kenya gave France. One name alone matches the place as giver and as receiver.
- `periods` is one year, month, or day, or a range such as `2019..2021`. `2019..` has no end.
- `source` is an id as `provenance` shows it. Some tables are put together from others and show an id of their own. That id names every table they are made from.

To name more rows, such as the same figure for another place, set `ROWS2` in the same way and add `"--rows=$ROWS2"` to the commands below. Write each as one word, with `=`, since the job refuses a line in which the same word comes twice.

#### Refuse a wrong row that no version has yet

A row that the source has wrong and that no stored version shows, such as next year's figure of the same series, is published by the first question that needs it. Give it in the takedown of a version that shows the other wrong rows, with `--rows-in-advance` in place of `--rows`, in the same form:

```sh
AHEAD='variable=Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal;nodes=AfricanDevelopmentBank+country/KEN;periods=2022'
```

Add `"--rows-in-advance=$AHEAD"` to the commands below, beside `"--rows=$ROWS"`. Every build that reads the row is refused until the block is lifted. The version cannot show whether you mistyped it, and a mistyped one refuses nothing, so the dry run ends with exit 1 and [asks for an approval](#exit-1-refused-or-partly-done), `--accept-unchecked=CODE`. If a stored version has the row after all, the run finds it as it does the others. A version that is already down takes such rows too, in a repeat of its command. With `--source-corrected` nothing is refused after the run, so the two do not go together.

#### What the comparison does not see

The rows are compared as the source publishes them, which has these limits:

- A total that the source publishes for a region or a group is a row of its own, and so is the same figure under another variable. Name each of them that is wrong, in the takedown of a version that has it.
- The value is not compared. A version that was built after the source was corrected has the same variable, places, and period, so the run finds it too. It is closed with the others, and [a lift](#lift-the-block) lets it be built again.
- An exchange rate or a price index that a conversion uses is not compared.
- A calculation from a version whose rows are no longer stored is refused while a row of its variable and source is named, since the rows cannot be compared.
- `admin migrate-pins` and `admin backfill-cited-frames` compare no rows. They can copy an old `/api` table that has the row to a `/v2` address, unless its dataset has a block. Take down each table with the row before you run either command.
- Within 30 seconds, Search leaves out the figures of every answer that serves the variable and can include the places you named, with the code `observations_withdrawn`. The same holds for a suggestion, a candidate, and an equivalent reading, which is another dataset for the same measure, given beside an answer. They show no value, and no count or year read from the data. Where Search cannot tell, the figures go too.
- Search does not look at `periods` or `source`. An answer for the same places loses its figures for every year and from every source, the sound ones too. Its builds are still compared with the periods and the source you gave.
- Answers for other places keep their figures. With `nodes=AfricanDevelopmentBank+country/KEN`, the aid of every provider to Kenya loses its figures, and the aid of Germany to Kenya keeps them. If you leave out `nodes`, every answer with the variable loses its figures, so name the places where you can.
- Lists of options, sources, and other measures in Search leave out the rows, series, and years of each entry that can include the row, and keep its name. So do the years that a total shares with the narrower answer it was made from, and the year in which the source's own total for a list of parties starts or ends. Search does not know which variables such an entry has, so an entry for the places you named loses its counts and years when it is of the same kind of measure, such as any amount of aid. Entries for other places keep theirs.
- An answer for other places or another measure keeps its figures. What it says about data for which it names no dataset can still count the row: the number of measures with data, the number of private donors left out, and the last year of a source that the answer did not use. A refusal can still say which years the data covers.

### 5. Do a dry run

The dry run writes nothing. In `REASON`, say why the figure goes. The reason stays on record with the version, so leave out names and internal details. Do not use the character `|`.

```sh
REASON='The 2021 figure for Kenya is wrong at the source'
datasets-maintenance admin takedown "$VERSION" "--rows=$ROWS" --by "$OPERATOR" --reason "$REASON" --serving "${SERVING:?}" --dry-run
```

A good answer has the line `== datasets_takedown_planned` and ends with `exit 0` or `exit 4`. Exit 4 is common: the run found other versions with the rows, or something in `not_done` will be left after the run. Exit 1 with `live charts` in `not_done` means that the run could not count [the live charts it withdraws](#live-charts-that-a-takedown-withdraws). For any other exit, go to [its section](#what-each-exit-status-means).

The run compares the rows of every stored version that can have the variable, so it can take minutes. It holds up nothing, stops after 45 minutes with exit 1, and starts again on a repeat. Read these fields of `datasets_takedown_planned`, in this order:

1. What goes with the version you named. For a `cv_...`, `versions` lists it and each version made from it. For a `spec_...@cv_...`, `would_revoke` lists them, and a sum closes with the version it was made from. `blocked_datasets` names the datasets that cannot be rebuilt until you [lift the block](#correct-the-source-and-lift-the-block). If something there must stay public, stop and settle that first.
2. `matches`, the number of other versions that have one of the rows. Each has a `datasets_takedown_match` line, with the version in `match` and the first row that it has in `rows`. `versions_with_matches` adds what is made from them. A long list is normal, since the same figure is in tables for more places and years. If a version is there that should stay, the rows you named are too wide: narrow the places, the period, or the source, and do the dry run again. If an earlier run already put wider rows in force, add `--again`, since rows without it are added to the earlier ones. A line with `left_public` is for the version of `--replaced-by`, or for one that it is made from. The run does not close it, and `--matches` does not count it: [check what stays public](#versions-that-can-show-these-rows-stay-public-for-the-replacement). `matches_revoked_before` lists `/api` versions with the rows that an earlier takedown closed. They stay closed, and need nothing from you.
3. `versions_unread`, the number of versions that could not be compared. [Settle them](#6-settle-the-versions-that-could-not-be-compared) in step 6.
4. `live_slots_lost`. It counts [live charts](#live-charts-that-a-takedown-withdraws) that the takedown withdraws for good. To keep them, a corrected version has to be public first. When the figure must go now, accept the loss and go on.
5. `old_cards`. When it is above 0, old charts (`cmp_...`) draw on the versions. Run this now, so that the takedown withdraws them and you need no extra repeat. Then do the dry run again, since its lists can change:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin map-components --drain
   ```

   It moves every old chart and share of the environment to `/v2`, and `--dry-run` shows what it would do. Skip it if you may not run the maintenance job, or if the environment has not had its [first move](README.md#map-old-cards-and-shares-to-components). Ask if you do not know. The figure goes all the same, because the API refuses an old chart once its version is down. [Do the rest later](#run-datasets-maintenance-admin-map-components---drain).

### 6. Settle the versions that could not be compared

Skip this step when `versions_unread` is 0, or when the figure must go now: the version you named and the matches can close first, and the run then ends with [exit 4](#versions-could-not-be-compared-with-these-rows).

Each such version has a `datasets_takedown_unread` line, with its name in `unread`. `why` says what stopped the run:

| `why` | Meaning |
| --- | --- |
| `its file is no longer stored`, `its file cannot be read` (damaged, or without a column that a row needs), or `its file has more than 32 MiB` (an old document that has to be read whole) | The rows could not be read |
| `what it was made from is no longer stored` | Its rows were read, and none is one that you named. It adds up, cuts, or computes from other rows, and those are gone |
| `no record of it is stored, and ... shows it` | Its record is gone, or was deleted while the run searched. Only the shares or charts named still have its figures. Look at them, as in [step 8](#8-look-at-the-public-pages), since `--unread=withdraw` closes the id and a share shows what it stored |

For the first two, set `NAME` to the name and look for the place and period from step 2. If nothing is printed, open the saved file, since it can have another code for the place:

```sh
NAME=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b@cv_1d2e3f405162738495a6b7c8d9e0f1a2
rows "$NAME" > "$INCIDENT/rows-$NAME.txt"; grep country/KEN "$INCIDENT/rows-$NAME.txt" | grep ,2021,
```

If the reply is `version_expired` or `version_unknown`, there are no rows to read. For a `spec_...@cv_...`, read what its dataset covers instead. A bare `cv_...` is then one that you cannot tell:

```sh
api /v2/datasets/spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b
```

In `definition`, `family` and `shape` say what it measures, `roles` which places, and `window` which years. A role that is missing covers every place, and a `window` of `all` or `latest` can cover any year.

Then add one of these to the command of step 7. Each applies to every version on the list. `CODE` stands for that list: copy the option from `next` on the last line, which has the code:

- `--unread=leave:CODE` when none has the figure. They stay public.
- `--unread=withdraw:CODE` when all have it, or when you cannot tell and the sound ones can go.

A line with `left_public` is not on that list. The run leaves it public for the version of `--replaced-by`: [check it](#versions-that-can-show-these-rows-stay-public-for-the-replacement).

If some have it and others do not, take down each one that does, from step 5, with its own name in `VERSION`. When only sound ones are left, do the dry run again and use its `--unread=leave:CODE`. A line with `revoked` is for an `/api` version that an earlier takedown closed. Nobody can read it now, and `withdraw` keeps it closed when that takedown is lifted.

### 7. Take the version down

Paste the `command` of the last `datasets_takedown_planned` line, with the option of step 6 if you need one. The command has `--matches=CODE`, which stands for the versions that you have seen on the `datasets_takedown_match` lines, such as `3-1f2e3d4c` for three of them. The run closes them only if it finds the same ones. If a question published another one meanwhile, the run closes the version you named, leaves the matches, and names them all again.

Two options cannot be added later. Most takedowns need neither:

- `--replaced-by cv_...` sends readers of a `cv_...` on to another version. Use it when that one is public, `rows` shows the right figure in it, and it is the same dataset for the same places and periods. A repeat has to give the same one. A corrected version has the same rows with other values, so the run compares the two versions figure by figure. It is refused when one of the rows you named has the same value in both. When it cannot compare a value, it asks for `--accept-replacement=CODE`, as [the table of errors](#exit-1-refused-or-partly-done) says. A replacement that has the rows, that is made from a version with them, or whose rows cannot be read stays public, and the run ends with exit 4 until [you have checked it](#versions-that-can-show-these-rows-stay-public-for-the-replacement).
- `--source-corrected` sets no block. Use it only when the API already serves the graph release with the correction. The rows are then not refused after the run, because the source is right. **The figures stay hidden in Search until each dataset is built again**, and nothing starts those builds, so [build each one](#build-the-datasets-again) that `open_datasets` and `stale_datasets` name. The run also frees most of the versions it closes at once, and lists them in `not_closed`: a build that finds the same rows can publish them again.

A good answer has the line `== datasets_version_taken_down` in it. The version you named is closed, whatever the exit status is, and `state` says how far the run came:

| `state` | Meaning |
| --- | --- |
| `purged` | Every version that the run found is closed, and nothing is left. Only a run that ends with exit 0 says this |
| `withdrawing` | A file is left. See [Exit 3](#exit-3-a-file-was-written-during-the-run) |
| `unfinished` | Something else is left. Your exit status says [where to look](#what-each-exit-status-means) |

Two fields need nothing from you: `stale_datasets` (marked to be built again), and `soft_deleted_pinned` (old files, kept for 90 days with no public address). Check the version:

```sh
rows "$VERSION"
```

The reply names `version_withdrawn` or `version_replaced`. For a `spec_...@cv_...` that only `/api` had it is `version_unknown`, as it was before the takedown, so it proves nothing: go by `state`, and by the pages in step 8. If the reply still shows figures, or the run printed no `datasets_version_taken_down` line, go to [Exit 1](#exit-1-refused-or-partly-done).

If the run ends with another status than `exit 0`, its last line is `datasets_takedown_unfinished`. Do what its `next` says and paste its `command`, until the run ends with `exit 0`. A repeat is safe. It searches again and changes nothing that is already done. It can leave out `--rows`, because the rows stay in force. Rows that a repeat gives are added to the earlier ones of this version. To replace a wrong row, give all the right ones together with `--again`.

Logs can be late, so read the last run once more with `show` and its name.

### 8. Look at the public pages

The shares to look at are those on `datasets_takedown_shares` lines, in `share_ids`. Print the website's address, then set `SHARE_ID` to one share at a time:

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

If it prints `no answer:`, ask again later. Each line has a status, a dataset, warnings, and a sentence. `observations_withdrawn` is a good answer, and can take 30 seconds to appear. Without it, Search shows figures from that dataset, so list its versions with `ids "/v2/datasets/spec_.../versions"`, and read them with `rows`. If one has the figure, start at step 2 with it.

### 9. Hand over the source

The figure is still wrong in the graph, and every build that reads the rows you named is refused while the block stands. [Have the source corrected](#have-the-source-corrected), [look for new versions by hand](#what-exit-0-does-not-prove), and [lift the block](#correct-the-source-and-lift-the-block) when the API serves the correction. If DFO cannot correct the source and the whole series is wrong, [exclude the series](#exclude-a-series-that-dfo-cannot-correct).

Until then an API image from before `HONOURS = "withdrawn_contents_in_every_unit"` is no way back. It can show a withdrawn figure again under another id or in another unit, so the deploy refuses a rollback to one (`withheld_contents_present`), and no override passes that. If the API has a fault meanwhile, roll back to a release that has the protection, or roll forward. Without such a release, the only other way is to correct the source, lift every block, and build the datasets first. The refusal names the datasets and the next step for each.

Keep the incident folder, with the versions you took down, those you left and why, and the shares you removed.

### Answer the person who reported it

The card stays hidden while its version is closed, after the correction too, and no command puts the right figure on it. It shows again, with its old title and words, if the version itself [comes back](#if-the-takedown-was-a-mistake). That can also happen without `--reissue` to a card on a sound selection of the withdrawn rows, once a build makes it from the corrected source. If the title or the words are wrong, remove the share for good with `take-down-share`, as in step 8. Only a live chart named in `components_moving` on the `datasets_version_taken_down` line moves to the corrected version by itself.

Once the dataset is built again, make a new link on the website. Anyone can do it: put the question to the search page, `/data`, check the figure, press Share, and copy the link, which has the form `/s/...`. For a chart, make it in Studio and press Share there. Open the link before you send it:

> The figure was wrong and we have removed it. The link you sent will keep saying that the data is not available. The corrected figure is at [new link].

If nobody makes a link, leave out the last sentence and give the right figure in words. Before the correction is served, say that the source is being corrected. Do not send a `/v/...` address, which gives raw data and no page, or an `/api/...` one, which answers nothing.

## What each exit status means

When causes combine, 1 comes before 3, and 3 before 4.

### Exit 0: nothing left that the run knows of

Go to step 8. Exit 0 has [limits](#what-exit-0-does-not-prove).

### Exit 1: refused or partly done

Look for the line `datasets_version_taken_down`. If it is there, the version is closed and a later part failed. If the line is not there, the version can still be public, so check it with `rows "$VERSION"`. For a `spec_...@cv_...` that answers `version_unknown`, do the dry run again: it lists the version in `would_revoke` while it is public.

After a dry run that wrote `datasets_takedown_planned`, read `not_done` on that line instead: it names what could not be read.

Without either line, read `error` on the `datasets_maintenance_failed` line:

| `error` says | Do this |
| --- | --- |
| `this image is commit ...`, `this image gives its own commit ...`, or `--serving takes the full 40-character commit` | Do step 3 again |
| `no version behind /api is recorded as ...` | Run it with the `cv_...` alone. If that fails too, check the id and the environment |
| `no analysis is recorded as ...` | Check both ids of the name and the environment |
| `... is an analysis and has no takedown of its own` | Take down the version in `computed_from` that has the wrong figure, as in [step 2](#ask-the-job-what-an-analysis-was-computed-from) |
| `... has no version row and no withdrawal` | No such version is stored. Check the id and the environment. For an id from an `/api` link, give `spec_...@cv_...` |
| `the first takedown of a version needs the wrong source rows in --rows` | [Name them](#4-name-the-wrong-rows). The message lists the variables and sources that the version has |
| `no row of ... is one of ...` | A part of the row is mistyped, or the row is not in this version. Compare it with the rows you saved. If no version has it yet, give it as [`--rows-in-advance`](#refuse-a-wrong-row-that-no-version-has-yet) |
| `--rows-in-advance adds to the wrong rows of the version` | Give the rows that the version has in `--rows` too. With `--again` give them all, since they replace those in force |
| `with --source-corrected no row is refused after the run` | Leave out `--rows-in-advance` or `--source-corrected` |
| `the places and periods of ... were not checked` | Nothing was written. The file of the version is gone or damaged, as after an earlier takedown, or a row of `--rows-in-advance` is not in it, so a mistyped place or period cannot be found out. It would match nothing and leave the wrong figure public. Compare each part with the wrong figure, then paste the `command` of the same line, which has `--accept-unchecked=CODE` for exactly these rows |
| `the search passed its time limit` | Only a dry run says this here. Repeat it. If it is cut short again, add a `--search-time-limit` of more than 2700, in seconds. The job itself ends after an hour, so ask the people who maintain the API to raise its timeout first when you need more than that |
| `reading one page of the versions passed its time limit` | Only a dry run says this here. The database was slow. Repeat it, and ask the people who maintain the API if it happens again |
| `the graph release could not be read` | Repeat the command when the API answers, or leave `source` out of the rows |
| `no row names the dataset of ...` | The run does not know which dataset the version belonged to, so nothing could keep the rows refused. Take down another version that shows the figure |
| `the block of ... was lifted, so its rows are in force no more` | If the rows are wrong again, add `--again` |
| `... was taken down before and issued again after a lift`, or `a lift freed ...` | Nothing was written, and the version is public or can be soon. Read it with `rows`. If it has the wrong figure, add `--again` to the dry run, and then to the run. If it is sound, do nothing |
| `the takedown of ... took more than ...`, with `waited_on` | Nothing was written. Repeat. If it fails again, add `--time-limit 60`. While it runs, new versions of every dataset wait, and some requests answer 503 until it ends |
| `the live charts this takedown would withdraw for good could not be counted ...` | [Read the error and repeat the dry run](#live-charts-that-a-takedown-withdraws) |
| `... was withdrawn with replaced_by=...` | Repeat with the `--replaced-by` that the message names, or without the option if it says `None` |
| `replacement cv_... has no version row`, `is withdrawn`, or `is derived from` | Give another replacement, or none |
| `the replacement cv_... has a row that this takedown withdraws, with the same value` | Nothing was written. The message names the figure. If it is wrong, take that version down first, by its name and with the same rows. Then repeat this command without `--replaced-by`, or with another version that has the right figure. If it is right, the rows you named are too wide: name the wrong ones alone. If this version was closed before, keep the option as it is |
| `the replacement cv_... has rows that this takedown withdraws, and their values were not compared` | Nothing was written. The reason is in brackets. Read the replacement with `rows`. If each of these rows is right in it, paste the `command` of the same line, which has `--accept-replacement=CODE` for this replacement and these rows. If one is wrong, give another replacement, or none |
| `a version behind /api has no replacement` | Leave `--replaced-by` out |
| `CLOUDFLARE_ZONE_ID ...` or `CLOUDFLARE_PURGE_API_TOKEN ...` | The job cannot clear the website's cache. In production, and on v2 once its public address is on, have the [purge settings](purge.md) corrected. Elsewhere `DFO_EDGE_PURGE_DATASET_FILES` has to be `false` |

A `job_failed` line with `datasets.takedown_search` does not exist means that this image is newer than the database, and nothing was written. Have the Datasets migrations of this release applied first.

Any other `job_failed` line is a fault of the run itself. Repeat the command once, then give the line to the people who maintain the API.

With the line `datasets_version_taken_down`, these fields name what failed. Correct the cause if you can see it, and repeat the `command` of the last line:

| Field or line | What failed |
| --- | --- |
| `failed_writes` | A file of the version could not be overwritten. The API refuses it all the same |
| `shares_unread`, `old_cards_unread`, `api_files_left_unread` | A list could not be read, so nothing in it was checked. A message about `PRESENTATION_STORE_RUNTIME_DB_USER` means that the job lacks that setting |
| `these rows failed` in `not_done` | The search, or closing the versions that it found. The version you named is closed, and the others can be public. When it says `time limit`, the search was cut short: a repeat starts it again, and has 45 minutes unless `--search-time-limit` gives another time |
| `what shares and charts show could not be read` in `not_done` | The run compared no expired version, though a share can still show the figures of one |
| `failed_component_withdrawals`, or `datasets_component_takedown_failed` | Charts that could not be withdrawn |
| `dataset_file_purge_failed` | The website's cache was not cleared, so it can still give a file |

### Exit 2: the command has a mistake

The output gives the usage and names the option. Nothing was written. Correct the command.

### Exit 3: a file was written during the run

The API refuses the version, but one of its files was written again after the run overwrote it. `withdrawing` names the version. Repeat the `command` until the exit status changes.

### Exit 4: something is left for you

The version is closed. The last line, `datasets_takedown_unfinished`, has `not_done` with what is left, `next` with the steps, and `command` to repeat after them. Find each `next` entry here by its words. After a dry run nothing is closed and there is no such line: `not_done` on the `datasets_takedown_planned` line says what the run would leave.

#### `versions that hold these rows are public`

The run found other versions with the rows, and `--matches` was missing or approved another list. Read the `datasets_takedown_match` lines as in [step 5](#5-do-a-dry-run), and paste the `command` of the last line, which has the code of the new list. If one should stay, do a dry run with narrower `--rows` and `--again`, and then the run. `--again` replaces the rows in force, and without it the narrower ones are added to them. The files of the version are overwritten by now, so the run cannot compare the new rows with it and asks for `--accept-unchecked=CODE`: check the places and periods before you give it.

#### `versions could not be compared with these rows`

Do [step 6](#6-settle-the-versions-that-could-not-be-compared), and repeat the `command` with `--unread=leave:CODE` or `--unread=withdraw:CODE`, as `next` has it. When the line adds `and the block is lifted`, a repeat closes nothing: use `leave` when they are sound, and otherwise do the dry run with `--again`, which blocks the dataset again.

#### `versions that can show these rows stay public for the replacement`

The version of `--replaced-by` has the rows with other values, is made from a version that has them, or could not be read. To close the version with the rows would close the replacement too, so the run leaves it public with all that is made from it. `left_public_for_replacement` lists them. Read each with `rows`, and look at the numbers that are computed from others with care, since a total hides the wrong row in it.

- If one is wrong, take it down by its name, from step 5. That closes what is made from it too, the replacement included when it is. Then repeat the `command`.
- If none is wrong, add the `--accept-public=CODE` that `next` gives. The code stands for exactly these versions. If another one is made from them meanwhile, the run asks again. So does a later repeat without the option.

#### `add the wrong source rows with --rows`

An earlier release closed this version, and no row was named then. So no other version was compared, and no build is refused for its rows. [Name the rows](#4-name-the-wrong-rows) and repeat the `command` with them.

#### `if their rows are wrong, add --again to command`

A lift has ended the refusal of these rows, and versions published before the lift still have them. Read those on the `datasets_takedown_match` lines. If the lift was right and they are sound, the incident is over. If they are wrong, do the dry run with `--again`, which blocks the dataset again, and then the run. The version of `--replaced-by` is not among them: it [waits for `--accept-public=CODE`](#versions-that-can-show-these-rows-stay-public-for-the-replacement), as before the lift.

#### `read each version of not_closed`

This takedown closed these versions once. Each is `public` again, because a build published the same rows, or `freed`, which means that a build can. Read each with `rows`. If one is wrong, add `--again` to the `command`, which closes them all. If they are sound, leave them: the incident is over, though the exit status stays 4.

#### `read each share named under unnamed`

These shares have a card that does not say which version it shows, so the API cannot hide it. Their ids are on the `datasets_takedown_shares` line with `shown_in: unnamed`. Open each one. Remove it with `take-down-share` if it shows the figure. If the rest can stay, repeat the `command` with `--accept-unnamed` and their exact number, `shares_unnamed` on the new run. The option takes only a number, so read the ids of that run before you give it.

#### `run datasets-maintenance admin map-components --drain`

Run the command of step 5, point 5, then repeat the `command` of the takedown. `old_cards` is then 0. If it is not, `legacy_component_stays_on_v1` lines say why a chart was not moved. The command exits 1 when any chart of the environment was not moved, which need not be yours. A live share with the code `version_withdrawn` waits, and repeating the command alone does not move it. It moves once its dataset is built again and the slot pass has moved the card. A share whose card shows a v1 version or calculation does not move, and leaves the list only when its owner deletes it. Until then `old_cards` can stay above 0, and the API refuses the withdrawn figures.

#### `repeat this command after components are on`

`DFO_TAKEDOWN_COMPONENTS` is off, so the run withdrew no charts and cleared no cache. The setting is part of the job's Terraform configuration, and a [rollback](README.md#roll-back) can turn it off. Keep the `command`, and repeat it when the setting is `true`. Until then the withdrawn figures can stay in the website's cache in production.

#### `correct the cause and repeat this command`

The run has no better advice. Read `not_done`, and use the second table under [Exit 1](#exit-1-refused-or-partly-done).

### Live charts that a takedown withdraws

A live chart moves to new data by itself, and one that already shows a corrected version stays as it is. Its earlier drawings on the withdrawn version answer 410. A title or text that its author wrote stays too, so read it if it can state the figure. `live_slots_lost` counts those that cannot, since no version that stands has the figures they need, and the takedown withdraws them for good. When the count could not be read, `live_slots_lost` is empty and `live_slots_unread` names the error. Correct the cause and repeat the dry run.

`live_slots_waiting` names charts that an earlier takedown left waiting for a version that this one withdraws. [Lift the block](#correct-the-source-and-lift-the-block) and let the dataset build before you repeat that earlier takedown, or it withdraws them for good.

## If the takedown was a mistake

A version comes back under its old id in two steps: you free the id, and then a build finds the same rows in the source. A lift alone brings nothing back, and until the build the address answers 410. If the source has changed since, the build publishes another version, and the old id stays closed.

1. List the ids that held right figures: the version you took down, and each other `cv_...` and `spec_...@cv_...` in `stays_closed` below that you want back. **Read the saved rows of each one first.** A freed id publishes its rows again without another check.
2. Do the dry run in [Lift the block](#lift-the-block) with one `--reissue=ID` for each id, written as one word, with `=`, since the job refuses a line in which the same word comes twice. The `/v2` id and the `/api` id of one table are two ids, so name both when both were public:

   ```sh
   JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" \
     --reissue=cv_8d0b6f1e2a3c4d5e6f708192a3b4c5d6 --reissue="$DATASET@cv_1f2e3d4c5b6a798897a6b5c4d3e2f101"
   ```

3. Read the line. If `figures_withheld_by` names other ids, Search needs those clear too: repeat step 2 for each of them, with its own version. `freed` names the ids that a build can issue again, and `issued_again` the `/api` ones that are public as soon as the lift is made. `stays_closed` names the others, each with the versions that keep it closed, such as `rows: spec_...@cv_...`. Free only what you listed. If an id you want stays closed for a version of another dataset, run the lift on that dataset too, with the same `--reissue`. For a bare `cv_...`, `ids` in step 2 or your notes name its dataset.
4. Check the ids in `freed` and `issued_again` and the rows in `rows_allowed`, paste the `command` of the line, which has `--apply` and the code of exactly those, and [build the datasets again](#build-the-datasets-again), those the version was made from first.

A version that was cut or made from the one you took down is in `freed` without being named. A build can still refuse it with a 410 when it cannot tell which table its rows were cut from. Name it with `--reissue` if its rows are right. If the 410 stays, name every id in `stays_closed` with the rows it was cut from too: those rows can be closed under several ids. Naming them says that they are right, so it frees each selection of them as well, now and later. `--reissue` also works after the blocks are lifted.

If a freed version must stay closed, or one that came back must go again, add `--again` to the takedown command. Without it a run that names the version refuses, so that an old command from a log cannot close it by accident. It also puts the [rows you named](#4-name-the-wrong-rows) for that version back in force, and `rows` on its line has them. To change them, give `--rows` in the same command, which replaces them all. A run that names another version closes this one too if it is public again and has one of the rows.

| | After the lift and the build |
| --- | --- |
| The version, its files, and its links | Public again if you freed its id and the source gives the same rows. Otherwise they stay withdrawn |
| Charts drawn on it, their later revisions too | Stay withdrawn if `DFO_TAKEDOWN_COMPONENTS` was on when the takedown ran. Make a new chart from a public version. With the setting off no chart was withdrawn, so they show again |
| Cards on it in shares | Show again, with their old titles and words. Remove a share whose words are wrong with `take-down-share`, as in step 8 |
| Shares you removed | Stay removed |
| The dataset | Builds again. While the rows are those of a version that is still closed, or a row you named is in force, it answers 410 |
| Search | Shows figures again when a public version is the latest under every id of the dataset. `figures_withheld_by` on the line of the lift [names the ids left](#build-the-datasets-again) |

## Correct the source and lift the block

A takedown blocks the dataset of the version you named, under each id it has, in `blocked_datasets` on the `datasets_version_taken_down` line. The datasets of the other versions it closed have no block, and `stale_datasets` names them. With `--source-corrected` it also names the `/v2` dataset of the version you named. Their builds are refused only while they read a row you named. In a blocked dataset, requests that need a build answer 410 until you lift the block, and so does a build of the same content from the same source under another id, and every build that reads a row you named. If `release_unread` is on that line, the run could not read the graph release, so the block does not say what the dataset holds. Run the same command again when the API answers: `names_added` then names each dataset whose block it completed. Until then the block of a dataset that names no source can miss the one that names it. If the takedown was a mistake, go to [the section above](#if-the-takedown-was-a-mistake).

### Have the source corrected

The `provenance` column of the rows you saved names the source. The [pipelines repository](https://github.com/DevelopmentFinanceObservatory/pipelines) has a page for each dataset that DFO loads, in [`docs/`](https://github.com/DevelopmentFinanceObservatory/pipelines/tree/main/docs).

If the source has no page there, Data Commons loads it from the publisher, and DFO cannot correct it. Report the figure to the publisher, keep the block, and lift it when the graph has the right figure. The block keeps the rows you named refused for every question. If the variable is wrong for many places or years, [exclude the series](#exclude-a-series-that-dfo-cannot-correct) as well.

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

A takedown closes the stored tables with the rows you name, and refuses every build that reads them. An exclusion closes the series itself. Use it when both of these hold:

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

Lift it when the source is correct and the API serves the graph release with the correction, or when the takedown was a mistake. When the figure was wrong, do not use `--reissue`: it lets the withdrawn rows be public again. The lift ends the refusal of the rows you named, so be sure of the release first: after a lift that comes too early, a build can publish the wrong figure again under another dataset.

Lift a block only after its takedown has ended with `exit 0`. A lift ends the search for more versions with the rows, so one that the takedown left open stays public. `search_unfinished` on the line of the lift, in a dry run too, names each takedown that has not finished with the other versions, one with `--source-corrected` too. Finish those first: the lift ends their search, `recover` stops naming them, and a repeat after it only names what is left. When you have checked that every match left is sound, the lift is also the way to end a search.

For an `/api` version, wait for the corrected release above all. `/v2` gives the same rows another id, so the closed id does not stop a build of them once the rows are free.

Write down the ids in `blocked_datasets` of all your takedowns, and work through them one at a time:

1. Set `DATASET` to the first id left, and do the dry run and the lift below.
2. Cross off every id that the lift names in `blocks` and `derived_blocks`. One lift can end the blocks of several, and a second lift of the same id exits 1. A block that another takedown set on one of those ids stands, so lift that id by itself, or name its version with `--reissue` if its rows are right.
3. Add every id in `figures_withheld_by` that is not on your list. One table can have several ids, on `/api` and on `/v2` and in several units, and Search shows its figures only when all of them are clear. `lift` beside an id means that its block still stands, so lift that one too. `build` means that it needs a build. If that build answers 410, a block on another id of the dataset stands: lift the id too. First check the ids that `figures_of_other_sources` names too: their block is for another source of the same figure, which can still be wrong. Lift one of those only when its own source is right.
4. Go on until no id is left to lift. Then build them all.

If `figures_not_told` names an id, the run could not work out its other ids. The others may still keep the figures away, so check Search after the builds. `release_unread` on the line means that the run could not read the graph release, and compared the datasets by their ids alone: run it again when the API answers.

Search and the builds of both APIs compare what two datasets say, and this comparison has three limits:

- It does not tell party totals kept from party totals left out, since a wrong total can come from a wrong figure in either. So Search also hides a sound dataset without the totals while the one with a wrong total is taken down, and shows it again with it. A build of the sound one answers 410 until the other's block is lifted.
- It does not tell one unit or price basis from another, since a figure that is wrong in the source is wrong in each. So Search hides the table in every currency and in current and constant prices, and no build makes one of them, until the block is lifted. This holds also when the conversion alone was wrong.
- It sees two definitions that say the same thing in different words as two datasets: a region beside the list of its members. Its builds are refused by the rows you named, but Search can offer the dataset without its figures.

Lifting the block also ends the refusal of the [rows named for its version](#4-name-the-wrong-rows), unless another block of that version stands. `rows_still_withheld` on the line of the lift then has those rows, and `blocked` in it the datasets to lift too. Rows named for another version still refuse a build, with a 410 that names that version. So does a version under a standing block whose rows are the same as those built.

The reason of a lift is stored and not public. It replaces the one in `REASON`, so set that again before another takedown. The first command changes nothing:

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

If `still_refused_by` names a dataset, yours is made from that one, or reads the same rows. Lift that one first. Exit 1 with `has no block` or `was lifted at` means that there is nothing left to lift.

**One lift ends the refusal for every version that the takedown found, whatever its dataset.** Read what it lets go before you apply it:

- `freed` names each version that a build can publish again, and `closed_for` says why it was closed: `rows: ...` for one with a wrong row, `made_from: ...` for one made from another. If the source is still wrong, each comes back with the wrong figure as soon as someone asks for it.
- `issued_again` names each `/api` version of `--reissue` that is public at once.
- `rows_allowed` has the source rows that builds may read again, those of [`--rows-in-advance`](#refuse-a-wrong-row-that-no-version-has-yet) among them.

[Print a figure from the graph](#print-the-figure-from-the-graph) for each row in `rows_allowed`. When all are right, paste the `command` of the line with `JOB="$NAMESPACE-datasets-maintenance"` in front. It has `--apply`, and `--frees=CODE` for exactly the versions and rows that you have read, such as `3-1f2e3d4c` for two versions and one row:

```sh
JOB="$NAMESPACE-datasets-maintenance" datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" --frees=3-1f2e3d4c --apply
```

When the lift would free something else, as after another takedown meanwhile, it writes nothing and exits 1 with `this lift frees other versions or rows than --frees approves`. The line has the new lists and the new `command`. A lift with nothing in these three lists needs no `--frees`.

The line `datasets_block_lifted` confirms it. If `blocked_by` names an id, no build can publish that id yet: a block on the dataset beside it stands, set by the takedown of another version. Wait until that source is right too, and lift that block then. `freed` on it names versions made from the withdrawn one, such as a selection of its rows, and each `/v2` version that the run closed for a row, unless it has the same rows as the withdrawn one. Name the others with `--reissue`. A selection stays closed until a build makes the same rows from a corrected table. A `/v2` version computed from other versions has their ids in its own, so when the correction gives an input a new id, the result gets a new id too, and the old one stays closed. Do not wait for it.

### Build the datasets again

Do this for every id on your list, for those from `figures_withheld_by`, and for those in `stale_datasets` of the takedown:

```sh
DATASET=spec_4f1c2a9be07d43568a1b9c0d2e3f4a5b
api "/v2/datasets/$DATASET/versions" -H 'Content-Type: application/json' -d '{}'
```

A good answer names a `cv_...` in `id` that is not withdrawn. Read it with `rows` and check the figure. If the build is still running, send the same command again. An id from an `/api` link can answer as another dataset, its `/v2` one.

The lift makes the next request build. `version_withdrawn` after a lift means that the build found the withdrawn rows again, or that a block on another dataset still refuses them. If you lifted several blocks and someone asked between two lifts, `/v2` can also keep its answer for up to 15 minutes: wait that long and send the command again. If it is still a 410, repeat the dry run of the lift with `--reissue` for the id you expect. If `blocked_by` names that id, its rows can be sound: wait for the lift of the dataset it gives.

When `blocked_by` is empty and a build found the withdrawn rows, the source that the API serves is not corrected. Correct it, wait 15 minutes, and send the command again.

When every id is built, run the lift command once more for one of them. It exits 1, since no block is left, and its line has `figures_withheld_by`. Build each id that it still names, and repeat until it is empty: only then does Search show the figures again, up to a minute later. An id of `/api` leaves the line once `/v2` has built its dataset after the lift, and the new version is not withdrawn and does not have the rows of an `/api` version of it that is still closed. If it stays after that, read [the next section](#when-an-api-id-stays-withheld).

### When an `/api` id stays withheld

The API has no build on `/api`, so an `/api` id waits for its dataset on `/v2`. The API's id map gives that dataset. Look for the cause in this order:

- The build found the withdrawn rows again. `/v2` gives them another id, which is not withdrawn. Read the new version with `rows`. If the figure is still wrong, take that version down. If its rows are right, [free the `/api` version](#if-the-takedown-was-a-mistake) that has them: give `--reissue` its `spec_...@cv_...`, as `stays_closed` names it.
- The version on `/v2` is from before the lift, because the id joined the map later or the lift was made by an earlier release of the API. The next build comes within 7 days, when someone asks for the dataset.
- The id is not in the map. It stays withheld, even when `/v2` has a sound version of the same table, until someone who maintains the API adds it with `admin load-id-map` and `/v2` builds it again. The load cannot add an id that the import holds back, such as one of no known family. Such an id stays withheld for good, unless its rows were right and `--reissue` frees its version.

A change to the database by hand is no way out. Search keeps the figures hidden under every id with the same content, in every unit. The address of the `/v2` version gives the table, so send readers that link. Another period or set of places is another dataset, and Search shows the figures of that one.

A `/v2` build can also fail for good, for example when the graph has lost the variable or the place. Read `code` and `detail` in the answer. If the graph should have it, ask a pipeline maintainer to load it again, and build the dataset when the API serves a release that has it. If it is gone for good, leave the dataset as it is.

While a dataset is withheld, tell the people who deploy the API: it stays in `withheld_contents_present`, so no rollback goes below `HONOURS = "withdrawn_contents_in_every_unit"` again. The same holds for a series that you exclude while a dataset of it is taken down.

When the new version has the right figure, [answer the person who reported it](#answer-the-person-who-reported-it).

## What exit 0 does not prove

Exit 0 means that every stored version with a row you named is closed, with what is made from it, apart from those you left with `--unread=leave:CODE` and those you left with `--accept-public=CODE`. It cannot find:

- a row whose place or period was mistyped, when you gave `--accept-unchecked=CODE` for it
- a wrong figure in the version of `--replaced-by`, when you gave `--accept-replacement=CODE` for it
- a total that the source itself publishes for a region or group that includes the place
- the figure under another variable, another code for the place, or another spelling of the period
- a version whose record names its variables and leaves out one that its rows have
- a share, a page, or a chart that states the figure in words that a person typed

### Look by hand

1. Think of the questions that show the figure: the same variable and place with more years, more places, a total, a share of a total, or a per-person value.
2. Put each to Search with `ask`. Take the dataset it prints, and list its versions with `ids`, as in step 2 of the takedown.
3. Read each version with `rows`, and look for the place and period.
4. Take down each version that has the figure, from step 4, with the rows that it shows.

While the source is wrong, a question that nobody has asked before publishes the figure when you ask it, unless you [named its row](#4-name-the-wrong-rows), if need be [in advance](#refuse-a-wrong-row-that-no-version-has-yet).

## Recover an interrupted run

Repeating a takedown command is safe, and finishes what is left. It is refused when a lift has freed the version since, or a build has published it again, unless you add `--again`.

If you closed the terminal, do steps 1 and 3 again. List the last runs, and print one with `show` and its name:

```sh
gcloud run jobs executions list --job="$JOB" --project="$PROJECT_ID" --region="$REGION" --limit=10
```

- If the run has a `datasets_version_taken_down` line, go on from step 7 with it.
- If it has none, check the version with `rows`. If the version is still public, start at step 4. If it is closed, the run stopped partway, and other versions with the rows can be public. The `recover` task of the maintenance job names each such takedown on its `datasets_takedown_searches_unfinished` line, with the command. Repeat that, with the same `--replaced-by` if it had one, until it ends with `exit 0`.

The `recover` task of the maintenance job reports unfinished takedowns. Where it is scheduled it runs every five minutes. It overwrites no file and withdraws no version:

| Line | Meaning |
| --- | --- |
| `datasets_withdrawals_unpurged` | These versions are closed, but their files are not overwritten. Repeat the takedown of each version in `takedowns`, the ones that operators named. It needs no `--rows`, because the rows stay in force |
| `datasets_takedowns_unfinished` | Charts are left. Run each `command`, with the commit from step 3 in place of the one after `--serving` |
| `datasets_takedown_searches_unfinished` | The version is closed, and others with its rows can be public: the run stopped partway, or nobody approved what it found. Run each `command`, with the commit from step 3 in place of `COMMIT`, and follow step 7 |
| `datasets_withdrawn_objects_found` | A file appeared after the takedown. Repeat the takedown of each version in `takedowns` |
| `datasets_revoked_pins_unwithdrawn` | The version is closed on `/api` and open on `/v2`. Take down each `cv_...` named, from step 4, with its wrong rows in `--rows` |

## Reference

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

The command in step 8 finds a page only while the Library is public. If `$SITE_URL/library` answers 404, ask an admin, who sees it all the same, to look there for the share's title. A person who can read the website's database can also run this:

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

1. Finish the takedown first, with `old_cards` at 0. Then remove each share in `share_ids` that shows the card, with `take-down-share` as in step 8. The API hides a share's copy of a card's title by comparing the two, so a share that stays would show the title again. The statements skip what a public share still shows.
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
