# Take down a version and its derivatives

Use this when the data must stop being served, including in citations. To remove a single drawing, use [component withdrawal](withdraw.md). A takedown survives a rebuild of the same version. It also [blocks the dataset](#correct-the-source-and-lift-the-block) of each version it withdraws, so no later build publishes the same figures under another version id. No command reverses the withdrawal: it is kept for good, and deleting its rows brings back only part of what it hid. Other versions can hold the same values and stay served. The run [names them](#check-the-other-versions) and withdraws none of them. A takedown does not change the graph, so search can still show the same figures, and so can a build of a dataset that is not blocked, until they are corrected there.

## Check the target

Correct the graph first, then take down. While the graph holds the figures, a new question can reach them through another dataset, with another period or set of places, and a reader can make one after the takedown. The block covers the datasets of the versions withdrawn and those derived from them. The run [lists the other stored versions](#check-the-other-versions) that may hold the figures, and each one that does needs a takedown of its own. A dataset with no stored version is not covered. One dataset can also have two ids: a v1 `spec_` id and the id its definition resolves to. The block covers every id that the id map or a stored alias binds to the dataset, and each `/v2` id that the v1 definition imports to, which the run works out from the definition when nothing binds the two. A v1 definition first posted after a takedown on `/v2` is refused in the same way. An `/api` version of the same question that has other rows stays up when nothing binds its id to the `/v2` one, and the run does not name it, so take it down [by its own address](#a-version-behind-api). An id depends on the source a question reads, so after a taxonomy release that gives a variable to a family that had none, repeat the takedowns of the datasets still under a block.

The block covers `/v2` and `/api` alike. A build through `/api` of a blocked dataset answers `410 snapshot_revoked`, with the `--reason` text, and a queued one fails with that code. After the lift the same request builds, one refused before it included. A version that stands and holds other rows is served at its own address and drawn in cards as before, and so is a new grouping of it. The dataset's own id answers with it only until the version is due for a rebuild, which is when its source changes or a day after it was built, or seven days for imported data. After that the id answers 410 until the lift. An analysis with `latest: "stored"` reads the version until that age, a changed source or not, and then answers 410 too. `/api` refuses the build before it reads the source, and checks again when it records the result, for a takedown that commits in between.

While the takedown waits for its locks and writes, new versions wait too, on `/v2` and `/api`. The run has 25 seconds for all of it. Past that it writes nothing, names the last lock it asked for in `waited_on` and exits 1. Run it again. The time grows with the versions withdrawn, so when hundreds are derived from the version give a longer `--time-limit SECONDS`. A write through `/api` waits five seconds, then answers `503 service_unavailable`, which a retry settles once the takedown is done, and a queued build is tried again. With a limit above 30 seconds a waiting write on `/v2` can fail in the same way.

Point the takedown job at the image that serves first. No deploy moves this job, since its account can delete in both dataset buckets, so it keeps the image it last had. `JOB_DATASETS_TAKEDOWN` is `<namespace>-datasets-takedown`, `SERVICE_APIS` the apis service and `API_URL` its address. The image is the digest of the revision that has the traffic: a tag can be moved in the registry, and the service's template can be a staged revision with no traffic. Run this again after any deploy during the incident:

```sh
unset REVISION IMAGE SERVING
REVISION=$(gcloud run services describe "$SERVICE_APIS" --project="$PROJECT_ID" --region="$REGION" --format=json |
  python3 -I -c 'import json, sys; t = [x["revisionName"] for x in json.load(sys.stdin)["status"]["traffic"] if x.get("percent")]; assert len(t) == 1, t; print(t[0])') &&
IMAGE=$(gcloud run revisions describe "${REVISION:?}" --project="$PROJECT_ID" --region="$REGION" --format='value(status.imageDigest)') &&
SERVING=$(curl -s -D - -o /dev/null -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$API_URL/v2/openapi.json" |
  tr -d '\r' | awk 'tolower($1) == "x-dfo-commit:" { print $2 }') &&
gcloud run jobs update "$JOB_DATASETS_TAKEDOWN" --project="$PROJECT_ID" --region="$REGION" --image="${IMAGE:?}" &&
echo "serving ${SERVING:?} on $IMAGE"
```

A read that fails leaves its variable empty, and `:?` then stops each line that needs it. The block stops with an `AssertionError` that names the revisions when two share the traffic. Finish the rollout first, or when that cannot wait, set `REVISION` to the newer one and run the rest.

When the API does not answer, `SERVING` is empty. The revision has no label or variable with the commit, but the image in its spec ends in the commit as its tag. Use that for the commit alone, and keep the digest for the job:

```sh
SERVING=$(gcloud run revisions describe "${REVISION:?}" --project="$PROJECT_ID" --region="$REGION" --format='value(spec.containers[0].image)') &&
SERVING=${SERVING##*:} && echo "serving ${SERVING:?}"
```

Every `admin takedown` takes that commit as `--serving "${SERVING:?}"`, a dry run and a repeat of an earlier command included. The command compares it with the commit of its own image, and exits 1 before it opens a store when they differ, when the value is not a full commit, or when its image does not know its own commit. An image older than the option refuses the command by itself, since it does not know `--serving`. Commands that a run prints carry the option with the commit you gave. Those that `recover` prints have the word `COMMIT` there, which the command refuses, so put the commit that serves now in its place. `--accept-other-image` lets a run go on when the two commits differ, for the one case below where no deploy can run. `image_commit`, `serving_commit` and `other_image_accepted` on the run's line record all three.

`roles/run.jobsExecutorWithOverrides`, which operators have on the job, runs it and does not let them change its image. Whoever runs the update needs `run.jobs.get` and `run.jobs.update` on the job and `iam.serviceAccounts.actAs` on its account. The deployer has no `actAs` on that account, so it cannot move the job even where it may update every job of the project. With it, a deploy could run any code as an account that deletes in both buckets. No deploy moves the job and a Terraform apply leaves its image alone, so it keeps the image of the last update until the next one.

Record the incident, operator, environment, dataset, exact version and reason. The `--reason` text is public: `/api` quotes it to anyone who asks for a v1 id of a withdrawn version. Keep names, contracts and other internal details in the incident record. The dry run repeats this in `reason_is_public`. Confirm the replacement version independently for a correction. Run the maintenance image as a dedicated operator that can create, read, list and delete objects in both dataset buckets and has access to both stores. Replacing an object with a tombstone requires create and delete permissions. The takedown account has the custom role `datasetsTakedownObjects` in every environment, which holds those four permissions and no other. Use a separate job with this service account, bind the purge secret there in production, and confirm the execution identity before starting. Leave the scheduled job’s permissions unchanged.

For component coverage, check `DFO_TAKEDOWN_COMPONENTS=true` before starting, and the purge setting of the environment:

| Environment | `DFO_EDGE_PURGE_DATASET_FILES` | What the run does with components on |
| --- | --- | --- |
| Production | `true`, with the [website purge credentials](purge.md) | Purges the edge and counts the tags in `dataset_tags_purged`. Without valid credentials it exits 1 before it writes anything. A purge that fails prints `dataset_file_purge_failed`, and the run exits 1 |
| v2 | `false`, since no edge stands in front of it | Asks for no credentials and purges nothing. It prints `dataset_file_purge_skipped` with the versions in `content_versions`, and `dataset_tags_purged` is 0. The skip is not in `not_done` and does not change the exit code |

The setting is on when it is not set, so a job on v2 that lacks it exits 1. Keep the token out of the command and logs.

Confirm that the image that serves withholds withdrawn data from shares and from the v1 card routes, along with cards on an analysis computed from it, the titles of withdrawn cards under `/v2`, and the analysis at its own addresses, and that its `/api` refuses to build a blocked dataset, or the rows of a withdrawn version after the block is lifted. An image an operator rolled back to may predate any of these. `x-dfo-commit` on any reply of the apis service names its commit, and this prints `protected` when it has every one of these protections:

```sh
git grep -q '^HONOURS = "withdrawn_versions_in_shares"$' "$SERVING" -- src && git grep -q '^HONOURS = "withdrawn_versions_in_components"$' "$SERVING" -- src && git grep -q '^HONOURS = "withdrawn_components_and_inputs_in_shares"$' "$SERVING" -- src && git grep -q '^HONOURS = "withdrawn_inputs_at_computed_addresses"$' "$SERVING" -- src && git grep -q '^HONOURS = "dataset_blocks_in_api"$' "$SERVING" -- src && git grep -q '^HONOURS = "withdrawn_rows_in_api"$' "$SERVING" -- src && echo protected
```

Without `protected`, dispatch the deploy of the branch tip first, then take the version down. If that deploy cannot run, take the version down anyway, from the takedown job on the branch tip's image: set `IMAGE` to that image in the update above, leave `SERVING` at the commit that serves, and add `--accept-other-image` to each takedown command. Then remove each share the preview names with `datasets-maintenance take-down-share SHARE_ID`, since the older image goes on serving their stored numbers. An image without the card protection also serves the version's numbers at `/api/presentation/components/{component_id}`, and one without the protection of computed addresses serves each analysis computed from the version at the analysis's own address, until a newer image is deployed. One without the block in `/api` can build the withdrawn figures again under another version. `protected` reads the service's commit, and a build that the previous image started can run for up to 25 minutes more without that check. After the first deploy that prints `protected`, wait 30 minutes before the takedown, or look for a new version of the dataset 30 minutes after that deploy.

## Preview the shares

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON" --serving "${SERVING:?}" --dry-run
```

The dry run writes nothing to a store. Keep its whole output with the incident before the run: it is the only comparison of the withdrawn rows with other versions that can be repeated at will. The run withdraws the versions first, then reads their rows, and then overwrites their files. Once it is done, the withdrawn version answers 410 and its files are gone, so its values can no longer be compared.

`versions_not_reached` on the dry run's line counts the versions it did not compare, because it stops after 200 versions or two minutes. While it is above 0, `command` there is the dry run again, and it accepts the versions in `versions_cleared` so that the next one reaches further. Add `--accept-standing` for each listed version you have read and leave up, take down those that must go, and repeat the dry run until `versions_not_reached` is 0. Only then start the takedown, with the `command` of the last dry run. For a `/v2` version this is the only way to compare them all, since the takedown overwrites the files that the comparison needs.

The run also revokes the versions behind `/api` that hold the withdrawn rows in the same dataset, under any of its ids, with every grouping and cut of them. `would_revoke` on the `datasets_takedown_planned` line lists each as `DATASET@VERSION` before anything is written, and `revoked_pairs` on the run's own line lists those it revoked. That includes a version a build recorded just before the run and had not yet made the dataset's newest: the build then ends with 410. A v1 dataset that nothing binds to the `/v2` one is found by its rows and its definition, and the run blocks it too, so that Search shows no figure of it. A version of another dataset with equal rows stays, and `standing_versions` names it. `refused_in_v2` lists the ids a `/v2` build of the same rows, or of a cut of them without party totals, would get under the dataset's other ids. The run withdraws them too, so `/v2` refuses the rows after a [lift](#correct-the-source-and-lift-the-block) under every id.

`standing_versions` lists each version of `/api` or `/v2` that can hold the withdrawn figures and that the run does not close, with how. Each stays served, since it has files and derived versions of its own. `next` has the command that takes it down, and the run exits 4 until each is down.

| `standing_versions` | The version |
| --- | --- |
| `same_rows` | has the withdrawn rows, under any dataset. Each row names its source, so they are the same figures |
| `cut` | has the rows of a recorded cut of the withdrawn version, or of a recorded grouping that selects some of its rows |
| `uncut_base` | is the version that the withdrawn one, or one with its rows, was cut from |
| `equal_digest` | shares the digest of a withdrawn version, but that does not show that it has the same figures: one of the two is a grouping, a derived version or an analysis, or no record says that the rows are there and name their provenance |
| `other_party_totals` | is of the dataset that differs only in keeping or leaving out the party totals |
| `not_compared:digest` | is of the same dataset, and either it or the withdrawn version is an old record with no digest of its rows |
| `not_compared:base` | groups or cuts a version with no digest, or with no record |
| `not_compared:version` | is of the same dataset, but the row of the withdrawn version is gone and no digest leads to it |
| `not_compared:dataset` | is the withdrawn `/v2` version itself: no row names its dataset, so no `/api` version was looked for |
| `not_searched:digest` | is one the run closes: no digest of its rows is recorded, so other datasets with equal rows could not be looked for. One entry stands for every such version of its dataset, and `versions_not_searched` counts them |
| `some_rows` | has at least one of the withdrawn rows among its own. A rebuild of the same dataset usually has most of them |
| `not_compared:rows` | is of the same dataset, has equal rows, or is public and can have some of them, but its rows or the withdrawn ones could not be read, or it has another value for the variable, places and period of a withdrawn row, which can be the withdrawn figure in another form. `not_compared` on its own line [says which](#versions-with-some-of-the-withdrawn-rows). A repeat finds the withdrawn files overwritten, so it names every such version here |
| `not_compared:record` | is named by something public, and no store has a record of it |
| `not_compared:sums` | has none of the withdrawn rows, but rows cannot clear it. It is a grouping, a cut, a derived version or an analysis, the withdrawn version was made from it, or the withdrawn version is itself made of others and its base stands. A sum can hold a figure that no row shows |

Some of these can be sound. A version with the other party totals has the same figures by country, but nothing recorded says whether they are the withdrawn ones. One that is `not_compared` may have other rows, and one with `some_rows` may share only figures that were right. One with an `equal_digest` can be sound too, since the same sum can come from sound inputs and a version whose rows no record describes can be empty, as every empty one has the same digest. An empty version of another dataset is not named. A version of the dataset, or one its definition can have, that has the same rows is closed for good also when the reason was that rows were missing, for example the twin that rightly leaves out the party totals. For `not_searched:digest`, look for other datasets with the figures by hand. Read each. If it holds the withdrawn figures, take it down. If it is sound, add `--accept-standing` with its id exactly as `standing_versions` gives it, once for each such version. For a long list, give the id of the dataset alone: that accepts every version of it that the run names and that can be sound, so read them all first. It does not accept `not_searched:digest`, which has to be given by its own id. The next command has those versions in place of the dataset id, so it accepts none that a later run finds. `next` gives the option with the dataset id for each dataset with several such versions, with how many it accepts, how many of them nobody compared, and how many have other values for withdrawn rows. An analysis is accepted as `ops_...@ocv_...`, as it is listed. A version named by its `cv_` alone goes by the id of its `/v2` dataset. The run's line records each accepted version in `standing_accepted`, also when you gave the dataset, and it no longer gives exit 4. The option has no effect on the other kinds, and nothing stores it, so give it again on each repeat. `versions_not_compared` counts those that no comparison cleared, the accepted ones included. A version leaves the list only when it has no row for the same subject as a withdrawn one. `versions_compared_clean` counts such versions and `versions_cleared` names them. Each has to be made of no other version, to be compared to the end with each withdrawn version that is made of no other, and to have no row for the variable, places and period of a withdrawn row, whatever its unit, measurement method, provenance and value. So every rebuild that still covers the withdrawn figures is listed once, a corrected one included, and a long list is no fault. `versions_with_other_values` gives how many rows each listed version has for those subjects with other values. They can be corrected figures, or the withdrawn ones converted, rounded or rescaled, so read them before you accept the version. A version that is `other_party_totals` or `equal_digest` stays listed, since rows do not settle these. A repeat after a lift names versions built from the corrected source too. The `command` of the `datasets_takedown_unfinished` line accepts what you gave and the versions in `versions_cleared`, since a repeat cannot compare their rows with files that are overwritten. It leaves out the rest: add each once you have read it.

A takedown made by an image without this step left such versions standing. Repeat its command once, with `--serving`, and the run revokes them and purges their copies at the edge. Repeat it also when a rebuild has revoked one already, since only the takedown purges: the edge can keep a file of a pinned version for a year, and a browser for an hour. Until then `/api` goes on answering with a version that stands, by the dataset's id too, for up to 14 days after it was built, while each rebuild of the same rows is refused. A repeat revokes only what is still open, which its dry run lists in `would_revoke`, and exits 0 when nothing else is owed.

A new grouping of a version with no digest is not refused after the lift, unless the version itself is revoked. This read lists those of a dataset, under each of its `spec_` ids:

```sql
SELECT subject_id, content_version, recorded_at FROM datasets.version_record
WHERE subject_id = ANY(ARRAY['spec_...']) AND frame_sha256 IS NULL AND base_content_version IS NULL
ORDER BY recorded_at DESC;
```

Compare each with the withdrawn rows by hand, and take down one that holds them by its own address, [as below](#a-version-behind-api).

Read `live_slots_unscheduled` on the `datasets_takedown_planned` line before the run. It counts the live share slots that a component pass could move to newer, clean data, and that a takedown would withdraw for good because `DFO_V2_COMPONENT_WRITES` is off on the maintenance job. While it is above 0 the run refuses, writes nothing, and exits 1. Turn component writes on first and repeat the dry run, or add `--withdraw-live-slots` to accept the loss of those slots. When the withdrawal is urgent, use the flag at once. It also lets the run go on when the slots cannot be counted (`live_slots_unread`). If they still cannot be read when the run comes to withdraw components, they stay up, `failed_component_withdrawals` names them, and their `/v2` addresses answer 410. Correct the cause and repeat the command until it reads them. The command that `recover` prints for an unfinished takedown leaves the flag out, so the run asks for it again.

Read `live_slots_lost` beside it. It counts the live slots that no component pass can move, most often because the version is the latest of its dataset. A takedown withdraws them for good, with component writes on or off, and does not refuse. To keep them, publish the corrected version first, when the incident allows the wait, and repeat the dry run: the slots that can move to it leave this count. A 0 in `live_slots_unscheduled` alone does not mean that every live slot is kept.

Read `live_slots_waiting` on the `datasets_takedown_planned` line, and on the `datasets_version_taken_down` line of the run. It names the live slots that an earlier takedown left to move to a version this one withdraws. They answer 410 until the dataset has a newer version. The takedown blocks the dataset, so it builds again only once you [lift the block](#correct-the-source-and-lift-the-block). After taking down a head, lift the block and let the dataset build before you repeat an earlier takedown that `recover` names, since a repeat before that withdraws the slots for good. The slots do not change the exit code. When they cannot be read, the field is null and `live_slots_waiting_unread` names the error.

The `datasets_takedown_planned` line lists the versions the run would withdraw and counts the shares that show them, and the `datasets_takedown_shares` lines name the shares. `cards` lose stored cards, `whole` answer as withdrawn, `slots` show the version in a slot, and `text` show a notice in place of the assistant's words or lose a share title copied from a withdrawn card, or the title or note a person gave a card in a slot. `computed` names the shares that show an `ocv_` frame an analysis computed from the version. A card on such a frame is withheld as one on the version is.

One list is served as before and needs a person. Each `unnamed` share has a card the takedown cannot withhold: a stored card that names no version, or an `ocv_` frame whose inputs are not recorded. A share with such a frame has a `datasets_takedown_share_still_public` line of its own, with its id, the frames and the command that removes it. Anyone with the link of an `unnamed` share reads its rows, so read each one, and remove it with `datasets-maintenance take-down-share SHARE_ID` if it shows the withdrawn data. The run exits 4 while any is left. To leave some as they are, add `--accept-unnamed N` with the exact count the line gives. The flag accepts a count and not a list, and most `unnamed` shares are the same for every takedown until someone settles them, so read the ids on the `datasets_takedown_shares` lines of this run before you give it. The log names each accepted share.

On an image with this protection, a share read withholds the withdrawn data from the moment of the withdrawal, and the rows stay in the Presentation database. When a share loses a card, or once showed a card on the version that a change replaced or removed, in a slot or in the page, a notice replaces each reply, activity summary and note the assistant wrote in it, each suggestion the person clicked, and the names of the steps that made cards. An answer that never made a card has no tie to a version, so its text stays and no list names it. A title or note that a person gave a card goes with the card. It also goes when the card is in a slot that showed the version once and shows clean data now. The title of a share of one card (`kind` `card`) is a copy of the card's, so it goes with the card too, and the share then has no title. A live share that was given more cards is a `canvas` one, and loses its title when that is, word for word, the title of a withdrawn card it was ever given. The page of either share under `/v2` loses the title as well. A live slot that has moved to clean data drops the title of a card written on the withdrawn version, at its `/v2` and its `/api` address, also after someone changed in v2 what it draws. A title that someone changed in v2 stays, so read it. The page's own title, the person's questions and their text cards are served as typed. Read those in the named shares, and remove a share whose words must go.

A Library page whose every data card is withdrawn shows none of its text. A page with a card that still stands keeps the editor's text, which can state the figure, and cites the withdrawn card by its sources, without its title. The run cannot tell a Library page from another share, because only the website's database records which is which. To find them, look up the share ids and page ids the run names in the `share_id` column of the website's `library_artifact` table, and read each page found. Open each page found in the Library's admin. Withdraw it when all its data is gone, or edit its text when a card still stands. Until then /library and the sitemap show its title.

The `datasets_takedown_old_cards` lines name the old cards (`cmp_`) that draw on the versions and are not withdrawn, and `old_cards` counts them. A card with a v2 component goes when that component is withdrawn. One with none goes when `datasets-maintenance admin map-components --drain` runs after the takedown. `old_cards_closed` counts the cards on a version behind `/api` that no v2 version replaces: they refuse as soon as that version is revoked and need no step. The counts do not change the exit code. When the cards cannot be read, `old_cards_unread` names the error and the run exits 1.

## Check the other versions

The dry run and the run both make two searches. The first finds the versions tied to the withdrawn one by dataset, by equal rows or by derivation. The second finds [versions with some of its rows](#versions-with-some-of-the-withdrawn-rows). `other_versions_result` on the run's own line sums up both, and `other_versions_searched` says what they cover. It says that the searches found nothing only when both ran to their end and named nothing, the rows of every withdrawn version were read, and every share names the versions it shows. It also counts the public versions that were not compared because their records name other variables only, and it always ends with [what no run finds](#recover-an-interrupted-run). Otherwise it says what is missing: an `unnamed` share may show the withdrawn rows, and no search can tell. `other_versions` counts the first search alone, so 0 there does not mean that the values are gone.

Each version of the first search gets a `datasets_takedown_other_version` line with its id (`other_version`), its dataset, the reason in `why`, and counts of the `shares`, `live_slots` and `components` that draw on it. `withdrawn_rows_in_it` says how many of the withdrawn rows are among its `rows`. A null or 0 there with a reason in `not_compared` settles nothing, and the [next section](#versions-with-some-of-the-withdrawn-rows) lists the reasons. The `datasets_takedown_other_version_draws` lines give their ids. A live slot reads `SHARE_ID:SLOT`.

| `why` | The version |
| --- | --- |
| `input` | is one the version taken down was built from. The run leaves it in place, and `still_served` is true until it expires |
| `same_dataset` | belongs to the same dataset, under its v2 id or a v1 id |
| `equal_rows` | belongs to another dataset and has equal rows. `standing_versions` lists it too, and it gives exit 4 until it is taken down. Only one listed there as `equal_digest` can be accepted |
| `derived` | is derived from, groups or cuts a version of the same dataset or with equal rows |
| `named_by_share` | has no stored row, but a share names it beside the dataset and may still hold its values |

`same_rows` is true when the rows equal those of a version being taken down, false when they differ, and null when a digest is missing. Versions whose rows differ can still hold some of the withdrawn rows, as `withdrawn_rows_in_it` says.

Read the counts on the run's own line before you rely on the list:

- `other_versions` is 0 only when every part of the first search ran to its end and found none. It is null when any part is missing, and the fields below say which. `other_versions_found` counts what was found either way.
- `other_versions_unread` names the error when the whole search failed.
- `other_version_draws_unread` means the versions are listed but what draws on them could not be read. This and `other_versions_unread` exit 1. Correct the cause and rerun.
- `other_versions_incomplete` names each search that did not finish, with `timed_out` after its limit, 20 seconds unless `--search-limit` gives more, or the error. `equal_rows` looks for v2 versions with equal rows, `equal_frames` for v1 records and analysis frames with an equal frame digest, and `derived` for v2 versions derived from those listed. The takedown itself is done, and the run exits 4. Rerun with a longer limit, such as `--search-limit 120`, and keep the incident open until the field is gone or the missing part is checked by hand.
- `other_versions_cut` is true when more were found than listed (`other_versions_listed`). Versions still drawn on come first. A version you take down leaves the list, so rerun to see the next ones.
- `other_versions_unsearched` names versions with no record of their dataset, so nothing was searched for them. Take the dataset from the incident record and check it by hand.
- `other_versions_no_rows_digest` names versions with no recorded digest, so equal rows under another dataset could not be found.

For each version listed, compare its values with the withdrawn ones and choose:

- If it must go, dry-run `admin takedown` on it, then take it down. Its own dry run names what that would reach.
- If the version is sound but a share still shows the withdrawn values, remove the share with `datasets-maintenance take-down-share SHARE_ID`.
- `command` on its line is the dry run to start with, with the reason, operator and serving commit of this run. A version that only `/api` serves is named as `DATASET@VERSION` there, and [closes the same way](#a-version-behind-api). `command` is null for an analysis (`ocv_`), which closes with a version it was computed from, and for a version with no stored row (`named_by_share`), which `admin takedown` refuses. Remove the shares such a version lists, and [withdraw](withdraw.md) its `comp_` components. A `cmp_` id has no v2 component yet, so run `datasets-maintenance admin map-components --drain` first and rerun the dry run for its `comp_` id.
- A line with `other_version` null and `drawn_by` `computed` names shares that show an analysis frame computed from a listed version. The listed version is not withdrawn, so their slots and their stored cards all still answer. Read each one.
- If it can stay, record the reason with the incident. A version in `standing_versions` keeps the exit code at 4 until you take it down or accept it. Any other version left in place does not change the exit code.

### A version behind `/api`

A version of `/api` that `/v2` does not hold is taken down by its dataset and version together, since two datasets with equal rows have the same version id:

```sh
VERSION=spec_...@cv_...
```

The steps are the same, the dry run first. The run revokes every version of the dataset with those rows, under any of the dataset's ids, and every grouping and cut of them, and blocks the dataset. Name a grouping or a cut and the run takes down the version it was made from, which `base_version` names, since the figures stay public while that one stands. Versions of other datasets with equal rows stay, each in `standing_versions` and on a line with its `command`, and so do the analyses of those datasets. An analysis closes with the datasets its stored recipe names. One whose recipe is missing, leaves out a dataset or a version, or names an id with no record of the version closes with every dataset that has the version.

The run refuses, writes nothing and exits 1 in three cases: no record of the pair, `--replaced-by`, which `/api` has no place to show, and a version of `/v2` with the same rows that still stands. In the last case `next` has the command that takes down the `/v2` version, and the `/api` versions with it.

`state` is `revoked` on the run's own line. The run overwrites no file and withdraws no component, since none can draw on such a version. The run also withdraws the ids a `/v2` build of the same rows would get, which `refused_in_v2` lists. So after a [lift](#correct-the-source-and-lift-the-block) neither `/api` nor `/v2` publishes these rows in this dataset again, nor a cut of them without party totals. The reverse has a limit: after a takedown of a `/v2` version without party totals, a build that keeps the totals is not refused, since it holds other rows. An old record with no digest gives no such id: `refused_in_v2` is empty and `base_rows_sha256` is null. Lift the block then only once the source is corrected, because nothing else keeps `/v2` from building the rows again.

`dataset_ids` lists every id the dataset has or can have, with what the run does there. `blocked` is an id of the dataset itself: no build of it publishes. `rows refused` is an id the definition would have if it read another source. That can be a sound dataset, so it is not blocked, and only the withdrawn rows are refused under it. A version that stands and can hold the figures is in [`standing_versions`](#check-the-target).

A `datasets_takedown_not_covered` line names a v1 id whose `/v2` id cannot be worked out, and `uncovered_in_v2` gives each with its reason. The takedown on `/api` is complete, but a `/v2` build of the same question is not refused. No block covers that question on `/v2`, and the run cannot list the versions there, since the id of their dataset is what it could not work out. Correct the source first where you can: a question that has no version on `/v2` yet publishes one when it is asked for, with the withdrawn figures while the source has them, and that version then has to be taken down too. For `placement_error`, the stored definition of the v1 id has the question. For `no_definition` none is stored, so take the question from the incident record, or from the share or page that shows the version. Find the dataset of the question on `/v2` and read every version that `GET /v2/datasets/DATASET/versions` lists. The version that answers is only the latest, and an older one can have the withdrawn figures. Take down each that has them. Then add `--accept-uncovered` with the v1 id, once for each. The run exits 4 until every one is accepted, and `uncovered_accepted` lists those that are.

### Files that stay

A file of an `/api` version stays in its bucket after either form of the command, since a version of another dataset can use the same object. Every address of the service refuses it from the moment of the run. A signed download address handed out just before works for five minutes at most. The working copy goes with the bucket's retention, and the pinned copy stays for good.

Each `datasets_takedown_files_left` line names the objects, and `api_files_left` counts them. To close a signed address at once, or to remove the bytes, delete the objects on the lines where `linked_elsewhere` is false:

```sh
gcloud storage rm "gs://BUCKET/OBJECT"
```

Leave an object where `linked_elsewhere` is true, because a version that is still served needs it. Soft delete keeps the bytes of a deleted object for the bucket's period. After a [lift](#correct-the-source-and-lift-the-block), a build that still finds the withdrawn rows writes the object back, so lift only once the corrected release is served, or delete the object again after each build that answers 410, by the `datasets_takedown_files_left` line that build writes.

### Versions with some of the withdrawn rows

A version of another dataset can hold the withdrawn rows beside good ones: nine rows for Kenya can sit unchanged in a table of Kenya and Uganda. Nothing recorded ties the two, so the run compares rows. It looks at the versions that a share, a live slot, a component page or an old card shows, and takes those that share a variable with the withdrawn version, those whose record names no variable, and every other version held by a share or component already named. A v1 version id is the digest of its rows, so two datasets can have the same one. The second then has a line here, and its `shares` count every share that shows the id, under either dataset. A share that shows the id under a dataset the service has no record of is found by the id alone, and no line names that dataset. A row counts when its variable, places, period, unit, measurement method, provenance and value are all equal.

Each version named has a `datasets_takedown_overlap` line, and `datasets_takedown_overlap_draws` lines give the ids that show it.

| `overlap` | Meaning |
| --- | --- |
| `overlaps` | `withdrawn_rows_in_it` of the withdrawn rows are among its `rows`. `withdrawn_rows` on the run's own line is the total, over every version withdrawn |
| `may_overlap` | the comparison did not clear it, and `not_compared` says why |

`not_compared` is one of these, or the type of an error:

- `withdrawn_rows_unread`: rows of a withdrawn version could not be read. A rerun after a finished run always says this, because that run overwrote them. Use the kept dry run.
- `no_record`, `no_file`, `file_unreadable`: the version has no stored row, no stored table, or one that does not read. A share can still hold its values.
- `size_limit`, `row_limit`: the table is over 16 MiB or 250,000 rows.
- `version_limit`, `time_limit`: 200 versions were compared, or two minutes passed. A repeat skips each version it is told to accept, so it reaches the next ones. For a `/v2` takedown only a repeated dry run does, since the run overwrites the withdrawn files. Those of the first search that something public shows are compared first, then those held beside a version already named. Those of the first search that nothing public shows come last.
- `different_columns`: no row is equal, but its table describes places by other columns than a withdrawn table.
- `same_series_and_period`: no row is equal, but `other_values_in_it` of its rows have the variable, places and period of a withdrawn row with another value, unit, measurement method or provenance. A row can be a corrected figure, or the withdrawn one converted, rounded or rescaled. The run does not say which.
- `made_of_others`: no row is equal, but the version is `not_compared:sums`.
- `accepted`: `--accept-standing` names the version, so its rows were not read again.

On the run's own line, `overlaps` and `may_overlap` give the full totals, `overlaps_listed` how many have a line, at most 1,000, and `overlaps_cut` whether some have none. `overlaps_compared` counts the versions whose rows were compared, and `overlaps_other_variables` the public ones left out because they record other variables only. `overlaps_unread` means the public versions could not be read, and exits 1. `withdrawn_rows_unread` names each withdrawn version whose rows are missing from the comparison. The search does not see a withdrawn figure under another variable, another place code or another spelling of the period.

Look at each version named and decide on it by itself. While it is served, `/api/datasets/DATASET/VERSION/observations` gives its rows. A version with the withdrawn values next to good data leaves three choices:

- Take the version down too. The withdrawn values stop being served everywhere it is used, and so does the good data in it, along with every card, share card and download drawn on it and every version derived from it. Nothing brings it back. Choose this when the values must not be public.
- Remove only the shares and components listed, with `datasets-maintenance take-down-share SHARE_ID` and [component withdrawal](withdraw.md). The good data stays served, and so do the withdrawn values, at the version's own address and in anything made from it later.
- Leave it, and record why. Every value stays public. Choose this when the version was withdrawn for a reason that does not touch these rows.

A live slot on the withdrawn version can move to another version after the run. Rerun the same command once live cards have refreshed, and check the list again.

## Correct the source and lift the block

While a dataset is blocked, a request that would build it, build a dataset derived from it, or rebuild one of its versions answers 410 before any graph read, and queues no job. The code is `version_withdrawn`, and the answer names the version taken down, with no link to a replacement. When the request names the withdrawn version itself, to rebuild it or as a fixed input of a definition, and that version was replaced, the code is `version_replaced` and the answer links to the replacement.

Versions that were not withdrawn wait for the lift too when they need a build: one that lost a file, and an expired one that a reader cites. Their 410 then names the version taken down, which is another version than the one asked for.

A build that began before the takedown ends with the same refusal. Versions published before and not withdrawn are served until they expire. The run's `datasets_version_taken_down` line reports the state in four fields:

- `blocked_datasets` names the datasets that are blocked.
- `open_datasets` names those with no block that stands under any of their ids, because the takedown ran with `--source-corrected` or a block was lifted. The field does not look at inputs: a derived dataset listed here still answers 410 while a dataset it is derived from is blocked. Lift that block too, once its source is corrected.
- `versions_without_dataset` names versions with no record of their dataset, so nothing could be blocked for them, and the line is a `WARNING`. Take the dataset from the incident record and check it by hand.
- `block_limits` states what a block does not cover.

`admin migrate-pins` and `admin backfill-cited-frames` import old frames, and a corrected source does not correct an old frame. So they refuse a frame of any dataset that has a block, one that stands or a lifted one, `--source-corrected` included. They report the pin or pair as `dataset_blocked` and go on with the rest, and exit 1 while one is left. Run either with `--dry-run` first. It writes one line for each, `datasets_pin_unmigrated` or `datasets_cited_frame_skipped`, with the pair in `subject_id` and `content_version`, its `dataset`, and `blocked_by`, which lists every version taken down that blocks it, each with its `dataset`, `version` and `block`, `stands` or `lifted`.

Compare the values of each frame with those of every version in `blocked_by`. If the frame holds none of them, name it on the next run, once per frame, by the `subject_id` and `content_version` of its line. The `dataset` and the versions in `blocked_by` are other ids, and the flag does not take them.

```sh
datasets-maintenance admin migrate-pins --accept-blocked "$SUBJECT_ID@$CONTENT_VERSION=$REASON"
```

`backfill-cited-frames` takes the same flag. An acceptance holds only for the versions that the last dry run listed. After another takedown, run `--dry-run` again and compare again before you repeat the command. Each frame taken gets a `datasets_blocked_import_accepted` line with the same `blocked_by`. An entry that matched no refused frame gets `datasets_blocked_import_accept_unmatched`: check its two ids. If the frame holds a withdrawn value, leave it out and settle what cites it.

The dry run lists the datasets it `would_block`. A repeat of the command leaves an existing block as it is, lifted or not.

If the source is corrected before the takedown, add `--source-corrected`. The datasets then stay open, and only a build that began before the takedown is refused. `--replaced-by` sends readers to another version and does not state that the source is corrected, so the block is set with it too.

Lift only once the corrected release is the one served. Builds keep what they read from the graph under the served release, so a build after an earlier lift can read the old figures again. Then preview the lift and apply it:

```sh
datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON"
datasets-maintenance admin lift-block "$DATASET" --by "$OPERATOR" --reason "$REASON" --apply
```

The first command writes nothing. Its `datasets_block_lift_planned` line lists each block with the version it was set for, who set it and when, and the blocks that takedowns of this dataset put on derived datasets, which are lifted with it. The blocks of a v1 dataset and of the `/v2` ids its definition imports to are lifted together, whichever of them you name. `next_build` compares the sources the withdrawn version read with the release the job reads:

| `next_build` | A build now |
| --- | --- |
| `same_withdrawn_version` | makes the withdrawn version again and is refused, because every source has the same revision |
| `source_changed` | reads another revision of a source. This does not prove that the figures are gone, so check the graph |
| `not_known` | cannot be predicted: a source has no release revision, the version's row is gone, the dataset is derived, or no release could be read (`release_unread`) |

`still_refused_by` names a block on a dataset this one is derived from, which needs its own lift. After `--apply` the next `/v2` request builds the dataset, and `/api` needs the `POST` described below. The withdrawn versions keep answering 410. The command exits 1 when the dataset has no block.

Through `/api`, a build after the lift that finds the withdrawn rows again stores them as revoked, and the dataset answers 410 from the store for the next 15 minutes without another build. Each such build writes its files to the bucket again, and a `datasets_takedown_files_left` line of the service names them. After every lift, send `POST /api/datasets` for the dataset and confirm that it answers 200. A 202 means the build is running, so ask again. If it answers 410, post again 15 minutes later: the first `POST` more than 15 minutes after the last build builds again, whether or not the source's date has changed. So a correction shows at the latest 15 minutes after it is in the graph, a new grouping included. While the graph still has the withdrawn rows, that is at most one build in 15 minutes for each instance of the service. A build that fails starts the same 15 minutes, except where the graph has imported the dataset's data again since the last build, when each `POST` tries again. Otherwise a source that is down is asked once in that time: the `POST` that started the build answers with the failure, and the next ones answer 410. A dataset whose variables and sources are all DFO's own is also built by any other request, once a new graph release has imported its data again. Until then, and for every other dataset at any time, a read by its id and an analysis with `latest: "stored"` do not check the source, and without the `POST` they can answer 410 until the last build is 14 days old. A dataset that serves corrected rows answers 410 again when a later build finds the withdrawn rows.

`/v2` keeps the same promise. After a build that found the withdrawn rows again, or one that failed, `POST /v2/datasets/{ds}/versions` answers 410 for 15 minutes, and the first one after that builds again, whatever the graph release and the age of the last build. A new release that gives a source of the dataset another revision makes a build due at once, except in the 15 minutes after a failed one.

A `/v2` grouping or analysis that was itself taken down, while the version it was computed from stands, can come back behind `/api` as an analysis (`ops_`, `ocv_`) after the lift, so take down the version it was computed from as well when its figures must stay closed.

A version withdrawn with no block on its dataset gets one when its takedown is run again.

## Run and verify

```sh
datasets-maintenance admin takedown "$VERSION" --by "$OPERATOR" --reason "$REASON" --serving "${SERVING:?}"
```

For a correction add `--replaced-by "$REPLACEMENT"`. Retain the job execution id, arguments and `datasets_version_taken_down` record, with the `blocked_datasets` it names. Check descendants, revoked pairs, failed writes, affected components and pages, purge tags and the dataset tag count. Review any soft-deleted pinned objects under the incident's retention requirements.

Require exit 0 and `state=purged`. Confirm that the origin refuses reads of the original and derived versions, including downloads, with 410. Check the replacement link when present. An analysis frame computed from the version, or from another analysis of it, answers 410 at its own `/api/datasets` addresses, and 404 with cause `revoked` where Presentation shows it. A download link signed before the takedown works for up to five minutes. A browser or proxy that read a version's description before the takedown can show it for up to 60 seconds. A takedown withdraws the whole card, including a later clean revision, because earlier drawings remain addressable. A live share slot is the exception: one that showed the version before and shows a clean version now stays up, and its earlier revision gives no rows: the JSON read has no `payload` and the CSV read answers 410. A slot that still shows the version under `/v2` while its dataset has a newer, clean head stays up as well. `components_moving` names it, a component pass job moves it, and its `/v2` address answers 410 until then. This needs `DFO_V2_COMPONENT_WRITES=true` on the maintenance job, and without it the takedown withdraws the slot. If the job ends without moving it, `recover` names the takedown as unfinished. The repeated command withdraws the slot when the job completed, since the card cannot be drawn on the head, and queues the job again when it failed. A slot whose job fails every time stays at 410 until you [withdraw it](withdraw.md). To republish a clean drawing, verify its sources and create a new card. Expect 410 for public cards and for the owner of a private card. Other readers see 404 for private cards. Check the [withdrawal record](withdraw.md) for each affected ID. An expanded page must still open with the removed item represented by its id. A takedown can stop the reference gate, and dfo-ai's deploy with it: a card or live slot on the version, or on an analysis computed from it, is `artifact_missing` in the gate's list until the card is replaced or its frame is accepted there ([Recipe migration to schema version 2](README.md#recipe-migration-to-schema-version-2)). Verify the [cached paths](purge.md) separately.

Search follows a takedown within 30 seconds. While the taken-down version is the latest one of its dataset, every answer that names the dataset, on `/api` and `/v2`, states what was asked and shows no value, count or year from the data, with the warning `observations_withdrawn`. The figures return when a clean version becomes the latest. Search reads the list of withdrawn datasets from the dataset store. If that read fails, each instance keeps its last list for up to 10 minutes and logs `withdrawn_datasets_read_failed`, so look for that line before you rely on the 30 seconds. Once reads have failed for 2 minutes, each failed one also logs `withdrawn_datasets_stale` at ERROR, with `failing_s`, the seconds since the first failure, and `figures_shown`, which is false once the figures are gone. The alert reads that line: check the dataset store and its connections before the 10 minutes are up. After 10 minutes, or on an instance with no list that cannot read one within two seconds, every answer leaves its figures out with the warning `withdrawal_check_failed`. A part whose figures could not be taken out cleanly goes out with its status and definition alone, and Search logs `withholding_failed` at ERROR. A new live search share over the withdrawn version is refused. An instance started without `DATASET_STORE_RUNTIME_DB_USER` checks nothing and logs `withdrawn_datasets_unchecked` once at start. A dataset whose block stands stays without figures after the daily delete removes its withdrawn version, until the block is lifted or a clean version becomes the latest.

The 30 seconds cover new answers only. Neither API lets a cache keep an answer, but the website keeps some copies longer:

| Copy | Kept for |
| --- | --- |
| Cards on share pages, embeds, and Library pages | Checked with the API on every view. Up to 1 hour while the API does not answer |
| Preview picture of a Library page | 300 seconds in a browser |
| File of a kept version | 1 hour in a browser, 1 year at the edge |
| File of a working version | 1 minute in a browser, 5 minutes at the edge |
| Current data of a dataset | 1 minute in a browser and at the edge |
| List of a dataset's versions | 5 minutes |
| `/v2` page of a dataset's options, with years and rows | 1 minute at the edge |

In production, with `DFO_TAKEDOWN_COMPONENTS` on, the takedown run purges the edge copies of a version by its `cv_` tag. v2 has no edge, so only the browser times apply there. A copy in a reader's browser stays until its time is up.

Check the website by hand for each share the run names. A Library page asks the API about its cards on every view, so a withdrawn card is gone at the next one. While the API does not answer, the page can draw a copy read up to an hour before. A browser can keep a preview picture for 300 seconds. Open the share page and its embed after the run, and confirm that neither shows a withdrawn number. A page whose data was corrected shows again at the next view. While the API does not answer, it can stay withdrawn for up to an hour.

## Finish a takedown run with components off

A run that leaves anything undone ends with a `datasets_takedown_unfinished` line. `done` counts what the run did, and `not_done` counts what it left, the shares still public and the old cards included. `next` gives the steps, and `command` is the exact command to repeat. The line says nothing about what it did not count. While `DFO_TAKEDOWN_COMPONENTS` is off, every takedown is unfinished, even when no page shows the data. The components that draw on the version are not withdrawn, and copies cached at the edge are not purged. The run exits 4 while such a component is left. With none left it can exit 0, and in production the edge copies still need the repeat. On v2 the line names the edge copies too, though there are none.

`admin withdraw` does nothing under that setting. It exits 1, and its `datasets_maintenance_failed` line has `hidden`, `not_done`, `next` and `command`. Nothing records the refusal, so keep the command with the incident.

`recover` names each takedown with components left on a `datasets_takedowns_unfinished` line, with the command that finishes it. The command queues a failed component pass again. A live slot that waits for a head withdrawn since is lost if the command runs before the dataset's next build, so [lift the block](#correct-the-source-and-lift-the-block) and let the dataset build first. The line is an `ERROR` once the withdrawal is more than 24 hours old, and the exit code of `recover` does not change. The command has no `--accept-unnamed`, because no store keeps that count: the run asks for it again and exits 4 until it is given. `recover` does not name a takedown with nothing left but one of these, so check the last line of the run for them:

- a skipped edge purge, in production
- a page that draws on the version, since a takedown withdraws no page
- an old card with no v2 component
- a share that is still public

`unfinished_takedowns` on the `datasets_recovered` line reads `not checked` when the job has no Presentation database user or the search failed.

Turn components on, repeat each command, and require exit 0. Close the incident after that.

## Recover an interrupted run

Exit 0 means that the run knows of no version left that can hold the withdrawn figures, apart from those you accepted. The run cannot find the versions below, so `standing_versions` leaves them out. If you know the question that was asked, look for its dataset and take such a version down by its own id, or on `/api` [by its own address](#a-version-behind-api):

- a version of a dataset that no stored row binds to the withdrawn one, when it is an old record with no digest whose id an older rule made
- a version with the same figures that an older writer stored in another form, so that its digest differs
- a version of another dataset with only some of the rows, when nothing public shows it
- a version that has the withdrawn figure under a renamed variable, another place code or another spelling of the period, since rows are compared by these. The run can count such a version in `versions_compared_clean`
- an analysis recorded with no digest, when its recipe names none of the versions the run closes
- a version with the party totals of a dataset that no stored row binds, after a takedown of the `/v2` version without them, when no cut of it was recorded, or when its cut is an old record with no digest whose id an older rule made
- any other version that has the same rows but for the party totals, when no dataset recorded a cut that ties the two. A `/v2` version of the same question and the same source is still named, as `other_party_totals`

Exit 4 means every version is purged and something is left for a person: components with component takedown off, `unnamed` shares, or a version that can hold the withdrawn figures or shares the digest of a withdrawn one (`standing_versions`), which stays served until you take it down or, when it can be sound, accept it, or a v1 id whose `/v2` id cannot be worked out (`uncovered_in_v2`) until you accept it, or a search that was cut short (`other_versions_incomplete`). Exit 3 means the final check still found a live object. A run stopped after the withdrawal and before it overwrote the files leaves the versions answering 410 and their files in the buckets. `recover` names them on a `datasets_withdrawals_unpurged` line and overwrites nothing. Repeat the command: it compares the rows of the files that are left, then overwrites them. Repeat a `DATASET@VERSION` run that stopped with its own command. `recover` does not name it as such: it names at most the `/v2` ids of the rows, and the command for one of those purges no `/api` copy at the edge. An error after the withdrawal is written leaves no `datasets_version_taken_down` line. Repeat the command then too, and its line lists the versions the first run revoked under `already_revoked`. Exit 1 can mean a refusal, a timeout or partial work, shares or old cards that could not be read (`shares_unread`, `old_cards_unread`), or other versions, what draws on them or the public versions to compare that could not be read (`other_versions_unread`, `other_version_draws_unread`, `overlaps_unread`). Exit 1 comes before exits 3 and 4, so read `state` and `withdrawing` to learn whether the takedown itself finished: `state` is `purged` and `withdrawing` is empty when it did. Check `waited_on`, failed object writes and component or purge errors. Correct the cause and rerun with the original arguments. Recheck all affected ids, including those already withdrawn. A `not_covered` field, an `other_versions_incomplete` field or, in production, a skipped purge leaves the incident open.
