# E2 Rebuild determinism

## Verdict

`holds with a change`. Today's content version hashes the frame's canonical row document and nothing else. Every one of 13 fixture definitions kept its content version across same-input rebuilds, hash seeds, upstream row and facet order, a new release id and graph revision, edited labels and four pyarrow versions. One input that is neither the definition nor upstream data decides which rows a build reads. The wall clock ends an open-ended window (`"to":null`, the design's own example), and setting the year back moved 13 of 13 content versions. The clock is cheap to remove for rebuilds, because the build already takes the year as a parameter and already records it. The promise of "the same bytes" is false for the files, because the Parquet footer names the pyarrow version and the CSV carries labels. The contract should promise the same `cv_` and the same rows.

## The claim

05 section 5, Retention item 5: "A rebuild from unchanged upstream data returns the same `cv_` and the same bytes, so most old links recover with one call." 06 section 5 item 6 repeats it. 05 section 5, Version: "The id is `cv_` plus 32 hex of SHA-256 over the dataset id and the canonical bytes" and "Labels and units are frozen at build, so the bytes never change with a release." The 30-day expiry of unkept versions (Retention item 1) is acceptable only if this holds.

Fails if (plan, E2): (a) any input to the content hash is not a function of the definition, the release and the upstream bytes, or (b) any fixture definition built twice from the same recorded inputs gives different content versions. The task narrows (a) to the definition and the upstream bytes.

## Method

Read the hash path and the writers:
- `packages/dfo-data-tools/src/materialise/content_version.py`, `formats.py`, `finish.py` and `window.py`
- the installed `dfo_frame_grammar` 1.3.0
- `src/datasets_api/adapter.py`
- `packages/dfo-analysis-engine/src/dfo_analysis_engine/identity.py` and `calls.py`

Built every case of `tests/observations/test_mint_live_parity.py` through `POST /api/datasets`, the offline build path in `../eval-replay/seams.md`, with no source or test edits.
- `e2_plugin.py` replaces the test module's `_mint_and_read_frozen` with a copy that builds each definition twice per process over new stores and a new graph double.
- For each build it records the content version, every stored object's SHA-256, the Parquet footer and the mint response.
- Each variation is set by one environment variable.
- In all: 12 runs of 13 definitions with 2 builds each, 312 builds.
- 13 definitions is every case the harness has: 12 hand-built upstreams and 1 recorded from the dev graph (`Count_Person_Rural`, Kenya and Ghana). They mint 11 distinct content versions.

```bash
cd /home/user/apis
bash docs/design-review/experiments/rebuild-determinism/run_variations.sh /tmp/e2runs
.venv/bin/python docs/design-review/experiments/rebuild-determinism/compare.py /tmp/e2runs
```

For library drift:
- `rewrite_parquet.py` rewrites each stored canonical frame with another pyarrow, exactly as `write_canonical_frame` writes it.
- `rehash.py` recomputes each content version under that pyarrow through both hash paths.
- The other pyarrow versions were installed with `uv pip install --target` into the scratchpad, not into the repository's environment.

```bash
E2_REPEATS=1 E2_SAVE=/tmp/e2obj E2_OUT=/tmp/e2save.jsonl PYTHONHASHSEED=0 \
  PYTHONPATH=docs/design-review/experiments/rebuild-determinism \
  .venv/bin/python -m pytest -q -p no:cacheprovider -p e2_plugin tests/observations/test_mint_live_parity.py
.venv/bin/python -I docs/design-review/experiments/rebuild-determinism/rewrite_parquet.py <pyarrow-dir or -> /tmp/e2obj
.venv/bin/python -I docs/design-review/experiments/rebuild-determinism/rehash.py <pyarrow-dir or -> /tmp/e2obj /tmp/e2save.jsonl
```

Read the pyarrow version in `uv.lock` at each of its 103 commits, and the git history of `execution_identity.py`. The machine was shared with other agents. Each run took 12 to 15 s, and no timing is reported as a result.

## Results

### 1. What enters today's content version

`content_version` is `cv_` plus 32 hex of SHA-256 over the JCS document `{"identity_version":"cv2","frame_sha256":<digest>}` (`dfo_frame_grammar/content_version.py:81-91`, `133-152`).
- `frame_sha256` is SHA-256 over the frame's canonical JCS document `{"columns":[...],"frame_version":"frame1","rows":[[...],...]}` (`dfo_frame_grammar/frame.py:495-530`).
- Builds mint through `mint_version_from_digest(frame_sha256(frame))` (`materialise/finish.py:218-219`, `347`), or the streamed equivalent (`materialise/content_version.py:48-107`).
- The module states that lineage, revisions, facets, `materialiser_build` and the grammar semver are not parameters (`dfo_frame_grammar/content_version.py:10-29`).
- The hash does not read the Parquet file.

| Input | Where | Function of definition and upstream values? |
| --- | --- | --- |
| Domain literals `cv2` and `frame1` | `dfo_frame_grammar/content_version.py:59`, `grammar.py:85` | Constant. They change only in a grammar release, which is an identity rotation (`tests/materialise/test_content_version_stability.py:1-7`) |
| Column order | `derive_columns`, `grammar.py:245-268`: `stat_var`, role columns by code point, `time_period`, `value`, `unit`, `measurementMethod`, `provenance`, optional `reporting_organisation`, `status` | Yes. Roles come from the definition. `reporting_organisation` is present when the builder hands it over, which is build code |
| Row order | Sorted by every grain column (`row_sort_key`, `grammar.py:720-739`, and `columnar.py:388`). A row that is not strictly increasing is refused (`materialise/content_version.py:110-124`) | Yes. Measured: upstream row and facet order do not matter |
| Cell text | JCS per cell. Strings are NFC (`frame.py:74`, `98`). `-0.0` collapses to `0` | Yes |
| Float formatting | Shortest round-trip `repr` in JCS layout (`frame.py:775-783`). The build's fast path takes Arrow's cast to string and rewrites the cases where it differs (`materialise/content_version.py:180-218`) | Yes. Measured stable across pyarrow 17.0.0 to 26.0.1 |
| Nulls | JCS `null`. `status` is `null` on every row (`frame.py:722`). NaN and infinities refuse | Yes |
| Dictionary encoding | Only a way to serialise each distinct cell once (`materialise/content_version.py:160-168`) | Does not reach the bytes |
| Parquet writer options, `created_by`, file and schema metadata | Not read by the hash | Not an input |
| Labels, release id, graph revision, catalogue build id, source revisions, build time | Trace and facts only (`finish.py:192-240`) | Not inputs |

What decides the rows is wider than the hash. These are the inputs to the canonical bytes:

| Input to the rows | Where | Class |
| --- | --- | --- |
| Definition: shape, members, window, unit request, facets | `adapter.py` | (a) |
| Upstream observation values and their facet ids, unit refs, provenance and method dcids | SDMX rows, graph facets | (a), but a dcid rename upstream changes bytes with equal values |
| Facet election under the window | trace `facets`, `choices` | (a) given the window. Policy code is (b) |
| Open-ended window end: `current_year()` = `date.today().year` | `window.py:37-66`, called from `adapter.py:776-793` | (b) the clock |
| Release views: coverage index for `latest`, code index, composites | freshness report section 1 | (b) when the builder or declarations change, (a) when they follow data |
| Origin catalogue: admission, partial-period marks | `dependencies.py:26-30` | (a) for marks stated upstream, (b) for admission rules |
| Conversion recipe bodies, facet default policy, frame grammar rules | `dependencies.py:19-20`, trace `default_policy_version` | (b) deployed code |
| pyarrow | Float text in the fast path | (b) in principle, measured not to move |

### 2. Classification

Class (b) inputs change while the data stay the same:

- **The clock**, through the open end of a range.
  - A range with `"to":null` ends at the current calendar year (`window.py:62-66`), and facet election runs under that window.
  - The rows move on 1 January when a source has rows dated after the current year.
  - Election moves when the new window changes which facet has most observations.
- **Deployed build code**: recipe bodies, the facet default policy, the grammar's byte rules, and the release builder's code index and declarations. A code change that changes output changes the `cv_`. That is correct behaviour, but it breaks "unchanged upstream data gives the same `cv_`" for every version the change touches.
- **Upstream identifiers that are not values.** A renamed StatVar, provenance or method dcid changes the frame bytes. The design's node-alias table protects the `ds_`, not the `cv_`.

Measured and not in class (b): the release id, the graph revision, labels, the hash seed, the build's clock when the window is closed or `all`, and the pyarrow version.

### 3. Rebuilds

Each count is the number of fixture definitions, out of 13, that keep the item. The comparison is build 0 against build 0.

| Variation | `cv_` | Canonical Parquet | CSV | Statistics Parquet | Facts |
| --- | --- | --- | --- | --- | --- |
| Second build in the same process (all 12 runs) | 13 | 13 | 13 | 13 | 13 |
| Second process, same seed | 13 | 13 | 13 | 13 | 13 |
| `PYTHONHASHSEED` 1, and random | 13 | 13 | 13 | 13 | 13 |
| SDMX rows returned in reverse order | 13 | 13 | 13 | 13 | 13 |
| Each place's facets listed in reverse order | 13 | 13 | 13 | 13 | 13 |
| Another release id (`67e960f0...` to `a3b3c519...`) and graph revision | 13 | 13 | 13 | 13 | 13 |
| Every label and `name` arc in the build's graph edited | 13 | 13 | 0 | 13 | 13 |
| Clock 2031-03-01, windows as minted (`all`) | 13 | 13 | 13 | 13 | 0 |
| Open-ended range from 2000, clock 2031 against 2026-12-12 | 13 | 13 | 13 | 13 | 0 |
| Open-ended range from 2000, clock 2020 against 2026-12-12 | 0 | 0 | 0 | 0 | 0 |

Every second build within a process also had a new graph revision, because each build constructs a new graph double. No same-input build gave a different content version, so fail condition (b) is not met.

- **Clock with the windows as minted.** The facts that moved differ only in the citation text, whose year is the build date (`description/citation.py:71-74`): "MintLiveParityB (2026)" against "(2031)".
- **Open range, clock 2020.** The recorded case went from 50 rows to 42 (window end 2024 against 2020). The multi-facet case's elected provenance switched from `MintLiveParityB` to `MintLiveParityA`.
- **Open range, clock 2031.** Nothing moved, because no fixture row is dated after 2024. A source with rows after the current year would move on the next 1 January. How many definitions have both an open end and such a source was not measured.
- **Label edit.** It changed the CSV of every definition and the observations door's body. The CSV header has `stat_var_label`, `unit_label`, `measurementMethod_label` and `provenance_label`. Every `cv_` and every canonical Parquet file stayed the same.

Results are in `results.json`.

### 4. Library drift

- **The hash is over a canonical row serialisation, not over Parquet.** Under pyarrow 17.0.0, 21.0.0, 25.0.0 and 26.0.1, all 11 stored frames gave their recorded content version through both the build's fast path and the grammar's reference path.
- **The canonical Parquet file is not stable.** Each file was rewritten with the same options under each version:
  - 26.0.1, the version that wrote them: 11 of 11 files byte-identical.
  - 26.0.0 and 25.0.0: 0 of 11 files identical, but 11 of 11 page bodies identical, so only the footer differed.
  - 21.0.0 and 17.0.0: 0 of 11 files and 0 of 11 page bodies identical.
- **`created_by` cannot be set.**
  - The footer's `created_by` is `parquet-cpp-arrow version 26.0.1` (measured). pyarrow 26.0.1's `ParquetWriter` has no argument to set it: a `created_by=` keyword raises `TypeError`.
  - The writer sets only `compression="zstd"` and the row-group size. It leaves `version='2.6'`, `use_dictionary=True`, `write_statistics=True` and `data_page_version='1.0'` at their defaults (`formats.py:1156-1202`).
  - The repository already handles this: `tests/materialise/test_stored_canonical_frame.py:32-38` rewrites `created_by` before comparing bytes.
- **Bump history.** `uv.lock` pinned pyarrow 24.0.0 from its first commit (2026-10-05) and moved to 26.0.1 in `0f36cb30` (2026-12-05). That is one bump in 103 lock commits over two months.

### 5. Derived versions

Today a `run_steps` result has two ids.
- Its `ocv_` hashes three things (`dfo_analysis_engine/identity.py:258-293`, `execution_identity.py:39-68`):
  - the op spec, whose `frame_ref` names the input `spec_id` and `content_version`
  - the sorted input content versions
  - an execution identity, `engine_version|frame_grammar_version|reduction_policy_version`
- Its `frame_content_version` hashes the frame alone (`calls.py:410-412`).

So the input's version id enters the derived id, but not the derived bytes. The engine version enters the id too. It moved three times (0.9.0 on 2026-10-29, 0.9.1 on 2026-10-30, 0.9.2 on 2026-12-03) and the reduction policy moved twice. Each move changes every `ocv_`. The frame grammar has no column for an input version, so no input id can reach a derived frame's bytes.

Under the design, a derived `cv_` hashes the derived `ds_` and the bytes.
- An input named by version puts that `cv_` into the `ds_`.
- An input that follows its newest version reaches the derived `cv_` only through its rows, which is what the promise needs.
- Relative periods (`"latest"`, `{"last":3}`) resolve at build time (05 section 5, Dataset). If they resolve against the clock rather than the data, they are a (b) input like the open window.

### 6. What has to change, and its size

- **Nothing leaves the hash.** The hash is already a pure function of the rows. The design must say that its "canonical bytes" are these row bytes and not the Parquet file. Otherwise the next pyarrow bump changes every `cv_`.
- **Freeze the clock for rebuilds.**
  - The build already takes the year: `election_window(clock_year=...)` (`window.py:41-66`) and `adapter._requested_window(clock_year=...)` (`adapter.py:776-793`).
  - It already records the resolved end in the dependencies (`dependencies.py:20-22`).
  - A rebuild of an expired version passes the recorded year. That needs the version row to outlive its objects, and 06 section 5 item 4 currently deletes it at 30 days.
  - The same record carries `resolved_periods` for derived versions.
  - Estimated size: one argument threaded from the rebuild route, one retention change and a few tests.
- **Do not carry the execution identity into derived ids.** The design's identity step replaces `ocv_` anyway, so this rides along.
- **Stored ids.** None of these changes alters the hash function, so on their own they invalidate no stored content version. The identity step changes every id anyway by adding the `ds_` to the preimage, and 07 already maps old ids to new ones.
- **Code changes stay.** A recipe, policy, grammar or code-index change that changes output will change the `cv_`, and should. 07's risk table already counts "rebuilds that return a different `cv_`". The cheap protection is for such a rebuild to say why, rather than keeping cited versions by default. If that count proves high, the owner's fallback in 07 ("requires keeping on citation") applies.

## What changes in the design

1. 05 section 5, Version. Replace "The id is `cv_` plus 32 hex of SHA-256 over the dataset id and the canonical bytes, so a `cv_` belongs to one dataset." with "The id is `cv_` plus 32 hex of SHA-256 over the dataset id and the canonical row bytes, the `frame1` JCS document of the rows, so a `cv_` belongs to one dataset. The Parquet file, its writer and library version, labels, the release id, the graph revision and the build time do not enter it."
2. 05 section 5, Version. Replace "Labels and units are frozen at build, so the bytes never change with a release." with "Labels and units are frozen at build, so a version's facts and files never change after it is built. A rebuild reads labels again, so its CSV and facts can carry newer labels under the same `cv_`."
3. 05 section 5, Retention item 5. Replace "A rebuild from unchanged upstream data returns the same `cv_` and the same bytes, so most old links recover with one call." with "A rebuild from unchanged upstream data under the same build rules returns the same `cv_` and the same rows, so most old links recover with one call. An open-ended window and relative periods resolve as they did at the first build. File digests can differ, because the Parquet footer names the library that wrote it. A rebuild that returns another `cv_` answers with the new version and `changed`, naming what moved: a source revision, a build rule or the code index."
4. 06 section 5 item 4. Replace "It deletes unkept version rows built more than 30 days ago." with "It keeps an unkept version's row, without its preview, while its dataset definition lives, so a rebuild reads under the recorded window end and resolved periods. The bucket rule deletes its objects at 30 days."
5. 06 section 5 item 6. Replace "A rebuild from unchanged data returns the same `cv_` and bytes, with a new `built_at`." with "A rebuild from unchanged data returns the same `cv_` and rows, with a new `built_at`. It reads under the window end and resolved periods the version row recorded."
6. 05 section 8. Replace "Golden byte vectors for the canonical Parquet, default CSV and facts writers" with "Golden `cv_` vectors over canonical row bytes, and byte vectors for the Parquet, CSV and facts writers under the pinned pyarrow. A pyarrow bump regenerates the writer vectors and leaves every `cv_` vector unchanged."
7. 06 section 15, row 3. Add: "A derived `cv_` hashes the derived dataset id and its rows, as a base one does. Today's `ocv_` execution identity (engine, grammar and reduction-policy versions) does not carry over."

## Limits

- **Coverage.** The 13 definitions cover one place-keyed and one role-keyed shape, one recorded upstream and simple values. No DFO import, UN source, declared dataset, composite or `latest` window is covered, and only one case converts currency. Two things would close this: a recorder for the Datasets build's graph and SDMX reads, which is missing (`../eval-replay/seams.md`), and a few dozen recorded definitions per source class.
- **Release views.** The release variation changed the release id and graph revision but not the release's views. A rebuild across two real releases with the same data, one built by newer builder code, is not testable here. It needs two published release manifests and their parts.
- **Code changes.** How often a code change moves real content versions is not measured. The trace records recipe digests and policy versions, so a month of production rebuilds comparing the `cv_` before and after each deploy would measure it.
- **Open windows.** How many stored definitions have an open-ended window over a source with rows after the current year is not measured. It needs the production definition table and the release's `series` part.
- **CSV parser.** The design's switch to `pyarrow.csv` for inline builds (06 section 6) adds a new parser of observation values. Whether it parses every value to the same float as today's parser was not tested.
- **pyarrow versions.** Only 17.0.0, 21.0.0, 25.0.0, 26.0.0 and 26.0.1 were tried. Versions 18 to 20 and 22 to 24 were not.
