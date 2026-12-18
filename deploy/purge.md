# Purge a saved answer or a cached file

## Search memo

Use one selector to invalidate a wrong reading or answer across memo versions. Confirm the environment and use the smallest applicable scope. Avoid putting private question text into job arguments or shell history.

```sh
datasets-maintenance admin purge --dataset "$DATASET"
```

For an approved question use `--question "$QUESTION"` in place of the dataset option. Check `datasets_memo_purged.deleted_memos`. A repeat may find zero entries. Check the next uncached reading against the corrected source. Memo deletion leaves published data and website caches intact.

## Website dataset files

[Version takedown](takedown.md) purges the website's mapped content-version tags in batches of at most 100. Check the maintenance job has the correct `CLOUDFLARE_ZONE_ID` and a secret binding for `CLOUDFLARE_PURGE_API_TOKEN`. Enable component coverage and keep `DFO_EDGE_PURGE_DATASET_FILES=true` for that run.

Compare `dataset_tags_purged` with the distinct mapped versions. Investigate `dataset_file_purge_failed` or `dataset_file_purge_skipped`. Restore the job configuration and repeat the same takedown after a failure. Verify previously cached download URLs, including any query strings in issued links, without bypassing the cache.

## Component and page tags

Step 6 checks `Cache-Tag` at the origin. The `purge_tags` list records what the public edge must remove once it caches components. Keep component caching disabled until the edge purge and post-purge reads have been verified. A dataset-file purge count gives no evidence about cached components or pages.
