# `artifact_store`

`artifact_store` keeps dataset files in Cloud Storage under their SHA-256 digest (`sha256:<hex>`), records where each is in Postgres (`datasets.artifact_inventory` and `datasets.artifact_location`), and signs download URLs. `named.py` also writes objects under caller-chosen names for v2 versions.

| Tier | Bucket setting | Lifecycle |
| :-- | :-- | :-- |
| `working` | `DATASETS_ARTIFACT_BUCKET_WORKING` | Deleted at 31 days of age (`WORKING_LIFECYCLE_AGE`), one day after an unkept version expires. `staging/` objects are deleted after one day. |
| `pinned` | `DATASETS_ARTIFACT_BUCKET_PINNED` | No expiry, 90 day soft delete. |

## Decisions

- **Writes are create-only.** Every content write uses `if_generation_match=0`, so a taken name has the same bytes. The runtime identity cannot delete, and staged streaming uploads are left to the lifecycle rule.
- **Renewal uses a new name.** The lifecycle rule counts from an object's creation, and an object cannot be overwritten, so a write of bytes past retention uploads them again as `<digest>#r<n>` and moves the location only after the upload returns. Deduplication against expired bytes is never recorded, so it never becomes servable. A view from `renewing(within=...)` renews early, for files that readers still use.
- **`renew()` rewrites server-side and does not rehash.** It copies through `staging/`, compares checksums before the final name, and relies on each name having been written once after hashing or a checked copy. `get()` rehashes whatever it reads.
- **Signing reads no inventory.** The caller passes the bucket and object name of the location it has, so a renewed location is signed under its new name.
- **URLs are signed through IAM `signBlob`** because Cloud Run has no private key. The service account needs `roles/iam.serviceAccountTokenCreator` on itself. Signed URLs live at most one hour and are reused for one minute, so a URL can be that much older than its caller thinks.
- **Errors include only the object name and digest.** Driver errors can contain signed URLs and credentials, and the platform logs exception chains. Wrap sites therefore raise after leaving the `except` block, since `from None` still sets `__context__`, which Starlette middleware can restore.
- **Takedown leaves a zero-byte tombstone** under a named object. It blocks later creates, and every read treats it as no object.

## Traps

- `ArtifactInventoryError` after a successful upload is logged as `artifact_inventory_write_failed`. The next write of the same bytes repairs the record.
- `ArtifactLocationDriftError` means a recorded bucket is not the tier's configured bucket, for example after a bucket setting changed.
- Superseded renewal objects stay until the lifecycle rule deletes them, and the reconciliation sweep reports them as orphaned until then.
- `STORAGE_EMULATOR_HOST` without `DFO_LOCAL_STACK=1` raises `StorageEmulatorRefused` at start-up. With both, links are unsigned media links, on `STORAGE_EMULATOR_LINK_BASE` if set. Only `scripts/local-stack/` sets them.

Test doubles are in `tests/apis/stores/artifacts/conftest.py`.
