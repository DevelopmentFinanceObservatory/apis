# Step 6 implementation

Jorge Rivera asked Codex to start a separate [draft stack](https://github.com/DevelopmentFinanceObservatory/apis/stack/957) while Steps 4, 5 and 5½ settle. The API base is [the shares branch](https://github.com/DevelopmentFinanceObservatory/apis/pull/954) at `2e07e25a0`. Verify the combined changes with the sibling branches before moving to `v2`. These amendments take precedence over the design of 17 December.

## Writes and recovery

Repair records cancellation in Datasets even if a writer has only created its Presentation intent. A late reserve must see that cancellation. Every hold insertion checks the attempt and withdrawal marker in the same transaction. Lock versions in a consistent order, including those about to lose a hold. Pause a writer before reserve and again before inserting a hold. Repair and resume it at each pause, then kill it. No count or hold may survive the losing attempt.

Keep derived inputs provisionally per attempt. Promote the winning citation's inputs at settlement and release temporary holds on every outcome. Apply last-hold expiry. Test a shared input with one winner, two losses and a partial copy. Count each permanent version once. Owner deletion and operator withdrawal both leave a durable marker and retryable cleanup. Serialize account moves and deletion with creates and recheck ownership at commit.

## Saved data and live components

A mapped page preserves each saved revision and frame. Compare two snapshots of the same card after editing it, after withdrawal and after rollback. Check downloads as well as pages. Reconcile website ownership and deletion timestamps. Serialize the first v2 edit with v1 mutations. Keep a fallback for unmapped ids, stop old writes and drain the last changes before stopping the mapper. Mapping depends on the schema, reservation, settlement and repair.

Keep search and conversation share paths available until the website can create and restore those shares, including sparse and derived parts. Do not send them to a missing page. Discover live components independently of v1 slots and retention. Verify daily refresh, two publications, history and fallback with only v2 components, including a guest's.

## Access and issued links

Forward edit validators across the website and preserve a strong validator on editable reads. Test compressed reads, updates and deletion through the SDK host. Separate admin, ordinary and guest signing contexts by grants, address and signing configuration. Enforce key and account limits and return a retryable failure if a presented key cannot be checked. Derive grants from deployed workload identities. Include live refresh and require positive comparison evidence for every grant.

Redirect an old URL only when it selects the same rows, version, format and bundle contents. Otherwise answer `410` with an accurate recovery request. Exercise fixed, live and emptied slots. Check archived bundles for the old Cloud Run hostname and document recovery for any issued links. Keep ingress restrictions in place.

## Release order

1. Pass the Step 4 and Step 5 gates and all Step 5½ checks. Ship rollback allowances one release before the gate merge. Keep mounts, writes, takedown, new paths and consumer switches off by default. Keep secret principals with an empty audience and module admission.
2. Prove the website issuer, verifier, workload identities, migration, worker, repair and takedown before allowing durable writes. Verify a keyed SDK create through the gateway and check its owner in the v2 environment. Rehearse freezing writes while existing ids remain readable and cleanup continues. The first durable write commits us to maintaining those readers and recovery paths.
3. The owner approves each production switch separately. Compare principals for seven days before changing enforcement. Compare admission modes before switching. Test destinations before emitting new URLs. Mount reads separately from enabling writes. Enable takedown with purge credentials before writes. The gateway must issue tokens before the first consumer switches.
4. Review 30 days of website traffic per mirrored group. Give groups with outside callers six months of notice. Otherwise allow 30 days from production activation. Record the notice date and a week of zero first-party calls. Deploy and verify website handling before each removal, including Step 4 dataset routes. Exercise mixed versions and rollback. Keep the Explorer paths and the required share readers until their callers have moved.

These are acceptance conditions. The draft stack supplies no evidence of production traffic, activation, retirement or a passed gate.
