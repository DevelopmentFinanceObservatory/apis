# A17: Infrastructure facts for the API design review

Source: the DFO infra repo, read only. Paths are relative to the repo root, as `infra:infra/...`. Every `infra/dfo-dev/<stack>/*.tf` and `infra/dfo-prod/<stack>/*.tf` is a symlink to `infra/stacks/<stack>/`, so dev and prod run identical code and differ only in `env.auto.tfvars` [V: `infra/dfo-prod/apis/README.md:3`]. Where a value differs it is shown as dev / prod. [V] verified in the file, [I] inferred.

## 1. Topology

Regions: dev `northamerica-northeast1` (Montreal), prod `europe-west1` (Belgium) [V: `infra/dfo-dev/apis/env.auto.tfvars:4`, `infra/dfo-prod/apis/env.auto.tfvars:5`]. The `edge`, `edge-logs` and `telemetry` stacks exist in prod only [V: file list; `infra/dfo-prod/telemetry/README.md:5`]. Dev has no load balancer, no Cloudflare and no telemetry.

```
Browser / SDK / MCP client
   |  https://developmentfinance.org  (also preview., mcp. hosts)
   v
Cloudflare (proxied A records; WAF, rate limit, cache, Access on preview)
   |  adds header x-dfo-edge-auth
   v
Global external ALB (443 only) -> Cloud Armor (allow only if header present)
   |  one serverless NEG, one backend, default URL map only
   v
dfo-prod-website (Cloud Run, ingress = internal+LB only)
   |  /api/v1, /api/search|datasets|graph  --ID token + x-dfo-caller-->  dfo-prod-apis
   |  /api/studio, /mcp  --bearer STUDIO_TOKEN / MCP_API_TOKEN-->        dfo-prod-ai
   v
dfo-prod-ai  --ID token-->  dfo-prod-apis  (DFO_APIS_URL, public run.app URL)
dfo-prod-apis --ID token--> dfo-prod-dc-datacommons-service (dcp mixer, private)
dfo-prod-apis --Cloud Tasks OIDC--> dfo-prod-datasets-worker (ingress internal-only)
apis/worker/website/ai --PSC--> Cloud SQL Postgres (one shared instance)
apis, worker, jobs --> GCS buckets;  jobs --> Spanner / BigQuery (dcp)
```

Deployed units that belong to apis [V unless stated]:
- Service `dfo-<env>-apis`: one image, five surfaces switched on by flags `DFO_DATASETS_SURFACE`, `DFO_GRAPH_SURFACE`, `DFO_PRESENTATION_SURFACE`, `DFO_SKILLS_SURFACE` (`infra/stacks/apis/main.tf:245,258,268,289`; Search is always mounted [I]).
- Service `dfo-<env>-datasets-worker`, `DFO_WORKER_SURFACE=1`, mounts only `POST /internal/datasets/operations/{id}/run` (`infra/stacks/apis/datasets_worker.tf:238,303-311`).
- Cloud Run Jobs from the same image: `datasets-migrate`, `presentation-migrate`, `datasets-reference-gate`, `datasets-maintenance` (Scheduler: sweep `0 3`, age-operations `30 3`, render-ahead `0 4` daily, sweep-export-claims every 5 min; `infra/stacks/apis/datasets_maintenance_job.tf:250-254`), `graph-release` (Scheduler every 2 min, `infra/stacks/apis/graph_release.tf:317`), `origin-catalogue` and `origin-catalogue-candidate` (every 15 min, `origin_catalogue.tf:335`), `search-catalogue` (tick off in both envs, started by the graph release builder; `infra/dfo-prod/apis/env.auto.tfvars:77`).
- `dc-workshop` backend and its IAM (`infra/stacks/apis/dc_workshop.tf`), not part of the five surfaces.
- website: service `dfo-prod-website` (dev `dfo-dev-website-staging`), jobs `website-migrate`, `website-share-migrate`, `website-library-share-check`, `website-export` (hourly) (`infra/stacks/website/*.tf`).
- ai: service `dfo-<env>-ai` and Job `langfuse-export` (hourly) (`infra/stacks/ai/langfuse_export.tf:133,284`).
- dcp: `dfo-<env>-dc-datacommons-service` (mixer), Spanner, Dataflow ingestion, Cloud Batch (`infra/stacks/dcp/`).
- telemetry (prod): analytics Jobs and Scheduler triggers, edge extract, dbt build, probes (`infra/stacks/telemetry/analytics_jobs.tf:546,680`).

Exposure:
- apis: ingress `INGRESS_TRAFFIC_ALL` (module default, not overridden) but `allow_unauthenticated = false` in both envs, so the public run.app URL answers only callers holding `run.invoker` [V: `infra/modules/cloud-run-service/variables.tf:135-140`, `infra/stacks/apis/main.tf:383`, both tfvars `allow_unauthenticated = false`; README "keeps the module's default INGRESS_TRAFFIC_ALL" `infra/dfo-dev/apis/README.md:91`].
- worker: `INGRESS_TRAFFIC_INTERNAL_ONLY`, invoker only the Cloud Tasks OIDC account (`datasets_worker.tf:258`, invoker grant in the same file).
- website: prod `INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER` (`infra/dfo-prod/website/env.auto.tfvars:~40`), dev `INGRESS_TRAFFIC_ALL`; both `allow_unauthenticated = true` (`infra/stacks/website/main.tf:245`).
- ai: `INGRESS_TRAFFIC_ALL` and `allow_unauthenticated = true` in both envs (`infra/stacks/ai/main.tf:175`; no ingress set). The harness checks its own bearer tokens [I from `STUDIO_API_TOKEN`, `MCP_API_TOKEN` secrets, `main.tf:71-78`].
- dcp mixer: private, `datacommons_services_allow_unauthenticated_access = false`; invokers listed in `infra/stacks/apis/dcp_access.tf` (apis runtime, worker, four jobs, workshop) [V].

Edge (prod only), `infra/stacks/edge/`:
- Hostnames: apex `developmentfinance.org`, `www` (301 to apex), `preview.` (Cloudflare Access, allow list by email domain), `mcp.` (301 to apex for every path except `/mcp`) (`cloudflare_dns.tf:20-58`, `cloudflare_rules.tf:87-125`, `cloudflare_access.tf`). No `api.` host exists [V: DNS file]. The data API is a path on the apex (`/api/v1/`, `/api/search`, `/api/datasets`, `/api/graph`; `cloudflare_rules.tf:18-23`).
- The LB has one backend (the website NEG) and a URL map with only `default_service` (`lb.tf:15-48`). No path rules, no second backend.
- Cloud Armor allows only requests with `x-dfo-edge-auth`; default deny 403 (`armor.tf:12-36`).
- Rate limits, per IP and per Cloudflare colo, 60 s window, 10 min block: data API 600 requests/min, Studio 60/min (`infra/dfo-prod/edge/env.auto.tfvars:10-11`, `cloudflare_rules.tf:129-160`). `/mcp` has no edge limit; the harness caps it at 20 req/s, burst 60 per instance (`ai/main.tf:124-125`).
- WAF: Cloudflare Managed Ruleset at defaults; OWASP core paranoia level 1 in log-only mode (`cloudflare_rules.tf:337-377`).
- Cache: one rule, GET only, no Authorization or X-API-Key header, on dataset files, manifests, derived-frame files and `/datasets/heads?spec_id=` under `/api/datasets/` and `/api/v1/datasets/`. TTL follows origin `Cache-Control` (pinned file 1 year, manifest/working/derived/heads 300 s). Search, Graph, Presentation and Skills are never cached at the edge [V: `cloudflare_rules.tf:188-296`; `edge_cache_enabled = true`, prod tfvars:16].
- Edge workers: none found. No Cloudflare Worker, no Cloud CDN on the ALB (no `enable_cdn` in `lb.tf`) [V by absence].

## 2. Cloud Run settings

The module sets no concurrency, no liveness probe, no execution environment and no traffic block (grep of `infra/modules` finds none) [V]. So: container concurrency is Cloud Run's default of 80 [I], execution environment is the platform default [I], traffic follows latest-revision 100 % [I], and `gcloud run services update --image` creates each new revision (`infra/modules/cloud-run-service/main.tf:166-188`). Settings are identical in dev and prod unless shown.

| Setting | apis | datasets worker | ai | website |
|---|---|---|---|---|
| CPU / memory | 1 / 4Gi (`main.tf:369,376`) | 2 / 6Gi (`datasets_worker.tf:292-297`) | 2 / 2Gi (`ai/main.tf:155,160`) | 1 / 2Gi (`website/main.tf:224,227`) |
| Min / max instances | 1 / 5 (`main.tf:364-365`) | dev 0, prod 1 / 4 (`datasets_worker.tf:264,269`; prod tfvars:36) | 1 / 2 (`ai/main.tf:153-154`) | prod 1, dev 0 / 5 (`website/main.tf:219-220`) |
| Service-wide cap (old + new revision) | 5 (`main.tf:368`) | 4 (`:249`) | 2 | 5 |
| Concurrency | default [I] | 1 (`:276`) | default [I] | default [I] |
| CPU mode | request-based, throttled between requests (`cpu_idle = true`, `main.tf:381`) | `cpu_idle = true` (`:299`) | `true` (`ai/main.tf` default) | `true` (`:232`) |
| Startup CPU boost | true (`main.tf:380`) | true (`:300`) | true | true |
| Startup probe | TCP default, 240 s, one try (module `:127-143`; no HTTP probe set) | none set (Cloud Run default) | TCP default | HTTP `/robots.txt`, 10 s x 12 (`:238-243`) |
| Liveness probe | none | none | none | none |
| Request timeout | 300 s (`main.tf:378`) | 1860 s (`:282`) | 900 s (`ai/main.tf:164`) | 900 s (`:230`) |
| VPC egress | direct VPC, `PRIVATE_RANGES_ONLY`, subnet `10.100.3.0/24`, no NAT (`main.tf:388`, `network.tf`) | same (same file) | same, `session_affinity = true` (`:173`) | same, subnet `10.100.1.0/24` |
| Ingress | all, IAM required | internal only | all, public | prod LB only; dev all |

- Always-allocated CPU is not used on any Terraform-managed service [V]. The deploy workflow calls apis after each rollout "because Cloud Run throttles the CPU of an instance with no request in flight", so lazy skills index and Graph schema builds stall otherwise (`main.tf:424-432`).
- Egress: Gemini, Jev (TypeSafe), the mixer and the other services' run.app URLs are public addresses, so they leave the VPC by the normal public path; only RFC 1918 (the Cloud SQL PSC endpoint) uses the VPC (`modules/cloud-run-service/main.tf:146-163`, `modules/consumer-psc-network/README.md:7`) [V].
- Pool and executor sizing set in Terraform for apis (`main.tf`): `GRAPH_NODE_POOL_SIZE = "16"` (`:252`); `PRESENTATION_COMPONENTS_MAX_CONCURRENCY = "20"` (`:303`); `SEARCH_JEV_MAX_CONCURRENCY` prod 32, dev unset (`prod tfvars:87`, `main.tf:353`); `DATASETS_OPERATION_BACKLOG_MAX = 20`, `DATASETS_OPERATION_MAX_ATTEMPTS = 3`, `DATASETS_OPERATION_DEADLINE_SECONDS = 36000` (`datasets_worker.tf:70,62,87`). The mint member concurrency, the read executor (8) and the work executor (6) are not set in infra [V by absence], so they are image defaults. Postgres pool sizes appear only in a comment: apis 12 per instance (datasets 10 + presentation 2), worker 10, website 5, ai 10 (`stacks/platform/main.tf:104-116`).
- Search engine: `SEARCH_BINDER = jev` in both envs (`infra/dfo-prod/apis/env.auto.tfvars:52`), `SEARCH_ENGINE_MODEL` default `gemini-3.5-flash-lite` (`variables.tf:48`), one Gemini key per caller in prod, shared in dev.
- ai env: `STUDIO_TOOL_TRANSPORT = in_process`, `EXTERNAL_MINT_CONCURRENCY` dev 3, prod unset (`ai tfvars`). Dev comment: apis admits two outside builds per instance, refuses the rest with a retryable 503 (`infra/dfo-dev/ai/env.auto.tfvars`).
- Jobs: graph-release 2 CPU / 8Gi, 1800 s, no retries (`graph_release.tf:168-184`); datasets-maintenance 2 / 6Gi, 3600 s (`datasets_maintenance_job.tf:46-62`); origin-catalogue 1 / 2Gi, 7200 s (`origin_catalogue.tf:132-144`); search-catalogue 1 / 4Gi, 1800 s (`search_catalogue.tf:142-156`).
- Memory alert: p99 above 80 % for apis or the worker (`graph_release.tf:767-780`).

## 3. Stateful services

- Cloud SQL: one shared instance `dfo-<env>-platform-postgres`, Postgres 18, Enterprise, zonal (no HA). Dev `db-custom-1-3840`, `max_connections` 200; prod `db-custom-2-7680`, 300 (`stacks/platform/main.tf:34-40,118`, `prod platform tfvars`). PSC only, no public IP, SSL enforced, IAM auth on, PITR on (`:44-58,60-63`). Hosts databases `datasets`, `presentation`, website and `ai_sessions`. No pooler (no PgBouncer; apps use the Cloud SQL connector with in-process pools) [V by absence]. Budget 165 connections against 300 in prod, so connection headroom exists only up to the `service_max_instances` caps (`platform/main.tf:104-116`). Query Insights on.
- GCS (all `public_access_prevention = enforced` and uniform access, no CDN in front):
  - `datasets-working`: delete at 30 days, `staging/` at 1 day, soft delete off, CORS GET (`dcp/dfo_datasets.tf:70-111`).
  - `datasets-pinned`: no age rule, soft delete 90 days (`:129-150`). Served through signed URLs behind the Files door [I from worker comment `datasets_worker.tf:176-181`].
  - `graph-release`, `origin-catalogue`, `search-catalogue`: no lifecycle rules, regional, versioned by path with a `current` pointer (`graph_release.tf:58`, `origin_catalogue.tf:19`, `search_catalogue.tf:33`).
  - ai `definition_store`: delete at 30 days; `materialisation_store`: no age rule (`ai/definition_store.tf:23`, `materialisation_store.tf:3`).
  - `edge-logs` (prod): delete `.log.gz` at 3 days (`telemetry/edge_logs.tf:14-45`).
- Cloud Tasks: queue `dfo-<env>-datasets-worker`, `max_concurrent_dispatches = 4`, `max_dispatches_per_second = 4`, `max_attempts = 3`, constant backoff 1680 s, dispatch deadline 1800 s (`datasets_worker.tf:579-620`). Lease 1620 s.
- Scheduler: the Jobs above. Pub/Sub: none found [V by absence; no `google_pubsub` resource].
- Secret Manager: gemini keys, typesafe key, six principals (first-party, pin, live-refresh, caller, share-import, verify), caller HMAC key, query HMAC key, all mounted as env vars, most pinned to a version so a rotation rolls the service (`main.tf:128-220`). Telemetry and GCS bucket lists are in `infra/dfo-prod/*/README.md`.
- Redis / Memorystore: none deployed. The dcp stack can create one (`enable_redis`) and sets it `false` in both envs (`infra/dfo-prod/dcp/dfo.auto.tfvars:32`, `infra/dfo-dev/dcp/dfo.auto.tfvars:56`), for the mixer only. The apis subnet is `10.100.3.0/24` with no Redis route [V].
- Spanner (mixer store): prod 1000 processing units, dev 100 (`dcp tfvars:38`, `:69`). BigQuery connection to Spanner used by the origin catalogue job.
- Mixer service: dev 1 instance (min = max = 1) 2 CPU / 8G; prod min 1, max 2, 4 CPU / 16G (`dcp tfvars`). Dev comment says upstream module has no `cpu_idle`, so the mixer bills full CPU always [V: `infra/dfo-dev/dcp/dfo.auto.tfvars:83-87`].

## 4. Identity between services

- Runtime accounts: `<service>-run` per Cloud Run service, one per job, and `datasets-worker-run`, `worker-invoker` (Cloud Tasks OIDC) (`modules/cloud-run-service/main.tf:4,14`, `datasets_worker.tf:101,258`).
- Callers of apis: IAM `roles/run.invoker` on `dfo-<env>-apis` for the website and ai runtime accounts (`website/main.tf:266-272`, `ai/main.tf:133-139`), the deployer (`apis/main.tf:433-439`), telemetry replay and topics jobs (`analytics_jobs.tf:521,532`), dev eval reader and sdk-e2e, and people and groups from the `dfo-<env>-apis-principals` secret (`apis/main.tf:403-422`). Token: Google ID token, audience the service origin, in `X-Serverless-Authorization` (`infra/dfo-dev/apis/README.md:~103`).
- App-level trust layered on IAM: shared principals sent as headers: `DFO_CALLER_PRINCIPAL` with `x-dfo-caller` (HMAC digest of the visitor or `/mcp` client) so per-caller allowances count separately; `DATASETS_FIRST_PARTY_PRINCIPAL` (publish door), `DATASETS_PIN_FIRST_PARTY_PRINCIPAL` (pin door), `LIVE_REFRESH_PRINCIPAL` (frame refresh, Presentation render), `VERIFY_PRINCIPAL`, `PRESENTATION_SHARE_IMPORT_PRINCIPAL` (`apis/main.tf:135-214`). Website holds `DFO_PRINCIPAL`(pin), live-refresh, caller principal and HMAC key (`website/main.tf:164-192`); ai holds first-party, live-refresh, caller principal (`ai/main.tf:68-70`).
- website to ai: bearer `STUDIO_TOKEN` and `MCP_API_TOKEN`, generated in the ai stack (`ai/studio_token.tf`, `mcp_token.tf`; `website/main.tf:167-169`).
- Outside callers' API keys: not in infra. The website issues and verifies keys; infra holds only the signing secrets `API_KEY_TAG_SECRETS` (tag of 8 chars) and the Cloudflare cache bypass for `Authorization` or `X-API-Key` (`website/main.tf:201-204`, `cloudflare_rules.tf:209`). The key store itself is in the website database [I; README says "before it reads the key store", `infra/dfo-dev/website/README.md:182`]. apis never sees an outside caller's key; outside callers are all mediated by the website or ai [I].
- Mixer access: apis runtime, worker, four jobs and the workshop have `run.invoker` on the mixer (`dcp_access.tf`).

## 5. Telemetry (prod only)

- Log sink `dfo-prod-telemetry` copies `cloud_run_revision` and `cloud_run_job` request, stdout and stderr logs into a Log Analytics bucket, 365 days, with BigQuery linked dataset `dfo_logs._AllLogs` (`telemetry/logs.tf:5-58`; `infra/dfo-prod/telemetry/env.auto.tfvars:8`). Website usage `event` lines are excluded (they live in Postgres). Cloud Run request logs carry status and latency for every service and revision [V: `logs.tf:17` comment]. This is the only per-request latency record for apis. The LB logs at sample rate 1 in `_Default` (`edge/variables.tf:26-29`), not routed to the telemetry bucket (sink filter names Cloud Run only) [V].
- apis writes JSON log lines with `logging.googleapis.com/trace`; `GOOGLE_CLOUD_PROJECT` is set for that (`main.tf:223-226`). `dfo_platform.request` log lines carry `client_name`, `http_status`; the log metric `dfo-<env>-client-calls` counts by client and status (`client_calls.tf`). No latency field is named in infra [V].
- Edge: Cloudflare Logpush `dataset-reads` job (GET on dataset paths only, incl. cache hits) to `edge-logs` bucket, extracted hourly into BigQuery `edge_export.deliveries` (`edge/README.md` "Logpush", `telemetry/analytics_jobs.tf`). No Logpush for Search or Graph paths.
- Probes writing latency: `replay_probe.slot_results.latency_ms` (`telemetry/analytics.tf:452`), Lighthouse on 5 URLs, repo probes, call-specs and topics passes, all weekly or hourly Jobs (`reporting.auto.tfvars`, `telemetry/README.md:225`).
- LLM tracing: Langfuse Cloud, exported hourly to BigQuery `langfuse_export` (`ai/langfuse_export.tf`); ai env `LANGFUSE_TRACING_ENVIRONMENT = <ns>-ai` (`ai/main.tf:~127`). The Python code may also export to Cloud Trace but infra does not enable it [V by absence: no `cloudtrace` resource].
- Alerts: apis `Search failing` (three infrastructure errors or three 5xx on `/api/search/resolve` in 5 min), memory above 80 %, graph release and catalogue heartbeats, Job failure and not-succeeding policies, 22+ for analytics. All email one channel in prod; dev notifies nobody (`search_alert.tf`, `main.tf:46-60`, `telemetry/README.md` "Alerts").
- Not found: uptime checks on apis, SLOs, burn-rate alerts, latency alerts, Cloud Trace. The only uptime check is the website docs corpus (`website/docs_corpus_alert.tf:96`) [V].

## 6. Deploy pipeline pieces in this repo

- This repo owns shape, not image. Terraform sets a `gcr.io/cloudrun/hello` bootstrap image and `ignore_changes` on image and revision labels, so apis CI does `gcloud run services update --image` (`modules/cloud-run-service/main.tf:81,166-188`).
- Revision and traffic: no `traffic` block, so each update becomes the 100 % revision [I]. No canary, tag or gradual split in this repo [V by absence]. `service_max_instances` is shared across old and new so connections stay inside the Postgres budget (`main.tf:366-368`).
- Warm-up: after rollout the apis deploy calls the service as `dfo-apis-deployer` with an ID token; the grant exists for that (`main.tf:424-445`).
- Order, per `infra/dfo-dev/apis/README.md:323-325`: candidate origin-catalogue Job runs verify, build, verify on the new image, then the worker and apis services move, then scheduled catalogue Job moves. The migrate Jobs and reference gate also run before traffic.
- Promotion: dev deploys from each repo's `dev` branch via GitHub Environment `dev`; prod from `main` via `production`, both through Workload Identity (`scripts/deploy-targets.sh:7-60`). dcp prod image pin arrives as a machine PR editing `image.auto.tfvars` (`dfo-prod/dcp/image.auto.tfvars`). Terraform apply is `apply.yml` per stack with a prod approval; producer stacks (apis) apply before ai and website.
- Secrets pinned to a version roll a new revision on apply; secrets at `latest` need a label change to roll (`website/README.md:21-30`).

## 7. Facts that bear on latency and cost

- Cold start: apis min 1 in both envs, so one warm instance at all times; scale-out to 5 instances still cold-starts, with a TCP-only probe so traffic reaches an instance as soon as the port opens, possibly before lazy indexes finish [V config, I effect]. Worker min 0 in dev, 1 in prod. Website min 0 in dev, 1 in prod. ai min 1.
- CPU throttling: every service throttles between requests. Background work, trace export and task creation stall (as A18 C15 says); infra confirms the cause [V].
- Single vCPU for the apis container with 4Gi, and 80 default concurrency [I]. Worker is 2 CPU with concurrency 1, so it is CPU-rich per operation.
- Regions, prod: all Cloud Run, Cloud SQL, GCS, Spanner and mixer are in `europe-west1`; the mixer URL is the project-number form in the same region (`prod apis tfvars:23-26`). No cross-region hop between apis, mixer, Postgres or buckets. Dev: all `northamerica-northeast1`. Telemetry BigQuery is EU multi-region [V]. Gemini and Jev are external; their region is not in infra [V].
- Mixer capacity: prod max 2 instances, dev max 1, so heavy parallel Graph reads queue on one or two mixers. Dev mixer billed at full CPU [V].
- Graph and catalogue data is served from GCS release artifacts loaded at start (`GRAPH_RELEASE_URI`, `GRAPH_RELEASE_COVERAGE`, `GRAPH_RELEASE_ORIGIN`; all true in both envs), and the service refuses to start without a published release (`main.tf:344-350`, `variables.tf:11`). So start time includes the release load [I].
- Headroom limits: apis cannot exceed 5 instances (Postgres budget), ai 2, worker 4. Postgres CPU in dev stayed under 15 % in 99 % of minutes over 74 days (`infra/dfo-prod/platform/env.auto.tfvars` comment). The Datasets backlog is capped at 20 operations.
- Public data API edge limit is 600 req/min per IP and colo. SDK users on shared egress addresses can hit it [I].
- Cost: min-1 apis, ai, worker (prod), website and mixer instances are billed at idle rate; mixer at full rate in dev; Spanner 1000 PU in prod; BigQuery reservation `spanner_create_bigquery_reservation = true`.

## 8. What a design may add cheaply

- The existing external ALB, Cloud Armor policy and certificate (`*.developmentfinance.org`, wildcard) can host an `api.developmentfinance.org` host or path routes: add a serverless NEG and URL map rules. Today only the default service exists. The wildcard certificate already covers a new host (`edge/README.md` "Certificate") [V]. apis is currently `ingress = all`, so using the LB would mean setting `INTERNAL_LOAD_BALANCER` and giving the NEG an unauthenticated route or a different auth path (module README: a NEG calls Cloud Run without an identity token, `modules/cloud-run-service/README.md:38`) [V]. That conflicts with the apis IAM-only model, so a gateway Cloud Run service in front is the likelier path [I].
- Cloudflare is already in front, with a cache rule that can be extended to other GET paths. Extending it needs the same Logpush check because cached hits are otherwise uncounted (`cloudflare_rules.tf:244`).
- Cloud CDN on the ALB backend: not enabled; one flag on the backend service [I].
- A Memorystore Redis instance can attach to the apis PSC network: the Cloud Run services already have direct VPC egress on `10.100.3.0/24`; Memorystore has a private IP in a VPC, so a Redis in `<ns>-apis-psc` or a peered range is reachable under `PRIVATE_RANGES_ONLY`. The network module declares no private services access, and the dev dcp tfvars note says Redis needs `servicenetworking.networksAdmin` that the applier lacks (`infra/dfo-dev/dcp/dfo.auto.tfvars:50-55`) [V; I for feasibility].
- Min instances, CPU always allocated and concurrency are one-line module changes; the module does not expose concurrency, so that needs a new input.
- Alert and metric plumbing: the client-calls log metric, the channel and the BigQuery log link are ready to add latency distribution metrics or SLO policies without new infrastructure.
- Cloud Tasks queue and worker are an existing async path for slow work; four concurrent dispatches is the cap.
- Unused or under-used: LB request logs at sample rate 1 are not routed to BigQuery; edge cache rule only covers datasets; `session_affinity` only on ai.

## 9. Not verified

- Actual deployed state: only Terraform is visible. Image-level settings (uvicorn workers per instance beyond a comment "one uvicorn worker per instance", `prod tfvars:84`; concurrency; executor widths) and gcloud-applied revision changes (`ignore_changes` on labels, image) are unknown.
- Container concurrency, execution environment and revision traffic: defaults inferred, no explicit value.
- Whether the website forwards `/mcp` to ai and which hosts it uses beyond env vars `STUDIO_API_BASE` and `SEARCH_API_BASE`: only env wiring and README prose were read, not website code.
- Where outside callers' API keys are stored: only signing secrets are in infra.
- Gemini and Jev regions, and the mixer's own concurrency and CPU mode in prod (upstream module).
- Cloud Trace, uptime checks, SLOs on apis: none in infra. They may exist outside Terraform.
- Cloud SQL actual connection use and lock behaviour; only the budget comment.
- Deploy workflow files in the apis repository (warm step, traffic moves) are not in this clone.
