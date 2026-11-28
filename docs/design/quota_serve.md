# QuotaServe and KV cache eviction policies

```bash
EVICTION_POLICY=quotaserve QUOTASERVE_APPS='["chat","agent"]' \
  QUOTASERVE_SESSION_IDLE_TTL_S=60 \
  vllm serve <model> --enable-prefix-caching --enable-prompt-tokens-details
```

`EVICTION_POLICY` selects `quotaserve`, one of its [two ablations](#quotaserve-ablations),
or a [baseline policy](#baseline-policies). The default is `lru`.

QuotaServe requires prefix caching and a JSON list of unique, nonempty app IDs.
Requests supply `application_id` and `session_id` through `vllm_xargs`.
Unregistered apps can borrow capacity but have no protected quota. App cache
salts apply to every policy in the comparison.

## QuotaServe tuning

Set `QUOTASERVE_CONFIG` to a JSON object when you launch vLLM. For example,
`QUOTASERVE_CONFIG='{"ewma_alpha": 0.35, "min_idle_timeout_s": 8}'` adjusts the
EWMA weight and the minimum learned timeout. The engine validates the object at
startup and fills in omitted fields with their defaults.

| Field | Default | Valid range | Effect |
| --- | --- | --- | --- |
| `ewma_alpha` | `0.2` | Greater than `0` and at most `1` | Weight of each new KV footprint or request gap observation |
| `session_idle_prior_s` | `60` | Greater than `0` | Idle timeout before the first observed gap |
| `min_idle_timeout_s` | `5` | Greater than `0` | Lower bound for the learned idle timeout |
| `idle_timeout_gap_multiplier` | `3` | At least `0` | Mean gap multiplier for the learned idle timeout |
| `reuse_guard_stddev_multiplier` | `2` | At least `0` | Standard deviation multiplier for the reuse guard |

All values must be finite JSON numbers. When `session_idle_prior_s` is omitted,
the engine uses `QUOTASERVE_SESSION_IDLE_TTL_S` if set. The replay runner reads
the same fields from the `quotaserve` mapping in its `--config` YAML file.
`GET /kv_cache_policy` reports the resolved settings used by the engine.

## Session demand

The scheduler registers sessions when requests arrive, including queued
requests. On normal completion, it counts the request's unique, non-null
physical KV blocks before release. Cached hits and partially filled blocks
count toward this footprint. Aborted requests do not update the footprint mean.
For sliding-window and hybrid models, the observation is the final resident
footprint, not necessarily the peak.

Each session retains its latest completed footprint while waiting for the next
turn. For full-attention cache groups, the scheduler also estimates blocks from
the arrived prompt, accounting for context-parallel block size. The larger of
that estimate and the latest completed footprint enters the session's demand.
This uses an already received request, without future-turn information. Other
cache types use the completed-footprint estimate.

Apps maintain a request-footprint EWMA with weight `ewma_alpha` for new samples.
Sessions without a footprint or arrived-prompt estimate use this mean. An unobserved app
uses the mean of observed apps; before any observations the prior is usable
capacity divided by registered app count. The app score sums known session
demands and prior estimates for unknown sessions, with at least one prior share
for an app that has no tracked sessions. Scores round up to whole blocks.

If the total score fits in capacity, quotas equal scores and unused capacity
remains shared. Otherwise, scores scale proportionally and use largest-remainder
rounding. These are soft quotas, not physical reservations or guarantees for
individual session prefixes.

## Think time and session expiration

A session becomes idle when its last unfinished request completes. A subsequent
request from a still-tracked idle session updates its app's think-time EWMA and
EWMA variance. Use `alpha = ewma_alpha`, `G` for the old mean, `V` for the old
variance, and `g` for the new gap.

```text
V <- (1 - alpha) * (V + alpha * (g - G)^2)
G <- (1 - alpha) * G + alpha * g
```

The first gap initializes the mean and zero variance. Once a gap is observed,
the idle timeout is `max(min_idle_timeout_s, idle_timeout_gap_multiplier * G)`.
Before the first gap, the timeout is `session_idle_prior_s`. Queued or running
sessions stay active. The policy checks expiration during policy updates.

## Block allocation and eviction

Resident occupancy includes both pinned blocks and unreferenced cached blocks.
A cache hit does not reduce occupancy. Uncached blocks stop counting when their
last request reference is released. Allocation proceeds one block at a time:

1. Use uncached free space.
2. Find owners with evictable cache and
   `resident[app] + (app == requester) > quota[app]`. Choose the oldest LRU head
   across these owners, independently of the amount of quota excess.
3. Before reclaiming that candidate, compare its time since release with
   `min(idle_timeout, G + reuse_guard_stddev_multiplier * sqrt(V))` for its owner.
   Within this reuse interval, use global LRU (`quotaserve_reuse`). Otherwise reclaim the quota
   candidate (`quotaserve`). Without a gap observation the interval is zero.
4. If no owner has an eligible quota-excess block, use global LRU
   (`quotaserve_pressure`) so requests can continue.

The reuse interval is a heuristic based on observed gaps, not a statistical
coverage guarantee. Both global-LRU paths can reclaim cache within another
app's quota. Neither path changes request references or permits reclaiming
pinned blocks. No app-specific think time is hardcoded.

## QuotaServe ablations

All three KSC configurations use the same QuotaServe adapter and block allocation
path. The ablations change one setting each.

| Policy | Idle demand | Return-gap guard |
| --- | --- | --- |
| `quotaserve` | Included | Enabled |
| `quotaserve_active_only` | Excluded | Enabled |
| `quotaserve_no_reuse` | Included | Disabled |

The original KSC measurements used policy names containing `no_retired`. The
research repository lists those measurements under the current policy names.
See vLLM commit `540d9ada3` for the earlier implementation with retired-block
priority.

## Baseline policies

- `lru` uses the native vLLM free queue in queue order.
- `fifo` orders cached blocks by insertion.
- `lfu` counts prefix acquisitions and breaks frequency ties by recency.
- `unicache` ranks blocks using the public SimpleHYBRID scoring rules described below.

Each policy can reclaim only blocks with zero request references. QuotaServe,
FIFO, LFU, and UniCache prefer uncached free space.

### UniCache

`EVICTION_POLICY=unicache` ports the multi-turn Chat and Agent paths of
`SimpleHYBRID`. Chat maps to `MULTI_TURN_TEXT`, and Agent maps to
`MULTI_TURN_AGENTIC`. The adapter rejects other task types. The benchmark covers
these two multi-turn paths. [Pinned UniCache revision bc51340](https://github.com/xsyslab/UniCache/tree/bc51340e3d8a623ecdfc6372ed8b64ec978f1b15)

The adapter retains the published CDF parameters, integer elapsed seconds,
within-queue ordering by recency and prefix position, cross-queue scoring and
tie rules, and queue-length occupancy calculation. It keeps the last 500 hit
observations per task. Each first admission decays other tasks' histories by
0.95. At eviction, the adapter updates weights once per admission count that is
a multiple of ten.

The adapter receives the prefix length on cache insertion and the hit token
count after batch admission. It counts each request once. The final reference
release supplies the last-use timestamp. Reset clears hit history, queue weights,
and candidate metadata.

## Validation and GPU replay

With `VLLM_SERVER_DEV_MODE=1`, `GET /kv_cache_policy` reports the cache
policy selected by the running engine and its effective settings. When the
experiment completes, the replay runner saves the response for each policy run
in `run_metrics.jsonl`.

```bash
.venv/bin/python -m pytest tests/v1/core/test_quota_serve.py \
  tests/v1/core/test_ranked_eviction.py tests/v1/core/test_request_observation.py \
  tests/v1/core/test_unicache.py -q
```

For UniCache parity tests, download `vllm/core/evictor.py` and
`vllm/simulator/output_simulator.py` from the pinned revision into one directory.
Set `UNICACHE_REFERENCE_DIR` to that directory when you run the test command.
The parity test runs the upstream methods and compares victims, weights, and
hit histories over a deterministic event sequence.

In the sibling QuotaServe repository, `002_serving_experiments/scripts/runner.py`
handles shared replay. The A10G plan in `002_serving_experiments/configs/a10g_vllm.yaml`
uses Llama-3.2-3B-Instruct, fixed KV memory, and a 64-request execution limit.
The saved input includes 60 Chat sessions and 120 Agent sessions with 10 turns
each. Chat waits 20 seconds after each response and Agent waits 1 second.
Requests reuse the original contexts and generate the original response lengths.

See `003_baseline_comparison/README.md` and `004_ablation_study/README.md` for
the GPU commands, saved measurements, and steps to regenerate the reports.
