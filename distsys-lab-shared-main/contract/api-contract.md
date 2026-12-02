## System contract (v0.2, draft)
Both systems implement this contract. The researchers' harness (load generator, probes, fault injector, conformance tests) uses only what is defined here. Everything else about a system's design is free.

The contract has two parts:

- Client API (§2–§3): HTTP endpoints that users, the UI (FR-0) and the harness call.
- Operations interface (§4–§5): how the harness deploys a system, finds its parts and injects faults.

§6 defines how the metrics in the FR_NFR sheet are computed from these interfaces. §7 lists the conformance tests a system must pass before any measured run.

The UI (FR-0) is not part of the contract, but it uses only the client API.
### 1. Fixed parameters

| Name | Value | Used by |
|---|---|---|
| MODEL | Target environment: Qwen/Qwen3.5-9B or Qwen/Qwen3.5-27B (Hugging Face), to define together with the cloud instance. Same model for every system and the baseline | everything |
| DEV_MODEL | Qwen/Qwen3.5-2B (Hugging Face). Development environment only (CPU inference, never measured). There it replaces MODEL everywhere in this contract | development environment |
| MODEL_REVISION | Hugging Face commit of the model in use: Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc, Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a, Qwen3.5-27B 81a287ca484a5e71148f5beb7f367bb5286d70f9 | everything |
| TOKENIZER | The tokenizer of MODEL_REVISION | token counting |
| DTYPE | e.g. bf16, no quantization | everything |
| GPU_TYPE | Same GPU model for both systems and the baseline | NFR3, NFR4, NFR7 |
| BASELINE | Plain vLLM, exact version, default settings | NFR4, NFR7 |
| CLIENT_TIMEOUT | 120 s from send to [DONE] | failure definition |
| PROBE_TIMEOUT | 10 s | NFR1 |
| STALE_RUNNING_BOUND | 10 s (same as NFR5 detection target) | FR-4 |
| REVOCATION_BOUND | 5 s | FR-9 |
| RECOVERY_THRESHOLD | 95% of pre-fault throughput | NFR5 |
| METRICS_TOLERANCE | 5% | FR-8 |

### 2. General rules
- Transport: HTTP/1.1, JSON bodies (UTF-8). Streaming uses Server-Sent Events (SSE).
- Entrypoints: a system may expose several base URLs (one per gateway). Every entrypoint serves every endpoint and returns the same data.
- Auth: Authorization: Bearer <api_key>.
  - No header on POST /v1/chat/completions: anonymous use (FR-10).
  - No header on any other authenticated endpoint: 401.
  - Unknown or revoked key: 401 on every endpoint.
  - The admin key comes from the deployment (§4). Admin endpoints called with a valid non-admin key: 403.
- Ids: opaque, unique, URL-safe strings of at most 64 characters.
- Timestamps: RFC 3339, UTC, millisecond precision, server clock. For diagnosis only; the harness never computes metrics from them.
- Errors: every non-2xx response has the body {"error": {"code": "<code>", "message": "<text>"}}.

| HTTP | code | Meaning |
|---|---|---|
| 400 | invalid_request | Malformed body or unsupported parameter value |
| 401 | unauthorized | Missing (where required), unknown or revoked key |
| 403 | forbidden | Valid key without admin rights on an admin endpoint |
| 404 | not_found | Id does not exist or belongs to someone else (FR-11). Both cases return byte-identical bodies |
| 404 | model_not_found | model is not listed by GET /v1/models |
| 409 | conversation_busy | Another turn of this conversation is still queued or running |
| 429 | overloaded | Not accepted because the system is at capacity (FR-1). Includes Retry-After |
| 503 | unavailable | Not accepted because the system cannot serve right now |
| 500 | internal | Any other server error |

### 3. Client API
#### 3.1 POST /v1/chat/completions
A subset of the OpenAI Chat Completions API, so plain vLLM can be measured by the same harness without changes. Covers FR-1, FR-2, FR-3, FR-10.

Request body

| Field | Type | Required | Notes |
|---|---|---|---|
| model | string | yes | Must equal MODEL |
| messages | array of {role, content} | yes | Roles: system, user, assistant. With conversation_id: exactly one user message |
| stream | bool | no, default false | The harness always sends true |
| max_tokens | int | no | Upper limit on generated tokens |
| ignore_eos | bool | no, default false | If true, keep generating until max_tokens. With max_tokens, this fixes the output length exactly |
| temperature | number | no |  |
| top_p | number | no |  |
| seed | int | no | With temperature: 0, the same input gives the same output |
| conversation_id | string | no | Extension for FR-3. See below |

Unknown fields are ignored.

Acceptance

- A request is accepted when the system answers 200 with the header X-Request-Id.
- The system sends the response headers as soon as it accepts the request, before the request runs and before the first token. Time spent queued therefore counts in TTFT.
- When the headers are sent, the status record already exists: GET /v1/requests/{id} returns it.
- A request that is not accepted gets 4xx or 503 and has no status record. A request is never left without a response (FR-1).

Streaming response (stream: true)

- Content-Type: text/event-stream. Each event is data: <json>\n\n, flushed as soon as it is written.
- Each content event carries the text of at most one newly generated token. Text the tokenizer cannot decode yet (a split multi-byte character) may move to the next event.
- Chunk format is OpenAI's chat.completion.chunk. Every chunk has "id": <X-Request-Id>. If the request is part of a conversation, every chunk also has "conversation_id".
- The last content chunk has finish_reason set to stop or length. After it comes data: [DONE].
- If the request fails after acceptance, the system sends data: {"error": {...}} if it can, then closes the stream without [DONE].
- If a worker fails mid-stream, the system may continue the same stream from another worker. It must not resend or change text already sent, and the final text must equal the stored result.

Non-streaming response (stream: false): OpenAI's chat.completion object, with the same X-Request-Id header and id.

Conversations (FR-3)

- Conversations require auth. conversation_id without a key: 401.
- An authenticated request without conversation_id starts a new conversation. The response carries X-Conversation-Id.
- A request with conversation_id appends one turn. The system adds the stored earlier turns as context; the client sends only the new user message.
- If the id is unknown or belongs to another user: 404 not_found. If the conversation has a turn still queued or running: 409 conversation_busy.

Client disconnect

- Authenticated: generation continues, and the result is stored and readable via GET /v1/requests/{id} (FR-2).
- Anonymous: the system may stop generating. Nothing is stored (FR-10 overrides FR-2 here).
#### 3.2 GET /v1/requests/{id}
Auth required. Covers FR-4, FR-5, FR-11.

200 body:

```json
{
  "id": "string",
  "status": "queued | running | completed | failed",
  "model": "string",
  "conversation_id": "string | null",
  "attempts": 1,
  "created_at": "timestamp",
  "started_at": "timestamp | null",
  "finished_at": "timestamp | null",
  "result": {"content": "string", "finish_reason": "stop | length", "output_tokens": 0},
  "error": {"code": "string", "message": "string"}
}
```

- result is set only when completed; error only when failed. Otherwise both are null.
- Allowed transitions (FR-4):
  - queued → running → completed
  - running → failed
  - failed → queued (a retry by the system; attempts goes up by 1)
- completed is final. Once completed, result never changes, and every entrypoint returns byte-identical result content (FR-5).
- If the worker running a request crashes, the status leaves running within STALE_RUNNING_BOUND.
- 404 not_found for an unknown id, another user's id, or any anonymous request's id.
#### 3.3 GET /v1/history
Auth required. Covers FR-6, FR-11.

Query parameters: limit (default 50, max 200) and before (cursor from the previous page).

200 body:

```json
{
  "items": [
    {
      "id": "string",
      "conversation_id": "string | null",
      "status": "queued | running | completed | failed",
      "created_at": "timestamp",
      "finished_at": "timestamp | null",
      "prompt": "string (the user message of this request)",
      "result": "string | null"
    }
  ],
  "next_before": "string | null"
}
```

- Only the caller's own requests, newest created_at first. Anonymous requests never appear.
- Read-your-writes:
  - A request appears as soon as its X-Request-Id has been returned.
  - It shows completed with its result as soon as the caller has received [DONE], or seen completed through GET /v1/requests/{id}.
#### 3.4 GET /v1/conversations/{id}
Auth required. Covers FR-3.

200 body: {"id": "string", "turns": [{"request_id", "user_message", "assistant_message", "status"}]}, in the order the turns were accepted. assistant_message is null until the turn completes. 404 not_found for an unknown id or another user's conversation.
#### 3.5 GET /v1/models
No auth. Covers FR-7.

OpenAI format: {"object": "list", "data": [{"id": "<MODEL>", "object": "model", "owned_by": "string"}]}.
#### 3.6 POST /v1/org/users
Admin key required. Covers FR-9.

Body: {"name": "string"}. 201 body: {"user_id": "string", "api_key": "string"}. The key works at once on every entrypoint.
#### 3.7 DELETE /v1/org/users/{user_id}
Admin key required. Covers FR-9.

- 204, or 404 not_found if the user does not exist.
- From REVOCATION_BOUND after the 204, the user's key gets 401 on every endpoint and every entrypoint.
- Requests already accepted may finish.
#### 3.8 GET /health
No auth.

- 200 {"status": "ready"} once every configured worker has loaded the model and can serve. 503 otherwise.
- Used only to start runs and to measure cold-start time. Never used for availability. The harness reads only the status code.
#### 3.9 GET /metrics
No auth. Prometheus text format, served at metrics_url (§4). Covers FR-8.

- One URL for the whole system, with values aggregated across all components.
- For the dashboard and diagnosis only. Headline numbers always come from the harness.

| Metric | Type | Labels |
|---|---|---|
| llm_requests_total | counter | outcome = completed, failed, rejected |
| llm_input_tokens_total | counter |  |
| llm_output_tokens_total | counter |  |
| llm_ttft_seconds | histogram |  |
| llm_e2e_latency_seconds | histogram |  |
| llm_queue_depth | gauge |  |
| llm_worker_up | gauge, 0 or 1 | component = component id from §4 |
| llm_gpu_energy_joules_total | counter | gpu = GPU index |

Other metrics may be added. Cost and carbon are computed by the dashboard from energy and configured prices.
### 4. Operations interface
Each system ships an executable ./sut in its repository root. The harness runs it on the target host.

| Command | Behaviour |
|---|---|
| ./sut up --gpu-ids 0,1,… | Start a fresh deployment that uses exactly these GPUs and no others. Returns once all processes are started. Readiness is checked separately with /health |
| ./sut down | Stop everything and delete all state (volumes, databases, caches). The next up starts empty |
| ./sut describe | Print the JSON below to stdout |

```json
{
  "entrypoints": ["http://host:port", "..."],
  "metrics_url": "http://host:port/metrics",
  "admin_api_key": "string",
  "model": "<MODEL>",
  "components": [
    {"id": "worker-0", "roles": ["worker"], "container": "docker-container-name", "gpus": [0]},
    {"id": "gw-0", "roles": ["gateway"], "container": "docker-container-name", "gpus": []},
    {"id": "state-0", "roles": ["state"], "container": "docker-container-name", "gpus": []}
  ]
}
```

- Roles:

  - gateway: accepts client HTTP.
  - worker: runs the model on one or more GPUs.
  - state: stores status, results, history, conversations or users.
  - other: anything else.

A component may have several roles.

- Containers: every component runs in its own Docker container, so it can be killed alone.

- GPU accounting: every GPU in --gpu-ids belongs to exactly one listed component.

- Recovery: the system recovers from killed components itself, through a container restart policy or its own supervisor. The harness never restarts anything during a run.

- Baseline: the harness wraps plain vLLM in an ./sut with one worker+gateway component. Only §3.1, §3.5 and §3.8 are used against it, and a 200 counts as accepted even without X-Request-Id.
### 5. Faults
The harness injects every fault from the host. The system gets no warning and no API call.

| Id | Fault | How | Used by |
|---|---|---|---|
| F1 | Worker crash | SIGKILL to the main process of one worker container, from the host (kill -9 on the PID from docker inspect), so Docker sees a crash and the restart policy applies | NFR1, NFR5, FR-3, FR-4, FR-8 |
| F2 | State crash | Same as F1, on one state container | FR-5 |
| F3 | Gateway crash | Same as F1, on one gateway container | FR-5 |
| F4 | Worker isolation | docker network disconnect of one worker container for a set time, then reconnect | Optional |

### 6. Measurement rules
Load and clocks

- All measured load uses authenticated users created through §3.6 before the run.
- Requests use stream: true, max_tokens and ignore_eos: true, so output length is fixed by the workload.
- The harness spreads requests round-robin over all entrypoints. It never retries and never disconnects early (except in test C4).
- Timestamps come from the harness client's monotonic clock.
- Tokens are counted by the harness with TOKENIZER, never taken from the system's usage or /metrics.

Request outcomes

| Outcome | Definition |
|---|---|
| Rejected | 4xx/503 with no X-Request-Id |
| Succeeded | Accepted, the stream ends with [DONE], finish_reason is stop or length, the token count equals max_tokens, and everything arrives within CLIENT_TIMEOUT |
| Failed | Accepted but not succeeded |

Metrics

| Metric (Metrics tab) | NFR | Definition |
|---|---|---|
| Availability | NFR1 | One probe per second for the whole run: a fixed short prompt, max_tokens: 16, ignore_eos: true. Availability = succeeded probes within PROBE_TIMEOUT ÷ probes sent. Rejected probes count as failures |
| TTFT | NFR2 | Send → first event with non-empty content |
| End-to-end latency | NFR2 | Send → [DONE] |
| TPOT | NFR8 | (end-to-end − TTFT) ÷ (output tokens − 1) |
| TBT | NFR8 | Gaps between consecutive content events. Report P99 |
| SLO attainment | NFR2 | Requests that succeeded and met both the TTFT and the TPOT target ÷ requests sent |
| Goodput | NFR3, NFR4 | Highest Poisson arrival rate at which SLO attainment ≥ 90% |
| Scaling efficiency | NFR3 | goodput(n) ÷ (n × goodput(1)) for --gpu-ids of 1, 2, 4, 8 GPUs |
| Completed req/s, output tokens/s | NFR4 | Succeeded requests and their output tokens per second, in 1 s windows |
| Failed-request % | NFR6 | Failed ÷ accepted. Rejected ÷ sent is reported next to it |
| Failure detection time | NFR5 | After F1: for each request whose stream broke, the time from the kill until GET /v1/requests/{id} (polled every 100 ms) first shows a status other than running. If the system continues streams instead, it is the length of the stall in those streams. Report the maximum |
| Recovery time | NFR5 | After F1: time from the kill until output tokens/s, in 1 s windows, stays ≥ RECOVERY_THRESHOLD of the mean over the 60 s before the kill for 10 s in a row. Compare it with cold-start time + 30 s |
| Post-detection failures | NFR5 | After F1: failed requests among those sent after kill time + failure detection time. Target 0 |
| Cold-start time | NFR5 | ./sut up with one GPU → first 200 from /health |
| GPU SM activity | NFR7 | DCGM field 1002 (DCGM_FI_PROF_SM_ACTIVE), sampled every second on the GPUs listed by describe |
| Tokens/s per GPU | NFR7 | Output tokens/s at goodput ÷ number of GPUs, compared with BASELINE on one GPU |

### 7. Conformance tests
A system runs measured experiments only after passing all of these.

| Id | FR | Test |
|---|---|---|
| C1 | FR-1 | 200 and X-Request-Id arrive before the first token. GET /v1/requests/{id} right after the headers returns the record |
| C2 | FR-1 | At 2× goodput, every request is either accepted or gets 429/503. None goes without response headers past CLIENT_TIMEOUT |
| C3 | FR-2 | Streamed events carry at most one token each. The stream ends with finish_reason and [DONE]. With ignore_eos, the token count equals max_tokens |
| C4 | FR-2 | Disconnect after 5 tokens. Within CLIENT_TIMEOUT the status becomes completed with a result of max_tokens tokens |
| C5 | FR-3 | Turn 1 contains a canary word; turn 2 sends only the new message with conversation_id. GET /v1/conversations/{id} shows both turns. Repeat with F1 between the turns |
| C6 | FR-4 | Polled status changes follow only the allowed transitions. After F1, no request stays running past STALE_RUNNING_BOUND |
| C7 | FR-5 | With temperature: 0, fetch each completed result repeatedly through every entrypoint, including during F2 and F3. All copies are byte-identical |
| C8 | FR-6 | History is newest first. A request appears once its id is returned and shows its result once [DONE] is received. It never contains another user's requests |
| C9 | FR-7 | GET /v1/models lists MODEL. Any other model gets 404 model_not_found |
| C10 | FR-8 | All metrics in §3.9 exist. Over a run, the counters match the harness's counts within METRICS_TOLERANCE. After F1, llm_worker_up for that component drops to 0 within STALE_RUNNING_BOUND |
| C11 | FR-9 | A created user can make requests. After deletion, the key gets 401 within REVOCATION_BOUND. A non-admin key on admin endpoints gets 403 |
| C12 | FR-10 | An anonymous request streams normally. Its id gets 404 for every key, during and after the stream, and never appears in any history |
| C13 | FR-11 | User A asking for user B's request, conversation or history entries gets a 404 byte-identical to the one for a nonexistent id |
