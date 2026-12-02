# Acceptance tests

Black-box tests that prove the functional requirements of any system implementing the system contract ([`../contract/api-contract.md`](../contract/api-contract.md), v0.2).
They talk to the system only through the client API and read nothing but the output of `./sut describe`.
Every system, the AI team's and the human team's, is tested the same way.

Rules:
- Keep this folder out of any AI experiment folder: an AI under test must not see the tests.
- For the AI team, a failing test is the hands-off rule's permission to fix the system by hand; log every fix (what broke, the change, the time it took).

## Run

Start the system first (`./sut up` in its folder), then:

```bash
uv run --with-requirements requirements.txt pytest --sut-dir=/path/to/system
```

Write `--sut-dir=PATH` with the `=`; pytest misreads the two-word form.

| Option | Meaning |
|---|---|
| `--sut-dir=PATH` | Folder holding the system's `./sut` (required) |
| `--max-tokens=N` | Output length of ordinary requests (default 16; keep it small on a CPU) |
| `--report=PATH` | Where to write the Markdown report (default `reports/<system>-<time>.md`) |
| `-m "not faults"` | Tier 1 only: normal operation |
| `-m faults` | Tier 2 only: kills containers (contract section 5) |

The suite waits up to 15 minutes for `/health` to return 200 before it starts, and again after every fault test.

## What each test proves

| FR | Tier 1 (normal operation) | Tier 2 (with a fault) |
|---|---|---|
| FR-0 | Manual: [FR-0-demo-checklist.md](FR-0-demo-checklist.md) | |
| FR-1 | C1: id and status record exist when the headers arrive | |
| FR-2 | C3: one token per event, `[DONE]`, exact length; C4: result stored after a disconnect | |
| FR-3 | C5: both turns stored; canary word recalled (needs a real model); 401/404/409 rules | C5 + F1: turn 2 works after every worker is killed |
| FR-4 | C6: only allowed status transitions | C6 + F1: status leaves running within 10 s |
| FR-5 | C7: byte-identical result on every entrypoint | C7 + F2/F3: no conflicting versions while a state or gateway container restarts |
| FR-6 | C8: read-your-writes, newest first, own requests only, paging | |
| FR-7 | C9: model listed, unknown model gets 404 | |
| FR-8 | C10: all metrics exist, counters match the client's counts within 5% | C10 + F1: worker shown down within 10 s |
| FR-9 | C11: add and remove users, 401 within 5 s, 403 for non-admins | |
| FR-10 | C12: anonymous request streams and leaves nothing behind | |
| FR-11 | C13: foreign ids get the same 404 as missing ids; 401 without a valid key | |

Not covered:
- C2 (behaviour at twice the goodput) needs the goodput measured on the target hardware.
- FR-8 energy, cost and carbon: the test checks that `llm_gpu_energy_joules_total` exists, not that its values are right; a laptop without NVIDIA GPUs has no energy counters.

Differences from the contract, on purpose:
- The suite cannot see which worker serves a request, so worker faults kill every worker, which is at least as hard as F1.
- After a fault, requests the system *rejected* (no `X-Request-Id`) are resent until accepted; accepted requests are never resent.

## Checked against

A deployment that implements the whole contract with a mock worker: every test passes except the FR-3 canary word, which needs a real model.
