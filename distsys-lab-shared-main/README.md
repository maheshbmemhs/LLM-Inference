# distsys-lab-shared

What both teams of Group 2 (Distributed Systems lab, VU Amsterdam, 2026-2027) build and measure against, in the "LLM vs Human Intelligence" lab.
Both systems implement the same contract and are checked by the same acceptance tests, so their results can be compared.

| Folder | Contents |
|---|---|
| [`contract/`](contract/api-contract.md) | The system contract (v0.2): client API, operations interface (`./sut`), faults, measurement rules and conformance tests |
| [`requirements/`](requirements/) | Functional and non-functional requirements, exported from the group's FR_NFR sheet on 30 Nov 2026 |
| [`acceptance/`](acceptance/README.md) | Black-box tests that prove the functional requirements against any system implementing the contract |

What belongs here: the contract, requirements, workload, metrics, hardware facts and the measurement harness.
What does not: either team's design, code or prompts, until both systems are frozen.

Change the contract only with both teams' agreement, and note the change in the commit message.
