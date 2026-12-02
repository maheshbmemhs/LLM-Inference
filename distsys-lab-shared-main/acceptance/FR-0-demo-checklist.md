# FR-0 demo checklist

FR-0 is about the client UI, which the contract does not define, so it is checked by hand.
Take a screenshot at each step for the slides.

Before the demo:
- Start the system and wait for `/health` to return 200.
- Create a user with `POST /v1/org/users` and the admin key from `./sut describe`; keep the user's API key at hand.

Steps, from the FR-0 use case:
1. Open the client and log in with the user's key.
2. Type a prompt and send it.
3. The answer appears token by token.
4. The request appears in the user's history, with its answer.
5. Stop the gateways (`docker stop` on every gateway container from `./sut describe`) and send another prompt: the client shows an error instead of hanging.
6. Start the gateways again (`docker start`).

| Step | Passed | Note |
|---|---|---|
| 1 Log in | | |
| 2 Send a prompt | | |
| 3 Answer streams | | |
| 4 Shows in history | | |
| 5 Error when the backend is down | | |
