from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from tokenizers import Tokenizer

from acceptance.client import Api

MODEL_REVISIONS = {
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "Qwen/Qwen3.5-27B": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
}
STALE_RUNNING_BOUND = 10.0
REVOCATION_BOUND = 5.0
METRICS_TOLERANCE = 0.05
READY_TIMEOUT = 900.0


def pytest_addoption(parser):
    parser.addoption("--sut-dir", required=True, help="folder holding the system's ./sut executable")
    parser.addoption("--max-tokens", type=int, default=16, help="max_tokens for ordinary test requests")
    parser.addoption("--report", default=None, help="Markdown report path (default: reports/<sut>-<time>.md)")


def pytest_configure(config):
    config.addinivalue_line("markers", "fr(id): functional requirement a test proves")
    config.addinivalue_line("markers", "faults: injects a fault (F1-F3) into the running system")
    config._fr_results = []


@pytest.fixture(scope="session")
def sut_dir(pytestconfig) -> Path:
    return Path(pytestconfig.getoption("--sut-dir")).resolve()


@pytest.fixture(scope="session")
def deployment(sut_dir) -> dict:
    out = subprocess.run([str(sut_dir / "sut"), "describe"], cwd=sut_dir, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.fixture(scope="session")
def model(deployment) -> str:
    return deployment["model"]


@pytest.fixture(scope="session")
def max_tokens(pytestconfig) -> int:
    return pytestconfig.getoption("--max-tokens")


@pytest.fixture(scope="session")
def apis(deployment) -> list[Api]:
    return [Api(base) for base in deployment["entrypoints"]]


@pytest.fixture(scope="session")
def api(apis) -> Api:
    return apis[0]


@pytest.fixture(scope="session")
def admin_key(deployment) -> str:
    return deployment["admin_api_key"]


@pytest.fixture(scope="session", autouse=True)
def ready(deployment):
    wait_ready(deployment)


def wait_ready(deployment: dict, timeout: float = READY_TIMEOUT) -> float:
    start = time.monotonic()
    while True:
        statuses = []
        for base in deployment["entrypoints"]:
            try:
                statuses.append(httpx.get(f"{base}/health", timeout=5).status_code)
            except httpx.HTTPError:
                statuses.append(None)
        if all(s == 200 for s in statuses):
            return time.monotonic() - start
        if time.monotonic() - start > timeout:
            pytest.exit(f"system not ready after {timeout}s: /health returned {statuses}", returncode=3)
        time.sleep(1)


@pytest.fixture(scope="session")
def tokenizer(model) -> Tokenizer:
    return Tokenizer.from_pretrained(model, revision=MODEL_REVISIONS[model])


@pytest.fixture(scope="session")
def count_tokens(tokenizer):
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


@pytest.fixture(scope="session")
def new_user(api, admin_key):
    def create(name: str | None = None) -> tuple[str, str]:
        r = api.post("/v1/org/users", {"name": name or f"acceptance-{secrets.token_hex(4)}"}, admin_key)
        assert r.status_code == 201, f"POST /v1/org/users: {r.status_code} {r.text}"
        body = r.json()
        return body["user_id"], body["api_key"]

    return create


@pytest.fixture(scope="session")
def user(new_user) -> tuple[str, str]:
    return new_user("acceptance-user-a")


@pytest.fixture(scope="session")
def other_user(new_user) -> tuple[str, str]:
    return new_user("acceptance-user-b")


class Faults:
    def __init__(self, deployment: dict):
        self.deployment = deployment
        self.components = {c["id"]: c for c in deployment["components"]}

    def with_role(self, role: str) -> list[str]:
        return [cid for cid, c in self.components.items() if role in c["roles"]]

    def kill(self, component_id: str) -> float:
        """SIGKILL the main process of one component's container (contract section 5). Returns the kill time."""
        container = self.components[component_id]["container"]
        pid = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Pid}}", container], capture_output=True, text=True, check=True
        ).stdout.strip()
        assert pid not in ("", "0"), f"{container} is not running"
        t = time.monotonic()
        if os.uname().sysname == "Linux" and os.geteuid() == 0:
            os.kill(int(pid), 9)
        else:
            # On Docker Desktop the PID lives inside Docker's VM, so the kill has to come from there.
            subprocess.run(
                ["docker", "run", "--rm", "--pid=host", "alpine:3.20", "kill", "-9", pid],
                check=True,
                capture_output=True,
            )
        return t


@pytest.fixture
def faults(deployment):
    f = Faults(deployment)
    yield f
    # /health can still report ready for a few seconds after a kill, before the system notices it.
    time.sleep(STALE_RUNNING_BOUND + 5)
    wait_ready(deployment)


@pytest.fixture
def evidence(record_property):
    return lambda key, value: record_property(key, value)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" or (rep.when == "setup" and rep.outcome != "passed"):
        marker = item.get_closest_marker("fr")
        message = ""
        if rep.failed:
            message = getattr(rep.longrepr, "reprcrash", None)
            message = message.message if message else str(rep.longrepr)
        elif rep.skipped:
            message = rep.longrepr[2] if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
        item.config._fr_results.append(
            {
                "fr": marker.args[0] if marker else "-",
                "test": item.name,
                "doc": (item.function.__doc__ or "").strip(),
                "faults": item.get_closest_marker("faults") is not None,
                "outcome": rep.outcome,
                "seconds": round(rep.duration, 1),
                "message": message,
                "evidence": dict(item.user_properties),
            }
        )


def pytest_sessionfinish(session, exitstatus):
    results = session.config._fr_results
    if not results:
        return
    sut = Path(session.config.getoption("--sut-dir")).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = session.config.getoption("--report") or Path(__file__).parent / "reports" / f"{sut.name}-{stamp}.md"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def fr_key(r):
        fr = r["fr"]
        return (int(fr.split("-")[1]) if fr.startswith("FR-") else 99, r["faults"], r["test"])

    lines = [
        f"# Acceptance report: {sut.name}",
        "",
        f"Run at {stamp} against `{sut}`.",
        "",
        "| FR | Test | Fault | Result | Time (s) |",
        "|---|---|---|---|---|",
    ]
    for r in sorted(results, key=fr_key):
        lines.append(f"| {r['fr']} | {r['test']} | {'yes' if r['faults'] else ''} | {r['outcome'].upper()} | {r['seconds']} |")
    lines += ["", "## Details", ""]
    for r in sorted(results, key=fr_key):
        lines.append(f"### {r['fr']} {r['test']}: {r['outcome'].upper()}")
        lines.append("")
        if r["doc"]:
            lines.append(r["doc"])
            lines.append("")
        if r["message"]:
            lines.append("```")
            lines.append(str(r["message"])[:2000])
            lines.append("```")
            lines.append("")
        for k, v in r["evidence"].items():
            lines.append(f"- {k}: `{v}`")
        lines.append("")
    path.write_text("\n".join(lines))
    session.config._fr_report_path = path


def pytest_terminal_summary(terminalreporter, config):
    path = getattr(config, "_fr_report_path", None)
    if path:
        terminalreporter.write_line(f"acceptance report: {path}")
