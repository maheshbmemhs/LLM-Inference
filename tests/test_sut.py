import importlib.machinery
import importlib.util
import json

import pytest


@pytest.fixture
def sut():
    loader = importlib.machinery.SourceFileLoader("contract_sut", "sut")
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_sut_creates_single_sqlite_owner_and_requested_gpu_workers(sut, monkeypatch, tmp_path):
    checkpoint = tmp_path / "models--Qwen--Qwen3.5-2B" / "snapshots" / sut.REVISION
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    monkeypatch.setenv("MODEL_CACHE", str(tmp_path))
    monkeypatch.setenv("SUT_GPU_TYPE", "chosen-gpu")
    monkeypatch.setenv("SUT_VLLM_IMAGE", "vllm/example:version")
    monkeypatch.setattr(sut.subprocess, "run", lambda *a, **k: type("Result", (), {"stdout": "3, chosen-gpu\n7, chosen-gpu\n"})())
    calls = []

    def docker(*args):
        calls.append(args)
        return ""

    monkeypatch.setattr(sut, "docker", docker)
    sut.up("3,7")
    runs = [call for call in calls if call[0] == "run"]
    workers = [call for call in runs if "--gpus" in call]
    assert len(workers) == 2
    assert {call[call.index("--gpus") + 1] for call in workers} == {"device=3", "device=7"}
    assert all("unless-stopped" in call for call in runs)
    state = next(call for call in runs if sut.STATE in call)
    assert f"type=volume,src={sut.VOLUME},dst=/state" in state
    assert "SUT_GPU_IDS=3,7" in state
    descriptions = [part for part in state if part.startswith("SUT_DESCRIPTION=")]
    description = json.loads(descriptions[0].removeprefix("SUT_DESCRIPTION="))
    assert description["model"] == sut.MODEL
    assert [component["gpus"] for component in description["components"][:2]] == [[3], [7]]
    assert description["components"][2]["roles"] == ["state", "gateway"]


def test_sut_refuses_duplicate_gpus_and_existing_volume(sut, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        sut.up("1,1")
    checkpoint = tmp_path / "models--Qwen--Qwen3.5-2B" / "snapshots" / sut.REVISION
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    monkeypatch.setenv("MODEL_CACHE", str(tmp_path))
    monkeypatch.setenv("SUT_GPU_TYPE", "chosen-gpu")
    monkeypatch.setenv("SUT_VLLM_IMAGE", "vllm/example:version")
    monkeypatch.setattr(sut.subprocess, "run", lambda *a, **k: type("Result", (), {"stdout": "0, chosen-gpu\n"})())
    monkeypatch.setattr(sut, "docker", lambda *args: sut.VOLUME if args[:2] == ("volume", "ls") else "")
    with pytest.raises(RuntimeError, match="refusing to reuse"):
        sut.up("0")


def test_sut_requires_model_cache_and_uses_cpu_without_gpu_ids(sut, monkeypatch, tmp_path):
    monkeypatch.delenv("MODEL_CACHE", raising=False)
    with pytest.raises(ValueError, match="MODEL_CACHE"):
        sut.up()
    checkpoint = tmp_path / "models--Qwen--Qwen3.5-2B" / "snapshots" / sut.DEV_REVISION
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    monkeypatch.setenv("MODEL_CACHE", str(tmp_path))
    calls = []
    monkeypatch.setattr(sut, "docker", lambda *args: calls.append(args) or "")
    sut.up()
    runs = [call for call in calls if call[0] == "run"]
    workers = [call for call in runs if sut.PREFIX + "-worker-0" in call]
    assert len(workers) == 1
    assert "--gpus" not in workers[0]
    assert f"type=bind,src={tmp_path},dst=/model-cache,readonly" in workers[0]
    state = next(call for call in runs if sut.STATE in call)
    description = json.loads(next(part for part in state if part.startswith("SUT_DESCRIPTION=")).split("=", 1)[1])
    assert description["model"] == sut.DEV_MODEL
    assert description["components"][0]["gpus"] == []


def test_sut_down_only_selects_owned_resources(sut, monkeypatch):
    calls = []

    def docker(*args):
        calls.append(args)
        if args[:2] == ("volume", "ls"):
            return sut.VOLUME
        if args[:2] == ("network", "ls"):
            return "owned-network-id"
        if args[0] == "ps":
            return "owned-container-id"
        return ""

    monkeypatch.setattr(sut, "docker", docker)
    sut.down()
    selections = [call for call in calls if call[0] == "ps" or call[:2] in {
        ("volume", "ls"), ("network", "ls")
    }]
    assert all(f"label={sut.INSTANCE_LABEL}" in call for call in selections)
    assert ("volume", "rm", sut.VOLUME) in calls


def test_sut_describe_reports_current_host_pids(sut, monkeypatch):
    components = [
        {"id": "worker-0", "roles": ["worker"], "container": sut.PREFIX + "-worker-0", "gpus": [0]},
        {"id": "state-gateway-0", "roles": ["state", "gateway"], "container": sut.STATE, "gpus": []},
    ]
    environment = ["SUT_DESCRIPTION=" + json.dumps({"components": components})]
    pids = {components[0]["container"]: 41001, sut.STATE: 41002}

    def docker(*args):
        if args[2] == "{{json .Config.Labels}}":
            return json.dumps({"org.llm-inference.contract": "1",
                               "org.llm-inference.checkout": sut.INSTANCE_LABEL.split("=", 1)[1]})
        if args[2] == "{{json .Config.Env}}":
            return json.dumps(environment)
        if args[2] == "{{.State.Pid}}":
            return str(pids[args[3]])
        raise AssertionError(args)

    monkeypatch.setattr(sut, "docker", docker)
    first = sut.describe()["components"]
    assert [component["pid"] for component in first] == [41001, 41002]
    assert all("container" not in component for component in first)

    pids[components[0]["container"]] = 42001
    assert sut.describe()["components"][0]["pid"] == 42001

    pids[components[0]["container"]] = 0
    with pytest.raises(RuntimeError, match="not running"):
        sut.describe()
