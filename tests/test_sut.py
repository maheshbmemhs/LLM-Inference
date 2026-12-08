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
    monkeypatch.delenv("SUT_MODEL_PROFILE", raising=False)
    _, model = sut.selected_model()
    checkpoint = tmp_path / model["repository"].replace("/", "--") / model["revision"]
    checkpoint.mkdir(parents=True)
    (checkpoint / ".checkpoint-complete").write_text(model["revision"])
    monkeypatch.setenv("SUT_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("SUT_GPU_TYPE", "chosen-gpu")
    monkeypatch.setenv("SUT_VLLM_IMAGE", "vllm/example:version")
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
    assert description["model"] == model["id"]
    assert [component["gpus"] for component in description["components"][:2]] == [[3], [7]]
    assert description["components"][2]["roles"] == ["state", "gateway"]


def test_sut_refuses_duplicate_gpus_and_existing_volume(sut, monkeypatch, tmp_path):
    monkeypatch.delenv("SUT_MODEL_PROFILE", raising=False)
    with pytest.raises(ValueError, match="duplicate"):
        sut.up("1,1")
    _, model = sut.selected_model()
    checkpoint = tmp_path / model["repository"].replace("/", "--") / model["revision"]
    checkpoint.mkdir(parents=True)
    (checkpoint / ".checkpoint-complete").write_text(model["revision"])
    monkeypatch.setenv("SUT_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("SUT_GPU_TYPE", "chosen-gpu")
    monkeypatch.setenv("SUT_VLLM_IMAGE", "vllm/example:version")
    monkeypatch.setattr(sut, "docker", lambda *args: sut.VOLUME if args[:2] == ("volume", "ls") else "")
    with pytest.raises(RuntimeError, match="refusing to reuse"):
        sut.up("0")


def test_sut_local_profile_uses_staged_qwen25_and_local_catalog(sut, monkeypatch, tmp_path):
    monkeypatch.setenv("SUT_MODEL_PROFILE", "local")
    catalog_path, model = sut.selected_model()
    checkpoint = tmp_path / model["repository"].replace("/", "--") / model["revision"]
    checkpoint.mkdir(parents=True)
    (checkpoint / ".checkpoint-complete").write_text(model["revision"])
    monkeypatch.setenv("SUT_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("SUT_GPU_TYPE", "rtx-3050-6gb")
    monkeypatch.setenv("SUT_VLLM_IMAGE", "vllm/example:version")
    calls = []
    monkeypatch.setattr(sut, "docker", lambda *args: calls.append(args) or "")

    sut.up("0")

    assert catalog_path == "config/models.json"
    assert model["id"] == "Qwen2.5-1.5B-Instruct"
    state = next(call for call in calls if call[0] == "run" and sut.STATE in call)
    description = json.loads(next(part for part in state if part.startswith("SUT_DESCRIPTION=")).split("=", 1)[1])
    assert description["model"] == model["id"]
    assert f"MODEL_CATALOG={catalog_path}" in state


def test_sut_rejects_unknown_model_profile(sut, monkeypatch):
    monkeypatch.setenv("SUT_MODEL_PROFILE", "unknown")
    with pytest.raises(ValueError, match="Unknown SUT_MODEL_PROFILE"):
        sut.up("0")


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
