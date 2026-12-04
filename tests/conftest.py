import pytest


@pytest.fixture(autouse=True)
def isolated_simulation_catalog(monkeypatch):
    monkeypatch.setenv('MODEL_CATALOG', 'config/models-simulation.json')
    monkeypatch.setenv('INFERENCE_MODE', 'simulation')
    monkeypatch.delenv('INFERENCE_DATABASE_URL', raising=False)
