import json
from pathlib import Path
from unittest.mock import patch

from inference.vllm_entrypoint import command


def test_real_catalog_fits_single_gpu():
    model=json.loads(Path('config/models.json').read_text())['models'][0]
    assert model['max_replicas']==1
    assert model['safe_concurrency']==1
    assert model['context_limit']==2048
    assert model['profiles']==['rtx-3050-6gb']


def test_vllm_does_not_require_mooncake_by_default(monkeypatch):
    monkeypatch.setenv('MODEL_CATALOG','config/models.json')
    monkeypatch.delenv('MOONCAKE_ENABLED',raising=False)
    with patch('pathlib.Path.exists',return_value=True):
        args=command()
    assert '--kv-transfer-config' not in args
    assert args[args.index('--max-num-seqs')+1]=='1'
    assert '--enforce-eager' in args


def test_mooncake_remains_explicit_opt_in(monkeypatch):
    monkeypatch.setenv('MOONCAKE_ENABLED','1')
    with patch('pathlib.Path.exists',return_value=True):
        args=command()
    assert '--kv-transfer-config' in args
