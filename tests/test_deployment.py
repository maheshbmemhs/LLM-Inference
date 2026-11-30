import json
import shutil
import subprocess

import pytest
import yaml


@pytest.mark.parametrize('profile',['values-local.yaml','values-gpu.yaml'])
def test_helm_worker_json_and_pod_contract(profile):
    helm=shutil.which('helm') or ('/tmp/linux-amd64/helm' if __import__('pathlib').Path('/tmp/linux-amd64/helm').exists() else None)
    if helm is None:
        pytest.skip('Helm is not installed')
    rendered=subprocess.check_output([helm,'template','test','deploy/chart','-f','deploy/chart/'+profile],text=True)
    docs=list(yaml.safe_load_all(rendered))
    template=next(d for d in docs if d and d['kind']=='ConfigMap' and d['metadata']['name']=='inference-worker-template')
    pod=json.loads(template['data']['worker-pod.json'])
    assert pod['spec']['restartPolicy']=='Never'
    assert pod['metadata']['annotations']['inference/model']=='${MODEL_ID}'
    if profile=='values-gpu.yaml':
        assert len(pod['spec']['containers'])==2
        assert pod['spec']['containers'][1]['resources']['limits']['nvidia.com/gpu']=='1'
        assert not any(d and d['kind']=='Service' and d['metadata']['name']=='mooncake' for d in docs)
    assert 'nvidia.com/mig-' not in rendered
    assert 'instaslice' not in rendered
