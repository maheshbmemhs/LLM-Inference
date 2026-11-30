import json
import shutil
import subprocess

import httpx
import pytest
import yaml

from inference.controller.placement import checkpoint_preference
from inference.infrastructure import KubernetesAllocation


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


async def test_controller_placement_reaches_kubernetes_worker_pod(monkeypatch):
    helm = shutil.which('helm') or ('/tmp/linux-amd64/helm' if __import__('pathlib').Path('/tmp/linux-amd64/helm').exists() else None)
    if helm is None:
        pytest.skip('Helm is not installed')
    rendered = subprocess.check_output([helm, 'template', 'test', 'deploy/chart', '-f', 'deploy/chart/values-gpu.yaml'], text=True)
    docs = list(yaml.safe_load_all(rendered))
    template = next(d for d in docs if d and d['kind'] == 'ConfigMap' and d['metadata']['name'] == 'inference-worker-template')
    submitted = []

    def create_pod(request):
        submitted.append(json.loads(request.content))
        return httpx.Response(201, json={'metadata': {'name': 'worker-1'}})

    provider = KubernetesAllocation.__new__(KubernetesAllocation)
    provider.template = json.loads(template['data']['worker-pod.json'])
    provider.base = '/api/v1/namespaces/test/pods'
    provider.client = httpx.AsyncClient(transport=httpx.MockTransport(create_pod), base_url='https://kubernetes.default.svc')
    model = {'id': 'Qwen2.5-1.5B-Instruct', 'revision': 'revision-123',
             'repository': 'Qwen/Qwen2.5-1.5B-Instruct', 'profiles': ['rtx-3050-6gb']}
    monkeypatch.setenv('CHECKPOINT_LABEL', 'inference.local/qwen-checkpoint')
    try:
        await provider.create(model, [], checkpoint_preference(model))
    finally:
        await provider.close()
    pod = submitted[0]
    preference = pod['spec']['affinity']['nodeAffinity']['preferredDuringSchedulingIgnoredDuringExecution'][0]
    assert preference['preference']['matchExpressions'] == [
        {'key': 'inference.local/qwen-checkpoint', 'operator': 'In', 'values': ['revision-123']}]
    assert pod['spec']['containers'][1]['resources']['limits']['nvidia.com/gpu'] == '1'
