"""Capacity providers. Kubernetes assigns whole GPUs; the controller only requests replica capacity."""
import json
import os
import time
import socket
from pathlib import Path

import httpx


class LocalAllocation:
    def __init__(self):
        self.endpoints = os.getenv("WORKER_ENDPOINTS", "http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103,http://127.0.0.1:8104").split(",")
        self.assigned = {}

    async def discover(self):
        return list(self.assigned.values())

    async def create(self, model, replicas, placement=None):
        used = {r["endpoint"] for r in replicas}
        endpoint = next((e for e in self.endpoints if e not in used), None)
        if not endpoint:
            raise RuntimeError("Local worker capacity exhausted")
        index = self.endpoints.index(endpoint)
        replica = {"id": f"local-{index + 1}", "model": model["id"], "revision": model["revision"],
                   "endpoint": endpoint, "node": socket.gethostname() if os.getenv("INFERENCE_MODE", "gpu") == "gpu" else f"sim-node-{index // 2 + 1}", "profile": model["profiles"][0],
                   "state": "pending", "active": 0, "queue_ms": 0, "heartbeat": 0,
                   "created_at": time.time(), "checkpoint": True}
        if os.getenv("SUT_COMPONENT_IDS") == "1":
            replica["component_id"] = f"worker-{index}"
        self.assigned[replica["id"]] = replica
        return replica

    async def delete(self, replica):
        self.assigned.pop(replica["id"], None)


class KubernetesAllocation:
    def __init__(self):
        root = Path("/var/run/secrets/kubernetes.io/serviceaccount")
        self.namespace = os.getenv("POD_NAMESPACE", root.joinpath("namespace").read_text().strip())
        self.client = httpx.AsyncClient(base_url="https://kubernetes.default.svc", verify=str(root / "ca.crt"),
                                       headers={"Authorization": "Bearer " + root.joinpath("token").read_text().strip()}, timeout=10)
        self.base = f"/api/v1/namespaces/{self.namespace}/pods"
        self.template = json.loads(Path(os.getenv("WORKER_POD_TEMPLATE", "/config/worker-pod.json")).read_text())

    async def discover(self):
        response = await self.client.get(self.base, params={"labelSelector": "app.kubernetes.io/component=inference-worker"})
        response.raise_for_status()
        result = []
        for pod in response.json()["items"]:
            meta, status = pod["metadata"], pod.get("status", {})
            annotations = meta.get("annotations", {})
            result.append({"id": meta["name"], "model": annotations["inference/model"],
                           "revision": annotations["inference/revision"], "node": pod["spec"].get("nodeName", "unassigned"),
                           "endpoint": "http://" + status.get("podIP", "0.0.0.0") + ":8100",
                           "profile": annotations["inference/profile"], "state": "pending",
                           "active": 0, "queue_ms": 0, "heartbeat": 0, "created_at": time.time(), "checkpoint": False})
        return result

    async def create(self, model, replicas, placement=None):
        # JSON substitution keeps the selected, whole-GPU resource contract in deployment config.
        source = json.dumps(self.template)
        for key, value in {"MODEL_ID": model["id"], "MODEL_REVISION": model["revision"],
                           "GPU_PROFILE": model["profiles"][0], "MODEL_REPOSITORY": model["repository"]}.items():
            source = source.replace("${" + key + "}", value)
        pod = json.loads(source)
        if placement:
            pod["spec"].setdefault("affinity", {}).setdefault("nodeAffinity", {})[
                "preferredDuringSchedulingIgnoredDuringExecution"] = [{
                    "weight": placement["weight"],
                    "preference": {"matchExpressions": [{"key": placement["label"],
                                                         "operator": "In", "values": [placement["revision"]]}]}}]
        pod["metadata"].pop("name", None)
        pod["metadata"]["generateName"] = "inference-worker-"
        response = await self.client.post(self.base, json=pod)
        response.raise_for_status()
        created = response.json()
        return {"id": created["metadata"]["name"], "model": model["id"], "revision": model["revision"],
                "endpoint": "http://0.0.0.0:8100", "node": "unassigned", "profile": model["profiles"][0],
                "state": "pending", "active": 0, "queue_ms": 0, "heartbeat": 0,
                "created_at": time.time(), "checkpoint": False}

    async def delete(self, replica):
        response = await self.client.delete(self.base + "/" + replica["id"])
        if response.status_code != 404:
            response.raise_for_status()

    async def close(self):
        await self.client.aclose()
