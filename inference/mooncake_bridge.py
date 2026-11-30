"""Read-only routing lookup for the pinned vLLM connector (dense text, TP=1).

Loaded only inside the GPU image. Native vLLM hashing and native Mooncake lookup
are reused; this module does not invent cache keys or publish speculative hits.
The loopback server is an internal sidecar interface, never exposed by Ingress.
"""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import MooncakeStoreConnector
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import LookupKeyClient
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash, resolve_kv_cache_block_sizes
from vllm.v1.request import Request


class RoutingMooncakeConnector(MooncakeStoreConnector):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        self._routing_server = None
        self._routing_client = None
        if self.connector_scheduler is None:
            return
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("Routing bridge v1 supports tensor parallel size 1 only")
        _, hash_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        init_none_hash(sha256)
        hasher = get_request_block_hasher(hash_size, sha256)
        lookup = self._routing_client = LookupKeyClient(vllm_config)
        limit = vllm_config.model_config.max_model_len

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/lookup":
                    self.send_error(404)
                    return
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if length <= 0 or length > 1024 * 1024:
                        raise ValueError("Invalid payload length")
                    body = json.loads(self.rfile.read(length))
                    tokens = body["token_ids"]
                    if not isinstance(tokens, list) or not 0 < len(tokens) <= limit or any(type(t) is not int or t < 0 for t in tokens):
                        raise ValueError("Invalid token IDs")
                    started = time.monotonic()
                    req = Request("route-" + uuid.uuid4().hex, tokens, SamplingParams(max_tokens=1), None, block_hasher=hasher)
                    result = lookup.lookup(req.request_id, req.num_tokens, req.block_hashes)
                    count = min(result.hit_length if result else 0, max(0, len(tokens) - 1))
                    payload = json.dumps({"cached_tokens": count, "location": "remote" if count else "miss",
                                          "lookup_ms": (time.monotonic() - started) * 1000,
                                          "source": "mooncake-native-lookup", "local_gpu_prefix": "unknown"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (ValueError, KeyError, TypeError):
                    self.send_error(400)

            def log_message(self, *_):
                pass

        self._routing_server = HTTPServer(("127.0.0.1", 8120), Handler)
        threading.Thread(target=self._routing_server.serve_forever, daemon=True, name="routing-cache-lookup").start()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if (request.kv_transfer_params or {}).get("skip_remote", False):
            return 0, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def shutdown(self):
        server = getattr(self, "_routing_server", None)
        if server is not None:
            self._routing_server = None
            server.shutdown()
            server.server_close()
        client = getattr(self, "_routing_client", None)
        if client is not None:
            self._routing_client = None
            client.close()
        super().shutdown()
