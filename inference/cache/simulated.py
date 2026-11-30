"""Simulation-only prefix index; never claimed to be Mooncake block hashes."""
import hashlib
import time
from collections import OrderedDict


def token_ids(prompt):
    # Lightweight deterministic token stand-ins; real mode uses the model tokenizer.
    return [int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big") for t in prompt.split()]


class SimulatedCache:
    def __init__(self, limit=1000, ttl=300):
        self.entries = OrderedDict()
        self.limit, self.ttl = limit, ttl

    def put(self, namespace, tokens, replica):
        key = (namespace, tuple(tokens), replica)
        self.entries[key] = time.time()
        self.entries.move_to_end(key)
        while len(self.entries) > self.limit:
            self.entries.popitem(last=False)

    def lookup(self, namespace, tokens, replica):
        best, location = 0, "miss"
        for (ns, prefix, owner), timestamp in list(self.entries.items()):
            if time.time() - timestamp > self.ttl:
                del self.entries[(ns, prefix, owner)]
                continue
            if ns != namespace:
                continue
            count = 0
            for a, b in zip(prefix, tokens):
                if a != b:
                    break
                count += 1
            count = count // 16 * 16
            if count > best or count == best and owner == replica:
                best, location = count, "local" if owner == replica else "remote"
        return {"cached_tokens": best, "location": location if best else "miss", "lookup_ms": 2}
