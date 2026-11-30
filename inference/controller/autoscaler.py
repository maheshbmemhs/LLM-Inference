"""Per-model reactive replica-count policy."""


class ScalingPolicy:
    def __init__(self):
        self.pressure = {}
        self.idle_since = {}

    def decide(self, model, replicas, demand, now):
        count = len(replicas)
        if count < model["min_replicas"]:
            return 1
        stale = any(r["state"] == "ready" and now - r["heartbeat"] > 15 for r in replicas)
        fresh_demand = now - demand.get("timestamp", 0) < 15
        overloaded = fresh_demand and (demand.get("pressure", False) or demand.get("outstanding", 0) >
                                       count * model["safe_concurrency"])
        self.pressure[model["id"]] = self.pressure.get(model["id"], 0) + 1 if overloaded else 0
        if overloaded:
            self.idle_since.pop(model["id"], None)
        if self.pressure[model["id"]] >= 3 and count < model["max_replicas"]:
            self.pressure[model["id"]] = 0
            return 1
        idle = fresh_demand and not stale and not overloaded and demand.get("outstanding", 0) <= (count - 1) * model["safe_concurrency"]
        if idle:
            self.idle_since.setdefault(model["id"], now)
            if now - self.idle_since[model["id"]] >= 120 and count > model["min_replicas"]:
                self.idle_since[model["id"]] = now
                return -1
        else:
            self.idle_since.pop(model["id"], None)
        return 0
