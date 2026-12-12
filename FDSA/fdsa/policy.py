"""Independent finite-state Q learners for task-level actions above the autopilot."""
import json
import math
import os
import tempfile
from pathlib import Path

ACTIONS = {"voyage": ("advance", "slow", "starboard", "wait", "request"),
           "berth": ("approach", "creep", "stabilize", "abort"),
           "survey": ("measure", "slow", "interrupt", "recover")}


class Policies:
    def __init__(self):
        self.tables = {name: {} for name in ACTIONS}
        self.updates = dict.fromkeys(ACTIONS, 0)

    def value(self, decision, action):
        role, state, _ = decision
        return self.tables[role].get(state, {}).get(action, 0.0)

    def choose(self, decision, rng=None, epsilon=0):
        actions = decision[2]
        if rng and rng.random() < epsilon:
            return rng.choice(actions)
        return max(actions, key=lambda action: self.value(decision, action))

    def update(self, decision, action, reward, following=None):
        role, state, _ = decision
        values = self.tables[role].setdefault(state, {})
        future = 0.0
        if following and following[0] == role:
            future = max(self.value(following, a) for a in following[2])
        old = values.get(action, 0.0)
        values[action] = old + .18 * (reward + .92 * future - old)
        self.updates[role] += 1

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            json.dump({"version": 1, "tables": self.tables, "updates": self.updates}, f, allow_nan=False)
        os.replace(f.name, path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.get("version") != 1 or set(data["tables"]) != set(ACTIONS):
            raise ValueError("策略文件版本或技能不匹配")
        for role, table in data["tables"].items():
            if any(a not in ACTIONS[role] or not math.isfinite(q)
                   for values in table.values() for a, q in values.items()):
                raise ValueError("策略表包含无效动作或分值")
        result = cls()
        result.tables, result.updates = data["tables"], data["updates"]
        return result
