"""Seeded failure schedules, expressed in rounds.

The same seed and rates always produce the same schedule, so an experiment
can be rerun exactly. The schedule is plain JSON, so a real chaos tool can
replay it by mapping rounds to wall-clock time.

Per worker, per round, one of:
  ok       trains and reports normally
  down     crashed; no update. Comes back after `down_rounds` rounds and must re-sync.
  slow     trains `slowdown`x slower (a straggler)
  corrupt  reports a broken update (NaN or blown-up values) to exercise guardrails
Plus optional coordinator crashes at given rounds.
"""

import json
import random
from dataclasses import asdict, dataclass, field


@dataclass
class FailureSchedule:
    num_workers: int
    num_rounds: int
    events: list                    # events[round][worker] -> "ok" | "down" | "slow" | "corrupt"
    coordinator_crashes: list = field(default_factory=list)
    slowdown: float = 4.0

    def state(self, round_index, worker):
        return self.events[round_index][worker]

    def to_json(self):
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text):
        return cls(**json.loads(text))

    def summary(self):
        counts = {}
        for row in self.events:
            for state in row:
                counts[state] = counts.get(state, 0) + 1
        return counts


def make_schedule(num_workers, num_rounds, seed=0, fail_rate=0.0, down_rounds=3,
                  slow_rate=0.0, slowdown=4.0, corrupt_rate=0.0, coordinator_crashes=(),
                  keep_one_alive=True):
    """fail_rate etc. are per-worker, per-round probabilities."""
    rng = random.Random(seed)
    down_until = [0] * num_workers
    events = []
    for r in range(num_rounds):
        row = []
        for w in range(num_workers):
            if r < down_until[w]:
                row.append("down")
                continue
            roll = rng.random()
            if roll < fail_rate:
                down_until[w] = r + down_rounds
                row.append("down")
            elif roll < fail_rate + slow_rate:
                row.append("slow")
            elif roll < fail_rate + slow_rate + corrupt_rate:
                row.append("corrupt")
            else:
                row.append("ok")
        if keep_one_alive and all(s == "down" for s in row):
            row[r % num_workers] = "ok"   # an all-down round would just stall; keep the sweep meaningful
            down_until[r % num_workers] = r
        events.append(row)
    return FailureSchedule(num_workers, num_rounds, events, sorted(coordinator_crashes), slowdown)
