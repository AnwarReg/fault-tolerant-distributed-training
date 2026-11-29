"""Single-process simulation of fault-tolerant distributed training.

N simulated workers each own a data shard. Every round, the live workers start
from the current global model, train H local steps, and send a pseudo-gradient.
The coordinator screens the updates, applies the outer optimizer, evaluates,
and checkpoints. A seeded FailureSchedule decides who is down, slow, or
corrupt each round, so every run can be repeated exactly.

The real coordinator and worker can reuse the same pieces: local_train,
pseudo_gradient, OuterOptimizer, UpdateScreen, LossSpikeMonitor, checkpoints.

Simulated wall-clock time: each local step costs `step_time` seconds (times
`slowdown` for a straggler) and each sync costs `comm_time`. With
slow_policy="wait" the round lasts as long as its slowest worker; with
"skip" the coordinator closes the round at a deadline and drops the straggler.

Example:
    python simulate.py --workers 4 --total-steps 2000 --local-steps 50 --fail-rate 0.1 --out results/demo.json
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from aggregate import OuterOptimizer, pseudo_gradient
from checkpoint import load_checkpoint, save_checkpoint
from data import load_cifar10, shard_indices
from guardrails import LossSpikeMonitor, UpdateScreen
from model import build_model
from schedule import make_schedule
from train import clone_state, evaluate, local_train, pick_device


@dataclass
class SimConfig:
    workers: int = 4
    total_steps: int = 2000          # local steps per worker over the whole run (fixed compute budget)
    local_steps: int = 50            # H: local steps between syncs
    batch_size: int = 64
    inner_optimizer: str = "adamw"
    inner_lr: float = 1e-3
    outer: str = "nesterov"          # "avg" (FedAvg) or "nesterov" (DiLoCo)
    outer_lr: float | None = None
    outer_momentum: float | None = None
    shard_mode: str = "iid"
    dirichlet_alpha: float = 0.5
    seed: int = 0
    # failures (per worker, per round probabilities)
    fail_rate: float = 0.0
    down_rounds: int = 3
    slow_rate: float = 0.0
    slowdown: float = 4.0
    corrupt_rate: float = 0.0
    coordinator_crashes: list = field(default_factory=list)
    slow_policy: str = "skip"        # "skip" or "wait"
    deadline_factor: float = 1.5     # skip: round deadline = deadline_factor * normal round time
    # guardrails
    screen_updates: bool = True
    rollback: bool = True
    # simulated time
    step_time: float = 0.05
    comm_time: float = 1.0
    # evaluation and checkpoints
    eval_every: int = 1              # rounds; larger is faster when H is small
    eval_limit: int | None = 2000    # test examples per periodic eval; final eval uses the full set
    checkpoint_path: str | None = None
    device: str = "auto"

    @property
    def rounds(self):
        return max(1, self.total_steps // self.local_steps)


def worker_seed(seed, worker, round_index):
    return seed * 1_000_003 + worker * 10_007 + round_index


def corrupt(delta, kind):
    if kind == "nan":
        key = next(iter(delta))
        broken = dict(delta)
        broken[key] = delta[key].clone()
        broken[key].view(-1)[0] = float("nan")
        return broken
    return {k: v * 1000.0 for k, v in delta.items()}


class Coordinator:
    """The coordinator's training state: global model, outer optimizer, guardrails."""

    def __init__(self, cfg, initial_state):
        self.cfg = cfg
        self.global_state = clone_state(initial_state)
        self.model_version = 0
        self.outer = OuterOptimizer(cfg.outer, cfg.outer_lr, cfg.outer_momentum)
        self.screen = UpdateScreen()
        self.monitor = LossSpikeMonitor()
        self.last_good = None

    def snapshot(self):
        return {"global_state": clone_state(self.global_state), "outer": self.outer.state_dict(),
                "model_version": self.model_version}

    def restore(self, snap):
        self.global_state = clone_state(snap["global_state"])
        self.outer.load_state_dict(snap["outer"])
        self.model_version = snap["model_version"]

    def save(self, path, round_index):
        save_checkpoint(path, round_index=round_index, model_version=self.model_version,
                        global_state=self.global_state, outer=self.outer, screen=self.screen,
                        monitor=self.monitor, last_good=self.last_good)

    @classmethod
    def load(cls, cfg, path, initial_state):
        saved = load_checkpoint(path)
        coord = cls(cfg, initial_state)
        if saved is None:
            return coord, 0
        coord.global_state = saved["global_state"]
        coord.model_version = saved["model_version"]
        coord.outer.load_state_dict(saved["outer"])
        coord.screen.load_state_dict(saved["screen"])
        coord.monitor.load_state_dict(saved["monitor"])
        coord.last_good = saved["last_good"]
        return coord, saved["round_index"] + 1


def run(cfg, train_set, test_set, log=print):
    device = pick_device(cfg.device)
    model = build_model(cfg.seed)
    initial = clone_state(model.state_dict())
    shards = [train_set.subset(idx) for idx in
              shard_indices(train_set.labels.numpy(), cfg.workers, cfg.seed, cfg.shard_mode, cfg.dirichlet_alpha)]
    schedule = make_schedule(cfg.workers, cfg.rounds, cfg.seed, cfg.fail_rate, cfg.down_rounds,
                             cfg.slow_rate, cfg.slowdown, cfg.corrupt_rate, cfg.coordinator_crashes)
    checkpoint_path = cfg.checkpoint_path
    if cfg.coordinator_crashes and checkpoint_path is None:
        raise ValueError("coordinator_crashes needs checkpoint_path")

    coord = Coordinator(cfg, initial)
    inner_states = [None] * cfg.workers      # each worker keeps its own inner optimizer state
    was_down = [False] * cfg.workers
    totals = {"rejoins": 0, "skipped_slow": 0, "rejected": 0, "rollbacks": 0,
              "coordinator_restarts": 0, "empty_rounds": 0}
    history, sim_time, started = [], 0.0, time.time()
    normal_round = cfg.local_steps * cfg.step_time

    for r in range(cfg.rounds):
        if r in schedule.coordinator_crashes:
            # Throw away the in-memory coordinator and rebuild it from disk, as after a crash.
            coord, resume_round = Coordinator.load(cfg, checkpoint_path, initial)
            assert resume_round == r, "checkpoint should be from the previous round"
            totals["coordinator_restarts"] += 1
            sim_time += cfg.comm_time * 5    # restart downtime, roughly

        updates, weights, losses, round_time, skipped = [], {}, [], 0.0, False
        for w in range(cfg.workers):
            state = schedule.state(r, w)
            if state == "down":
                was_down[w] = True
                inner_states[w] = None       # process died: optimizer state is lost
                continue
            if was_down[w]:
                totals["rejoins"] += 1       # rejoin = download latest global, fresh optimizer
                was_down[w] = False
            if state == "slow" and cfg.slow_policy == "skip":
                totals["skipped_slow"] += 1
                skipped = True
                continue
            generator = torch.Generator().manual_seed(worker_seed(cfg.seed, w, r))
            result = local_train(model, coord.global_state, shards[w], cfg.local_steps, generator,
                                 cfg.batch_size, cfg.inner_optimizer, cfg.inner_lr,
                                 optimizer_state=inner_states[w], device=device)
            inner_states[w] = result.optimizer_state
            delta = pseudo_gradient(coord.global_state, result.state)
            if state == "corrupt":
                delta = corrupt(delta, "nan" if (r + w) % 2 else "scale")
            updates.append((w, delta))
            weights[w] = result.num_samples
            losses.append(result.mean_loss)
            round_time = max(round_time, normal_round * (cfg.slowdown if state == "slow" else 1.0))
        if skipped:
            round_time = max(round_time, normal_round * cfg.deadline_factor)
        sim_time += round_time + cfg.comm_time

        if cfg.screen_updates:
            accepted, rejected = coord.screen.screen(updates)
        else:
            accepted, rejected = [w for w, _ in updates], {}
        totals["rejected"] += len(rejected)
        chosen = [(w, d) for w, d in updates if w in accepted]
        if chosen:
            coord.global_state = coord.outer.step(coord.global_state, [d for _, d in chosen],
                                                  [weights[w] for w, _ in chosen])
            coord.model_version += 1
        else:
            totals["empty_rounds"] += 1

        row = {"round": r, "model_version": coord.model_version, "sim_time": round(sim_time, 3),
               "steps_done": (r + 1) * cfg.local_steps, "participants": len(chosen),
               "train_loss": sum(losses) / len(losses) if losses else None,
               "rejected": rejected, "states": schedule.events[r]}
        last_round = r == cfg.rounds - 1
        if r % cfg.eval_every == 0 or last_round:
            loss, acc = evaluate(model, coord.global_state, test_set, device, limit=cfg.eval_limit)
            row.update(test_loss=loss, test_acc=acc)
            spiked = coord.monitor.observe(loss)
            row["loss_spike"] = spiked
            if cfg.rollback and spiked and coord.last_good is not None:
                coord.restore(coord.last_good)
                totals["rollbacks"] += 1
                row["rolled_back"] = True
            elif not spiked:
                coord.last_good = coord.snapshot()
        if checkpoint_path:
            coord.save(checkpoint_path, r)
        history.append(row)
        if "test_acc" in row:
            log(f"round {r + 1}/{cfg.rounds}  v{coord.model_version}  workers {len(chosen)}  "
                f"test_acc {row['test_acc']:.3f}  test_loss {row['test_loss']:.3f}  sim_t {sim_time:.0f}s")

    final_loss, final_acc = evaluate(model, coord.global_state, test_set, device)
    return {
        "config": asdict(cfg),
        "rounds": cfg.rounds,
        "final_test_loss": final_loss,
        "final_test_acc": final_acc,
        "sim_time": sim_time,
        "real_seconds": time.time() - started,
        "schedule": schedule.summary(),
        "totals": totals,
        "history": history,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = SimConfig()
    for name, value in asdict(defaults).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        elif isinstance(value, list):
            parser.add_argument(flag, type=int, nargs="*", default=value)
        elif value is None:
            kind = int if name == "eval_limit" else (str if name == "checkpoint_path" else float)
            parser.add_argument(flag, type=kind, default=None)
        else:
            parser.add_argument(flag, type=type(value), default=value)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default=None, help="write results JSON here")
    return parser.parse_args()


def main():
    args = vars(parse_args())
    data_root, out = args.pop("data"), args.pop("out")
    cfg = SimConfig(**args)
    train_set, test_set = load_cifar10(data_root)
    result = run(cfg, train_set, test_set)
    print(f"final test acc {result['final_test_acc']:.4f}  totals {result['totals']}")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
