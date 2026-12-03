"""Worker-side ML: turn a task + model file into an update file. Needs torch.

The worker process (worker/worker.py) handles HTTP, storage, and heartbeats, and calls:

    trainer = WorkerTrainer(data_root="ml/data")
    update_bytes, info = trainer.run_task(task, model_bytes)

`trainer` keeps the inner optimizer state between rounds. If the worker
process restarts, a new WorkerTrainer starts fresh, which is the rejoin path.

Also: python worker_task.py init --out v0.safetensors   (creates model version 0)
"""

import argparse
import time

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

from aggregate import pseudo_gradient
from data import load_cifar10, shard_indices
from model import build_model
from train import local_train, pick_device

TASK_DEFAULTS = {
    "local_steps": 50,
    "batch_size": 64,
    "inner_optimizer": "adamw",
    "inner_lr": 1e-3,
    "weight_decay": 0.0,
    "num_shards": 2,
    "shard_mode": "iid",
    "dirichlet_alpha": 0.5,
    "data_seed": 0,
}


def round_seed(base_seed, shard_index, round_id):
    return base_seed * 1_000_003 + shard_index * 10_007 + round_id


class WorkerTrainer:
    def __init__(self, data_root="data", device="auto"):
        self.device = pick_device(device)
        self.train_set, _ = load_cifar10(data_root)
        self.model = build_model(0)
        self.optimizer_state = None
        self.shard_key = None
        self.shard = None

    def _shard(self, task):
        key = (task["num_shards"], task["shard_index"], task["shard_mode"], task["data_seed"], task["dirichlet_alpha"])
        if key != self.shard_key:
            parts = shard_indices(self.train_set.labels.numpy(), task["num_shards"], task["data_seed"],
                                  task["shard_mode"], task["dirichlet_alpha"])
            self.shard = self.train_set.subset(parts[task["shard_index"]])
            self.shard_key = key
            self.optimizer_state = None   # new data slice: start the inner optimizer over
        return self.shard

    def run_task(self, task, model_bytes, progress_callback=None):
        task = {**TASK_DEFAULTS, **task}
        started = time.time()
        global_state = st_load(model_bytes)
        shard = self._shard(task)
        generator = torch.Generator().manual_seed(round_seed(task["data_seed"], task["shard_index"], task["round_id"]))
        result = local_train(self.model, global_state, shard, task["local_steps"], generator,
                             task["batch_size"], task["inner_optimizer"], task["inner_lr"],
                             task["weight_decay"], self.optimizer_state, self.device,
                             progress_callback=progress_callback)
        self.optimizer_state = result.optimizer_state
        delta = {k: v.contiguous() for k, v in pseudo_gradient(global_state, result.state).items()}
        info = {
            "worker_id": task["worker_id"],
            "round_id": task["round_id"],
            "shard_index": task["shard_index"],
            "base_version": task["model_version"],
            "num_samples": result.num_samples,
            "train_loss": round(result.mean_loss, 6),
            "final_loss": round(result.final_loss, 6),
            "train_seconds": round(time.time() - started, 3),
        }
        return st_save(delta, metadata={k: str(v) for k, v in info.items()}), info


def initial_model_bytes(seed=0):
    state = {k: v.contiguous() for k, v in build_model(seed).state_dict().items()}
    return st_save(state, metadata={"model_version": "0", "seed": str(seed)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="write model version 0")
    init.add_argument("--out", default="v0.safetensors")
    init.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with open(args.out, "wb") as handle:
        handle.write(initial_model_bytes(args.seed))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
