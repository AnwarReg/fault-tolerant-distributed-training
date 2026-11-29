# ML side

Training code, update combining, guardrails, and a single-process simulator for running the
experiments without the cloud. Needs only `torch`, `numpy`, and `matplotlib` (for plots).
CIFAR-10 is downloaded to `ml/data/` on first use (about 170 MB, checksum-verified).

Run everything from inside `ml/`.

## Files

| File | What it does |
| --- | --- |
| `model.py` | `SmallCNN`, about 360K parameters (about 1.4 MB fp32 / 0.7 MB fp16). No BatchNorm, so every weight averages cleanly. |
| `data.py` | CIFAR-10 loader, deterministic IID or non-IID (Dirichlet) shards, batch sampler with flip/crop augmentation. |
| `train.py` | `local_train(...)`: what a worker runs each round (start from global, H steps, return new weights). `evaluate(...)`. |
| `aggregate.py` | `pseudo_gradient`, `OuterOptimizer("avg")` = FedAvg, `OuterOptimizer("nesterov")` = DiLoCo. |
| `guardrails.py` | Reject NaN/Inf updates and updates whose norm is >10x the median; staleness check; loss-spike rollback monitor. |
| `serialize.py` | Weights to bytes and back (optional fp16, SHA-256), whatever transport we end up using. |
| `checkpoint.py` | Atomic coordinator training checkpoint (global model, outer momentum, guardrail state). |
| `schedule.py` | Seeded failure schedule (down / slow / corrupt per worker per round, plus coordinator crashes) as JSON. |
| `simulate.py` | N workers in one process, driven by a schedule. Produces the experiment results. |
| `baseline.py` | Plain single-machine training, the reference every result is compared to. |
| `sweep.py` | The experiment grids (sync interval x FedAvg/DiLoCo, failure rate, stragglers, guardrails), 3 seeds each. |
| `plot.py` | Turns sweep results into PNGs and summary tables. |
| `test_ml.py` | Unit tests on a tiny synthetic dataset (no download). |
| `update_format.py` | Standard-library-only file reader/writer and combine step for the coordinator. |
| `worker_task.py` | What the real worker calls: task + model file -> update file. |
| `test_interface.py` | Checks the stdlib combine matches the torch code. |
| `INTERFACE.md` | The coordinator/worker contract (file format, task message, round closing). |

## Quick start

    python -m unittest test_ml.py                 # ~15 s
    python baseline.py --steps 2000               # reference accuracy
    python simulate.py --workers 4 --total-steps 2000 --local-steps 50 --fail-rate 0.1
    python sweep.py sync --quick                  # smoke-test a grid
    python sweep.py all                           # full grids, 3 seeds (long)
    python plot.py

## How a round works (same in the simulator and the real system)

1. Coordinator has global model version `v`.
2. Each live worker downloads `v`, runs `local_train` for H steps on its shard, and sends
   `delta = global - local` along with `num_samples` and `v`.
3. Coordinator drops stale updates (`is_stale`) and screens the rest (`UpdateScreen`).
4. `OuterOptimizer.step` combines accepted deltas, weighted by `num_samples`, into version `v+1`.
5. Coordinator evaluates; if the loss spiked, it restores the last good model (`LossSpikeMonitor`).
6. Coordinator writes a checkpoint before announcing `v+1`.

A worker that rejoins just downloads the latest version and starts with a fresh inner optimizer.
A slow worker is either waited for (`--slow-policy wait`) or skipped at a deadline (`skip`).

## Fair comparisons

- The `total_steps` budget is per worker and fixed across a sweep, so H=1 and H=500 do the same
  compute; only the number of syncs changes.
- Compare N workers x T steps against `baseline.py --steps T` (same wall-clock) and
  `--steps N*T` (same total compute).
- `sim_time` models the cost of syncing (`--step-time`, `--comm-time`). Set `--comm-time` from a
  measured upload/download once the real endpoint exists. That plot is what shows why rare
  syncing (DiLoCo) matters.

## Not done here (waiting on the transport/deployment decisions)

- Wiring `local_train` / `OuterOptimizer` into `worker/worker.py` and `coordinator/core.py`.
- How weights travel (Cloud Storage vs HTTP endpoint) and where combining runs (the VM cannot
  install torch or numpy right now).
- DDP / torchft baselines.

GPU: the installed torch is the CPU build. For the RTX 4060, install the CUDA build
(`pip install torch --index-url https://download.pytorch.org/whl/cu128`); `device="auto"` picks it up.

## First findings (quick runs, 4 workers, 200 steps each, 1 seed: smoke tests, not results)

- Baseline, 1000 steps on one machine: 62% test accuracy.
- H=1 with DiLoCo's outer optimizer: 15%. The same with plain averaging: 49%. DiLoCo's outer
  momentum (lr 0.7, m 0.9) is tuned for rare syncs and is too aggressive when applied every step,
  so the sync sweep runs both outer optimizers at every H.
- A full CPU sweep (`sweep.py all`, 3 seeds) is a few hours; the CUDA build of torch should cut that a lot.
