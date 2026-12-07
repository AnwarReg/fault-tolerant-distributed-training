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
| `status_log.py` | Live run: records the coordinator's admin status every second on the VM, prints round closes, drops and rejoins. Standard library only. |
| `evaluate.py` | Live run: scores every saved model version on the CIFAR-10 test set and lines it up with the status log and update metadata. |
| `LIVE_RUN.md` | Live run procedure: settings, failure script, commands. |
| `ML_CONTRIBUTION.md` | Full write-up of the ML side. `ml_results.html` is the visual version. |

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

## Results (full sweep, 4 workers, 2000 local steps each, 3 seeds, mean +- std test accuracy)

Run on Dec 3 2026 in the simulator (`python sweep.py all`, one process per seed on an RTX 4060
laptop GPU, about 75 min total). `sim_time` uses the defaults `--step-time 0.05 --comm-time 1.0`,
not a measured network yet. Result JSONs are in `results/` (not committed); charts are in `figures/`.

**Sync interval (H local steps between syncs)**

| H | FedAvg (avg) | DiLoCo (nesterov) | sim_time |
| --- | --- | --- | --- |
| 1 | 0.735 +- 0.005 | 0.317 +- 0.188 | 2100 s |
| 10 | 0.748 +- 0.012 | **0.767 +- 0.005** | 300 s |
| 50 | 0.742 +- 0.005 | 0.760 +- 0.003 | 140 s |
| 200 | 0.739 +- 0.002 | 0.734 +- 0.005 | 110 s |
| 500 | 0.734 +- 0.002 | 0.718 +- 0.003 | 104 s |

- Syncing rarely costs almost nothing: DiLoCo at H=50 beats every-step averaging (76.0% vs 73.5%)
  in 1/15 of the simulated time.
- DiLoCo's outer momentum is unstable at H=1 (one seed near chance), so H=1 should be compared
  against plain averaging. DiLoCo's advantage disappears by H=200.

The remaining grids all use DiLoCo with H=50.

**Worker failures** (chance per worker per round of going down):
0% 0.759 +- 0.005, 5% 0.752 +- 0.005, 10% 0.736 +- 0.018, 20% 0.709 +- 0.013, 30% 0.697 +- 0.004.
Accuracy falls off gradually, about 2 points per 10% failure rate.

**Stragglers** (4x slower workers):

| slow rate | wait | skip at deadline |
| --- | --- | --- |
| 10% | 0.760 +- 0.002 | 0.754 +- 0.004 |
| 30% | 0.761 +- 0.005 | 0.736 +- 0.009 |

Waiting keeps accuracy flat but costs time. Skipping is nearly free at 10% slow and costs about
2.5 points at 30%.

**Guardrails** (5% of updates corrupted): screening and rollback on 0.756 +- 0.004, off
0.100 +- 0.000 (all three seeds collapse to chance). This is the clearest result: without
screening, corrupted updates destroy the model.

**Two workers** (simulator, DiLoCo H=50, seed 0, to match the two-laptop run): 1000 steps per
worker 0.655, 2000 steps 0.720. The real two-laptop run scored 0.653 at 1000 steps.

**Single-machine baseline** (`baseline.py`, 3 seeds): 2000 steps 0.694 +- 0.007, 8000 steps
0.786 +- 0.009.

- Same wall-clock (2000 sequential steps): 4 workers with DiLoCo at H=50 beat one machine by about
  6.5 points (76.0% vs 69.4%).
- Same total compute (8000 steps): one machine is about 2.6 points ahead (78.6% vs 76.0%; the best
  distributed setting, H=10, is 1.9 behind). That gap is the accuracy cost of splitting the work.

Not yet done: `sim_time` with a measured `--comm-time` from the real deployment.
