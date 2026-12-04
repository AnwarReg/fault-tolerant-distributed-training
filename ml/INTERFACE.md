# Coordinator / worker ML interface

The training code plugs into the coordinator as follows. Small messages stay in the JSON
API; model files and updates go through storage (Cloud Storage in the cloud, a folder in local mode).

## Files

Both model files and update files use **safetensors**: an 8-byte length, a JSON header, then raw
float32 values. Workers write them with torch; the coordinator reads them with
`ml/update_format.py`, which is **standard library only**, so the VM needs no new packages.
The coordinator uses its standard-library copy of this reader.

| Object | Path (suggested) | Written by | Contents |
| --- | --- | --- | --- |
| Model version v | `models/v{v}.safetensors` | coordinator (v0: `python ml/worker_task.py init`) | full weights, about 1.4 MB |
| Outer momentum | `models/v{v}.momentum.safetensors` | coordinator | DiLoCo momentum buffer, same shape as the model |
| Worker update | `updates/r{round}/s{shard}-{worker_id}.safetensors` | worker | pseudo-gradient = base weights - trained weights |

Each update file carries metadata strings: `worker_id`, `round_id`, `shard_index`, `base_version`,
`num_samples`, `train_loss`, `final_loss`, `train_seconds`.

Write the model and momentum file for version v+1 **before** the checkpoint JSON points at
v+1, so a restarted coordinator never references a missing file. Old versions can stay for
rollback and for evaluating accuracy afterwards.

## Task message (coordinator -> worker, JSON)

```json
{
  "worker_id": "alice",
  "round_id": 12,
  "model_version": 11,
  "model_url": "...v11.safetensors",
  "update_url": ".../v1/update/12",
  "shard_index": 0,
  "num_shards": 2,
  "shard_mode": "iid",
  "data_seed": 0,
  "local_steps": 50,
  "batch_size": 64,
  "inner_optimizer": "adamw",
  "inner_lr": 0.001
}
```

- Every worker downloads CIFAR-10 itself and computes its own slice from
  `(num_shards, shard_index, shard_mode, data_seed)`, so no data is sent.
- The coordinator keeps each worker's usual `shard_index` fixed. Under the default
  `failure_policy = "drop"`, a dead worker's slice is left out of that round and its owner trains
  it again on rejoin. Under `"reassign"`, a live worker may receive the unsubmitted slice as an
  extra task in the same round, and the original worker returns to its usual slice next round.
- Run-wide settings (`local_steps`, learning rate, ...) come from one experiment config on the
  coordinator, so a whole run is described in one place.

## Worker side

```python
from worker_task import WorkerTrainer
trainer = WorkerTrainer(data_root="ml/data")            # once per process
update_bytes, info = trainer.run_task(task, model_bytes)
# upload update_bytes to task["update_url"], then POST /v1/result with
# {"round_id", "model_version", "shard_index", "num_samples", "train_loss"}
```

The trainer keeps its optimizer state between rounds on the same slice. Switching to a takeover
slice resets that state. A restarted worker downloads the latest model and starts a fresh optimizer.
After each optimizer step, the trainer reports the completed step count to the worker process;
the worker includes that count in its heartbeat for the current round and slice. Repeating the
same count proves connectivity but does not reset the task's progress timeout.

## Coordinator side: closing a round

Under `"drop"` (the default), the round closes once every slice has a committed result or
belongs to an unavailable worker (heartbeat timeout or no step progress), and at least one update
has arrived. `combine` weights by `num_samples`, so it divides by what was received. Under
`"reassign"`, the round closes only after every slice has a result; a live worker may claim an
unavailable worker's slice. Either way there is no ML round deadline, a round with no update waits
for a worker to return, and one slice can contribute only one update.

```python
import update_format as uf
model, _ = uf.read_file(model_bytes)                    # current version v
accepted, rejected, norms = [], {}, {}
for result in results:
    tensors, meta = uf.read_file(download(result["update_url"]))
    reason = uf.check_update(tensors, meta, model, current_version=v)   # stale / NaN / shape
    if reason:
        rejected[meta.get("worker_id")] = reason
        continue
    norms[meta["worker_id"]] = uf.norm(tensors)
    accepted.append((meta["worker_id"], tensors, int(meta["num_samples"])))
rejected |= uf.screen_norms(norms, history=recent_accepted_norms)   # > 10x median
accepted = [a for a in accepted if a[0] not in rejected]
if accepted:
    new_model, new_momentum = uf.combine(model, [(t, n) for _, t, n in accepted],
                                         momentum, outer="nesterov")
    # upload v+1 model + momentum, then save checkpoint JSON with version v+1
```

If every update was rejected, close the round without a new version; the next round retrains from v.
`outer="nesterov"` is DiLoCo (lr 0.7, momentum 0.9). `outer="avg"` is plain averaging (FedAvg).
These go in the experiment config. Default to nesterov with `local_steps` >= 10; use avg for H=1.

Cost: about 0.25 s per round for 2 workers in pure Python, fine for H >= 10.

## Checkpoint JSON additions

`model_version`, `momentum` file path, `recent_accepted_norms` (last 50), `recent_losses` (last 5),
`shard_assignments` {worker_id: index}, and the experiment config.

## Rollback (later)

After each round, take the `num_samples`-weighted mean of the accepted updates' `train_loss`. If
it is non-finite or more than 1.5x the lowest of the last 5 rounds, go back to the previous model
version and momentum file. Same rule as `guardrails.LossSpikeMonitor`; no torch needed.

## Evaluation

The coordinator does not compute test accuracy. A script on a laptop (Taha) reads saved model
versions and evaluates them, during or after a run.

## Settings we need to agree on

- `num_shards` 2 for the current two-worker experiment. Measure normal CPU step times before
  adjusting `progress_timeout_seconds` (default 300); it detects stalled tasks separately from
  the shorter heartbeat failure timeout.
- Max staleness 0 for now: updates must be trained from the current version.
