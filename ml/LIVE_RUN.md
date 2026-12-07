# Live run: two laptops on the cloud coordinator

This is the run whose numbers go in the presentation. The coordinator runs on the GCP VM, and both laptops connect over HTTPS with mTLS as workers. (Local `--local` mode only accepts connections from the same machine, so it can't be used for two computers.)

The one-round cloud run on 6 December (H=1, one round, two CPU VMs) stays in the write-up as the pipeline smoke test. It verified the whole path end to end: enrollment, shard assignment, upload, merge, checkpoint. It wasn't meant to train the model.

## What we ran on 6 December

A clean training run with no failures injected: both laptops ran `--rounds 20` (each worker exits by itself after 20 rounds), so the failure script below was skipped. The first 20 rounds took about 1 minute 36 seconds and v20 scored 65.26%, against 65.54% for the simulator with the same settings (`python simulate.py --workers 2 --total-steps 1000 --local-steps 50 --outer nesterov --seed 0`). We then restarted the logger and both workers with `--rounds 20` again, continuing from v20 to v40, so each laptop trained 2,000 steps like a worker in the sweep. The simulator gives 72.03% for 2 workers at 2,000 steps. `evaluate.py` treats the pause between the two parts as a gap in the log and doesn't count it in any round's time.

## Settings

| Setting | Value | Where it comes from |
| --- | --- | --- |
| Local steps per round (H) | **50** | Best sync interval in the sweep (`ml/README.md`) |
| Outer optimizer | DiLoCo (Nesterov) | Chosen automatically when H > 1 (`coordinator/core.py:132`) |
| Data slices | 2, IID, seed 0 | One per laptop |
| Inner optimizer | AdamW, lr 0.001, batch 64 | Same as the sweep |
| Failure policy | drop | Sweep and `node-failure-policy.md` |
| Heartbeat timeout | 20 s | Coordinator default; this is what detects a killed worker |
| Progress timeout | 300 s (unchanged) | Only for a worker that is connected but stuck |
| Rounds | 20 (1,000 steps per laptop) | Enough to show the curve; about 10 minutes |

Expected result: roughly 60 to 68% test accuracy at round 20. The sweep reached about 68% at the same point with four workers, and two workers see half as much data per round.

## Failure script

| When the logger shows | Do this | What should happen |
| --- | --- | --- |
| v0 to v8 | nothing | Both slices merge every round |
| v8, then wait about 5 s | Anwar presses Ctrl+C on his worker | About 20 s later: `live workers 2 -> 1`, then `round closed -> v9 DROPPED=[...]` |
| v9 to v11 | Taha trains alone | One slice per round; the model keeps improving |
| v11 | Anwar reruns the same worker command | `live workers 1 -> 2`; he gets his old slice back |
| v14 (optional) | `sudo systemctl restart training-coordinator` on the VM | Logger says unreachable for a few seconds, then continues at the same round and version |
| v20 | Both press Ctrl+C, then stop the logger | Done |

## Steps

Commands are PowerShell. Steps 1 to 5 run on Anwar's laptop (except Taha's own enrollment in step 4), from `infra/foundation`, because his machine has the Terraform state and the GCP login. They set the same variables as `infra/DEPLOY.md`:

```powershell
$projectId = gcloud config get-value project
$artifactBucket = terraform output -raw artifact_bucket_name
$edgeIp = terraform output -raw worker_endpoint_ip
```

### 1. Stop the two cloud worker VMs

Otherwise they connect to the new experiment and take both data slices.

```powershell
gcloud compute instances stop training-worker-a training-worker-b --zone=us-east1-b --project=$projectId
```

### 2. Set H=50 on the coordinator

Use the same inputs as the smoke test, changing only `local_steps`. Keep `worker_rounds` as it was so the worker VMs are left alone. Pass every input through `TF_VAR_*` environment variables: that's the approach that worked for Stage 4, and `-var="..."` flags failed in Anwar's PowerShell. Check the plan before applying: the coordinator VM should be updated in place, not replaced.

```powershell
$env:TF_VAR_project_id = $projectId
$env:TF_VAR_artifact_bucket_name = $artifactBucket
$env:TF_VAR_enable_edge = 'true'
$env:TF_VAR_server_certificate_name = 'training-server-ip'
$env:TF_VAR_enable_ml_training = 'true'
$env:TF_VAR_enable_cloud_workers = 'true'
$env:TF_VAR_local_steps = '50'
$env:TF_VAR_worker_rounds = '1'
$env:TF_VAR_worker_server_certificate_pem = Get-Content .local/server.crt -Raw
terraform plan -out=live.tfplan
terraform apply live.tfplan
Get-ChildItem Env:TF_VAR_* | Remove-Item
```

### 3. Start a fresh experiment

The coordinator saves its experiment settings and shard owners in the checkpoint the first time it runs. The old checkpoint still says H=1, and the cloud VMs still own both slices in it. Move the checkpoint, the smoke-test model and the smoke-test updates to `archive/smoke-test/`. Keep `models/v0.safetensors`, the starting model.

```powershell
gcloud storage ls "gs://$artifactBucket/models/"
gcloud storage mv "gs://$artifactBucket/state/coordinator.json" "gs://$artifactBucket/archive/smoke-test/coordinator.json"
gcloud storage mv "gs://$artifactBucket/models/v1.safetensors" "gs://$artifactBucket/archive/smoke-test/v1.safetensors"
gcloud storage cp -r "gs://$artifactBucket/updates" "gs://$artifactBucket/archive/smoke-test/"
gcloud storage rm -r "gs://$artifactBucket/updates"
gcloud storage ls -r "gs://$artifactBucket/"
gcloud compute instances reset training-coordinator --zone=us-east1-b --project=$projectId
```

Before the reset, the last listing should show only `models/v0.safetensors` plus everything under `archive/smoke-test/`. If it shows other `v1+` model files, move those too. The old `updates/` have to go because the new run writes to the same `updates/r1/` folder, and the evaluator would mix the cloud workers' round-one files with the laptops'.

### 4. Enroll both laptops

The reset wiped the old enrollments along with the checkpoint, so both laptops enroll now. SSH into the VM:

```powershell
gcloud compute ssh training-coordinator --zone=us-east1-b --project=$projectId --tunnel-through-iap
```

On the VM, create one invitation per laptop. Each token lasts ten minutes.

```bash
curl -sS -X POST http://127.0.0.1:8002/admin/invitations -H 'Content-Type: application/json' -d '{"worker_id":"laptop-anwar"}'
curl -sS -X POST http://127.0.0.1:8002/admin/invitations -H 'Content-Type: application/json' -d '{"worker_id":"laptop-taha"}'
```

Confirm the new experiment has H=50. In a second terminal on Anwar's laptop:

```powershell
gcloud storage cat "gs://$artifactBucket/state/coordinator.json" | Select-String '"local_steps"'
```

Anwar sends Taha `infra/foundation/.local/server.crt` (the public certificate, never `server.key`), the edge IP, and Taha's token. Each laptop saves `server.crt` in the repository root and runs this from the root, with its own worker id and token:

```powershell
$edgeIp = "PASTE_EDGE_IP"   # Taha only; Anwar already has it from the commands above
python worker/worker.py enroll --url "https://${edgeIp}:8443" --server-cert server.crt --worker-id laptop-taha --token 'PASTE_TOKEN' --cert laptop-taha.crt --key laptop-taha.key
```

Both laptops need `ml/requirements.txt` installed and CIFAR-10 already in `ml/data/`, so round 1 doesn't include a download. To fetch it once:

```powershell
python -c "import sys; sys.path.insert(0,'ml'); from data import download_cifar10; download_cifar10('ml/data')"
```

### 5. Start the status logger on the VM

From the repository root on Anwar's laptop:

```powershell
gcloud compute scp ml/status_log.py training-coordinator:~ --zone=us-east1-b --project=$projectId --tunnel-through-iap
```

Then in the VM's SSH session:

```bash
python3 status_log.py --out live_status.jsonl
```

Leave this window open and put it on the projector. It prints one line each time a round closes, a worker drops or comes back, or an update gets rejected. If you use the optional coordinator restart, do it with `systemctl restart` rather than resetting the VM, so the logger keeps running.

### 6. Run both workers

`--rounds 0` keeps each worker running until you press Ctrl+C. That way a restarted worker doesn't stop early on its own round count. Anwar:

```powershell
python worker/worker.py run --url "https://$edgeIp" --server-cert server.crt --cert laptop-anwar.crt --key laptop-anwar.key --ml --rounds 0
```

Taha runs the same command with `laptop-taha.crt` and `laptop-taha.key`. Then follow the failure script above.

### 7. Collect everything for Taha

When the run is done, copy the log back and download the models and updates. From the repository root on Anwar's laptop (`live_run/` is in `.gitignore`):

```powershell
mkdir live_run
gcloud compute scp training-coordinator:~/live_status.jsonl live_run/ --zone=us-east1-b --project=$projectId --tunnel-through-iap
gcloud storage cp -r "gs://$artifactBucket/models" live_run/
gcloud storage cp -r "gs://$artifactBucket/updates" live_run/
```

Send Taha the `live_run` folder.

### 8. Score it (Taha)

From `ml/`:

```powershell
python evaluate.py --models ../live_run/models --status-log ../live_run/live_status.jsonl --updates ../live_run/updates --out results/live_run.json
python evaluate.py --models cloud-v1.safetensors --out results/cloud_smoke.json
```

The first command prints accuracy for every version next to its round time, how long the round waited on its last slice, and any dropped slices. It also gives each laptop's step time, taken from the metadata in its update files, and checks whether the coordinator kept its round and version through the restart. The JSON fills section 6 of `ML_CONTRIBUTION.md` and the live cards in `ml_results.html`.

## If something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| Worker gets `409 All training shards are assigned` | The old checkpoint is still loaded. Redo step 3 and the reset. |
| The checkpoint shows `"local_steps": 1` | The coordinator restarted before Terraform applied H=50. Apply step 2 again, then redo step 3. |
| `terraform plan` asks for a variable or ignores one | A `TF_VAR_*` value is missing or misspelled in this terminal. Check with `Get-ChildItem Env:TF_VAR_*`. |
| A cloud worker VM shows up in the logger | It wasn't stopped. Stop it and start over from step 3. |
| Round 1 is very slow on one laptop | CIFAR-10 is downloading. It's a one-time cost, but say so if it shows up in the round times. |
| A round closes without a slice nobody killed | That laptop missed heartbeats for 20 s, probably from the network or sleep mode. Keep both laptops plugged in with sleep turned off. |

## Rehearsed locally

On 6 December the scripts were tested on one machine in `--local --ml` mode. The run used H=20 and 6 rounds; one worker was killed after v3 and restarted after v4.

- The logger showed the drop 20 s after the kill.
- Round v4 closed with one slice, `DROPPED=['1']`, 21 s after the surviving worker finished.
- The restarted worker got its old slice back. Accuracy went from 6.9% at v0 to 42.2% at v6.
- `evaluate.py` matched every version to its round and recovered per-worker step times from the update files.
