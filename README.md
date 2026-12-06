# Fault-Tolerant Distributed Training

A small distributed training system built for a distributed systems course. A coordinator runs on a private Google Cloud VM while workers train a CNN on laptops. The dummy worker remains available for a quick smoke test.

## How it works

    Worker laptops
        | HTTPS + worker certificate
        v
    Google Cloud load balancer
        |
        v
    Private coordinator VM
        |
        v
    Cloud Storage artifact bucket

The coordinator assigns numbered rounds and data slices, accepts worker updates, tracks heartbeats, and saves its state to Cloud Storage. When a worker stops reporting, the round closes without its slice and the coordinator averages the updates that arrived. A restarted coordinator loads the saved state and continues. One-time invitations enroll laptop workers for client certificates through Google Certificate Authority Service.

The VM has no public IP. IAP and OS Login provide administrative SSH access. Terraform defines the network, VM, bucket, load balancer, firewall rules, and certificate trust configuration.

## Repository layout

| Path | Purpose |
| --- | --- |
| coordinator/ | HTTP API, round logic, Google API adapters, and service unit |
| worker/ | Worker enrollment, model transfer, training loop, and dummy smoke test |
| ml/ | Taha's CNN trainer and safetensors update format |
| infra/bootstrap/ | Terraform for the remote-state bucket |
| infra/foundation/ | Terraform for the private VM and HTTPS worker edge |
| infra/DEPLOY.md | Staged deployment, worker enrollment, failure demo, and teardown |
| PLAN.md | Project scope and roadmap |
| node-failure-policy.md | Why a dead worker's slice is dropped for the round instead of reassigned |
| ml/LIVE_RUN.md | The two-laptop training run: settings, failure script, step-by-step commands |
| ml/ML_CONTRIBUTION.md | ML write-up: model choice, experiments, results, live-run tables |
| ml/ml_results.html | Visual version of the results for the presentation (open in a browser) |

## Current scope

The ML path has run in GCP once as a one-round smoke test: two cloud CPU workers, one local step each, both updates merged into `v1.safetensors`. The two-laptop training run with the settings chosen by the simulator sweep (H=50, DiLoCo, drop policy, 20 rounds, one worker killed and rejoined) is described in [ml/LIVE_RUN.md](ml/LIVE_RUN.md). The project targets two workers and light training. Cloud Storage holds coordinator checkpoints, model versions, and worker updates; no SQL database is required for this scope.

By default (`failure_policy = "drop"`), once every slice has either submitted or belongs to an unavailable worker, the coordinator closes the round and combines the updates it received, weighted by sample count. A worker is unavailable after the heartbeat timeout, or when it keeps sending heartbeats without completing a step for the configured progress timeout. The dropped slice is not trained that round; its owner trains it again when it rejoins, starting from the latest model. A late result from the original worker is rejected. Setting `failure_policy = "reassign"` instead has a live worker train the missing slice in the same round, which keeps every slice in each update at the cost of a longer round. `node-failure-policy.md` explains the choice. The coordinator can recover after its process or VM restarts once the VM is running again. It does not automatically replace a stopped VM or provide zero-downtime coordinator failover.

## Local checks

To run the dummy coordinator without GCP, start it in one terminal from the repository root:

    python coordinator/app.py --local

In two other terminals, run one worker each:

    python worker/worker.py run --local --worker-id alice --rounds 1 --value 2
    python worker/worker.py run --local --worker-id bob --rounds 1 --value 4

The coordinator listens only on 127.0.0.1:8000 in local mode. Workers register test identities automatically. No cloud credentials, certificates, or bucket are used. The local checkpoint is state.json, ignored by Git.

For a local CNN run, install `ml/requirements.txt` on the worker machine and create the initial model once:

    python -m pip install -r ml/requirements.txt
    python ml/worker_task.py init --out v0.safetensors
    python coordinator/app.py --local --ml --state-file artifacts/coordinator.json --initial-model v0.safetensors
    python worker/worker.py run --local --ml --worker-id alice --rounds 2
    python worker/worker.py run --local --ml --worker-id bob --rounds 2

Run the two worker commands in separate terminals. The first run downloads CIFAR-10 into `ml/data/`. The coordinator stores binary files under `artifacts/`; its JSON checkpoint holds paths and version numbers. To start a new experiment, use a fresh state file and artifact directory.

For cloud ML mode, generate `models/v0.safetensors` on a laptop, upload it to the artifact bucket, then set `enable_ml_training = true` in Terraform and apply. The VM needs only Python's standard library. Worker traffic uses the HTTPS load balancer and client certificates; model and update files pass through the coordinator's binary routes. An ML round closes when every data slice submits or belongs to an unavailable worker; heartbeats and step progress decide which workers are unavailable.

Set `enable_cloud_workers = true` to create two private CPU worker VMs that run unattended. Their outbound traffic uses Cloud NAT, while SSH remains IAP-only. On first boot, each VM proves its Google VM identity, creates its private key, and enrolls for its own certificate automatically; see [infra/DEPLOY.md](infra/DEPLOY.md). The worker service runs a configured number of rounds and retains its data cache on the VM disk.

To run the local checks from the repository root:

    python -m unittest discover -s coordinator -p "test_*.py"
    python -m unittest discover -s ml -p "test_progress.py"
    terraform -chdir=infra/foundation fmt -check
    terraform -chdir=infra/foundation validate

See [infra/DEPLOY.md](infra/DEPLOY.md) before creating paid cloud resources. Keep Terraform state, credentials, and certificate private keys out of Git.
