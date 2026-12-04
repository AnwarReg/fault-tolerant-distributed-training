# Deployment and demo

This extends the existing private VM foundation. It reserves a public IP, deploys two HTTPS frontends, creates a Google managed worker CA, and installs the coordinator as a systemd service. Two optional private CPU worker VMs can run the ML worker unattended.

## Network paths

| Purpose | Path | Gate |
| --- | --- | --- |
| Admin SSH | IAP to VM port 22 | IAM, OS Login, SSH key |
| Worker API | Load balancer port 443 to VM port 8000 | Worker mTLS certificate |
| Enrollment | Load balancer port 8443 to VM port 8001 | One-time token and CSR |
| Admin API | VM loopback port 8002 | IAP SSH session |
| Restart state | GCS artifact bucket | VM service account |
| Cloud worker egress | Private worker subnet through Cloud NAT to HTTPS edge, package mirrors, and CIFAR-10 | Outbound only |
| Cloud worker admin SSH | IAP to each worker VM port 22 | IAM, OS Login, SSH key |

The coordinator and optional worker VMs have no external IPs. Only Google frontend and health check ranges can reach coordinator ports 8000 and 8001. The IP-address server certificate is self-signed because this project has no domain. Workers explicitly trust it. It expires after 30 days.

## Prerequisites

Use the same GCP project and state bucket as the existing foundation. Install Terraform, gcloud, OpenSSL, and Python 3. Sign in with gcloud auth login and gcloud auth application-default login. Enable compute.googleapis.com, iam.googleapis.com, storage.googleapis.com, privateca.googleapis.com, certificatemanager.googleapis.com, and networksecurity.googleapis.com. Your Terraform account must be allowed to create these resources and manage CA pool IAM.

## Stage 1: reserve the IP and configure the VM

Run PowerShell from final_project/infra/foundation. Keep using your own project ID locally.

    $projectId = gcloud config get-value project
    $stateBucket = terraform -chdir=../bootstrap output -raw state_bucket_name
    terraform init -backend-config="bucket=$stateBucket"
    $artifactBucket = terraform output -raw artifact_bucket_name
    terraform fmt -check
    terraform validate
    terraform plan -var="project_id=$projectId" -var="artifact_bucket_name=$artifactBucket" -out=stage1.tfplan
    terraform apply stage1.tfplan
    $edgeIp = terraform output -raw worker_endpoint_ip

Inspect the plan for unexpected VM replacement before applying. If the artifact bucket output cannot be read, use the exact bucket name from your original foundation apply. The startup script installs the bundled Python files and service at VM boot. Apply the metadata update, then restart the VM with:

    gcloud compute instances reset training-coordinator --zone=us-east1-b --project=$projectId

The reset interrupts the current SSH session. Reconnect using IAP and check sudo systemctl status training-coordinator.

## Stage 2: upload the IP server certificate

From the same directory:

    .\create-ip-certificate.ps1 -ProjectId $projectId -IpAddress $edgeIp

The script creates .local/server.crt and .local/server.key and uploads them directly to a Compute Engine SSL certificate resource named training-server-ip. The private key stays out of Terraform state and Git. Never send server.key to a worker. If OpenSSL is not on PATH, invoke it by full path.

## Stage 3: turn on the HTTPS edge and worker CA

    terraform plan -var="project_id=$projectId" -var="artifact_bucket_name=$artifactBucket" -var="enable_edge=true" -var="server_certificate_name=training-server-ip" -out=stage3.tfplan
    terraform apply stage3.tfplan
    gcloud compute instances reset training-coordinator --zone=us-east1-b --project=$projectId

The second reset gives the coordinator its CA pool setting. Wait for both load balancer backend services to become healthy. The endpoints are https://IP on port 443 for workers and https://IP:8443 for enrollment.

## Enroll and run

SSH into the VM through IAP. Create one invitation per worker on the VM:

    curl -sS -X POST http://127.0.0.1:8002/admin/invitations -H 'Content-Type: application/json' -d '{"worker_id":"laptop-a"}'

The reply has a one-time token valid for ten minutes. On a worker laptop, from final_project:

    $edgeIp = terraform -chdir=infra/foundation output -raw worker_endpoint_ip
    python worker/worker.py enroll --url "https://${edgeIp}:8443" --server-cert infra/foundation/.local/server.crt --worker-id laptop-a --token 'PASTE_TOKEN' --cert laptop-a.crt --key laptop-a.key
    python worker/worker.py run --url "https://$edgeIp" --server-cert infra/foundation/.local/server.crt --cert laptop-a.crt --key laptop-a.key --rounds 3 --value 2

Copy only server.crt to Taha's laptop through a secure channel. Create a second invitation for laptop-b, enroll it there, and run with --value 4. Each worker creates its own private key. Keep each worker key private. For the local Docker demo, use the same procedure with unique IDs and mounted individual cert/key files.

The commands above still run the dummy smoke test. For real ML training, use `--ml` on the worker and enable ML mode on the coordinator as described next. On the VM, inspect `curl http://127.0.0.1:8002/admin/status` and `sudo journalctl -u training-coordinator -n 100 --no-pager`.

## Stage 4: two unattended CPU workers

First complete stages 1–3, then generate the initial model on a machine with Taha's ML dependencies and upload its file to the artifact bucket as `models/v0.safetensors`. In PowerShell from `infra/foundation`:

    $projectId = gcloud config get-value project
    $artifactBucket = terraform output -raw artifact_bucket_name
    gcloud storage cp .local/v0.safetensors "gs://$artifactBucket/models/v0.safetensors"
    $env:TF_VAR_worker_server_certificate_pem = Get-Content .local/server.crt -Raw
    terraform plan -var="project_id=$projectId" -var="artifact_bucket_name=$artifactBucket" -var="enable_edge=true" -var="server_certificate_name=training-server-ip" -var="enable_ml_training=true" -var="enable_cloud_workers=true" -var="local_steps=1" -var="worker_rounds=2" -out=workers.tfplan
    terraform apply workers.tfplan
    Remove-Item Env:TF_VAR_worker_server_certificate_pem
    gcloud compute instances reset training-coordinator --zone=us-east1-b --project=$projectId
    terraform output cloud_worker_names

The example uses one local training step and two tasks per worker for a short first run. Set `worker_rounds=0` when you want the service to keep training until you stop it. ML rounds close when every slice submits or belongs to an unavailable worker; `round_seconds` applies only to the dummy smoke test. Generate `.local/v0.safetensors` with `python ../../ml/worker_task.py init --out .local/v0.safetensors` if the current computer has `torch` and `safetensors`, or copy the file from Taha's machine. The ML experiment configuration is saved in `state/coordinator.json` on first use; use a fresh checkpoint for a separate experiment. Review the Terraform plan before applying, especially any existing VM replacement.

Terraform creates `training-worker-a` and `training-worker-b`, a private worker subnet, Cloud NAT, IAP-only SSH, a worker service account with no artifact-bucket role, and systemd services. The startup script installs CPU-only PyTorch, NumPy, and safetensors on each worker. This can take several minutes.

Each worker service enrolls automatically on its first start. It obtains a Google-signed VM identity token from its metadata server and creates a private key on that VM. The coordinator verifies the token's signature, project, zone, VM name, service account, and audience before asking CA Service to sign the certificate. It records the certificate fingerprint in the checkpoint. Later boots reuse the certificate while valid; renewal or VM replacement uses a fresh VM identity token and rotates the registered fingerprint. The public `server.crt` is embedded in the worker startup script; `server.key` stays on the machine that created the load balancer certificate.

The coordinator metadata update may need the reset shown above before its new enrollment route is active. Workers retry service startup after transient failures. Inspect either worker through IAP:

    gcloud compute ssh training-worker-a --zone=us-east1-b --project=$projectId --tunnel-through-iap
    sudo systemctl status training-worker
    sudo journalctl -u training-worker -n 100 --no-pager

Repeat the inspection for `training-worker-b`. After enrollment, systemd keeps the worker running across SSH disconnects and restarts it after a failure; it exits after the configured number of rounds. The service starts again after a VM reboot. The workers use HTTPS routes on the coordinator to transfer models and updates; they have no direct Cloud Storage permissions. Laptop workers still use the manual invitation flow above because they have no Google VM identity.

For a first run, watch the coordinator status and verify `models/v1.safetensors` appears in the artifact bucket. Stop one worker with `sudo systemctl stop training-worker`. After its heartbeat expires, the round closes with the other worker's update alone (`failure_policy=drop`, the default). With `-var="failure_policy=reassign"` the other worker instead receives the missing slice in the same round. Workers also include completed optimizer steps in their heartbeats. If a connected worker reports no new step for `progress_timeout_seconds` (default 300), it counts as unavailable. Set this threshold only after measuring normal CPU step times; a slow but healthy step can otherwise drop or reassign a slice unnecessarily. Check `worker_progress` and `slice_claims` during the round and `last_round_slices` and `last_round_dropped` afterward in the coordinator admin status. Bring the stopped worker back with `sudo systemctl start training-worker`; a stale update from its old assignment is rejected. Drop, takeover, and progress checks have local tests but still need a cloud run before presenting them as verified in GCP. For a failure demo, use `worker_rounds=0` so the surviving service keeps polling.

## Failure demo

1. Stop one worker process. The other submits its own slice; after the heartbeat timeout the round closes without the missing slice (`last_round_dropped` in admin status). Under `failure_policy=reassign`, the survivor instead claims the missing slice and trains it from the same model version.
2. Restart the stopped worker. Its next request makes it live again. Stale results are rejected.
3. Restart the coordinator VM. systemd starts the app again, and the app reloads state/coordinator.json from the artifact bucket.
4. Compare admin/status before and after. The round and last aggregate should survive.

This is restart recovery with one coordinator, not a zero-downtime coordinator cluster. The dummy worker retries temporary network and 502/503/504 failures, including an interrupted request during VM restart. Cloud workers renew their certificates automatically when their service starts; laptop workers still need an invitation and manual enrollment. The single JSON checkpoint and serialized writes are suitable for this small demo, not a large worker fleet.

## Teardown

Destroy the edge resources with enable_edge=true and the same certificate name, then delete the uploaded SSL certificate. The artifact bucket has force_destroy=false: remove its checkpoint objects deliberately before destroying the foundation. The bootstrap state bucket has prevent_destroy=true and must be handled last.
