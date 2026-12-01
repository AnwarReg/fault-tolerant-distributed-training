# Terraform: cloud foundation and worker edge

The foundation now defines a reserved public IP, HTTPS load balancer, worker mTLS, Google CA Service, boot-time coordinator installation, and two optional private CPU worker VMs with Cloud NAT. Cloud worker VMs enroll themselves at startup using Google-signed VM identity tokens; laptop workers still use invitations. See DEPLOY.md for the staged apply and demo commands. The original first-milestone notes below explain why the state bucket and private VM were created separately.

The first milestone created a custom VPC, regional subnet, private coordinator VM, VM service account, model-artifact bucket, and SSH firewall rule restricted to IAP. The service account can manage objects in the model-artifact bucket. The later edge stage adds the public load balancer and narrowly scoped certificate-request permission.

## Before applying

1. Confirm that the chosen GCP project has billing enabled and check the trial status. Set a project budget or spend control.
2. Install Terraform and gcloud, then sign in with `gcloud auth login` and `gcloud auth application-default login` from your own terminal. Never commit credential files.
3. Choose an existing project ID, globally unique names for the state and model-artifact buckets, and a region/zone. The examples use `us-east1` and `us-east1-b`.
4. Enable the Compute Engine, IAM, and Cloud Storage APIs in that project. The account applying Terraform needs permission to create the resources and use IAP/OS Login.

## Bootstrap state storage

The GCS backend requires an existing bucket. `bootstrap` uses local state to create that bucket, then `foundation` uses the bucket for remote state. Keep the bootstrap state file backed up securely; it is ignored by Git. Do not destroy this bucket while `foundation` still uses it.

From `infra/bootstrap`:

```powershell
terraform init
terraform fmt -check
terraform validate
terraform plan -var="project_id=YOUR_PROJECT_ID" -var="state_bucket_name=YOUR_GLOBALLY_UNIQUE_BUCKET"
terraform apply -var="project_id=YOUR_PROJECT_ID" -var="state_bucket_name=YOUR_GLOBALLY_UNIQUE_BUCKET"
```

## Create the foundation

From `infra/foundation`:

```powershell
terraform init -backend-config="bucket=YOUR_GLOBALLY_UNIQUE_BUCKET"
terraform fmt -check
terraform validate
terraform plan -var="project_id=YOUR_PROJECT_ID" -var="artifact_bucket_name=YOUR_UNIQUE_ARTIFACT_BUCKET"
terraform apply -var="project_id=YOUR_PROJECT_ID" -var="artifact_bucket_name=YOUR_UNIQUE_ARTIFACT_BUCKET"
```

Review each plan before applying it. Afterward, check the VM in the console: its external IP should be empty. With appropriate IAP and OS Login permissions, connect using:

```powershell
gcloud compute ssh training-coordinator --project YOUR_PROJECT_ID --zone us-east1-b --tunnel-through-iap
```

IAP is for administration. Startup scripts install the coordinator and optional worker code. The coordinator uses Private Google Access for Google APIs and Cloud Storage. The optional worker subnet uses Cloud NAT to download CPU training packages and data and reach the public HTTPS edge. The model-artifact bucket is distinct from the Terraform state bucket; object versioning is not enabled on the artifact bucket.

## Current recovery storage

The coordinator saves its current round and worker records as one JSON object in the artifact bucket. Model versions and worker updates are separate objects. This is sufficient for the planned two-worker demo.
