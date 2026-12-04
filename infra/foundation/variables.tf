variable "project_id" {
  description = "Existing GCP project ID with billing enabled."
  type        = string
}

variable "artifact_bucket_name" {
  description = "Globally unique name for model versions, updates, and checkpoints."
  type        = string
}

variable "region" {
  description = "Region containing the coordinator subnet."
  type        = string
  default     = "us-east1"
}

variable "zone" {
  description = "Zone containing the coordinator VM."
  type        = string
  default     = "us-east1-b"
}

variable "subnet_cidr" {
  description = "Private IPv4 range for the coordinator subnet."
  type        = string
  default     = "10.42.0.0/24"
}

variable "machine_type" {
  description = "Small VM size for the coordinator; it does not train the model."
  type        = string
  default     = "e2-small"
}

variable "enable_ml_training" {
  description = "Enable safetensors model/update transfer after uploading models/v0.safetensors."
  type        = bool
  default     = false

  validation {
    condition     = !var.enable_ml_training || var.enable_edge
    error_message = "ML training requires the HTTPS worker edge."
  }
}

variable "round_seconds" {
  description = "Timeout for dummy smoke-test rounds; ML rounds finish after every data slice submits."
  type        = number
  default     = 45
}

variable "progress_timeout_seconds" {
  description = "Maximum seconds without a completed training step before a live worker's task can be reassigned."
  type        = number
  default     = 300

  validation {
    condition     = var.progress_timeout_seconds >= 1
    error_message = "progress_timeout_seconds must be positive."
  }
}

variable "failure_policy" {
  description = "What an ML round does about a dead worker: drop its slice for that round, or reassign it to a survivor."
  type        = string
  default     = "drop"

  validation {
    condition     = contains(["drop", "reassign"], var.failure_policy)
    error_message = "failure_policy must be \"drop\" or \"reassign\"."
  }
}

variable "required_updates" {
  description = "Expected worker count and number of CIFAR-10 shards."
  type        = number
  default     = 2
}

variable "local_steps" {
  description = "Training steps per worker before syncing."
  type        = number
  default     = 50
}

variable "enable_cloud_workers" {
  description = "Create two private CPU training VMs after the HTTPS edge and ML mode are ready."
  type        = bool
  default     = false

  validation {
    condition     = !var.enable_cloud_workers || (var.enable_edge && var.enable_ml_training)
    error_message = "Cloud workers require enable_edge and enable_ml_training."
  }
}

variable "worker_machine_type" {
  description = "CPU size for each of the two training workers."
  type        = string
  default     = "e2-standard-4"
}

variable "worker_rounds" {
  description = "Rounds for each worker service before it exits; 0 runs continuously."
  type        = number
  default     = 3

  validation {
    condition     = var.worker_rounds >= 0 && floor(var.worker_rounds) == var.worker_rounds
    error_message = "worker_rounds must be a nonnegative whole number."
  }
}

variable "worker_server_certificate_pem" {
  description = "Public HTTPS server certificate distributed to cloud workers for IP-based TLS verification."
  type        = string
  default     = ""

  validation {
    condition     = !var.enable_cloud_workers || can(regex("-----BEGIN CERTIFICATE-----", var.worker_server_certificate_pem))
    error_message = "Set worker_server_certificate_pem to the public server certificate when enabling workers."
  }
}

variable "worker_subnet_cidr" {
  description = "Private IPv4 range for cloud training workers."
  type        = string
  default     = "10.42.1.0/24"
}

variable "enable_edge" {
  description = "Create the public HTTPS load balancer and worker CA after uploading the IP certificate."
  type        = bool
  default     = false
}

variable "server_certificate_name" {
  description = "Name of the separately uploaded self-managed certificate for the reserved IP."
  type        = string
  default     = ""

  validation {
    condition     = !var.enable_edge || length(var.server_certificate_name) > 0
    error_message = "Set server_certificate_name when enable_edge is true."
  }
}
