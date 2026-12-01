# Keep training machines off the public internet while allowing outbound downloads.
resource "google_compute_subnetwork" "workers" {
  count                    = var.enable_cloud_workers ? 1 : 0
  name                     = "training-worker-subnet"
  ip_cidr_range            = var.worker_subnet_cidr
  region                   = var.region
  network                  = google_compute_network.project.id
  private_ip_google_access = true
}

# Public NAT provides outbound access to package mirrors, CIFAR-10, and the HTTPS edge.
resource "google_compute_router" "workers" {
  count   = var.enable_cloud_workers ? 1 : 0
  name    = "training-worker-router"
  network = google_compute_network.project.id
  region  = var.region
}

resource "google_compute_router_nat" "workers" {
  count                              = var.enable_cloud_workers ? 1 : 0
  name                               = "training-worker-nat"
  router                             = google_compute_router.workers[0].name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "LIST_OF_SUBNETWORKS"

  subnetwork {
    name                    = google_compute_subnetwork.workers[0].id
    source_ip_ranges_to_nat = ["ALL_IP_RANGES"]
  }
}

# Admin SSH uses IAP. No worker ports are opened to the public internet.
resource "google_compute_firewall" "worker_iap_ssh" {
  count         = var.enable_cloud_workers ? 1 : 0
  name          = "training-allow-worker-iap-ssh"
  network       = google_compute_network.project.name
  direction     = "INGRESS"
  source_ranges = ["35.235.240.0/20"]
  target_tags   = ["training-worker"]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

# Workers have a distinct identity with no bucket permissions; all artifacts go via the coordinator.
resource "google_service_account" "worker" {
  count        = var.enable_cloud_workers ? 1 : 0
  account_id   = "training-worker"
  display_name = "Distributed training CPU workers"
}

resource "google_compute_instance" "worker" {
  for_each     = var.enable_cloud_workers ? toset(["worker-a", "worker-b"]) : toset([])
  name         = "training-${each.key}"
  machine_type = var.worker_machine_type
  zone         = var.zone
  tags         = ["training-worker"]

  boot_disk {
    initialize_params {
      image = "debian-cloud/debian-12"
      size  = 30
    }
  }

  network_interface {
    subnetwork = google_compute_subnetwork.workers[0].id
  }

  service_account {
    email  = google_service_account.worker[0].email
    scopes = ["cloud-platform"]
  }

  metadata = {
    enable-oslogin = "TRUE"
    startup-script = templatefile("${path.module}/worker-startup.sh.tftpl", {
      worker_id       = each.key
      edge_ip         = google_compute_global_address.worker_edge.address
      worker_rounds   = var.worker_rounds
      worker_b64      = filebase64("${path.module}/../../worker/worker.py")
      server_cert_b64 = base64encode(var.worker_server_certificate_pem)
      ml_files_b64 = {
        for filename in ["worker_task.py", "aggregate.py", "data.py", "model.py", "train.py"] :
        filename => filebase64("${path.module}/../../ml/${filename}")
      }
    })
  }

  depends_on = [google_compute_router_nat.workers]
}
