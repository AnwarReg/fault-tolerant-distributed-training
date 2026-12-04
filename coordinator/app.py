"""HTTP entry points for cloud and explicitly enabled local development."""

import argparse
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

from core import FAILURE_POLICIES, Coordinator, InvalidRequest
from gcp import CertificateIssuer, GcsArtifacts, GcsStore, LocalArtifacts, LocalStore
from vm_identity import GoogleVmIdentityVerifier


def make_handler(coordinator, role):
    # Each listener exposes only the routes meant for its network boundary.
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, payload):
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def respond_bytes(self, data):
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def read_json(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise InvalidRequest(400, "Invalid Content-Length") from exc
            if size < 1 or size > 65536:
                raise InvalidRequest(400, "Request body must be 1 to 65536 bytes")
            try:
                payload = json.loads(self.rfile.read(size))
            except (ValueError, UnicodeDecodeError) as exc:
                raise InvalidRequest(400, "Invalid JSON") from exc
            if not isinstance(payload, dict):
                raise InvalidRequest(400, "Expected a JSON object")
            return payload

        def worker_identity(self):
            # The mTLS load balancer replaces this header with the verified cert hash.
            fingerprint = self.headers.get("X-Worker-Cert-Fingerprint", "")
            if not fingerprint:
                raise InvalidRequest(401, "Worker certificate required")
            return fingerprint

        def read_update(self):
            # A bounded binary body can carry a CNN update without inflating checkpoint JSON.
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise InvalidRequest(400, "Invalid Content-Length") from exc
            if size < 1 or size > 16 * 1024 * 1024:
                raise InvalidRequest(413, "Update must be 1 to 16 MiB")
            return self.rfile.read(size)

        def do_GET(self):
            try:
                if self.path == "/health":
                    self.respond(200, {"status": "ok"})
                elif role in ("worker", "local") and self.path == "/v1/task":
                    self.respond(200, coordinator.get_task(self.worker_identity()))
                elif role in ("worker", "local") and self.path == "/v1/status":
                    self.worker_identity()
                    self.respond(200, coordinator.status())
                elif role in ("worker", "local") and self.path.startswith("/v1/model/"):
                    try:
                        version = int(self.path.removeprefix("/v1/model/"))
                    except ValueError as exc:
                        raise InvalidRequest(400, "Invalid model version") from exc
                    self.respond_bytes(coordinator.model_bytes(self.worker_identity(), version))
                elif role in ("admin", "local") and self.path == "/admin/status":
                    self.respond(200, coordinator.status())
                else:
                    raise InvalidRequest(404, "Route not found")
            except InvalidRequest as exc:
                self.respond(exc.status, {"error": exc.message})
            except Exception:
                logging.exception("GET %s failed", self.path)
                self.respond(503, {"error": "Coordinator unavailable"})

        def do_POST(self):
            try:
                payload = self.read_json()
                if role == "local" and self.path == "/local/register":
                    result = coordinator.register_local_worker(payload.get("worker_id"))
                elif role == "enrollment" and self.path == "/enroll":
                    result = coordinator.enroll(payload.get("token"), payload.get("csr"))
                elif role == "enrollment" and self.path == "/enroll-cloud":
                    result = coordinator.enroll_cloud_worker(
                        payload.get("worker_id"), payload.get("identity_token"), payload.get("csr"),
                    )
                elif role in ("worker", "local") and self.path == "/v1/heartbeat":
                    result = coordinator.heartbeat(self.worker_identity(), payload)
                elif role in ("worker", "local") and self.path == "/v1/result":
                    result = (coordinator.submit_ml(self.worker_identity(), payload)
                              if coordinator.artifacts else coordinator.submit(self.worker_identity(), payload))
                elif role == "admin" and self.path == "/admin/invitations":
                    result = coordinator.create_invitation(payload.get("worker_id"))
                else:
                    raise InvalidRequest(404, "Route not found")
                self.respond(200, result)
            except InvalidRequest as exc:
                self.respond(exc.status, {"error": exc.message})
            except Exception:
                logging.exception("POST %s failed", self.path)
                self.respond(503, {"error": "Coordinator unavailable"})

        def do_PUT(self):
            try:
                if role not in ("worker", "local") or not self.path.startswith("/v1/update/"):
                    raise InvalidRequest(404, "Route not found")
                try:
                    round_id = int(self.path.removeprefix("/v1/update/"))
                except ValueError as exc:
                    raise InvalidRequest(400, "Invalid round ID") from exc
                self.respond(200, coordinator.upload_update(
                    self.worker_identity(), round_id, self.read_update(),
                ))
            except InvalidRequest as exc:
                self.respond(exc.status, {"error": exc.message})
            except Exception:
                logging.exception("PUT %s failed", self.path)
                self.respond(503, {"error": "Coordinator unavailable"})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Run an HTTP demo on loopback without cloud services")
    parser.add_argument("--state-file", default="state.json", help="Local-mode checkpoint path")
    parser.add_argument("--ml", action="store_true", help="Enable model training and binary file transfer")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Local model/update folder")
    parser.add_argument("--initial-model", help="Initial safetensors file for a new local ML run")
    parser.add_argument("--round-seconds", type=int, default=45)
    parser.add_argument("--required-updates", type=int, default=2)
    parser.add_argument("--local-steps", type=int, default=50)
    parser.add_argument("--progress-timeout-seconds", type=int, default=300)
    parser.add_argument("--failure-policy", choices=FAILURE_POLICIES, default="drop",
                        help="drop: close a round without a dead worker's slice; "
                             "reassign: a survivor trains it in the same round")
    args = parser.parse_args(argv)
    if (args.round_seconds < 1 or args.required_updates < 1 or args.local_steps < 1 or
            args.progress_timeout_seconds < 1):
        parser.error("Round settings must be positive")
    if args.local and args.ml and not args.initial_model and not LocalArtifacts(args.artifacts_dir).root.joinpath("models/v0.safetensors").exists():
        parser.error("New local ML runs need --initial-model")

    if args.local:
        # Local mode never opens a public interface or requests cloud credentials.
        store = LocalStore(args.state_file)
        artifacts = LocalArtifacts(args.artifacts_dir) if args.ml else None
        if args.ml and args.initial_model and not store.load():
            artifacts.write("models/v0.safetensors", Path(args.initial_model).read_bytes())
        coordinator = Coordinator(
            store, local_mode=True, artifacts=artifacts,
            ml_config={"local_steps": args.local_steps, "num_shards": args.required_updates},
            worker_base_url="http://127.0.0.1:8000", round_seconds=args.round_seconds,
            required_updates=args.required_updates,
            progress_timeout_seconds=args.progress_timeout_seconds,
            failure_policy=args.failure_policy,
        )
        listeners = [("local", "127.0.0.1", 8000)]
    else:
        # The deployed VM retains its original certificate and bucket-backed routes.
        bucket = os.getenv("ARTIFACT_BUCKET")
        store = GcsStore(bucket) if bucket else LocalStore(os.getenv("LOCAL_STATE_FILE", "state.json"))
        ca_pool = os.getenv("CA_POOL")
        issuer = CertificateIssuer(ca_pool) if ca_pool else None
        vm_identity = [os.getenv(name, "") for name in (
            "CLOUD_WORKER_AUDIENCE", "CLOUD_WORKER_PROJECT", "CLOUD_WORKER_ZONE",
            "CLOUD_WORKER_SERVICE_ACCOUNT",
        )]
        vm_verifier = GoogleVmIdentityVerifier(*vm_identity) if all(vm_identity) else None
        ml_enabled = os.getenv("TRAINING_MODE") == "ml"
        artifacts = GcsArtifacts(bucket) if ml_enabled and bucket else None
        coordinator = Coordinator(
            store, issuer, artifacts=artifacts,
            ml_config={"local_steps": int(os.getenv("LOCAL_STEPS", "50")),
                       "num_shards": int(os.getenv("REQUIRED_UPDATES", "2"))},
            worker_base_url=os.getenv("WORKER_BASE_URL", ""),
            round_seconds=int(os.getenv("ROUND_SECONDS", "45")),
            required_updates=int(os.getenv("REQUIRED_UPDATES", "2")),
            progress_timeout_seconds=int(os.getenv("PROGRESS_TIMEOUT_SECONDS", "300")),
            failure_policy=os.getenv("FAILURE_POLICY", "drop"),
            vm_verifier=vm_verifier,
        )
        listeners = [
            ("worker", "0.0.0.0", 8000),
            ("enrollment", "0.0.0.0", 8001),
            ("admin", "127.0.0.1", 8002),
        ]

    # Distinct listeners keep enrollment and administration off the worker route.
    for role, host, port in listeners:
        server = ThreadingHTTPServer((host, port), make_handler(coordinator, role))
        Thread(target=server.serve_forever, daemon=True).start()
    Event().wait()


if __name__ == "__main__":
    main()
