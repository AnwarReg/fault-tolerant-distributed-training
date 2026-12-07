"""Round state transitions shared by the HTTP listeners."""

import base64
import copy
import hashlib
import re
import secrets
import ssl
import threading
import time
from urllib.error import HTTPError

import update_format as uf


DEFAULT_ML_CONFIG = {
    "num_shards": 2, "shard_mode": "iid", "data_seed": 0,
    "local_steps": 50, "batch_size": 64, "inner_optimizer": "adamw",
    "inner_lr": 0.001, "weight_decay": 0.0, "dirichlet_alpha": 0.5,
}
# "drop": close a round without a dead worker's slice; the owner trains it again on rejoin.
# "reassign": a survivor trains the dead worker's slice in the same round.
FAILURE_POLICIES = ("drop", "reassign")


class InvalidRequest(Exception):
    def __init__(self, status, message):
        self.status = status
        self.message = message
        super().__init__(message)


class Coordinator:
    def __init__(self, store, issuer=None, clock=time.time, round_seconds=45,
                 heartbeat_seconds=20, required_updates=2, local_mode=False,
                 artifacts=None, ml_config=None, worker_base_url="", vm_verifier=None,
                 progress_timeout_seconds=300, failure_policy="drop"):
        if failure_policy not in FAILURE_POLICIES:
            raise ValueError(f"failure_policy must be one of {FAILURE_POLICIES}")
        self.failure_policy = failure_policy
        self.store = store
        self.issuer = issuer
        self.local_mode = local_mode
        self.clock = clock
        self.round_seconds = round_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.progress_timeout_seconds = progress_timeout_seconds
        self.required_updates = required_updates
        self.artifacts = artifacts
        self.ml_config = {**DEFAULT_ML_CONFIG, **(ml_config or {})}
        self.worker_base_url = worker_base_url.rstrip("/")
        self.vm_verifier = vm_verifier
        self.lock = threading.RLock()
        self.state = store.load() or {
            "round_id": 1,
            "round_started": clock(),
            "workers": {},
            "invitations": {},
            "updates": {},
            "completed_rounds": 0,
            "last_aggregate": None,
            "last_round_workers": [],
        }
        if artifacts:
            # Keep the version separate from the round: a rejected round creates no model.
            self.state.setdefault("model_version", 0)
            self.state.setdefault("momentum_path", None)
            self.state.setdefault("recent_accepted_norms", [])
            self.state.setdefault("shard_assignments", {})
            self.state.setdefault("shard_claims", {})
            self.state.setdefault("last_rejected", {})
            self.state.setdefault("experiment", self.ml_config)
            self.ml_config = self.state["experiment"]

    def _save(self, new_state):
        # Publish a transition only after durable storage acknowledges it.
        self.store.save(new_state)
        self.state = new_state

    def _worker(self, state, fingerprint):
        # The load balancer omits the final Base64 padding on SHA-256 fingerprints.
        if not self.local_mode and len(fingerprint) == 43:
            fingerprint += "="
        for worker_id, worker in state["workers"].items():
            if secrets.compare_digest(worker["fingerprint"], fingerprint):
                return worker_id, worker
        raise InvalidRequest(403, "Unknown worker certificate")

    def _finish_round(self, state, now):
        if self.artifacts:
            return self._finish_ml_round(state, now)
        updates = list(state["updates"].values())
        if not updates:
            state["round_started"] = now
            return
        total_weight = sum(update["weight"] for update in updates)
        state["last_aggregate"] = sum(
            update["value"] * update["weight"] for update in updates
        ) / total_weight
        state["last_round_workers"] = list(state["updates"])
        state["completed_rounds"] += 1
        state["round_id"] += 1
        state["round_started"] = now
        state["updates"] = {}

    def _finish_ml_round(self, state, now):
        # Read only update paths chosen by the coordinator, never a URL from a worker.
        version = state["model_version"]
        model, _ = uf.read_file(self.artifacts.read(f"models/v{version}.safetensors"))
        accepted, rejected, norms = [], {}, {}
        for shard, entry in state["updates"].items():
            worker_id = entry["worker_id"]
            update_key = f"{worker_id}/s{shard}"
            try:
                tensors, metadata = uf.read_file(self.artifacts.read(entry["path"]))
                if (metadata.get("worker_id") != worker_id or
                        metadata.get("round_id") != str(state["round_id"]) or
                        metadata.get("shard_index") != shard):
                    reason = "worker, shard, or round metadata mismatch"
                else:
                    reason = uf.check_update(tensors, metadata, model, version)
                if reason:
                    rejected[update_key] = reason
                else:
                    norms[update_key] = uf.norm(tensors)
                    accepted.append((update_key, tensors, int(metadata["num_samples"])))
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                rejected[update_key] = f"invalid update: {exc}"
        rejected.update(uf.screen_norms(norms, state["recent_accepted_norms"]))
        accepted = [entry for entry in accepted if entry[0] not in rejected]

        if accepted:
            momentum = (uf.read_file(self.artifacts.read(state["momentum_path"]))[0]
                        if state["momentum_path"] else None)
            outer = "avg" if self.ml_config["local_steps"] == 1 else "nesterov"
            new_model, new_momentum = uf.combine(
                model, [(tensors, samples) for _, tensors, samples in accepted],
                momentum, outer=outer,
            )
            next_version = version + 1
            self.artifacts.write(f"models/v{next_version}.safetensors", uf.write_file(new_model))
            momentum_path = None
            if new_momentum:
                momentum_path = f"models/v{next_version}.momentum.safetensors"
                self.artifacts.write(momentum_path, uf.write_file(new_momentum))
            # The checkpoint changes only after both version files are durable.
            state["model_version"] = next_version
            state["momentum_path"] = momentum_path
            state["recent_accepted_norms"] = (
                state["recent_accepted_norms"] + [norms[key] for key, _, _ in accepted]
            )[-50:]
        state["last_rejected"] = rejected
        state["last_round_dropped"] = [
            str(shard) for shard in range(self.ml_config["num_shards"])
            if str(shard) not in state["updates"]
        ]
        state["last_round_workers"] = [entry["worker_id"] for entry in state["updates"].values()]
        state["last_round_slices"] = {
            shard: entry["worker_id"] for shard, entry in state["updates"].items()
        }
        state["completed_rounds"] += 1
        state["round_id"] += 1
        state["round_started"] = now
        state["updates"] = {}
        state["shard_claims"] = {}

    def _assign_shard(self, state, worker_id):
        # A rejoining worker keeps its original data slice.
        assignments = state["shard_assignments"]
        if worker_id not in assignments:
            available = set(range(self.ml_config["num_shards"])) - set(assignments.values())
            if not available:
                raise InvalidRequest(409, "All training shards are assigned")
            assignments[worker_id] = min(available)
        return assignments[worker_id]

    def _drop_ready(self, state, now):
        # Under "drop", close once every slice is submitted or held by an unavailable
        # worker. At least one update is required, so a round never closes empty.
        if self.failure_policy != "drop" or not state["updates"]:
            return False
        owners = {index: name for name, index in state["shard_assignments"].items()}
        for shard in range(self.ml_config["num_shards"]):
            if str(shard) in state["updates"]:
                continue
            holder = state["shard_claims"].get(str(shard), owners.get(shard))
            if not self._holder_unavailable(state, holder, shard, now):
                return False
        return True

    def _holder_unavailable(self, state, holder, shard, now):
        # Missed heartbeats detect a lost worker. Unchanged step counts detect a
        # connected worker whose training task has stopped making progress.
        if holder is None:
            return now - state["round_started"] > self.heartbeat_seconds
        worker = state["workers"][holder]
        if now - max(worker["last_heartbeat"], state["round_started"]) > self.heartbeat_seconds:
            return True
        return (worker.get("assigned_round") == state["round_id"] and
                worker.get("assigned_shard") == shard and
                now - worker.get("progress_at", state["round_started"]) > self.progress_timeout_seconds)

    def create_invitation(self, worker_id):
        if not isinstance(worker_id, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", worker_id):
            raise InvalidRequest(400, "Invalid worker_id")
        with self.lock:
            if worker_id in self.state["workers"]:
                raise InvalidRequest(409, "Worker already enrolled")
            token = secrets.token_urlsafe(32)
            state = copy.deepcopy(self.state)
            state["invitations"][hashlib.sha256(token.encode()).hexdigest()] = {
                "worker_id": worker_id,
                "expires_at": self.clock() + 600,
            }
            self._save(state)
            return {"worker_id": worker_id, "token": token, "expires_in_seconds": 600}

    def register_local_worker(self, worker_id):
        # Local registration replaces certificate enrollment only for a loopback demo.
        if not self.local_mode:
            raise InvalidRequest(404, "Local registration is disabled")
        if not isinstance(worker_id, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", worker_id):
            raise InvalidRequest(400, "Invalid worker_id")
        fingerprint = f"local:{worker_id}"
        with self.lock:
            existing = self.state["workers"].get(worker_id)
            if existing:
                if existing["fingerprint"] != fingerprint:
                    raise InvalidRequest(409, "Worker ID already enrolled")
                return {"worker_id": worker_id, "fingerprint": fingerprint}
            state = copy.deepcopy(self.state)
            state["workers"][worker_id] = {
                "fingerprint": fingerprint,
                "last_heartbeat": 0,
                "assigned_round": 0,
            }
            if self.artifacts:
                self._assign_shard(state, worker_id)
            self._save(state)
            return {"worker_id": worker_id, "fingerprint": fingerprint}

    def enroll(self, token, csr):
        if not isinstance(token, str) or not isinstance(csr, str) or len(csr) > 16384:
            raise InvalidRequest(400, "Token and CSR are required")
        if "-----BEGIN CERTIFICATE REQUEST-----" not in csr:
            raise InvalidRequest(400, "CSR must be PEM encoded")
        if self.issuer is None:
            raise InvalidRequest(503, "Certificate issuer is not configured")
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with self.lock:
            invitation = self.state["invitations"].get(token_hash)
            if invitation is None or invitation["expires_at"] < self.clock():
                raise InvalidRequest(403, "Invitation is invalid or expired")
            worker_id = invitation["worker_id"]
            if worker_id in self.state["workers"]:
                raise InvalidRequest(409, "Worker already enrolled")
            certificate, chain = self.issuer.sign(csr)
            fingerprint = base64.b64encode(hashlib.sha256(
                ssl.PEM_cert_to_DER_cert(certificate)
            ).digest()).decode("ascii")
            state = copy.deepcopy(self.state)
            del state["invitations"][token_hash]
            state["workers"][worker_id] = {
                "fingerprint": fingerprint,
                "last_heartbeat": 0,
                "assigned_round": 0,
            }
            if self.artifacts:
                self._assign_shard(state, worker_id)
            self._save(state)
            return {"worker_id": worker_id, "certificate": certificate, "chain": chain}

    def enroll_cloud_worker(self, worker_id, identity_token, csr):
        # Google signs the VM identity; only the two expected instances may join automatically.
        if worker_id not in ("worker-a", "worker-b") or not isinstance(csr, str) or len(csr) > 16384:
            raise InvalidRequest(400, "Invalid cloud worker enrollment")
        if "-----BEGIN CERTIFICATE REQUEST-----" not in csr:
            raise InvalidRequest(400, "CSR must be PEM encoded")
        if self.issuer is None or self.vm_verifier is None:
            raise InvalidRequest(503, "Cloud enrollment is not configured")
        try:
            vm_instance_id = self.vm_verifier.verify(identity_token, worker_id)
        except ValueError as exc:
            raise InvalidRequest(403, "VM identity was not accepted") from exc
        with self.lock:
            state = copy.deepcopy(self.state)
            if self.artifacts:
                self._assign_shard(state, worker_id)
            certificate, chain = self.issuer.sign(csr)
            fingerprint = base64.b64encode(hashlib.sha256(
                ssl.PEM_cert_to_DER_cert(certificate)
            ).digest()).decode("ascii")
            # Re-enrollment rotates a certificate after expiry or VM replacement.
            state["workers"][worker_id] = {
                "fingerprint": fingerprint,
                "vm_instance_id": vm_instance_id,
                "last_heartbeat": 0,
                "assigned_round": 0,
            }
            self._save(state)
            return {"worker_id": worker_id, "certificate": certificate, "chain": chain}

    def get_task(self, fingerprint):
        with self.lock:
            state = copy.deepcopy(self.state)
            worker_id, worker = self._worker(state, fingerprint)
            now = self.clock()
            # ML rounds finish when every slice submits; only dummy rounds use a deadline.
            if not self.artifacts and now - state["round_started"] >= self.round_seconds:
                self._finish_round(state, now)
            worker["last_heartbeat"] = now
            shard_index = None
            if self.artifacts and self._drop_ready(state, now):
                self._finish_round(state, now)
            if self.artifacts:
                # Offer a worker its usual slice first. Once it finishes, a dead peer's
                # unsubmitted slice can be claimed without changing permanent ownership.
                own_shard = self._assign_shard(state, worker_id)
                claims = state["shard_claims"]
                done = state["updates"]
                if str(own_shard) not in done and claims.get(str(own_shard), worker_id) == worker_id:
                    shard_index = own_shard
                elif self.failure_policy == "reassign":
                    owners = {index: name for name, index in state["shard_assignments"].items()}
                    for candidate in range(self.ml_config["num_shards"]):
                        holder = claims.get(str(candidate), owners.get(candidate))
                        if (holder != worker_id and str(candidate) not in done and
                                self._holder_unavailable(state, holder, candidate, now)):
                            shard_index = candidate
                            claims[str(candidate)] = worker_id
                            break
                if shard_index is not None:
                    claims[str(shard_index)] = worker_id
                    if (worker.get("assigned_round") != state["round_id"] or
                            worker.get("assigned_shard") != shard_index or
                            "progress_at" not in worker):
                        # Start the progress clock once for each new task, not on retries.
                        worker["steps_completed"] = 0
                        worker["progress_at"] = now
                    worker["assigned_shard"] = shard_index
                    worker["assigned_round"] = state["round_id"]
            else:
                worker["assigned_round"] = state["round_id"]
            self._save(state)
            if self.artifacts and shard_index is None:
                return {"status": "waiting", "round_id": state["round_id"]}
            task = {
                "worker_id": worker_id,
                "round_id": state["round_id"],
                "model_version": state["model_version"] if self.artifacts else state["round_id"] - 1,
            }
            if self.artifacts:
                task.update(self.ml_config)
                task["shard_index"] = shard_index
                task["model_url"] = f"{self.worker_base_url}/v1/model/{task['model_version']}"
                task["update_url"] = f"{self.worker_base_url}/v1/update/{task['round_id']}"
            else:
                task["task"] = "dummy-training"
            return task

    def model_bytes(self, fingerprint, version):
        if not self.artifacts:
            raise InvalidRequest(404, "Model files are disabled")
        with self.lock:
            self._worker(self.state, fingerprint)
            if version != self.state["model_version"]:
                raise InvalidRequest(409, "Model version is no longer current")
            return self.artifacts.read(f"models/v{version}.safetensors")

    def upload_update(self, fingerprint, round_id, data):
        if not self.artifacts:
            raise InvalidRequest(404, "Model updates are disabled")
        with self.lock:
            worker_id, worker = self._worker(self.state, fingerprint)
            if round_id != self.state["round_id"] or worker["assigned_round"] != round_id:
                raise InvalidRequest(409, "Worker has no current assignment")
            try:
                _, metadata = uf.read_file(data)
            except (ValueError, KeyError, TypeError) as exc:
                raise InvalidRequest(400, f"Invalid model update: {exc}") from exc
            shard = metadata.get("shard_index")
            if (shard != str(worker.get("assigned_shard")) or
                    self.state["shard_claims"].get(shard) != worker_id):
                raise InvalidRequest(409, "Worker does not own this slice in the current round")
            if shard in self.state["updates"]:
                raise InvalidRequest(409, "Slice update already submitted")
            if (metadata.get("worker_id") != worker_id or
                    metadata.get("round_id") != str(round_id) or
                    metadata.get("base_version") != str(self.state["model_version"])):
                raise InvalidRequest(400, "Update identity, round, or model version mismatch")
            path = f"updates/r{round_id}/s{shard}-{worker_id}.safetensors"
            self.artifacts.write(path, data)
            return {"status": "uploaded", "path": path}

    def submit_ml(self, fingerprint, payload):
        if not self.artifacts:
            raise InvalidRequest(404, "Model updates are disabled")
        try:
            round_id = int(payload["round_id"])
            version = int(payload["model_version"])
            shard = str(int(payload["shard_index"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRequest(400, "round_id, model_version, and shard_index are required") from exc
        with self.lock:
            state = copy.deepcopy(self.state)
            worker_id, worker = self._worker(state, fingerprint)
            if round_id == state["round_id"] - 1 and worker_id in state["last_round_workers"]:
                return {"status": "duplicate", "round_id": round_id}
            if (round_id != state["round_id"] or version != state["model_version"] or
                    worker["assigned_round"] != round_id or
                    str(worker.get("assigned_shard")) != shard or
                    state["shard_claims"].get(shard) != worker_id):
                raise InvalidRequest(409, "Update belongs to a stale assignment")
            if shard in state["updates"]:
                return {"status": "duplicate", "round_id": round_id}
            path = f"updates/r{round_id}/s{shard}-{worker_id}.safetensors"
            try:
                self.artifacts.read(path)
            except (FileNotFoundError, HTTPError) as exc:
                if isinstance(exc, HTTPError) and exc.code != 404:
                    raise
                raise InvalidRequest(400, "Upload the update file first") from exc
            state["updates"][shard] = {"path": path, "worker_id": worker_id}
            worker["last_heartbeat"] = self.clock()
            # Under "reassign", let the next task request decide whether a timed-out
            # slice can be taken over; closing here would discard a survivor's chance to help.
            now = self.clock()
            if len(state["updates"]) >= self.ml_config["num_shards"] or self._drop_ready(state, now):
                self._finish_round(state, now)
            self._save(state)
            return {"status": "accepted", "round_id": round_id}

    def heartbeat(self, fingerprint, payload=None):
        with self.lock:
            state = copy.deepcopy(self.state)
            worker_id, worker = self._worker(state, fingerprint)
            now = self.clock()
            # Count only progress for this worker's current claimed slice.
            if payload and "steps_completed" in payload:
                try:
                    round_id = int(payload["round_id"])
                    shard = int(payload["shard_index"])
                    steps = int(payload["steps_completed"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise InvalidRequest(400, "Invalid task progress") from exc
                if steps < 0 or steps > self.ml_config["local_steps"]:
                    raise InvalidRequest(400, "Task progress is outside the expected range")
                if (round_id == state["round_id"] and
                        worker.get("assigned_round") == round_id and
                        worker.get("assigned_shard") == shard and
                        state.get("shard_claims", {}).get(str(shard)) == worker_id and
                        steps > worker.get("steps_completed", 0)):
                    worker["steps_completed"] = steps
                    worker["progress_at"] = now
            worker["last_heartbeat"] = now
            self._save(state)
            return {"worker_id": worker_id, "status": "alive"}

    def submit(self, fingerprint, payload):
        try:
            round_id = int(payload["round_id"])
            value = float(payload["value"])
            weight = int(payload.get("weight", 1))
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRequest(400, "round_id, value, and weight must be numeric") from exc
        if not (-1e6 <= value <= 1e6) or not (1 <= weight <= 1000000):
            raise InvalidRequest(400, "Update is non-finite or outside allowed limits")
        with self.lock:
            state = copy.deepcopy(self.state)
            worker_id, worker = self._worker(state, fingerprint)
            if round_id == state["round_id"] - 1 and worker_id in state["last_round_workers"]:
                return {"status": "duplicate", "round_id": round_id}
            if round_id != state["round_id"]:
                raise InvalidRequest(409, "Update belongs to a stale round")
            if worker["assigned_round"] != round_id:
                raise InvalidRequest(409, "Worker has no assignment for this round")
            if worker_id in state["updates"]:
                return {"status": "duplicate", "round_id": round_id}
            state["updates"][worker_id] = {"value": value, "weight": weight}
            worker["last_heartbeat"] = self.clock()
            if len(state["updates"]) >= self.required_updates or (
                self.clock() - state["round_started"] >= self.round_seconds
            ):
                self._finish_round(state, self.clock())
            self._save(state)
            return {"status": "accepted", "round_id": round_id}

    def status(self):
        with self.lock:
            now = self.clock()
            return {
                "round_id": self.state["round_id"],
                "completed_rounds": self.state["completed_rounds"],
                "live_workers": sum(
                    now - worker["last_heartbeat"] <= self.heartbeat_seconds
                    for worker in self.state["workers"].values()
                ),
                "pending_updates": len(self.state["updates"]),
                "last_aggregate": self.state["last_aggregate"],
                "model_version": self.state.get("model_version"),
                "last_rejected": self.state.get("last_rejected", {}),
                "slice_claims": self.state.get("shard_claims", {}),
                "completed_slices": list(self.state["updates"]) if self.artifacts else [],
                "last_round_slices": self.state.get("last_round_slices", {}),
                "last_round_dropped": self.state.get("last_round_dropped", []),
                "failure_policy": self.failure_policy if self.artifacts else None,
                "worker_progress": {
                    worker_id: {
                        "round_id": worker.get("assigned_round"),
                        "shard_index": worker.get("assigned_shard"),
                        "steps_completed": worker.get("steps_completed", 0),
                        "seconds_since_progress": (round(now - worker["progress_at"])
                                                   if "progress_at" in worker else None),
                    }
                    for worker_id, worker in self.state["workers"].items()
                } if self.artifacts else {},
            }
