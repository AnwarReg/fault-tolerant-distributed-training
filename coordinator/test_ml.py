"""Check model-file rounds and restart recovery without torch or cloud access."""

import tempfile
import unittest
import json
import copy
import threading
from array import array
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import update_format as uf
from app import make_handler
from core import Coordinator, InvalidRequest
from gcp import LocalArtifacts, LocalStore


class MlRoundTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.store = LocalStore(root / "state.json")
        self.artifacts = LocalArtifacts(root / "artifacts")
        self.artifacts.write("models/v0.safetensors", uf.write_file({"w": ([1], array("f", [10]))}))
        self.now = 1000
        self.clock = lambda: self.now
        self.coordinator = self.new_coordinator()
        self.coordinator.register_local_worker("alice")
        self.coordinator.register_local_worker("bob")

    def new_coordinator(self, progress_timeout_seconds=300, failure_policy="drop"):
        return Coordinator(self.store, clock=self.clock, local_mode=True,
                           artifacts=self.artifacts, ml_config={"local_steps": 1},
                           worker_base_url="http://127.0.0.1:8000",
                           progress_timeout_seconds=progress_timeout_seconds,
                           failure_policy=failure_policy)

    def use_reassign(self):
        self.coordinator = self.new_coordinator(failure_policy="reassign")

    def update(self, worker_id, delta, round_id=1, version=0, shard=None):
        shard = {"alice": 0, "bob": 1}[worker_id] if shard is None else shard
        return uf.write_file({"w": ([1], array("f", [delta]))}, {
            "worker_id": worker_id, "round_id": round_id,
            "base_version": version, "shard_index": shard, "num_samples": 10,
        })

    def submit(self, worker_id, round_id=1, version=0, shard=None):
        shard = {"alice": 0, "bob": 1}[worker_id] if shard is None else shard
        return self.coordinator.submit_ml(f"local:{worker_id}", {
            "round_id": round_id, "model_version": version, "shard_index": shard,
        })

    def test_two_updates_create_model_then_restart(self):
        # Equal samples with H=1 should use plain averaging of the two deltas.
        alice = self.coordinator.get_task("local:alice")
        bob = self.coordinator.get_task("local:bob")
        self.assertEqual((alice["shard_index"], bob["shard_index"]), (0, 1))
        self.assertEqual(alice["model_version"], 0)
        for worker, delta in (("alice", 2), ("bob", 4)):
            self.coordinator.upload_update(f"local:{worker}", 1, self.update(worker, delta))
            self.submit(worker)
        model, _ = uf.read_file(self.artifacts.read("models/v1.safetensors"))
        self.assertAlmostEqual(model["w"][1][0], 7)
        restarted = self.new_coordinator()
        self.assertEqual(restarted.status()["model_version"], 1)
        self.assertEqual(restarted.get_task("local:alice")["shard_index"], 0)

    def test_stale_update_and_rejected_round_do_not_advance_model(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        with self.assertRaises(InvalidRequest):
            self.coordinator.upload_update("local:alice", 1, self.update("alice", 2, version=9))
        self.coordinator.upload_update("local:alice", 1, self.update("alice", float("nan")))
        self.submit("alice")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", float("nan")))
        self.submit("bob")
        next_task = self.coordinator.get_task("local:alice")
        self.assertEqual(next_task["round_id"], 2)
        self.assertEqual(next_task["model_version"], 0)
        self.assertIn("alice/s0", self.coordinator.status()["last_rejected"])

    def test_binary_http_routes_transfer_update_and_model(self):
        # Exercise the same GET, PUT, and JSON commit order used by the ML worker.
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.coordinator, "local"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        def call(path, worker, data=None, method="GET"):
            headers = {"X-Worker-Cert-Fingerprint": f"local:{worker}"}
            request = Request(base + path, data=data, headers=headers, method=method)
            with urlopen(request, timeout=3) as response:
                return response.read()

        task = json.loads(call("/v1/task", "alice"))
        self.assertEqual(task["model_version"], 0)
        self.assertEqual(call("/v1/model/0", "alice"), self.artifacts.read("models/v0.safetensors"))
        call("/v1/task", "bob")
        call("/v1/heartbeat", "alice", json.dumps({
            "round_id": 1, "shard_index": 0, "steps_completed": 1,
        }).encode(), "POST")
        self.assertEqual(self.coordinator.status()["worker_progress"]["alice"]["steps_completed"], 1)
        for worker, delta in (("alice", 2), ("bob", 4)):
            call("/v1/update/1", worker, self.update(worker, delta), "PUT")
            call("/v1/result", worker,
                 json.dumps({"round_id": 1, "model_version": 0,
                             "shard_index": {"alice": 0, "bob": 1}[worker]}).encode(), "POST")
        self.assertEqual(self.coordinator.status()["model_version"], 1)

    def test_update_larger_than_json_limit(self):
        # This specifically covers the 64 KiB request limit that blocked CNN weights.
        values = array("f", [0.1]) * 20000
        self.artifacts.write("models/v0.safetensors", uf.write_file({"w": ([20000], values)}))
        self.coordinator.get_task("local:alice")
        update = uf.write_file({"w": ([20000], values)}, {
            "worker_id": "alice", "round_id": 1, "base_version": 0,
            "shard_index": 0, "num_samples": 10,
        })
        self.assertGreater(len(update), 65536)
        self.coordinator.upload_update("local:alice", 1, update)
        self.assertEqual(self.artifacts.read("updates/r1/s0-alice.safetensors"), update)

    def test_pending_update_survives_restart(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:alice", 1, self.update("alice", 2))
        self.submit("alice")
        restarted = self.new_coordinator()
        self.assertEqual(restarted.status()["pending_updates"], 1)
        restarted.upload_update("local:bob", 1, self.update("bob", 4))
        restarted.submit_ml("local:bob", {"round_id": 1, "model_version": 0,
                                           "shard_index": 1})
        self.assertEqual(restarted.status()["model_version"], 1)

    def test_survivor_takes_missing_slice_once(self):
        # A live worker finishes its own slice, then claims a peer's stale assignment.
        self.use_reassign()
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        self.assertEqual(self.coordinator.get_task("local:bob")["status"], "waiting")
        self.now += 21
        restarted = self.new_coordinator(failure_policy="reassign")
        takeover = restarted.get_task("local:bob")
        self.assertEqual((takeover["round_id"], takeover["shard_index"]), (1, 0))
        with self.assertRaises(InvalidRequest):
            restarted.upload_update("local:alice", 1, self.update("alice", 2))
        restarted.upload_update("local:bob", 1, self.update("bob", 2, shard=0))
        restarted.submit_ml("local:bob", {"round_id": 1, "model_version": 0,
                                           "shard_index": 0})
        model, _ = uf.read_file(self.artifacts.read("models/v1.safetensors"))
        self.assertAlmostEqual(model["w"][1][0], 7)
        self.assertEqual(restarted.status()["pending_updates"], 0)
        self.assertEqual(restarted.status()["last_round_slices"], {"1": "bob", "0": "bob"})

    def test_round_waits_for_active_takeover_without_a_deadline(self):
        # A late task request cannot close a round while takeover work is alive.
        self.use_reassign()
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.now += 180
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        task = self.coordinator.get_task("local:bob")
        self.assertEqual((task["round_id"], task["shard_index"]), (1, 0))
        self.now += 170
        self.coordinator.heartbeat("local:bob")
        self.now += 10
        self.assertEqual(self.coordinator.get_task("local:alice")["status"], "waiting")
        self.assertEqual(self.coordinator.status()["round_id"], 1)
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 2, shard=0))
        self.submit("bob", shard=0)
        self.assertEqual(self.coordinator.status()["round_id"], 2)

    def test_takeover_when_second_worker_never_joins(self):
        # A missing VM may never enroll, so its unowned slice must still run.
        self.use_reassign()
        state = copy.deepcopy(self.coordinator.state)
        del state["workers"]["alice"]
        del state["shard_assignments"]["alice"]
        self.coordinator._save(state)
        self.assertEqual(self.coordinator.get_task("local:bob")["shard_index"], 1)
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        self.now += 21
        self.assertEqual(self.coordinator.get_task("local:bob")["shard_index"], 0)

    def test_live_but_stuck_worker_loses_its_slice(self):
        # Repeated heartbeats with the same step keep a worker live, but not productive.
        coordinator = self.new_coordinator(progress_timeout_seconds=30, failure_policy="reassign")
        coordinator.ml_config["local_steps"] = 2
        coordinator.get_task("local:alice")
        coordinator.get_task("local:bob")
        coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        coordinator.submit_ml("local:bob", {"round_id": 1, "model_version": 0,
                                             "shard_index": 1})
        self.now += 10
        progress = {"round_id": 1, "shard_index": 0, "steps_completed": 1}
        coordinator.heartbeat("local:alice", progress)
        self.now += 15
        progress["steps_completed"] = 2
        coordinator.heartbeat("local:alice", progress)
        self.assertEqual(coordinator.get_task("local:bob")["status"], "waiting")
        self.now += 16
        coordinator.heartbeat("local:alice", progress)
        self.assertEqual(coordinator.get_task("local:bob")["status"], "waiting")
        self.now += 15
        coordinator.heartbeat("local:alice", progress)
        coordinator = self.new_coordinator(progress_timeout_seconds=30, failure_policy="reassign")
        takeover = coordinator.get_task("local:bob")
        self.assertEqual(takeover["shard_index"], 0)
        self.assertEqual(coordinator.status()["live_workers"], 2)
        coordinator.heartbeat("local:alice", progress)
        self.assertEqual(coordinator.status()["slice_claims"]["0"], "bob")
        with self.assertRaises(InvalidRequest):
            coordinator.upload_update("local:alice", 1, self.update("alice", 2))

    # Drop policy (the default): a dead worker's slice is left out of the round.

    def test_drop_closes_round_without_dead_worker(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        # Alice may only be slow until her heartbeat expires.
        self.now += 15
        self.assertEqual(self.coordinator.get_task("local:bob")["status"], "waiting")
        self.now += 6
        task = self.coordinator.get_task("local:bob")
        self.assertEqual((task["round_id"], task["shard_index"], task["model_version"]), (2, 1, 1))
        # Only Bob's delta is averaged: divide by updates received, not by slices.
        model, _ = uf.read_file(self.artifacts.read("models/v1.safetensors"))
        self.assertAlmostEqual(model["w"][1][0], 6)
        status = self.coordinator.status()
        self.assertEqual(status["last_round_dropped"], ["0"])
        self.assertEqual(status["last_round_slices"], {"1": "bob"})
        self.assertEqual(status["failure_policy"], "drop")

    def test_drop_never_offers_a_peers_slice(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        self.now += 21
        task = self.coordinator.get_task("local:bob")
        self.assertNotEqual(task.get("shard_index"), 0)
        self.assertEqual(self.coordinator.status()["slice_claims"], {"1": "bob"})

    def test_drop_waits_for_a_live_worker(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        for _ in range(5):
            self.now += 15
            self.coordinator.heartbeat("local:alice")
            self.assertEqual(self.coordinator.get_task("local:bob")["status"], "waiting")
        self.coordinator.upload_update("local:alice", 1, self.update("alice", 2))
        self.submit("alice")
        self.assertEqual(self.coordinator.status()["round_id"], 2)
        self.assertEqual(self.coordinator.status()["last_round_dropped"], [])

    def test_drop_rejects_late_result_and_rejoin_keeps_slice(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        self.now += 21
        self.coordinator.get_task("local:bob")
        # Alice was only slow: her round-1 work arrives after the round closed.
        with self.assertRaises(InvalidRequest):
            self.coordinator.upload_update("local:alice", 1, self.update("alice", 2))
        rejoin = self.coordinator.get_task("local:alice")
        self.assertEqual((rejoin["round_id"], rejoin["shard_index"], rejoin["model_version"]), (2, 0, 1))

    def test_drop_closes_on_submit_when_peer_already_dead(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.now += 25
        self.coordinator.heartbeat("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.assertEqual(self.submit("bob")["status"], "accepted")
        self.assertEqual(self.coordinator.status()["round_id"], 2)

    def test_drop_skips_stuck_worker(self):
        coordinator = self.new_coordinator(progress_timeout_seconds=30)
        coordinator.ml_config["local_steps"] = 2
        coordinator.get_task("local:alice")
        coordinator.get_task("local:bob")
        progress = {"round_id": 1, "shard_index": 0, "steps_completed": 1}
        coordinator.heartbeat("local:alice", progress)
        coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        coordinator.submit_ml("local:bob", {"round_id": 1, "model_version": 0, "shard_index": 1})
        # Alice keeps sending heartbeats, but her step count stops at 1.
        for _ in range(2):
            self.now += 10
            coordinator.heartbeat("local:alice", progress)
            self.assertEqual(coordinator.get_task("local:bob")["round_id"], 1)
        self.now += 11
        coordinator.heartbeat("local:alice", progress)
        self.assertEqual(coordinator.get_task("local:bob")["round_id"], 2)
        self.assertEqual(coordinator.status()["last_round_dropped"], ["0"])

    def test_drop_with_worker_that_never_joins(self):
        state = copy.deepcopy(self.coordinator.state)
        del state["workers"]["alice"]
        del state["shard_assignments"]["alice"]
        self.coordinator._save(state)
        self.coordinator.get_task("local:bob")
        self.coordinator.upload_update("local:bob", 1, self.update("bob", 4))
        self.submit("bob")
        self.now += 21
        self.assertEqual(self.coordinator.get_task("local:bob")["round_id"], 2)

    def test_drop_never_closes_an_empty_round(self):
        self.coordinator.get_task("local:alice")
        self.coordinator.get_task("local:bob")
        self.now += 100
        self.assertEqual(self.coordinator.status()["round_id"], 1)
        self.assertEqual(self.coordinator.get_task("local:bob")["round_id"], 1)
        self.assertEqual(self.coordinator.status()["model_version"], 0)

    def test_unknown_failure_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            self.new_coordinator(failure_policy="retry")


if __name__ == "__main__":
    unittest.main()
