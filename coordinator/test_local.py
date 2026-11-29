"""Exercise the real local HTTP and worker CLI path without GCP."""

import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import make_handler
from core import Coordinator
from gcp import LocalStore


class LocalModeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = LocalStore(Path(self.directory.name) / "state.json")
        self.coordinator = Coordinator(self.store, local_mode=True)
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.coordinator, "local")
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.worker = Path(__file__).resolve().parent.parent / "worker" / "worker.py"

    def test_two_workers_complete_a_round_and_restore_state(self):
        # Run the same commands a developer will run, using an ephemeral local port.
        url = f"http://127.0.0.1:{self.server.server_port}"
        for worker_id, value in (("alice", "2"), ("bob", "4")):
            result = subprocess.run(
                [sys.executable, str(self.worker), "run", "--local",
                 "--url", url, "--worker-id", worker_id,
                 "--rounds", "1", "--work-seconds", "0", "--value", value],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("accepted", result.stdout)
        restarted = Coordinator(self.store, local_mode=True)
        self.assertEqual(restarted.status()["completed_rounds"], 1)
        self.assertEqual(restarted.status()["last_aggregate"], 3)

    def test_local_flag_rejects_remote_server(self):
        result = subprocess.run(
            [sys.executable, str(self.worker), "run", "--local",
             "--url", "http://example.com:8000", "--worker-id", "alice"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("127.0.0.1", result.stderr)

    def test_cloud_worker_listener_has_no_local_registration(self):
        # A deployed worker listener must not inherit the local shortcut.
        cloud = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(Coordinator(self.store), "worker"),
        )
        thread = threading.Thread(target=cloud.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(
                f"http://127.0.0.1:{cloud.server_port}/local/register",
                data=b'{"worker_id":"alice"}',
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(HTTPError) as error:
                urlopen(request, timeout=3)
            self.assertEqual(error.exception.code, 404)
        finally:
            cloud.shutdown()
            cloud.server_close()


if __name__ == "__main__":
    unittest.main()
