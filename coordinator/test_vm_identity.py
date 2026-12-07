"""Exercise Google VM token validation with an independently signed test JWT."""

import base64
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from app import make_handler
from core import Coordinator, InvalidRequest
from gcp import LocalStore
from vm_identity import GoogleVmIdentityVerifier


def encoded(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


class VmIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("openssl"):
            raise unittest.SkipTest("OpenSSL is needed to sign the independent test token")
        cls.directory = tempfile.TemporaryDirectory()
        cls.key = Path(cls.directory.name) / "key.pem"
        subprocess.run(["openssl", "genrsa", "-out", str(cls.key), "2048"],
                       check=True, capture_output=True)
        modulus = subprocess.check_output(
            ["openssl", "rsa", "-in", str(cls.key), "-noout", "-modulus"],
            stderr=subprocess.DEVNULL).decode().strip().split("=", 1)[1]
        cls.jwk = {"kid": "test-key", "kty": "RSA", "n": encoded(bytes.fromhex(modulus)),
                   "e": encoded((65537).to_bytes(3, "big"))}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def token(self, **changes):
        payload = {
            "iss": "https://accounts.google.com",
            "aud": "https://192.0.2.1:8443/enroll-cloud",
            "email": "worker@example.iam.gserviceaccount.com",
            "email_verified": True,
            "iat": 1000,
            "exp": 2000,
            "google": {"compute_engine": {
                "project_id": "training-project", "zone": "us-east1-b",
                "instance_name": "training-worker-a", "instance_id": "12345",
            }},
        }
        payload.update(changes)
        message = ".".join((encoded(json.dumps({"alg": "RS256", "kid": "test-key"}).encode()),
                            encoded(json.dumps(payload).encode())))
        signature = subprocess.check_output(
            ["openssl", "dgst", "-sha256", "-sign", str(self.key)],
            input=message.encode())
        return message + "." + encoded(signature)

    def verifier(self):
        return GoogleVmIdentityVerifier(
            "https://192.0.2.1:8443/enroll-cloud", "training-project", "us-east1-b",
            "worker@example.iam.gserviceaccount.com", fetch_keys=lambda: [self.jwk],
            clock=lambda: 1100,
        )

    def test_accepts_signed_identity_for_expected_vm(self):
        self.assertEqual(self.verifier().verify(self.token(), "worker-a"), "12345")

    def test_rejects_wrong_vm_and_audience(self):
        with self.assertRaises(ValueError):
            self.verifier().verify(self.token(), "worker-b")
        with self.assertRaises(ValueError):
            self.verifier().verify(self.token(aud="https://other.example/enroll-cloud"), "worker-a")

    def test_rejects_tampered_claims(self):
        token = self.token()
        pieces = token.split(".")
        payload = json.loads(base64.urlsafe_b64decode(pieces[1] + "=" * (-len(pieces[1]) % 4)))
        payload["google"]["compute_engine"]["instance_name"] = "training-worker-b"
        pieces[1] = encoded(json.dumps(payload).encode())
        with self.assertRaises(ValueError):
            self.verifier().verify(".".join(pieces), "worker-b")

    def test_coordinator_rotates_certificate_for_verified_vm(self):
        class Issuer:
            serial = 0

            def sign(self, csr):
                self.serial += 1
                body = base64.b64encode(f"cert-{self.serial}".encode()).decode()
                return f"-----BEGIN CERTIFICATE-----\n{body}\n-----END CERTIFICATE-----\n", []

        class Verifier:
            def verify(self, token, worker_id):
                if token != "signed-vm-token" or worker_id != "worker-a":
                    raise ValueError("unexpected VM")
                return "instance-123"

        with tempfile.TemporaryDirectory() as directory:
            coordinator = Coordinator(LocalStore(Path(directory) / "state.json"),
                                      issuer=Issuer(), vm_verifier=Verifier())
            csr = "-----BEGIN CERTIFICATE REQUEST-----\ntest\n-----END CERTIFICATE REQUEST-----"
            first = coordinator.enroll_cloud_worker("worker-a", "signed-vm-token", csr)
            original = coordinator.state["workers"]["worker-a"]["fingerprint"]
            second = coordinator.enroll_cloud_worker("worker-a", "signed-vm-token", csr)
            self.assertNotEqual(first["certificate"], second["certificate"])
            current = coordinator.state["workers"]["worker-a"]["fingerprint"]
            self.assertNotEqual(original, current)
            # GCP forwards the fingerprint without its Base64 padding.
            self.assertEqual(coordinator.get_task(current.rstrip("="))["worker_id"], "worker-a")
            with self.assertRaises(InvalidRequest):
                coordinator.get_task(original.rstrip("="))
            self.assertEqual(coordinator.state["workers"]["worker-a"]["vm_instance_id"], "instance-123")
            with self.assertRaises(InvalidRequest):
                coordinator.enroll_cloud_worker("worker-b", "signed-vm-token", csr)

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(coordinator, "enrollment"))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                body = json.dumps({"worker_id": "worker-a", "identity_token": "signed-vm-token",
                                   "csr": csr}).encode()
                request = Request(f"http://127.0.0.1:{server.server_port}/enroll-cloud",
                                  data=body, headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(json.load(response)["worker_id"], "worker-a")
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
