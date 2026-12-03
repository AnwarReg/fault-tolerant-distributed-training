"""Enroll a worker and run either a local ML task or the dummy smoke test."""

import argparse
import hmac
import json
import itertools
import os
import ssl
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


def request_json(url, context, path, payload=None, extra_headers=None):
    # Cloud requests verify TLS; local requests use HTTP only on loopback.
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    headers.update(extra_headers or {})
    request = Request(url + path, data=body, headers=headers)
    for attempt in range(8):
        try:
            with urlopen(request, context=context, timeout=20) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in (502, 503, 504) or attempt == 7:
                raise
        except (URLError, TimeoutError):
            if attempt == 7:
                raise
        # A VM restart or brief load balancer outage should not abort training.
        time.sleep(min(2 ** attempt, 10))


def request_bytes(address, context, headers, data=None):
    # Model and update files are binary; they never enter the small JSON API.
    request = Request(address, data=data, headers=headers,
                      method="PUT" if data is not None else "GET")
    for attempt in range(8):
        try:
            with urlopen(request, context=context, timeout=60) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (502, 503, 504) or attempt == 7:
                raise
        except (URLError, TimeoutError):
            if attempt == 7:
                raise
        time.sleep(min(2 ** attempt, 10))


def enroll(args):
    # The private key stays on this worker; only its CSR crosses the network.
    key = Path(args.key)
    csr = key.with_suffix(".csr")
    if key.exists():
        raise SystemExit(f"Refusing to overwrite existing key: {key}")
    subprocess.run([
        "openssl", "req", "-new", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(key), "-out", str(csr), "-subj", f"/CN={args.worker_id}",
        "-addext", "keyUsage=digitalSignature",
        "-addext", "extendedKeyUsage=clientAuth",
    ], check=True)
    if os.name != "nt":
        key.chmod(0o600)
    context = ssl.create_default_context(cafile=args.server_cert)
    result = request_json(args.url, context, "/enroll", {
        "token": args.token,
        "csr": csr.read_text(),
    })
    Path(args.cert).write_text(result["certificate"] + "".join(result["chain"]))
    csr.unlink()
    print(f"Enrolled {result['worker_id']}; certificate saved to {args.cert}")


def _valid_worker_certificate(cert, key):
    if not cert.exists() or not key.exists():
        return False
    try:
        # Keep a valid cert and key across VM reboots; renew before expiry.
        check = subprocess.run(["openssl", "x509", "-checkend", "3600", "-noout",
                                "-in", str(cert)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
        cert_public = subprocess.check_output(
            ["openssl", "x509", "-pubkey", "-noout", "-in", str(cert)],
            stderr=subprocess.DEVNULL)
        key_public = subprocess.check_output(
            ["openssl", "pkey", "-pubout", "-in", str(key)],
            stderr=subprocess.DEVNULL)
        return check.returncode == 0 and hmac.compare_digest(cert_public, key_public)
    except (OSError, subprocess.CalledProcessError):
        return False


def enroll_cloud(args):
    cert, key = Path(args.cert), Path(args.key)
    if _valid_worker_certificate(cert, key):
        print(f"Worker certificate is valid: {cert}")
        return
    audience = args.url.rstrip("/") + "/enroll-cloud"
    identity_url = (
        "http://metadata.google.internal/computeMetadata/v1/instance/"
        "service-accounts/default/identity?" + urlencode({"audience": audience, "format": "full"})
    )
    identity_request = Request(identity_url, headers={"Metadata-Flavor": "Google"})
    with urlopen(identity_request, timeout=10) as response:
        identity_token = response.read().decode("ascii")

    # Rotate through temporary files so a failed enrollment keeps the old credentials.
    new_key = key.with_name(key.name + ".new")
    new_cert = cert.with_name(cert.name + ".new")
    csr = key.with_name(key.stem + ".csr.new")
    try:
        subprocess.run([
            "openssl", "req", "-new", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(new_key), "-out", str(csr),
            "-subj", f"/CN={args.worker_id}",
            "-addext", "keyUsage=digitalSignature",
            "-addext", "extendedKeyUsage=clientAuth",
        ], check=True, stdout=subprocess.DEVNULL)
        new_key.chmod(0o600)
        context = ssl.create_default_context(cafile=args.server_cert)
        result = request_json(args.url, context, "/enroll-cloud", {
            "worker_id": args.worker_id,
            "identity_token": identity_token,
            "csr": csr.read_text(),
        })
        new_cert.write_text(result["certificate"] + "".join(result["chain"]))
        os.replace(new_key, key)
        os.replace(new_cert, cert)
        print(f"Enrolled {result['worker_id']} using its Google VM identity")
    finally:
        for temporary in (new_key, new_cert, csr):
            temporary.unlink(missing_ok=True)


def run(args):
    if args.local:
        # This shortcut is deliberately limited to the same machine.
        url = args.url or "http://127.0.0.1:8000"
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            raise SystemExit("Local mode requires an HTTP URL on 127.0.0.1 or localhost")
        context = None
        registration = request_json(url, context, "/local/register", {"worker_id": args.worker_id})
        headers = {"X-Worker-Cert-Fingerprint": registration["fingerprint"]}
    else:
        # Cloud mode still proves possession of the worker's private key with mTLS.
        url = args.url
        context = ssl.create_default_context(cafile=args.server_cert)
        context.load_cert_chain(args.cert, args.key)
        headers = {}
    if args.ml:
        # Keep one trainer per worker process so its optimizer state survives rounds.
        sys.path.insert(0, str(Path(args.ml_dir).resolve()))
        from worker_task import WorkerTrainer
        trainer = WorkerTrainer(data_root=args.data_root)
    previous_task = None
    # A systemd worker uses zero for an unbounded task loop; demos can use a fixed count.
    rounds = itertools.count() if args.rounds == 0 else range(args.rounds)
    for _ in rounds:
        # Keep polling after submission so a dead peer's slice can be assigned in this round.
        while True:
            task = request_json(url, context, "/v1/task", extra_headers=headers)
            task_key = (task["round_id"], task.get("shard_index"))
            if task.get("status") != "waiting" and task_key != previous_task:
                break
            request_json(url, context, "/v1/heartbeat", {}, headers)
            time.sleep(3)
        print("Task:", task)
        if args.ml:
            stop = Event()
            progress = [0]

            def record_progress(step):
                # The heartbeat thread reads the latest completed optimizer step.
                progress[0] = step

            def keep_alive():
                # Heartbeats carry task progress; connectivity alone cannot show training is moving.
                while not stop.wait(10):
                    try:
                        request_json(url, context, "/v1/heartbeat", {
                            "round_id": task["round_id"],
                            "shard_index": task["shard_index"],
                            "steps_completed": progress[0],
                        }, headers)
                    except (HTTPError, URLError, TimeoutError):
                        pass

            heartbeat = Thread(target=keep_alive, daemon=True)
            heartbeat.start()
            try:
                model = request_bytes(task["model_url"], context, headers)
                update, info = trainer.run_task(task, model, progress_callback=record_progress)
                request_bytes(task["update_url"], context,
                              {**headers, "Content-Type": "application/octet-stream"}, update)
                result = request_json(url, context, "/v1/result", {
                    "round_id": task["round_id"],
                    "model_version": task["model_version"],
                    "shard_index": task["shard_index"],
                    "num_samples": info["num_samples"],
                    "train_loss": info["train_loss"],
                }, headers)
                print("Result:", result)
            except HTTPError as exc:
                if exc.code != 409:
                    raise
                # A skipped round should not carry its local optimizer state forward.
                trainer.optimizer_state = None
                previous_task = None
                print("Round changed while training; fetching a fresh task")
            else:
                previous_task = task_key
            finally:
                stop.set()
                heartbeat.join(timeout=1)
            continue
        remaining = args.work_seconds
        while remaining > 0:
            interval = min(remaining, 10)
            time.sleep(interval)
            remaining -= interval
            request_json(url, context, "/v1/heartbeat", {}, headers)
        result = request_json(url, context, "/v1/result", {
            "round_id": task["round_id"],
            "value": args.value,
            "weight": args.weight,
        }, headers)
        print("Result:", result)
        previous_task = task_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("enroll", "enroll-cloud", "run"):
        command = subcommands.add_parser(name)
        command.add_argument("--url", help="Cloud HTTPS URL, or local HTTP URL with --local")
        command.add_argument("--server-cert")
        command.add_argument("--cert")
        command.add_argument("--key")
        if name in ("enroll", "enroll-cloud"):
            command.add_argument("--worker-id", required=True)
            if name == "enroll":
                command.add_argument("--token", required=True)
        else:
            command.add_argument("--local", action="store_true")
            command.add_argument("--worker-id", help="Required with --local")
            command.add_argument("--rounds", type=int, default=1, help="Rounds to run; 0 keeps a cloud worker running")
            command.add_argument("--work-seconds", type=float, default=2)
            command.add_argument("--value", type=float, default=1.0)
            command.add_argument("--weight", type=int, default=1)
            command.add_argument("--ml", action="store_true", help="Train using ml/worker_task.py")
            command.add_argument("--ml-dir", default="ml", help="Directory containing worker_task.py")
            command.add_argument("--data-root", default="ml/data", help="CIFAR-10 cache directory")
    args = parser.parse_args()
    # Enforce cloud credentials only for the commands that actually use mTLS.
    if args.command != "run" or not args.local:
        required = ("url", "server_cert", "cert", "key")
    else:
        required = ("worker_id",)
    missing = [name.replace("_", "-") for name in required if not getattr(args, name)]
    if missing:
        parser.error("Missing required options: " + ", ".join("--" + name for name in missing))
    if args.command == "run" and args.rounds < 0:
        parser.error("--rounds must be zero or positive")
    if args.command == "enroll":
        enroll(args)
    elif args.command == "enroll-cloud":
        enroll_cloud(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
