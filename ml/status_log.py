"""Record the coordinator's admin status during a live run. Standard library only.

Run it on the coordinator VM (the admin port listens on 127.0.0.1 only):

    python3 status_log.py --out live_status.jsonl

Every poll is one JSON line: {"t": unix_time, "status": {...}}. The terminal shows
one short line whenever a round closes, a worker drops or rejoins, or a slice is
dropped or rejected. Stop it with Ctrl+C. evaluate.py reads the file afterward.
"""

import argparse
import json
import time
from urllib.error import URLError
from urllib.request import urlopen


def poll(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def describe(prev, cur):
    """One line about what changed, or None."""
    notes = []
    if prev is None:
        notes.append("logging started")
    else:
        if cur.get("model_version") != prev.get("model_version"):
            dropped = cur.get("last_round_dropped") or []
            notes.append(f"round closed -> v{cur['model_version']}"
                         f" slices={cur.get('last_round_slices')}"
                         + (f" DROPPED={dropped}" if dropped else ""))
        if cur.get("live_workers") != prev.get("live_workers"):
            notes.append(f"live workers {prev.get('live_workers')} -> {cur.get('live_workers')}")
        if cur.get("last_rejected") and cur.get("last_rejected") != prev.get("last_rejected"):
            notes.append(f"REJECTED {cur['last_rejected']}")
    if not notes:
        return None
    return (f"{time.strftime('%H:%M:%S')}  round {cur.get('round_id')}  "
            f"v{cur.get('model_version')}  " + "; ".join(notes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8002/admin/status")
    parser.add_argument("--out", default="live_status.jsonl")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between polls")
    args = parser.parse_args()

    prev = None
    with open(args.out, "a", encoding="utf-8") as log:
        while True:
            try:
                status = poll(args.url)
            except (URLError, OSError, ValueError) as exc:
                # A coordinator restart is part of the demo: keep polling through it.
                print(f"{time.strftime('%H:%M:%S')}  coordinator unreachable ({exc}); retrying")
                time.sleep(args.every)
                continue
            log.write(json.dumps({"t": round(time.time(), 3), "status": status}) + "\n")
            log.flush()
            line = describe(prev, status)
            if line:
                print(line, flush=True)
            prev = status
            time.sleep(args.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
