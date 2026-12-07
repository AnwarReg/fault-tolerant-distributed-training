"""Check on the parallel sweep (one `sweep.py all --seeds N` process per seed). Read-only.

    python watch_sweep.py            # one status report
    python watch_sweep.py --loop 300 # refresh every 5 minutes (Ctrl+C to stop)

Reads results/sweep_pids.json (written at launch), the result JSONs, and results/sweep_s*.log/.err.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
FALLBACK_RUN_SECONDS = 300  # guess per run while 3 run in parallel, until real timings exist


def expected_runs():
    # Same grid as sweep.py, copied so this script doesn't need to import torch.
    labels = {"sync": [f"sync_{o}_H{h}" for o in ["avg", "nesterov"] for h in [1, 10, 50, 200, 500]],
              "failures": [f"fail_{r}" for r in [0.0, 0.05, 0.1, 0.2, 0.3]],
              "stragglers": [f"slow_{p}_{r}" for p in ["wait", "skip"] for r in [0.1, 0.3]],
              "guardrails": ["guard_on", "guard_off"]}
    return [(g, f"{label}_seed{{}}.json") for g, ls in labels.items() for label in ls]


def alive(pid):
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        import os
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def current_run(seed):
    log = RESULTS / f"sweep_s{seed}.log"
    if not log.exists():
        return "(no log yet)"
    starts = [l for l in log.read_text(errors="replace").splitlines() if l.startswith("===")]
    return starts[-1][4:] if starts else "(starting up)"


def report():
    info = json.loads((RESULTS / "sweep_pids.json").read_text())
    launched = datetime.fromisoformat(info["launched"])
    runs = expected_runs()
    total_all = done_all = 0
    etas = []
    now = datetime.now(launched.tzinfo)
    print(f"Sweep status at {now:%a %b %d %I:%M %p}  (launched {launched:%I:%M %p}, "
          f"{str(now - launched).split('.')[0]} ago)\n")

    for seed, pid in info["pids"].items():
        done, new_times = 0, []
        for grid, pattern in runs:
            f = RESULTS / grid / pattern.format(seed)
            if f.exists():
                done += 1
                if f.stat().st_mtime > launched.timestamp():
                    new_times.append(json.loads(f.read_text())["real_seconds"])
        total = len(runs)
        total_all += total
        done_all += done
        is_alive = alive(pid)
        err = RESULTS / f"sweep_s{seed}.err"
        err_text = err.read_text(errors="replace").strip() if err.exists() else ""
        if done == total:
            state = "DONE"
        elif is_alive:
            state = "running"
        else:
            state = "STOPPED EARLY (rerun the same command to resume)"
        per_run = sum(new_times) / len(new_times) if new_times else FALLBACK_RUN_SECONDS
        left = (total - done) * per_run if state == "running" else 0
        etas.append(left)
        basis = f"avg {per_run:.0f}s/run over {len(new_times)}" if new_times else "guessed"
        print(f"seed {seed} [pid {pid}] {state}: {done}/{total} runs  ~{left / 60:.0f} min left ({basis})")
        if state == "running":
            print(f"    now: {current_run(seed)}")
        if err_text:
            print("    stderr (last lines):")
            for line in err_text.splitlines()[-5:]:
                print(f"      {line}")

    print(f"\nOverall: {done_all}/{total_all} runs done")
    if max(etas) > 0:
        finish = now + timedelta(seconds=max(etas))
        print(f"ETA: about {finish:%I:%M %p} (slowest process sets the finish time)")
    elif done_all == total_all:
        print("All done. Next: python plot.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loop", type=int, metavar="SECONDS", help="refresh every SECONDS")
    args = parser.parse_args()
    while True:
        report()
        if not args.loop:
            break
        time.sleep(args.loop)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
