"""Score the model versions from a live run and line them up with the coordinator log.

    python evaluate.py --models run/models --status-log run/live_status.jsonl \
        --updates run/updates --out results/live_run.json

--models      folder with v0.safetensors, v1.safetensors, ... (momentum files are skipped)
--status-log  optional, the JSONL file from status_log.py: adds round times, dropped
              slices, rejections, and gaps in the log (a coordinator restart, or the
              logger stopped and started again), with whether state survived each
--updates     optional, the bucket's updates/ folder: adds each worker's training time
              per round, from the metadata the worker wrote into its update file

Accuracy is on the full 10,000-image CIFAR-10 test set. It also works on a single
file: python evaluate.py --models cloud-v1.safetensors
"""

import argparse
import json
import re
import statistics
import struct
from pathlib import Path

import torch
from safetensors.torch import load_file

from data import load_cifar10
from model import build_model
from train import evaluate, pick_device

VERSION_RE = re.compile(r"^v(\d+)\.safetensors$")
UPDATE_RE = re.compile(r"^s(\d+)-(.+)\.safetensors$")


def model_files(path):
    path = Path(path)
    if path.is_file():
        m = re.search(r"v(\d+)", path.name)
        return {int(m.group(1)) if m else 0: path}
    found = {}
    for f in path.iterdir():
        m = VERSION_RE.match(f.name)
        if m:
            found[int(m.group(1))] = f
    return dict(sorted(found.items()))


def safetensors_metadata(path):
    with open(path, "rb") as handle:
        (n,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(n)).get("__metadata__", {}) or {}


def read_log(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rounds_from_log(entries, every):
    """One record per new model version: when it appeared and what the round looked like."""
    rounds, start, first_submit, live_min = {}, None, None, None
    prev = None
    gap_limit = max(2.5, 2.5 * every)
    for e in entries:
        s, t = e["status"], e["t"]
        v = s.get("model_version")
        if prev is None:
            prev = e
            continue
        if t - prev["t"] > gap_limit:
            # The log has a hole (logger restarted, or coordinator down): don't time
            # a round across it. The round's clock restarts at its next slice claim.
            start, first_submit, live_min = None, None, None
        pv = prev["status"].get("model_version")
        if start is None and s.get("slice_claims"):
            start = t
        if v == pv:
            if first_submit is None and s.get("completed_slices"):
                first_submit = t
            live = s.get("live_workers")
            live_min = live if live_min is None else min(live_min, live)
        if v is not None and pv is not None and v > pv:
            rounds[v] = {
                "version": v,
                "round_id": prev["status"].get("round_id"),
                "closed_at": t,
                "round_seconds": round(t - start, 1) if start is not None else None,
                "wait_for_last_slice": round(t - first_submit, 1) if first_submit else None,
                "slices": s.get("last_round_slices", {}),
                "dropped": s.get("last_round_dropped", []),
                "rejected": s.get("last_rejected", {}),
                "min_live_workers": live_min,
            }
            start, first_submit, live_min = t, None, None
        prev = e

    gaps = []
    for a, b in zip(entries, entries[1:]):
        gap = b["t"] - a["t"]
        if gap > gap_limit:
            sa, sb = a["status"], b["status"]
            gaps.append({
                "down_seconds": round(gap, 1),
                "before": {"round_id": sa.get("round_id"), "model_version": sa.get("model_version")},
                "after": {"round_id": sb.get("round_id"), "model_version": sb.get("model_version")},
                "state_preserved": (sa.get("model_version") == sb.get("model_version") and
                                    sa.get("round_id") == sb.get("round_id")),
            })
    # A gap is either a coordinator restart or the logger being stopped and started
    # again; either way state_preserved says whether round and version survived it.
    return rounds, gaps


def worker_times(updates_dir):
    """{round_id: {worker_id: {train_seconds, local_steps, step_seconds, bytes}}}"""
    out = {}
    for rdir in Path(updates_dir).iterdir():
        if not (rdir.is_dir() and rdir.name.startswith("r") and rdir.name[1:].isdigit()):
            continue
        for f in rdir.iterdir():
            m = UPDATE_RE.match(f.name)
            if not m:
                continue
            meta = safetensors_metadata(f)
            out.setdefault(int(rdir.name[1:]), {})[m.group(2)] = {
                "shard": int(m.group(1)),
                "train_seconds": float(meta["train_seconds"]) if "train_seconds" in meta else None,
                "train_loss": float(meta["train_loss"]) if "train_loss" in meta else None,
                "bytes": f.stat().st_size,
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True)
    parser.add_argument("--status-log")
    parser.add_argument("--updates")
    parser.add_argument("--local-steps", type=int, default=50, help="H, to turn train time into step time")
    parser.add_argument("--log-every", type=float, default=1.0, help="status_log.py poll interval")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="results/live_run.json")
    args = parser.parse_args()

    device = pick_device(args.device)
    _, test = load_cifar10(args.data_root)
    model = build_model(0)

    files = model_files(args.models)
    if not files:
        raise SystemExit(f"no v*.safetensors files in {args.models}")
    log_rounds, gaps = ({}, [])
    if args.status_log:
        log_rounds, gaps = rounds_from_log(read_log(args.status_log), args.log_every)
    times = worker_times(args.updates) if args.updates else {}

    rows = []
    print(f"{'ver':>4} {'acc':>7} {'loss':>7} {'round s':>8} {'wait s':>7}  slices / dropped")
    for v, path in files.items():
        state = {k: t.float() for k, t in load_file(str(path)).items()}
        loss, acc = evaluate(model, state, test, device=device)
        row = {"version": v, "test_acc": round(acc, 4), "test_loss": round(loss, 4),
               "model_bytes": path.stat().st_size, **log_rounds.get(v, {})}
        rid = row.get("round_id", v)
        if rid in times:
            # With a log, keep only the workers the coordinator merged that round, so
            # leftover files from an earlier experiment in the same folder can't leak in.
            merged = set(row["slices"].values()) if "slices" in row else None
            row["workers"] = {
                w: {**info, "step_seconds": (round(info["train_seconds"] / args.local_steps, 4)
                                             if info["train_seconds"] else None)}
                for w, info in times[rid].items() if merged is None or w in merged
            }
        rows.append(row)
        extra = ""
        if "slices" in row:
            extra = f"{row['slices']}" + (f"  DROPPED {row['dropped']}" if row["dropped"] else "")
        print(f"v{v:<3} {acc:7.2%} {loss:7.3f} {row.get('round_seconds') or '':>8} "
              f"{row.get('wait_for_last_slice') or '':>7}  {extra}")

    trained = [r for r in rows if r["version"] > 0]
    round_secs = [r["round_seconds"] for r in trained if r.get("round_seconds")]
    clean_rounds = [r for r in trained if not r.get("dropped")]
    step_by_worker = {}
    for r in trained:
        for w, info in r.get("workers", {}).items():
            if info["step_seconds"]:
                step_by_worker.setdefault(w, []).append(info["step_seconds"])
    summary = {
        "final_version": rows[-1]["version"],
        "final_test_acc": rows[-1]["test_acc"],
        "rounds": len(trained),
        "median_round_seconds": statistics.median(round_secs) if round_secs else None,
        "median_clean_round_seconds": (statistics.median([r["round_seconds"] for r in clean_rounds
                                                          if r.get("round_seconds")])
                                       if any(r.get("round_seconds") for r in clean_rounds) else None),
        "median_step_seconds": {w: round(statistics.median(v), 4) for w, v in step_by_worker.items()},
        "rounds_with_dropped_slice": [r["version"] for r in trained if r.get("dropped")],
        "drop_round_wait_seconds": [r.get("wait_for_last_slice") for r in trained if r.get("dropped")],
        "rejected": {r["version"]: r["rejected"] for r in trained if r.get("rejected")},
        "log_gaps": gaps,
        "model_bytes": rows[-1]["model_bytes"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rounds": rows}, indent=1), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
