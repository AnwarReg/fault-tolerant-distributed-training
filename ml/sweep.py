"""Run the project's experiment grids in the simulator. Finished runs are skipped, so it can be resumed.

    python sweep.py sync         # how rarely can workers sync? H = 1..500, FedAvg vs DiLoCo
    python sweep.py failures     # accuracy vs worker failure rate
    python sweep.py stragglers   # wait for slow workers vs skip them
    python sweep.py guardrails   # corrupt updates with screening/rollback on vs off
    python sweep.py all

Add --quick for a short smoke-test version of any grid.
"""

import argparse
import json
from pathlib import Path

from data import load_cifar10
from simulate import SimConfig, run

SEEDS = [0, 1, 2]


def grid(name):
    if name == "sync":
        # Both outer optimizers: DiLoCo's momentum (lr 0.7, m 0.9) is tuned for rare syncs and
        # diverges-ish at H=1, where plain averaging (= synchronous data parallel) is the right reference.
        for outer in ["avg", "nesterov"]:
            for h in [1, 10, 50, 200, 500]:
                yield f"sync_{outer}_H{h}", {"local_steps": h, "outer": outer, "eval_every": max(1, 100 // h)}
    elif name == "failures":
        for rate in [0.0, 0.05, 0.1, 0.2, 0.3]:
            yield f"fail_{rate}", {"local_steps": 50, "fail_rate": rate}
    elif name == "stragglers":
        for policy in ["wait", "skip"]:
            for rate in [0.1, 0.3]:
                yield f"slow_{policy}_{rate}", {"local_steps": 50, "slow_rate": rate, "slow_policy": policy}
    elif name == "guardrails":
        for on in [True, False]:
            yield f"guard_{'on' if on else 'off'}", {"local_steps": 50, "corrupt_rate": 0.05,
                                                     "screen_updates": on, "rollback": on}
    else:
        raise SystemExit(f"unknown grid {name!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid", choices=["sync", "failures", "stragglers", "guardrails", "all"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--total-steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--quick", action="store_true", help="tiny budget, one seed")
    parser.add_argument("--results", default="results")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    if args.quick:
        args.total_steps, args.seeds = 200, [0]

    names = ["sync", "failures", "stragglers", "guardrails"] if args.grid == "all" else [args.grid]
    train_set, test_set = load_cifar10(args.data)
    for name in names:
        for label, overrides in grid(name):
            for seed in args.seeds:
                local_steps = min(overrides.get("local_steps", 50), args.total_steps)
                out = Path(args.results) / name / f"{label}_seed{seed}.json"
                if out.exists():
                    print(f"skip {out} (done)")
                    continue
                cfg = SimConfig(workers=args.workers, total_steps=args.total_steps, seed=seed,
                                **{**overrides, "local_steps": local_steps})
                print(f"=== {name}: {label} seed {seed} ({cfg.rounds} rounds)")
                result = run(cfg, train_set, test_set, log=lambda *_: None)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result))
                print(f"    acc {result['final_test_acc']:.4f}  sim_time {result['sim_time']:.0f}s  "
                      f"real {result['real_seconds']:.0f}s  {result['totals']}")


if __name__ == "__main__":
    main()
