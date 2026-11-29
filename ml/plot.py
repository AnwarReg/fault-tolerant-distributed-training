"""Plot sweep results: python plot.py [--results results]  ->  results/*.png"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(folder):
    runs = []
    for path in sorted(Path(folder).glob("*.json")):
        runs.append(json.loads(path.read_text()))
    return runs


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def summary_plot(runs, key, xlabel, title, out, logx=False, series=None):
    """Mean +- std of final accuracy over seeds; one line per value of `series` (a config key)."""
    groups = defaultdict(lambda: defaultdict(list))
    for run in runs:
        line = run["config"][series] if series else ""
        groups[line][run["config"][key]].append(run["final_test_acc"])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for line, points in sorted(groups.items()):
        xs = sorted(points)
        stats = [mean_std(points[x]) for x in xs]
        ax.errorbar(xs, [m for m, _ in stats], yerr=[s for _, s in stats], marker="o", capsize=3,
                    label=f"{series}={line}" if series else None)
    if series:
        ax.legend(fontsize=8)
    if logx:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="final test accuracy", title=title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def curve_plot(runs, key, label_fmt, x_field, xlabel, title, out):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for run in sorted((r for r in runs if r["config"]["seed"] == 0), key=lambda r: r["config"][key]):
        points = [(row[x_field], row["test_acc"]) for row in run["history"] if "test_acc" in row]
        ax.plot(*zip(*points), label=label_fmt.format(run["config"][key]))
    ax.set(xlabel=xlabel, ylabel="test accuracy", title=title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    root = Path(args.results)
    if (sync := load(root / "sync")):
        summary_plot(sync, "local_steps", "local steps between syncs (H)", "Sync interval",
                     root / "sync_acc.png", logx=True, series="outer")
        for outer in ["avg", "nesterov"]:
            subset = [r for r in sync if r["config"]["outer"] == outer]
            if subset:
                curve_plot(subset, "local_steps", "H={}", "sim_time", "simulated wall-clock (s)",
                           f"Accuracy vs time ({outer})", root / f"sync_time_{outer}.png")
                curve_plot(subset, "local_steps", "H={}", "steps_done", "local steps per worker",
                           f"Accuracy vs compute ({outer})", root / f"sync_steps_{outer}.png")
    if (fail := load(root / "failures")):
        summary_plot(fail, "fail_rate", "per-round worker failure probability", "Failures", root / "failures_acc.png")
    for name in ["stragglers", "guardrails"]:
        runs = load(root / name)
        if runs:
            print(f"\n{name}:")
            groups = defaultdict(list)
            for run in runs:
                groups[run_label(run)].append(run["final_test_acc"])
            for label, accs in sorted(groups.items()):
                m, s = mean_std(accs)
                print(f"  {label:40s} {m:.4f} +- {s:.4f}  (n={len(accs)})")


def run_label(run):
    c = run["config"]
    return (f"H={c['local_steps']} outer={c['outer']} slow={c['slow_rate']}/{c['slow_policy']} "
            f"corrupt={c['corrupt_rate']} guard={c['screen_updates']}")


if __name__ == "__main__":
    main()
