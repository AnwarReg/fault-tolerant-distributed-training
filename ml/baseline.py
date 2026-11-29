"""Single-machine reference run: one model, all of the training data, no distribution.

Two fair comparisons against an N-worker run with T local steps each:
  --steps T      same number of sequential steps (same wall-clock budget)
  --steps N*T    same total compute (same number of examples processed)

Example:
    python baseline.py --steps 8000 --out results/baseline_8000.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from data import load_cifar10
from model import build_model, count_parameters
from train import clone_state, evaluate, local_train, pick_device


def run(train_set, test_set, steps=8000, batch_size=64, optimizer="adamw", lr=1e-3,
        seed=0, eval_every=500, device="auto", log=print):
    device = pick_device(device)
    model = build_model(seed)
    log(f"SmallCNN with {count_parameters(model):,} parameters on {device}")
    state = clone_state(model.state_dict())
    generator = torch.Generator().manual_seed(seed)
    opt_state, history, done, started = None, [], 0, time.time()
    while done < steps:
        chunk = min(eval_every, steps - done)
        # One local_train call per chunk with persistent optimizer state is plain sequential training.
        result = local_train(model, state, train_set, chunk, generator, batch_size, optimizer, lr,
                             optimizer_state=opt_state, device=device)
        state, opt_state, done = result.state, result.optimizer_state, done + chunk
        loss, acc = evaluate(model, state, test_set, device)
        history.append({"steps_done": done, "train_loss": result.mean_loss, "test_loss": loss, "test_acc": acc})
        log(f"step {done}/{steps}  train_loss {result.mean_loss:.3f}  test_acc {acc:.3f}")
    return {"config": {"steps": steps, "batch_size": batch_size, "optimizer": optimizer, "lr": lr, "seed": seed},
            "final_test_loss": history[-1]["test_loss"], "final_test_acc": history[-1]["test_acc"],
            "real_seconds": time.time() - started, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--optimizer", default="adamw")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    train_set, test_set = load_cifar10(args.data)
    result = run(train_set, test_set, args.steps, args.batch_size, args.optimizer, args.lr,
                 args.seed, args.eval_every, args.device)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
