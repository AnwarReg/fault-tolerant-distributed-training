"""Check that the stdlib coordinator code agrees with the torch code, end to end.

    python -m unittest test_interface.py
"""

import math
import time
import unittest

import torch
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

import update_format as uf
from aggregate import OuterOptimizer, pseudo_gradient
from data import synthetic_dataset
from model import build_model
from train import local_train


def to_torch(flat):
    return {k: torch.tensor(list(v), dtype=torch.float32).view(shape) for k, (shape, v) in flat.items()}


def to_flat(state):
    return uf.read_file(st_save({k: v.contiguous() for k, v in state.items()}))[0]


class FormatTests(unittest.TestCase):
    def test_stdlib_reads_what_torch_writes_and_back(self):
        state = build_model(0).state_dict()
        data = st_save({k: v.contiguous() for k, v in state.items()}, metadata={"round_id": "3"})
        flat, meta = uf.read_file(data)
        self.assertEqual(meta["round_id"], "3")
        for k, v in to_torch(flat).items():
            torch.testing.assert_close(v, state[k])
        again = st_load(uf.write_file(flat, {"model_version": "1"}))
        for k in state:
            torch.testing.assert_close(again[k], state[k])

    def test_half_precision_files_are_readable(self):
        state = {"w": torch.randn(4, 3)}
        flat, _ = uf.read_file(st_save({"w": state["w"].half()}))
        torch.testing.assert_close(to_torch(flat)["w"], state["w"].half().float())

    def test_rejects_garbage(self):
        for bad in [b"", b"\xff" * 8 + b"{}", uf.write_file({"w": ([2], [1.0, 2.0])})[:-4]]:
            with self.assertRaises(Exception):
                uf.read_file(bad)


class CombineTests(unittest.TestCase):
    def setUp(self):
        self.model = build_model(0)
        self.global_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        data = synthetic_dataset(256)
        self.deltas = []
        for seed in (1, 2, 3):
            result = local_train(self.model, self.global_state, data, 3, torch.Generator().manual_seed(seed), 32)
            self.deltas.append(pseudo_gradient(self.global_state, result.state))
        self.samples = [96, 96, 64]

    def test_matches_torch_outer_optimizer_over_two_rounds(self):
        for outer in ("avg", "nesterov"):
            ref = OuterOptimizer(outer)
            torch_state = ref.step(self.global_state, self.deltas, self.samples)
            torch_state = ref.step(torch_state, self.deltas[:2], self.samples[:2])
            flat_deltas = [to_flat(d) for d in self.deltas]
            flat, buf = uf.combine(to_flat(self.global_state), list(zip(flat_deltas, self.samples)), None, outer)
            flat, buf = uf.combine(flat, list(zip(flat_deltas[:2], self.samples[:2])), buf, outer)
            for k, v in to_torch(flat).items():
                torch.testing.assert_close(v, torch_state[k], atol=1e-5, rtol=1e-4)

    def test_check_update(self):
        model = to_flat(self.global_state)
        delta = to_flat(self.deltas[0])
        meta = {"worker_id": "a", "round_id": "1", "base_version": "4", "num_samples": "96"}
        self.assertIsNone(uf.check_update(delta, meta, model, current_version=4))
        self.assertIn("stale", uf.check_update(delta, meta, model, current_version=5))
        broken = dict(delta)
        name = next(iter(broken))
        values = broken[name][1][:]
        values[0] = math.nan
        broken[name] = (broken[name][0], values)
        self.assertEqual(uf.check_update(broken, meta, model, 4), "non-finite values")

    def test_screen_norms(self):
        self.assertEqual(uf.screen_norms({"a": 1.0, "b": 1.1, "c": 0.9}, []), {})
        self.assertIn("d", uf.screen_norms({"a": 1.0, "b": 1.1, "c": 0.9, "d": 50.0}, []))
        self.assertIn("b", uf.screen_norms({"a": 1.0, "b": 30.0}, [1.0, 1.2]))

    def test_combine_speed_for_two_workers(self):
        model = to_flat(self.global_state)
        updates = [(to_flat(d), n) for d, n in zip(self.deltas[:2], self.samples[:2])]
        started = time.time()
        uf.combine(model, updates, None, "nesterov")
        seconds = time.time() - started
        print(f"\nstdlib combine, 2 workers, {sum(len(v) for _, v in model.values()):,} params: {seconds:.2f}s")
        self.assertLess(seconds, 10)


class WorkerTaskTests(unittest.TestCase):
    def test_run_task_produces_a_valid_update(self):
        import worker_task
        trainer = worker_task.WorkerTrainer.__new__(worker_task.WorkerTrainer)
        trainer.device, trainer.model = torch.device("cpu"), build_model(0)
        trainer.train_set, trainer.optimizer_state, trainer.shard_key = synthetic_dataset(256), None, None
        task = {"worker_id": "alice", "round_id": 1, "model_version": 0, "shard_index": 1,
                "num_shards": 2, "local_steps": 3, "batch_size": 32}
        v0 = worker_task.initial_model_bytes()
        update, info = trainer.run_task(task, v0)
        tensors, meta = uf.read_file(update)
        model, _ = uf.read_file(v0)
        self.assertIsNone(uf.check_update(tensors, meta, model, current_version=0))
        self.assertEqual(info["num_samples"], 96)


if __name__ == "__main__":
    unittest.main()
