"""Unit tests for the ML pieces. Uses a tiny synthetic dataset, so no download is needed.

    python -m unittest discover -s ml -p test_ml.py
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from aggregate import OuterOptimizer, pseudo_gradient, weighted_mean
from data import shard_indices, synthetic_dataset
from guardrails import LossSpikeMonitor, UpdateScreen, is_stale
from model import build_model
from schedule import FailureSchedule, make_schedule
from serialize import bytes_to_state, digest, state_to_bytes
from simulate import SimConfig, run
from train import clone_state, evaluate, local_train


def small_state(value):
    return {"w": torch.full((3,), float(value)), "b": torch.tensor([float(value)])}


class AggregationTests(unittest.TestCase):
    def test_avg_outer_equals_weighted_mean_of_local_models(self):
        global_state = small_state(1.0)
        locals_ = [small_state(0.0), small_state(4.0)]
        deltas = [pseudo_gradient(global_state, s) for s in locals_]
        new = OuterOptimizer("avg").step(global_state, deltas, [1, 3])
        torch.testing.assert_close(new["w"], torch.full((3,), 3.0))   # (0*1 + 4*3) / 4

    def test_nesterov_matches_torch_sgd(self):
        param = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        reference = torch.optim.SGD([param], lr=0.7, momentum=0.9, nesterov=True)
        outer = OuterOptimizer("nesterov")
        state = {"p": param.detach().clone()}
        for grad in [torch.tensor([0.5, 0.1]), torch.tensor([-0.2, 0.3]), torch.tensor([0.1, 0.1])]:
            param.grad = grad.clone()
            reference.step()
            state = outer.step(state, [{"p": grad}], [1])
        torch.testing.assert_close(state["p"], param.detach())

    def test_outer_state_roundtrip(self):
        outer = OuterOptimizer("nesterov")
        outer.step(small_state(1.0), [small_state(0.5)], [1])
        copy = OuterOptimizer("avg")
        copy.load_state_dict(outer.state_dict())
        self.assertEqual(copy.kind, "nesterov")
        torch.testing.assert_close(copy.buffer["w"], outer.buffer["w"])

    def test_weighted_mean_requires_updates(self):
        with self.assertRaises(ValueError):
            weighted_mean([], [])


class GuardrailTests(unittest.TestCase):
    def test_rejects_nan_and_huge_updates(self):
        screen = UpdateScreen()
        nan = small_state(0.1)
        nan["w"][0] = float("nan")
        updates = [(0, small_state(0.1)), (1, small_state(0.12)), (2, small_state(0.09)),
                   (3, nan), (4, small_state(50.0))]
        accepted, rejected = screen.screen(updates)
        self.assertEqual(sorted(accepted), [0, 1, 2])
        self.assertEqual(rejected[3], "non-finite")
        self.assertIn("median", rejected[4])

    def test_uses_history_when_round_is_small(self):
        screen = UpdateScreen()
        screen.screen([(0, small_state(0.1)), (1, small_state(0.1)), (2, small_state(0.1))])
        accepted, rejected = screen.screen([(0, small_state(0.1)), (1, small_state(5.0))])
        self.assertEqual(accepted, [0])
        self.assertIn(1, rejected)

    def test_staleness(self):
        self.assertFalse(is_stale(5, 5))
        self.assertTrue(is_stale(4, 5))
        self.assertFalse(is_stale(3, 5, max_staleness=2))

    def test_loss_spike_monitor(self):
        monitor = LossSpikeMonitor(spike_factor=1.5)
        self.assertFalse(monitor.observe(2.0))
        self.assertFalse(monitor.observe(1.8))
        self.assertTrue(monitor.observe(3.0))
        self.assertTrue(monitor.observe(float("nan")))
        self.assertFalse(monitor.observe(1.7))


class DataTests(unittest.TestCase):
    def test_shards_are_disjoint_complete_and_repeatable(self):
        labels = np.random.default_rng(0).integers(0, 10, 1000)
        for mode in ["iid", "dirichlet"]:
            shards = shard_indices(labels, 4, seed=3, mode=mode)
            joined = np.concatenate(shards)
            self.assertEqual(len(joined), 1000)
            self.assertEqual(len(np.unique(joined)), 1000)
            again = shard_indices(labels, 4, seed=3, mode=mode)
            for a, b in zip(shards, again):
                np.testing.assert_array_equal(a, b)


class SerializeTests(unittest.TestCase):
    def test_roundtrip_and_half_precision(self):
        state = clone_state(build_model(0).state_dict())
        data = state_to_bytes(state)
        restored = bytes_to_state(data)
        for k in state:
            torch.testing.assert_close(restored[k], state[k])
        half = state_to_bytes(state, half=True)
        self.assertLess(len(half), len(data) * 0.6)
        self.assertEqual(digest(data), digest(state_to_bytes(state)))


class ScheduleTests(unittest.TestCase):
    def test_repeatable_and_json_roundtrip(self):
        a = make_schedule(4, 30, seed=7, fail_rate=0.2, slow_rate=0.1, corrupt_rate=0.05)
        b = make_schedule(4, 30, seed=7, fail_rate=0.2, slow_rate=0.1, corrupt_rate=0.05)
        self.assertEqual(a.events, b.events)
        self.assertEqual(FailureSchedule.from_json(a.to_json()).events, a.events)
        self.assertTrue(all(any(s != "down" for s in row) for row in a.events))

    def test_down_lasts_down_rounds(self):
        s = make_schedule(1, 20, seed=1, fail_rate=1.0, down_rounds=3, keep_one_alive=False)
        self.assertTrue(all(state == "down" for state in s.events[0]))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.train = synthetic_dataset(512, seed=0)
        self.test = synthetic_dataset(256, seed=1)

    def test_local_training_is_repeatable_and_learns(self):
        model = build_model(0)
        start = clone_state(model.state_dict())
        before, _ = evaluate(model, start, self.test)
        runs = [local_train(model, start, self.train, 40, torch.Generator().manual_seed(5)) for _ in range(2)]
        for k in start:
            torch.testing.assert_close(runs[0].state[k], runs[1].state[k])
        after, _ = evaluate(model, runs[0].state, self.test)
        self.assertLess(after, before)

    def tiny(self, **overrides):
        base = dict(workers=3, total_steps=60, local_steps=10, batch_size=32, eval_limit=256, device="cpu")
        return SimConfig(**{**base, **overrides})

    def test_simulation_survives_failures_and_screens_corruption(self):
        result = run(self.tiny(fail_rate=0.2, corrupt_rate=0.2, slow_rate=0.2, seed=2),
                     self.train, self.test, log=lambda *_: None)
        self.assertEqual(len(result["history"]), result["rounds"])
        self.assertGreater(result["totals"]["rejected"], 0)
        self.assertTrue(np.isfinite(result["final_test_loss"]))

    def test_without_guardrails_corruption_breaks_the_model(self):
        cfg = self.tiny(corrupt_rate=0.5, screen_updates=False, rollback=False, seed=2)
        result = run(cfg, self.train, self.test, log=lambda *_: None)
        self.assertFalse(np.isfinite(result["final_test_loss"]))

    def test_rollback_alone_recovers_from_corruption(self):
        cfg = self.tiny(corrupt_rate=0.5, screen_updates=False, rollback=True, seed=2)
        result = run(cfg, self.train, self.test, log=lambda *_: None)
        self.assertGreater(result["totals"]["rollbacks"], 0)
        self.assertTrue(np.isfinite(result["final_test_loss"]))

    def test_coordinator_crash_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = run(self.tiny(checkpoint_path=str(Path(tmp) / "a.pt")), self.train, self.test, log=lambda *_: None)
            crashed = run(self.tiny(checkpoint_path=str(Path(tmp) / "b.pt"), coordinator_crashes=[2, 4]),
                          self.train, self.test, log=lambda *_: None)
        self.assertEqual(crashed["totals"]["coordinator_restarts"], 2)
        self.assertEqual(plain["final_test_loss"], crashed["final_test_loss"])


if __name__ == "__main__":
    unittest.main()
