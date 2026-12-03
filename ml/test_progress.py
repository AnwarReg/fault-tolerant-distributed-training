"""Check that real optimizer steps reach the worker progress callback."""

import unittest

import torch

from data import Dataset
from train import local_train


class TrainingProgressTests(unittest.TestCase):
    def test_reports_each_completed_optimizer_step(self):
        # A tiny in-memory dataset exercises the training loop without CIFAR downloads.
        dataset = Dataset(torch.zeros((4, 3, 32, 32), dtype=torch.uint8),
                          torch.tensor([0, 1, 0, 1]))
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 2))
        completed = []
        result = local_train(model, model.state_dict(), dataset, steps=2,
                             generator=torch.Generator().manual_seed(1), batch_size=2,
                             progress_callback=completed.append)
        self.assertEqual(completed, [1, 2])
        self.assertEqual(result.num_samples, 4)


if __name__ == "__main__":
    unittest.main()
