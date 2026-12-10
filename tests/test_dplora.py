import copy
import tempfile
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from dplora import DPLoRALinear, inject, load_adapters, save_adapters
from dplora.checkpoint import CompactLinear


class DPLoRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.device = torch.device("cuda")
        self.base = nn.Sequential(nn.Linear(5, 4, device=self.device))
        self.model = inject(copy.deepcopy(self.base), ["0"], rank=2, branches=2)
        self.layer = self.model[0]
        with torch.no_grad():
            self.layer.down.normal_()
            self.layer.up.normal_()
            self.layer.logits.copy_(torch.tensor([[0.25, 0.10], [0.30, 0.35]], device=self.device).log())
        self.inputs = torch.randn(2, 3, 5, device=self.device)

    def test_shared_budget_and_masked_cross_terms(self):
        layer = self.layer
        torch.testing.assert_close(layer.importance().sum(), torch.tensor(1.0, device=self.device))
        with torch.no_grad():
            layer.logits.zero_()
            down, up = layer.factors()
            torch.testing.assert_close(down, 0.25 * layer.down.sum(0))
            torch.testing.assert_close(up, 0.25 * layer.up.sum(0))

            layer.logits.copy_(torch.tensor([[0.40, 0.10], [0.28, 0.22]], device=self.device).log())
            expected = self.base(self.inputs) + F.linear(
                self.inputs, 0.28 * 0.40 * (layer.up[0] @ layer.down[0])
            )
            torch.testing.assert_close(self.model(self.inputs), expected)

    def test_freezing_and_inactive_gradients(self):
        layer = self.layer
        with torch.no_grad():
            layer.logits.copy_(torch.tensor([[0.40, 0.10], [0.28, 0.22]], device=self.device).log())
        self.model(self.inputs).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertIsNone(layer.base.bias.grad)
        self.assertGreater(layer.down.grad[0].abs().sum().item(), 0)
        self.assertGreater(layer.up.grad[0].abs().sum().item(), 0)
        self.assertEqual(layer.down.grad[1].abs().sum().item(), 0)
        self.assertEqual(layer.up.grad[1].abs().sum().item(), 0)
        self.assertTrue(torch.all(layer.logits.grad != 0))

    def test_branch_compact_and_merged_outputs_match(self):
        self.model.eval()
        expected = self.model(self.inputs)
        with tempfile.TemporaryDirectory() as path:
            for compact in (False, True):
                save_adapters({"model": self.model}, path, compact=compact)
                for merge in (False, True):
                    base = copy.deepcopy(self.base).eval()
                    load_adapters({"model": base}, path, merge=merge)
                    expected_layer = nn.Linear if merge else (CompactLinear if compact else DPLoRALinear)
                    self.assertIsInstance(base[0], expected_layer)
                    torch.testing.assert_close(base(self.inputs), expected)


if __name__ == "__main__":
    unittest.main()
