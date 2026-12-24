import unittest

import torch
from torch import nn

from alignserve.data import prompt_id, split_pairs
from alignserve.inference import select_turn, turn_history
from alignserve.model import LoRA
from alignserve.posttrain import dpo_loss, reinforce_loss
from alignserve.reward import pair_loss


class ResearchTests(unittest.TestCase):
    def test_lora_initial_identity(self):
        base = nn.Linear(5, 3)
        x = torch.ones(2, 5)
        layer = LoRA(base, rank=2)
        torch.testing.assert_close(layer(x), base(x))
        self.assertFalse(base.weight.requires_grad)

    def test_lora_has_gradient(self):
        layer = LoRA(nn.Linear(5, 3), rank=2)
        layer(torch.randn(3, 5)).sum().backward()
        self.assertGreater(layer.b.grad.norm().item(), 0)
        self.assertIsNone(layer.base.weight.grad)

    def test_reward_gradient_direction(self):
        a = torch.tensor([0.1], requires_grad=True)
        b = torch.tensor([0.2], requires_grad=True)
        pair_loss(a, b).backward()
        self.assertLess(a.grad.item(), 0)
        self.assertGreater(b.grad.item(), 0)

    def test_dpo_reference_equality(self):
        x = torch.tensor(-4.0)
        y = torch.tensor(-6.0)
        self.assertAlmostEqual(dpo_loss(x, y, x, y).item(), 0.693147, places=5)

    def test_dpo_preferred_margin(self):
        self.assertLess(
            dpo_loss(
                torch.tensor(-3.0), torch.tensor(-7.0), torch.tensor(-4.0), torch.tensor(-6.0)
            ).item(),
            0.6931472,
        )

    def test_rl_gradient_direction(self):
        lp = torch.tensor([-2.0, -2.0], requires_grad=True)
        reinforce_loss(lp, lp.detach(), torch.tensor([1.0, 0.0])).backward()
        self.assertLess(lp.grad[0].item(), 0)
        self.assertGreater(lp.grad[1].item(), 0)

    def test_blending(self):
        self.assertEqual([select_turn("blend", i) for i in range(4)], [0, 1, 0, 1])

    def test_context(self):
        self.assertTrue(
            turn_history("Human: Q\n\nAssistant: A", "followup").endswith("Human: followup")
        )

    def test_no_exact_prompt_leakage(self):
        rows = [(f"Human: prompt {i}", "yes", "no") for i in range(100)]
        parts = split_pairs(rows, [("Human: prompt 5", "yes", "no")])
        ids = [{prompt_id(p) for p, _, _ in part} for part in parts]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


if __name__ == "__main__":
    unittest.main()
