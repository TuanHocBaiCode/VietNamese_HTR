import unittest
import torch
from scripts.contextual_ctc_adapter import ResidualCTCContext


class ContextTests(unittest.TestCase):
    def test_zero_gate_identity_and_gate_gradient(self):
        torch.manual_seed(42);m=ResidualCTCContext(channels=8,hidden=4).eval()
        x=torch.randn(2,7,8,requires_grad=True);y=m(x)
        self.assertTrue(torch.equal(x,y))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(m.gate.grad));self.assertGreater(float(m.gate.grad.abs()),0.)
        self.assertEqual(float(m.projection.weight.grad.abs().sum()),0.)
    def test_open_gate_eval_mode_backward(self):
        m=ResidualCTCContext(channels=8,hidden=4).eval()
        with torch.no_grad():m.gate.fill_(.01)
        m(torch.randn(1,9,8)).square().mean().backward()
        for p in m.sequence.parameters():
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(float(p.grad.abs().sum()),0.)
    def test_shape_validation(self):
        with self.assertRaises(ValueError):ResidualCTCContext(channels=8,hidden=4)(torch.zeros(1,0,8))


if __name__=='__main__':unittest.main()
