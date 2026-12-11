import unittest
from unittest.mock import patch
import torch
from scripts.controlled_contextual_ctc import ControlledContextualCTC
from scripts.contextual_memory_bridge import ContextualMemoryBridge


class ContextualMemoryBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        self.base=ControlledContextualCTC().eval()
        with torch.no_grad():self.base.ctc_context.gate.fill_(.2)
        self.model=ContextualMemoryBridge().eval();self.model.load_contextual_state(self.base.state_dict())
        self.features=torch.randn(1,256,4,16)

    def test_zero_gate_identity_and_ctc_invariance_when_open(self):
        with torch.no_grad():
            torch.testing.assert_close(self.base.features_to_memory(self.features),self.model.features_to_memory(self.features),atol=0,rtol=0)
            self.model.memory_bridge_gate.fill_(.1)
            torch.testing.assert_close(self.base.ctc_from_features(self.features),self.model.ctc_from_features(self.features),atol=0,rtol=0)
            self.assertFalse(torch.equal(self.base.features_to_memory(self.features),self.model.features_to_memory(self.features)))

    def test_bypass_skips_context_call(self):
        self.model.memory_bridge_active=False
        with patch.object(self.model.ctc_context,'forward',side_effect=AssertionError('Bypass ran GRU')):
            torch.testing.assert_close(self.base.features_to_memory(self.features),self.model.features_to_memory(self.features),atol=0,rtol=0)

    def test_gate_and_shared_context_get_decoder_path_gradients(self):
        for gate in (0.,.01):
            self.model.zero_grad(set_to_none=True)
            with torch.no_grad():self.model.memory_bridge_gate.fill_(gate)
            self.model.features_to_memory(self.features).square().mean().backward()
            self.assertTrue(torch.isfinite(self.model.memory_bridge_gate.grad))
            self.assertGreater(abs(float(self.model.memory_bridge_gate.grad)),1e-8)
            norm=sum(float(p.grad.square().sum()) for p in self.model.ctc_context.sequence.parameters())
            if gate==0.:self.assertEqual(norm,0.)
            else:self.assertGreater(norm,0.)


if __name__=='__main__':unittest.main()
