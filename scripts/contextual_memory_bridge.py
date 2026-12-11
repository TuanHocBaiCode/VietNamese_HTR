"""Zero-gated reuse of learned CTC sequence residual in Transformer visual memory."""
import torch
from torch import nn
from scripts.controlled_contextual_ctc import ControlledContextualCTC


class ContextualMemoryBridge(ControlledContextualCTC):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.memory_bridge_gate=nn.Parameter(torch.zeros(()))
        self.memory_bridge_active=True

    def features_to_memory(self,features):
        if not self.memory_bridge_active:return super().features_to_memory(features)
        sequence=features.mean(dim=2).transpose(1,2)
        delta=(self.ctc_context(sequence)-sequence).transpose(1,2).unsqueeze(2)
        bridged=features+torch.tanh(self.memory_bridge_gate)*delta
        return super().features_to_memory(bridged)

    def load_contextual_state(self,state):
        result=self.load_state_dict(state,strict=False)
        if set(result.missing_keys)!={'memory_bridge_gate'} or result.unexpected_keys:
            raise ValueError('Expected complete contextual source plus exactly one new bridge gate')
        if float(self.memory_bridge_gate.detach())!=0.:raise ValueError('Fresh bridge gate must start at zero')
        return result.missing_keys
