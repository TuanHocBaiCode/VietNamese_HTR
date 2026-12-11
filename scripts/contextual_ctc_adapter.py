"""Versioned CTC-only context extension; historical model files remain frozen."""
import torch
from torch import nn
from models.hybrid_model_v2_visual_refinement import DenseNetTransformerCTCVisualRefinement


class ResidualCTCContext(nn.Module):
    def __init__(self,channels=256,hidden=128):
        super().__init__();self.channels=channels
        self.norm=nn.LayerNorm(channels)
        self.sequence=nn.GRU(channels,hidden,num_layers=1,batch_first=True,bidirectional=True,dropout=0.)
        self.projection=nn.Linear(2*hidden,channels)
        self.gate=nn.Parameter(torch.zeros(()))

    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.channels or x.shape[1]<1:raise ValueError('Expected nonempty [B,T,C]')
        # The existing risk scorer uses eval mode WITH autograd. Native GRU
        # permits this in both modes; do not depend on cuDNN eval-only reserves.
        with torch.backends.cudnn.flags(enabled=False):
            context,_=self.sequence(self.norm(x))
        return x+torch.tanh(self.gate)*self.projection(context)


class DenseNetTransformerContextualCTC(DenseNetTransformerCTCVisualRefinement):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ctc_context=ResidualCTCContext(self.ctc_head.in_features)

    def ctc_from_features(self,features):
        sequence=features.mean(dim=2).transpose(1,2)
        return self.ctc_head(self.ctc_context(sequence))

    def load_legacy(self,state):
        missing,unexpected=self.load_state_dict(state,strict=False)
        if unexpected or not missing or any(not k.startswith('ctc_context.') for k in missing):
            raise ValueError(f'Unexpected legacy compatibility mismatch: {missing}, {unexpected}')
        return missing
