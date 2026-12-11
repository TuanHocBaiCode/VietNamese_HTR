"""Versioned paired control: A bypasses frozen context; B learns gated context."""
import torch
from scripts.contextual_ctc_adapter import DenseNetTransformerContextualCTC

MODEL_KIND='DenseNetTransformerContextualCTCControlled-v1'
CONTEXT_CONFIG=dict(channels=256,hidden_per_direction=128,layers=1,dropout=0.,backend='native_GRU',A_bypass_frozen_context=True)


class ControlledContextualCTC(DenseNetTransformerContextualCTC):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.context_active=True
    def ctc_from_features(self,features):
        if not self.context_active:return self.ctc_head(features.mean(dim=2).transpose(1,2))
        return super().ctc_from_features(features)


def configure_arm(model,branch):
    if branch not in ('A','B'):raise ValueError('Unknown branch')
    model.context_active=branch=='B'
    for p in model.ctc_context.parameters():p.requires_grad_(branch=='B')
    if branch=='A' and float(model.ctc_context.gate.detach())!=0.:raise ValueError('Control gate must remain zero')


def make_optimizer(model):
    return torch.optim.AdamW([
        dict(params=[p for n,p in model.named_parameters() if not n.startswith(('visual_refinement.','ctc_context.'))],lr=1e-5),
        dict(params=model.visual_refinement.parameters(),lr=2e-4),
        dict(params=model.ctc_context.parameters(),lr=2e-4)],weight_decay=0.)


def load_context_start():
    from scripts.diagnose_contextual_ctc import SOURCE,SOURCE_SHA
    from scripts.sequence_refreshed_cache import load_start as load_B40,read_json
    from scripts.train_dense_memory_ab import sha,seed_all
    from scripts.train_sequence_risk_ab import signature
    if sha(SOURCE)!=SOURCE_SHA:raise ValueError('A43 control checkpoint changed')
    legacy,vocab,device=load_B40();del legacy
    cp=torch.load(SOURCE,map_location='cpu',weights_only=False)
    parent=read_json('runs/sequence_cache_refresh_ab_20261112/protocol.json')
    if cp['signature']!=signature(parent) or cp['branch']!='A' or cp['updates']!=2218 or cp['vocab']!=vocab['itos']:raise ValueError('A43 metadata mismatch')
    seed_all(42);model=ControlledContextualCTC(vocab_size=len(vocab['itos'])).to(device)
    model.load_legacy(cp['model']);del cp
    return model.eval(),vocab,device


def checkpoint_metadata(branch):return dict(model_kind=MODEL_KIND,context_config=CONTEXT_CONFIG,context_active=branch=='B')


def validate_checkpoint(cp,branch,sig):
    if cp['signature']!=sig or cp['branch']!=branch or any(cp.get(k)!=v for k,v in checkpoint_metadata(branch).items()):
        raise ValueError('Context checkpoint version/config/branch mismatch')


def context_metrics(model):
    def norm(params):return sum(float(p.grad.detach().square().sum()) for p in params if p.grad is not None)**.5
    return dict(context_gate=float(model.ctc_context.gate.detach()),context_gain=float(model.ctc_context.gate.detach().tanh()),
        context_grad_norm_after_clip=norm(model.ctc_context.parameters()),
        context_rnn_grad_norm_after_clip=norm(model.ctc_context.sequence.parameters()))
