"""V2-compatible DenseNet-Transformer with zero-initialized residual visual refinement.

For 64x1024 line images, DenseNetV2 features [B,256,4,256]. The proposed
refinement adds horizontal context BEFORE the *unchanged* 4x64 adaptive-pooling
and 2-D positional encoding used by the original Transformer decoder.

At initialization, visual_refinement.gate == 0, so output tensors are exactly
identical to V2 (in eval mode on the same platform). The CTC path stays on
original 256-column DenseNet features and is unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .hybrid_model_v2 import DenseNetTransformerCTC


class ResidualVisualRefinement(nn.Module):
    """Context aggregation across horizontal columns, preserving [B,C,H,W].

    Uses 7-column local and 13-column dilated depthwise contexts and a
    learnable 1x1 channel mixer. GroupNorm avoids adding new BatchNorm buffers
    in the batch-size-one training regime. A per-channel zero-initialized gate
    ensures exact V2 compatibility before fine-tuning.
    """

    def __init__(self, channels: int = 256):
        super().__init__()
        if channels < 1:
            raise ValueError('channels must be >=1')
        groups = next(g for g in (32,16,8,4,2,1) if channels % g == 0)
        self.input_norm = nn.GroupNorm(groups, channels)
        self.local = nn.Conv2d(
            channels, channels, kernel_size=(1, 7),
            padding=(0, 3), groups=channels, bias=False
        )
        self.context = nn.Conv2d(
            channels, channels, kernel_size=(1, 7),
            dilation=(1, 2), padding=(0, 6),
            groups=channels, bias=False
        )
        self.activation = nn.GELU()
        self.mix = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=False)
        # Gate range approximately [-0.25, +0.25] times the learned branch.
        # Exactly zero at initialization; old CNN/decoder/CTC behavior preserved.
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(f'Expected [B,C,H,W], got {tuple(features.shape)}')
        if features.shape[1] != self.gate.shape[1]:
            raise ValueError('Unexpected number of feature channels')
        normalized = self.input_norm(features)
        local = self.activation(self.local(normalized))
        context = self.activation(self.context(normalized))
        delta = self.mix(torch.cat((local, context), dim=1))
        scale = 0.25 * torch.tanh(self.gate)
        return features + scale * delta

    @torch.no_grad()
    def gate_summary(self) -> dict:
        scale = 0.25 * torch.tanh(self.gate.detach().float())
        return {
            'gate_mean_abs': float(scale.abs().mean().item()),
            'gate_max_abs': float(scale.abs().max().item()),
        }


class DenseNetTransformerCTCVisualRefinement(DenseNetTransformerCTC):
    """Exact topology of V2 plus a zero-gated visual refinement module.

    All V2 checkpoint state_dict names/shapes remain unchanged. CTC branch is
    intentionally kept on unrefined backbone output to isolate the experiment.
    Only the Transformer memory has access to the optional residual refinement.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visual_refinement = ResidualVisualRefinement(
            channels=self.decoder.d_model
        )

    def features_to_memory(self, features: torch.Tensor) -> torch.Tensor:
        refined = self.visual_refinement(features)
        # Identical pooling, 2-D position encoding, flatten order and decoder.
        return super().features_to_memory(refined)


def transfer_v2_weights(model: DenseNetTransformerCTCVisualRefinement,
                        checkpoint: dict, expected_vocab=None) -> dict:
    """Safe transfer: load ALL V2 tensors strictly, allowing ONLY new module.

    checkpoint must be a trusted dict containing a V2 `model` state_dict.
    Never call torch.load(weights_only=False) on untrusted files.
    """
    if not isinstance(model, DenseNetTransformerCTCVisualRefinement):
        raise TypeError('Expected DenseNetTransformerCTCVisualRefinement')
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError("Checkpoint must be a dict with 'model' state_dict")
    if expected_vocab is not None:
        if 'vocab' not in checkpoint or list(checkpoint['vocab']) != list(expected_vocab):
            raise ValueError('Vocabulary mismatch between checkpoint and dataset')
        if len(expected_vocab) != model.vocab_size:
            raise ValueError('Vocabulary size mismatch')

    original = checkpoint['model']
    current = model.state_dict()
    permitted_new = {k for k in current if k.startswith('visual_refinement.')}
    required_old = set(current) - permitted_new
    missing = sorted(required_old - set(original))
    unexpected = sorted(set(original) - required_old)
    shape_errors = sorted(k for k in required_old & set(original)
                          if current[k].shape != original[k].shape)
    if missing or unexpected or shape_errors:
        raise RuntimeError(f'Unsafe V2 transfer: missing={missing[:8]}, '
                           f'unexpected={unexpected[:8]}, shape={shape_errors[:8]}')
    result = model.load_state_dict(original, strict=False)
    if set(result.missing_keys) != permitted_new or result.unexpected_keys:
        raise RuntimeError(f'Unexpected load_state_dict results: {result}')
    bad = [k for k in required_old if not torch.equal(model.state_dict()[k].cpu(),
                                                       original[k].cpu())]
    if bad:
        raise RuntimeError(f'Old tensors changed during transfer: {bad[:8]}')
    if not torch.count_nonzero(model.visual_refinement.gate).item() == 0:
        raise RuntimeError('Refinement gate must be zero at initialization')
    return {
        'copied_old_state_tensors': len(required_old),
        'new_refinement_state_tensors': sorted(permitted_new),
        'old_weights_verified': True,
        'gate_zero_verified': True,
    }


__all__ = [
    'ResidualVisualRefinement',
    'DenseNetTransformerCTCVisualRefinement',
    'transfer_v2_weights',
]
