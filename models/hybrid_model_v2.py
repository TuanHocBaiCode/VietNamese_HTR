"""Hybrid V2: V1-compatible DenseNet/Transformer plus CTC auxiliary head.

The CTC branch operates on 256 horizontal steps (for 1024 px input), while
Transformer memory is pooled horizontally to 64 columns * 4 rows = 256 tokens.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .densenet_backbone_v2 import DenseNetBackboneV2
from .positional_encoding import Sinusoidal2DPositionalEncoding
from .transformer_decoder import TransformerDecoder


class DenseNetTransformerCTC(nn.Module):
    def __init__(
        self,
        vocab_size=278,
        pad_id=0,
        d_model=256,
        nhead=8,
        decoder_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        max_target_len=512,
        memory_width=64,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.blank_id = self.vocab_size
        self.memory_width = int(memory_width)
        self.backbone = DenseNetBackboneV2(
            in_channels=1, initial_channels=48, growth_rate=96,
            block_layers=4, dropout=0.0, d_model=d_model,
        )
        self.visual_positional_encoding = Sinusoidal2DPositionalEncoding(
            d_model=d_model, max_height=64, max_width=max(128, memory_width),
        )
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size, d_model=d_model, nhead=nhead,
            num_layers=decoder_layers, dim_feedforward=dim_feedforward,
            dropout=dropout, max_len=max_target_len, pad_id=pad_id,
        )
        self.ctc_head = nn.Linear(d_model, vocab_size + 1)

    def encode_features(self, images):
        return self.backbone(images)  # [B,256,4,256] for 64x1024

    def features_to_memory(self, features):
        # Pool only horizontally for decoder efficiency; CTC keeps native W.
        h, w = features.shape[-2:]
        if w > self.memory_width:
            features = F.adaptive_avg_pool2d(features, (h, self.memory_width))
        positioned = self.visual_positional_encoding(features)
        return positioned.flatten(2).transpose(1, 2)

    def encode_image(self, images):
        return self.features_to_memory(self.encode_features(images))

    def ctc_from_features(self, features):
        # Height pooling => [B,W,d_model] ; CTC classes = vocab+blank.
        sequence = features.mean(dim=2).transpose(1, 2)
        return self.ctc_head(sequence)

    def forward(self, images, target_tokens, return_ctc=False):
        features = self.encode_features(images)
        memory = self.features_to_memory(features)
        attn_logits = self.decoder(target_tokens, memory)
        if return_ctc:
            return attn_logits, self.ctc_from_features(features)
        return attn_logits


def make_ctc_targets(tokens, pad_id=0, sos_id=1, eos_id=2, unk_id=3):
    """Remove special tokens from targets; preserve spaces and punctuation."""
    if tokens.ndim != 2:
        raise ValueError('tokens must have shape [B,L]')
    if not tokens[:, 0].eq(sos_id).all():
        raise ValueError('Each target sequence must start with SOS')
    valid = ~(
        tokens.eq(pad_id) | tokens.eq(sos_id) |
        tokens.eq(eos_id) | tokens.eq(unk_id)
    )
    # Never silently drop an actual UNK target: it invalidates CTC supervision.
    if tokens.eq(unk_id).any():
        raise ValueError('UNK target found: fix vocabulary before CTC training')
    lengths = valid.long().sum(dim=1)
    targets = tokens[valid].long()
    return targets, lengths


def minimum_ctc_steps(tokens, pad_id=0, sos_id=1, eos_id=2):
    """Minimum CTC steps = token count + adjacent identical pairs."""
    counts = []
    for row in tokens:
        ids = [int(x) for x in row.tolist() if x not in (pad_id, sos_id, eos_id)]
        repeats = sum(a == b for a, b in zip(ids, ids[1:]))
        counts.append(len(ids) + repeats)
    return torch.tensor(counts, dtype=torch.long, device=tokens.device)


def ctc_auxiliary_loss(ctc_logits, tokens, blank_id, input_lengths=None,
                       pad_id=0, sos_id=1, eos_id=2, unk_id=3):
    """CTC loss; diagnostics insist that all sequences are alignable.

    For V2 experiments, default input_lengths=T (including right-padded image
    columns). For a fully padding-aware CTC pipeline, pass measured valid
    time lengths derived from resized, unpadded image widths.
    """
    batch, time_steps, classes = ctc_logits.shape
    if classes != blank_id + 1:
        raise ValueError(f'CTC classes={classes}, expected {blank_id + 1}')
    targets, target_lengths = make_ctc_targets(
        tokens, pad_id, sos_id, eos_id, unk_id
    )
    if input_lengths is None:
        input_lengths = torch.full(
            (batch,), time_steps, dtype=torch.long, device=ctc_logits.device
        )
    else:
        input_lengths = torch.as_tensor(
            input_lengths, dtype=torch.long, device=ctc_logits.device
        )
    required = minimum_ctc_steps(tokens, pad_id, sos_id, eos_id)
    if ((required > input_lengths) | (input_lengths > time_steps)).any():
        raise ValueError(
            f'Invalid CTC alignment: required={required.tolist()}, '
            f'available={input_lengths.tolist()}, T={time_steps}'
        )
    # Never let CTC emit PAD/SOS/EOS/UNK. Blank is the extra final class.
    logits = ctc_logits.float().clone()
    logits[..., [pad_id, sos_id, eos_id, unk_id]] = -1e4
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
    criterion = nn.CTCLoss(blank=blank_id, reduction='mean', zero_infinity=False)
    loss = criterion(log_probs, targets, input_lengths, target_lengths)
    if not torch.isfinite(loss):
        raise RuntimeError('CTC loss is NaN/Inf')
    return loss


__all__ = [
    'DenseNetTransformerCTC', 'ctc_auxiliary_loss',
    'make_ctc_targets', 'minimum_ctc_steps',
]
