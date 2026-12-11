import torch
import torch.nn as nn

from .positional_encoding import Sinusoidal1DPositionalEncoding


class TransformerDecoder(nn.Module):
    """
    Transformer Decoder cho bài toán autoregressive Vietnamese HTR.

    - Pre-LN: norm_first=True
    - 8 attention heads
    - causal self-attention mask
    - cross-attention với visual memory
    - target padding mask
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_len: int = 512,
        pad_id: int = 0,
    ):
        super().__init__()

        self.d_model = d_model
        self.pad_id = pad_id
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = Sinusoidal1DPositionalEncoding(d_model, max_len=max_len)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)

    @staticmethod
    def causal_mask(length: int, device: torch.device, dtype: torch.dtype = torch.float32):
        """Tạo upper-triangular mask cho causal self-attention."""
        # Bool mask giúp đồng nhất kiểu với tgt_key_padding_mask trong PyTorch.
        # True = vị trí bị che (không được nhìn vào token tương lai).
        return torch.triu(
            torch.ones((length, length), device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(
        self,
        target_tokens: torch.Tensor,
        memory: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            target_tokens: [B, L] token IDs, thường là tokens[:, :-1].
            memory: [B, S, d_model] visual features.

        Returns:
            logits: [B, L, vocab_size]
        """
        if target_tokens.ndim != 2:
            raise ValueError("target_tokens phải có shape [B, L].")
        if memory.ndim != 3:
            raise ValueError("memory phải có shape [B, S, d_model].")
        if memory.size(-1) != self.d_model:
            raise ValueError(
                f"memory dimension {memory.size(-1)} != d_model {self.d_model}."
            )

        x = self.token_embedding(target_tokens) * (self.d_model ** 0.5)
        x = self.position_embedding(x)

        length = target_tokens.size(1)
        causal = self.causal_mask(length, target_tokens.device, x.dtype)
        target_padding_mask = target_tokens.eq(self.pad_id)

        x = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal,
            tgt_key_padding_mask=target_padding_mask,
        )
        x = self.final_norm(x)
        return self.output_projection(x)


__all__ = ["TransformerDecoder"]
