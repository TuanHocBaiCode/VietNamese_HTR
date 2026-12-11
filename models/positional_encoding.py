import math
import torch
import torch.nn as nn


class Sinusoidal2DPositionalEncoding(nn.Module):
    """
    2D sinusoidal positional encoding.

    d_model được chia thành hai nửa:
        - nửa đầu mã hóa vị trí theo chiều H (Y)
        - nửa sau mã hóa vị trí theo chiều W (X)

    Input/output: [B, C, H, W]
    """

    def __init__(self, d_model: int = 256, max_height: int = 64, max_width: int = 512):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError("d_model phải chia hết cho 4 để xây dựng 2D sinusoidal PE.")

        self.d_model = d_model
        self.max_height = max_height
        self.max_width = max_width

        pe = self._build_pe(max_height, max_width, d_model)
        self.register_buffer("pe", pe, persistent=False)

    @staticmethod
    def _build_1d(length: int, channels: int) -> torch.Tensor:
        position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, channels, 2, dtype=torch.float32)
            * (-math.log(10000.0) / channels)
        )
        pe = torch.zeros(length, channels, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    @classmethod
    def _build_pe(cls, height: int, width: int, d_model: int) -> torch.Tensor:
        channels_per_axis = d_model // 2
        y = cls._build_1d(height, channels_per_axis)  # [H, C/2]
        x = cls._build_1d(width, channels_per_axis)   # [W, C/2]

        y = y[:, None, :].expand(height, width, channels_per_axis)
        x = x[None, :, :].expand(height, width, channels_per_axis)
        pe = torch.cat([y, x], dim=-1)  # [H, W, C]
        return pe.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W], got shape {tuple(x.shape)}")
        _, channels, height, width = x.shape
        if channels != self.d_model:
            raise ValueError(
                f"Input channels ({channels}) != d_model ({self.d_model})."
            )
        if height > self.max_height or width > self.max_width:
            raise ValueError(
                f"Feature map {(height, width)} vượt giới hạn PE "
                f"({self.max_height}, {self.max_width})."
            )
        return x + self.pe[:, :, :height, :width].to(dtype=x.dtype)


class Sinusoidal1DPositionalEncoding(nn.Module):
    """Sinusoidal PE cho chuỗi token của Transformer Decoder."""

    def __init__(self, d_model: int = 256, max_len: int = 512):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model phải là số chẵn.")

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.max_len:
            raise ValueError(
                f"Sequence length {x.size(1)} vượt max_len={self.max_len}."
            )
        return x + self.pe[:, :x.size(1)].to(dtype=x.dtype)


__all__ = ["Sinusoidal2DPositionalEncoding", "Sinusoidal1DPositionalEncoding"]
