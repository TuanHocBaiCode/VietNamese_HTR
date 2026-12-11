import torch
import torch.nn as nn


class DenseLayer(nn.Module):
    """Một DenseNet layer: BN -> GELU -> 3x3 Conv."""

    def __init__(self, in_channels: int, growth_rate: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(
                in_channels,
                growth_rate,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DenseBlock(nn.Module):
    """Dense block với phép nối (concatenation) theo chiều channel."""

    def __init__(
        self,
        in_channels: int,
        num_layers: int = 4,
        growth_rate: int = 96,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DenseLayer(
                    in_channels + i * growth_rate,
                    growth_rate,
                    dropout=dropout,
                )
                for i in range(num_layers)
            ]
        )
        self.out_channels = in_channels + num_layers * growth_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.layers:
            new_feature = layer(torch.cat(features, dim=1))
            features.append(new_feature)
        return torch.cat(features, dim=1)


class Transition(nn.Module):
    """Giảm channel một nửa và giảm kích thước không gian 2x."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DenseNetBackbone(nn.Module):
    """
    DenseNet visual encoder cho ảnh dòng chữ [B, 1, 64, 512].

    Cấu hình Week 7:
        initial_channels = 48
        growth_rate = 96
        3 Dense Blocks, mỗi block 4 layers
        2 Transition layers
        projection: 684 -> 256

    Với input [B, 1, 64, 512], output mặc định:
        [B, 256, 4, 32]
    """

    def __init__(
        self,
        in_channels: int = 1,
        initial_channels: int = 48,
        growth_rate: int = 96,
        block_layers: int = 4,
        dropout: float = 0.0,
        d_model: int = 256,
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                initial_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm2d(initial_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        channels = initial_channels

        self.block1 = DenseBlock(
            channels,
            num_layers=block_layers,
            growth_rate=growth_rate,
            dropout=dropout,
        )
        channels = self.block1.out_channels  # 48 + 4*96 = 432

        channels_after_t1 = channels // 2  # 216
        self.transition1 = Transition(channels, channels_after_t1)
        channels = channels_after_t1

        self.block2 = DenseBlock(
            channels,
            num_layers=block_layers,
            growth_rate=growth_rate,
            dropout=dropout,
        )
        channels = self.block2.out_channels  # 216 + 4*96 = 600

        channels_after_t2 = channels // 2  # 300
        self.transition2 = Transition(channels, channels_after_t2)
        channels = channels_after_t2

        self.block3 = DenseBlock(
            channels,
            num_layers=block_layers,
            growth_rate=growth_rate,
            dropout=dropout,
        )
        channels = self.block3.out_channels  # 300 + 4*96 = 684

        self.projection = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )

        self.out_channels_before_projection = channels
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)          # [B, 48, 16, 128]
        x = self.block1(x)        # [B, 432, 16, 128]
        x = self.transition1(x)   # [B, 216, 8, 64]
        x = self.block2(x)        # [B, 600, 8, 64]
        x = self.transition2(x)   # [B, 300, 4, 32]
        x = self.block3(x)        # [B, 684, 4, 32]
        x = self.projection(x)    # [B, 256, 4, 32]
        return x


__all__ = [
    "DenseLayer",
    "DenseBlock",
    "Transition",
    "DenseNetBackbone",
]
