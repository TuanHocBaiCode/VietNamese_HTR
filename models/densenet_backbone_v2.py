"""DenseNet V2: retains V1 parameters, preserves horizontal resolution for CTC."""
import torch
import torch.nn as nn

from .densenet_backbone import DenseNetBackbone


class DenseNetBackboneV2(DenseNetBackbone):
    """For input [B,1,64,1024] produce [B,256,4,256].

    Only pooling geometry changes. Every V1 trainable parameter and BN buffer
    keeps its original name and shape, enabling direct checkpoint transfer.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.transition1.block[3] = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.transition2.block[3] = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))


__all__ = ["DenseNetBackboneV2"]
