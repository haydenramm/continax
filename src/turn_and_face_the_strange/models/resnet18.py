"""Custom ResNet 18 implementation.
Based in part on:
https://www.geeksforgeeks.org/deep-learning/resnet18-from-scratch-using-pytorch/
(even though it has some mistakes in it, which I have hopefully fixed here.)

https://arxiv.org/pdf/1512.03385
"""

import torch
from torch import nn


class ResBlock(nn.Module):
    """Single residual block class."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 2
    ):
        """Initialization function for the res block.

        Parameters
        ----------
            in_channels : int
                The number of channels at the input of the block.
            out_channels : int
                The number of channels at the output of the block.
            kernel_size : int
                The size of the kernel applied during convolution.
            stride : int
                The stride of the convolution.
        """
        super().__init__()

        # C1 Layer in Block
        # IN_CHANS -> OUT_CHANS
        # K = 3, Stride = 1 or 2
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=1,
            stride=stride,
            bias=False,
        )

        # BN1 -- First batch normalization layer
        self.bn1 = nn.BatchNorm2d(num_features=out_channels)

        self.relu = nn.ReLU()

        # C2 Layer in Block
        # OUT_CHANS -> OUT_CHANS
        # K = 3, Stride = 1
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=1,
            stride=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(num_features=out_channels)

        # Residual connection -- requires reshaping of X to be same
        # dimensions as the output of the block
        self.res_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.res_connection = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(num_features=out_channels),
            )

    def __repr__(self):
        return "RESNET nn.Module"

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # C1 -> BN1 -> ReLU
        out = self.relu(self.bn1(self.conv1(x)))

        # C2 -> BN2
        out = self.bn2(self.conv2(out))

        # Res. Conn. -> ReLU
        out = self.relu(out + self.res_connection(x))
        return out


class ResNet_18(nn.Module):
    """18-layer resnet model"""

    def __init__(
        self, dropout_p: float, img_size: int, in_channels: int, no_classes: int = 10
    ) -> None:
        """Initialization function for the ResNet18 model.

        Parameters
        ----------
            dropout_p : float
                The dropout probability for the network
            img_size : int
                The dimensions of the input image. This can be 28 for Fashion-MNIST or
                32 for CIFAR-10.
            in_channels : int
                The number of channels in the input image. This is 1 for Fashion-Mnist or
                3 for CIFAR-10.
            no_classes : int
                Number of classes in the
        """
        super().__init__()

        self.dropout_p = dropout_p
        self.img_size = img_size
        self.relu = nn.ReLU()  # global activation function

        # CONV1
        self.conv1 = nn.Conv2d(
            in_channels=in_channels, out_channels=64, stride=2, kernel_size=7
        )
        self.bn1 = nn.BatchNorm2d(num_features=64)

        # CONV2
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=1)
        self.layer2 = self._get_res_blocks(
            kernel_size=3, in_channels=64, out_channels=64, stride=1
        )
        self.bn2 = nn.BatchNorm2d(64)  # should probably move into layer

        # CONV3
        self.layer3 = self._get_res_blocks(
            in_channels=64,
            out_channels=128,
        )
        self.bn3 = nn.BatchNorm2d(128)

        # CONV4
        self.layer4 = self._get_res_blocks(in_channels=128, out_channels=256)
        self.bn4 = nn.BatchNorm2d(256)

        # CONV5
        self.layer5 = self._get_res_blocks(in_channels=256, out_channels=512)
        self.bn5 = nn.BatchNorm2d(512)

        # Global Average Pool- Flattens every feature map channel into a
        # 1x1 matrix (number)
        self.global_average_pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # FC layer must map 512 -> 10
        #   and have dropout applied after activation
        self.fc = nn.Linear(512, no_classes)

    def _get_res_blocks(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
        no_blocks: int = 2,
        kernel_size: int = 3,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (no_blocks - 1)
        layers = []
        for s in strides:
            block = ResBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=s,
            )
            layers.append(block)
            in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # CONV 1
        out = self.relu(self.bn1(self.conv1(x)))

        # CONV 2
        out = self.maxpool2(out)
        out = self.relu(self.bn2(self.layer2(out)))

        # CONV 3
        out = self.relu(self.bn3(self.layer3(out)))

        # CONV 4
        out = self.relu(self.bn4(self.layer4(out)))

        # CONV 5
        out = self.relu(self.bn5(self.layer5(out)))

        # Global average pool
        out = self.global_average_pool(out)

        # Apply dropout to final layer
        out = out.view(out.size(0), -1)  # Flatten into N x 512 layer
        out = self.fc(out)
        return out
