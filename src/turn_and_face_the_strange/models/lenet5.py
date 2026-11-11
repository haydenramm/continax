"""
Custom implementation of the LeNet 5 architecture.
"""

import torch
from torch import nn


class LeNet5(nn.Module):
    """Implementation of the LeNet5 CNN."""

    def __init__(self, img_size: int, img_channels: int, no_classes: int) -> None:
        """LeNet5 Initialization method

        Args:
            img_size (int): The dimensions of the image (i.e. height and width) for
                the dataset. Note that different datasets produce images of different sizes.
            img_channels (int): The number of channels in the input image data, i.e. the C in (CxHxW).
            out_features (int): The number of output features for the final fully-connected layer, which
                the same as the number of classes in the dataset.
        """
        super().__init__()

        # Retrieve image statistics
        self.img_size = img_size
        self.img_channels = img_channels
        self.no_classes = no_classes

        # Calculate the number of features for the FC1 layer
        self.fc1_in_features = self._calculate_fc_features()

        # Convolution Layers
        self.conv1 = nn.Conv2d(
            in_channels=self.img_channels, out_channels=6, kernel_size=5, stride=1
        )
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        # self.fc1 = nn.Linear(in_features=16 * 4 * 4, out_features=120)
        self.fc1 = nn.Linear(in_features=self.fc1_in_features, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=self.no_classes)
        self.activation = nn.Tanh()
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def __repr__(self):
        return "LENET5 nn.Module"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # C1 + S2
        out = self.pool(self.activation(self.conv1(x)))

        # C3 + S4
        out = self.pool(self.activation(self.conv2(out)))

        # Resize feature maps for fully connected layers.
        # out = out.view(-1, 16 * 4 * 4)
        out = out.view(-1, self.fc1_in_features)

        # MLP layers.
        out = self.activation(self.fc1(out))
        out = self.activation(self.fc2(out))
        out = self.fc3(out)

        assert out.shape == torch.Size([x.shape[0], self.no_classes])

        return out

    def _convolution_width_change(self, wi: int, kernel_size: int, stride: int) -> int:

        wf = 1 + (wi - kernel_size) / stride

        return wf

    def _calculate_fc_features(self) -> int:
        wf = self._convolution_width_change(wi=self.img_size, kernel_size=5, stride=1)
        wf = wf / 2
        wf = self._convolution_width_change(wi=wf, kernel_size=5, stride=1)
        wf = wf / 2

        fc_features = wf * wf * 16  # number of channels before FC1 is 16

        if (fc_features // 1) != fc_features:
            raise ValueError(
                f"Error: calculated decimal number of features {fc_features} for LENET5"
            )

        fc_features = int(fc_features)
        self.logger.info(f"LENET FC1 Features: {fc_features}")

        return fc_features
