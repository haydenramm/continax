"""Custom ResNet 18 implementation.
Based in part on:
https://www.geeksforgeeks.org/deep-learning/resnet18-from-scratch-using-pytorch/
(even though it has some mistakes in it, which I have hopefully fixed here.)

https://arxiv.org/pdf/1512.03385
"""

import equinox as eqx
import jax

from continax.models.config import AttrDict


class ResBlock(eqx.Module):
    """Single residual block class."""

    def __init__(self, cfg: AttrDict | None = None):
        """Initialization function for the res block."""
        self.cfg: AttrDict = AttrDict(
            {"in_channels": None, "out_channels": None, "kernel_size": 3, "stride": 2}
        )
        super().__init__(cfg)

        if self.cfg.in_channels is None:
            raise ValueError(
                "Error: must specify a number of input channels for ResBlock."
            )
        if self.cfg.out_channels is None:
            raise ValueError(
                "Error: must specify a number of output channels for ResBlock"
            )

        in_channels = self.cfg.in_channels
        out_channels = self.cfg.out_channels
        kernel_size = self.cfg.kernel_sizes
        stride = self.cfg.stride

        # C1 Layer in Block
        # IN_CHANS -> OUT_CHANS
        # K = 3, Stride = 1 or 2
        self.conv1 = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=1,
            stride=stride,
            bias=False,
        )

        # BN1 -- First batch normalization layer
        self.bn1 = eqx.nn.BatchNorm(num_features=out_channels)

        self.relu = jax.nn.relu()

        # C2 Layer in Block
        # OUT_CHANS -> OUT_CHANS
        # K = 3, Stride = 1
        self.conv2 = eqx.nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=1,
            stride=1,
            bias=False,
        )
        self.bn2 = eqx.nn.BatchNorm2d(num_features=out_channels)

        # Residual connection -- requires reshaping of X to be same
        # dimensions as the output of the block
        self.res_connection = eqx.nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.res_connection = eqx.nn.Sequential(
                eqx.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                eqx.nn.BatchNorm(num_features=out_channels),
            )

    def __repr__(self):
        return "RESNET nn.Module"

    def forward(self, x: jax.Array) -> jax.Array:

        # C1 -> BN1 -> ReLU
        out = self.relu(self.bn1(self.conv1(x)))

        # C2 -> BN2
        out = self.bn2(self.conv2(out))

        # Res. Conn. -> ReLU
        out = self.relu(out + self.res_connection(x))
        return out


class ResNet_18(eqx.Module):
    """18-layer resnet model"""

    def __init__(self, cfg: AttrDict | None = None) -> None:
        """Initialization function for the ResNet18 model."""

        cfg = AttrDict(
            {
                "img_size": None,
                "in_channels": None,
                "activation": jax.nn.relu,
                "no_classes": None,
            }
        )
        super().__init__(cfg)

        if self.cfg.img_size is None:
            raise ValueError("Must specify an image size.")
        if self.cfg.in_channels is None:
            raise ValueError("Must specify a number of input channels for the network.")
        if self.no_classes is None:
            raise ValueError("Must specify a number of classes over which to classify.")

        # CONV1
        self.conv1 = eqx.nn.Conv2d(
            in_channels=self.cfg.in_channels, out_channels=64, stride=2, kernel_size=7
        )
        self.bn1 = eqx.nn.BatchNorm(num_features=64)

        # CONV2
        self.maxpool2 = eqx.nn.MaxPool2d(kernel_size=3, stride=1)
        blocks2_cfg = AttrDict(
            {"kernel_size": 3, "in_channels": 64, "out_channels": 64}
        )
        self.layer2 = self._get_res_blocks(cfg=blocks2_cfg, first_stride=1)
        self.bn2 = eqx.nn.BatchNorm2d(64)  # should probably move into layer

        # CONV3
        blocks3_config = AttrDict({"in_channels": 64, "out_channels": 128})
        self.layer3 = self._get_res_blocks(cfg=blocks3_config)
        self.bn3 = eqx.nn.BatchNorm(128)

        # CONV4
        blocks4_config = AttrDict({"in_channels": 128, "out_channels": 256})
        self.layer4 = self._get_res_blocks(cfg=blocks4_config)
        self.bn4 = eqx.nn.BatchNorm(256)

        # CONV5
        blocks5_config = AttrDict({"in_channels": 256, "out_channels": 512})
        self.layer5 = self._get_res_blocks(cfg=blocks5_config)
        self.bn5 = eqx.nn.BatchNorm(512)

        # Global Average Pool- Flattens every feature map channel into a
        # 1x1 matrix (number)
        self.global_average_pool = eqx.nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # FC layer must map 512 -> class no.
        self.fc = eqx.nn.Linear(512, self.cfg.no_classes)

    def _get_res_blocks(
        self,
        cfg: AttrDict | None = None,
        first_stride=2,
        no_blocks=2,
    ) -> eqx.nn.Sequential:
        strides = [first_stride] + [1] * (no_blocks - 1)
        layers = []
        for s in strides:
            block_cfg = AttrDict(
                {
                    "in_channels": cfg.in_channels,
                    "out_channels": cfg.out_channels,
                    "kernel_size": cfg.kernel_size,
                    "stride": s,
                }
            )
            block = ResBlock(cfg=block_cfg)
            layers.append(block)
            cfg.in_channels = cfg.out_channels

        return eqx.nn.Sequential(*layers)

    def forward(self, x: jax.Array) -> jax.Array:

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

        out = out.view(out.size(0), -1)  # Flatten into N x 512 layer
        out = self.fc(out)
        return out
