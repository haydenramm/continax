"""Custom ResNet 18 implementation.
Based in part on:
https://www.geeksforgeeks.org/deep-learning/resnet18-from-scratch-using-pytorch/
(even though it has some mistakes in it, which I have hopefully fixed here.)

https://arxiv.org/pdf/1512.03385
"""

import logging
from dataclasses import dataclass, replace

import equinox as eqx
import jax


@dataclass
class ResNetCfg:
    img_size: int | None = None
    in_channels: int | None = None
    activation: callable = jax.nn.relu
    no_classes: int | None = None


@dataclass
class ResBlockCfg:
    in_channels: int | None = None
    out_channels: int | None = None
    activation: callable = jax.nn.relu
    kernel_size: int = 3
    stride: int = 2


class ResBlock(eqx.Module):
    """Single residual block class."""

    cfg: ResBlockCfg
    layers: list

    logger = logging.getLogger(__name__)

    def __init__(self, cfg: ResBlockCfg | dict | None = None):
        """Initialization function for the res block."""

        if cfg is not None:
            self.cfg = replace(ResBlockCfg(), **cfg)
        else:
            self.cfg = ResBlockCfg()

        self._check_cfg()
        self.layers = self._build_network()

    def _build_network(self, key):
        in_channels = self.cfg.in_channels
        out_channels = self.cfg.out_channels
        kernel_size = self.cfg.kernel_sizes
        stride = self.cfg.stride
        conv1 = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=1,
            stride=stride,
            bias=False,
        )
        bn1 = eqx.nn.BatchNorm(num_features=out_channels)
        conv2 = eqx.nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=1,
            stride=1,
            bias=False,
        )
        bn2 = eqx.nn.BatchNorm2d(num_features=out_channels)
        res_connection = eqx.nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            res_connection = eqx.nn.Sequential(
                eqx.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                eqx.nn.BatchNorm(num_features=out_channels),
            )

        return [
            conv1,
            bn1,
            self.cfg.activation,
            conv2,
            bn2,
            res_connection,
            self.cfg.activation,
        ]

    def _check_cfg(self):
        if self.cfg.in_channels is None:
            raise ValueError(
                "Error: must specify a number of input channels for ResBlock."
            )
        if self.cfg.out_channels is None:
            raise ValueError(
                "Error: must specify a number of output channels for ResBlock"
            )

    def __call__(self, x: jax.Array) -> jax.Array:

        for layer in self.layers[:-2]:
            x = layer(x)

        return self.layers[-1](x + self.layers[-2](x))


class ResNet_18(eqx.Module):
    """18-layer resnet model"""

    cfg: ResNetCfg

    def __init__(self, cfg: ResNetCfg | dict | None = None) -> None:
        """Initialization function for the ResNet18 model."""

        if cfg is not None:
            self.cfg = replace(ResNetCfg(), **cfg)
        else:
            self.cfg = ResNetCfg()

        self._check_cfg()

    def _check_cfg(self):
        if self.cfg.img_size is None:
            raise ValueError("Must specify an image size.")
        if self.cfg.in_channels is None:
            raise ValueError("Must specify a number of input channels for the network.")
        if self.no_classes is None:
            raise ValueError("Must specify a number of classes over which to classify.")

    def _build_network(self):
        # CONV1
        conv1 = eqx.nn.Conv2d(
            in_channels=self.cfg.in_channels, out_channels=64, stride=2, kernel_size=7
        )
        bn1 = eqx.nn.BatchNorm(num_features=64)

        # CONV2
        maxpool2 = eqx.nn.MaxPool2d(kernel_size=3, stride=1)
        blocks2_cfg = replace(
            ResBlockCfg(), {"kernel_size": 3, "in_channels": 64, "out_channels": 64}
        )
        layer2 = self._get_res_blocks(cfg=blocks2_cfg, first_stride=1)
        bn2 = eqx.nn.BatchNorm2d(64)  # should probably move into layer

        # CONV3
        blocks3_config = replace(
            ResBlockCfg(), {"in_channels": 64, "out_channels": 128}
        )
        layer3 = self._get_res_blocks(cfg=blocks3_config)
        bn3 = eqx.nn.BatchNorm(128)

        # CONV4
        blocks4_config = replace(
            ResBlockCfg(), {"in_channels": 128, "out_channels": 256}
        )
        layer4 = self._get_res_blocks(cfg=blocks4_config)
        bn4 = eqx.nn.BatchNorm(256)

        # CONV5
        blocks5_config = replace(
            ResBlockCfg(), {"in_channels": 256, "out_channels": 512}
        )
        layer5 = self._get_res_blocks(cfg=blocks5_config)
        bn5 = eqx.nn.BatchNorm(512)

        # Global Average Pool- Flattens every feature map channel into a
        # 1x1 matrix (number)
        global_average_pool = eqx.nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # FC layer must map 512 -> class no.
        fc = eqx.nn.Linear(512, self.cfg.no_classes)

        return [
            conv1,
            bn1,
            self.cfg.activation,
            maxpool2,
            layer2,
            bn2,
            self.cfg.activation,
            layer3,
            bn3,
            self.cfg.activation,
            layer4,
            bn4,
            self.cfg.activation,
            layer5,
            bn5,
            self.cfg.activation,
            global_average_pool,
            fc,
        ]

    def __call__(self, x: jax.Array) -> jax.Array:

        for layer in self.layers:
            x = layer(x)

    def _get_res_blocks(
        self,
        cfg: ResBlockCfg | None = None,
        first_stride=2,
        no_blocks=2,
    ) -> eqx.nn.Sequential:
        strides = [first_stride] + [1] * (no_blocks - 1)
        layers = []
        for s in strides:
            block_cfg = replace(
                cfg,
                {
                    "in_channels": cfg.in_channels,
                    "out_channels": cfg.out_channels,
                    "kernel_size": cfg.kernel_size,
                    "stride": s,
                },
            )
            block = ResBlock(cfg=block_cfg)
            layers.append(block)
            cfg.in_channels = cfg.out_channels

        return eqx.nn.Sequential(*layers)
