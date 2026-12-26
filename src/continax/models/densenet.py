"""
Implementation adapted from https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/JAX/tutorial5/Inception_ResNet_DenseNet.html
"""

import equinox as eqx
import jax
import jax.numpy as jnp


class DenseNetCfg(eqx.Module):
    no_classes: int
    activation: callable = jax.nn.relu
    no_layers: tuple = (6, 6, 6, 6)
    bn_size: int = 2
    growth_rate: int = 16


class DenseBlockCfg(eqx.Module):
    no_layers: int  # Number of dense layers to apply in the block
    bn_size: int  # Bottleneck size to use in the dense layers
    growth_rate: int  # Growth rate to use in the dense layers
    act_fn: callable  # Activation function to use in the dense layers
    layers: list


class TransitionLayerCfg(eqx.Module):
    c_out: int  # Output feature size
    activation: callable  # Activation function
    layers: list
    batch_norm: eqx.Module
    conv: eqx.Module
    pool: eqx.Module


class DenseLayerCfg(eqx.Module):
    bn_size: int  # Bottleneck size (factor of growth rate) for the output of the 1x1 convolution
    growth_rate: int  # Number of output channels of the 3x3 convolution
    act_fn: callable  # Activation function


class DenseLayer(eqx.Module):
    layers: list

    def __init__(self, key, cfg):

        self.cfg = cfg
        self.layers = self._build_network()

    def _build_network(self):

        batch_norm = eqx.nn.BatchNorm()
        conv1 = eqx.nn.Conv2d(
            in_channels=self.in_chans,
            out_channels=self.bn_size * self.growth_rate,
            kernel_size=(1, 1),
            use_bias=False,
        )
        conv2 = eqx.nn.Conv2d(
            in_channels=self.bn_size * self.growth_rate,
            out_channels=self.bn_size * self.growth_rate,
            kernel_size=(3, 3),
            use_bias=False,
        )

        concatenate_layer = eqx.nn.Lambda(lambda x, z: jnp.concatenate([x, z], axis=-1))

        return [
            batch_norm,
            self.cfg.activation,
            conv1,
            batch_norm,
            self.cfg.activation,
            conv2,
            concatenate_layer,
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)

        return x
        z = self.batch_norm(x)
        z = self.act_fn(z)
        z = self.conv1(z)
        z = self.batch_norm(x)
        z = self.act_fn(z)
        z = self.conv2(z)
        x_out = jnp.concatenate([x, z], axis=-1)
        return x_out


class DenseBlock(eqx.Module):
    def __init__(self, name, bases, dict, /, **kwds):
        self.layers = [
            DenseLayer(
                bn_size=self.bn_size, growth_rate=self.growth_rate, act_fn=self.act_fn
            )
            for i in self.no_layers
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TransitionLayer(eqx.Module):
    layers: list
    cfg: TransitionLayerCfg

    def __init__(self, key, cfg: TransitionLayerCfg):
        self.cfg = cfg
        self.layers = self._build_network()

    def _build_network(self):

        batch_norm = eqx.nn.BatchNorm()

        conv = eqx.nn.Conv(out_channels=self.c_out, kernel_size=(1, 1), use_bias=False)
        pool = eqx.nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))

        return [batch_norm, self.cfg.activation, conv, pool]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class DenseNet(eqx.Module):
    layers: list
    cfg: dict | DenseNetCfg

    def __init__(self, key, cfg):
        self.cfg = cfg

        self.layers = self._build_network()

    def _build_network(self):
        layers = []
        c_hidden = (self.cfg.growth_rate, self.cfg.bn_size)

        conv1 = eqx.nn.Conv(c_hidden, kernel_size=(3, 3))
        layers.append(conv1)

        for block_idx, no_layers in enumerate(self.no_layers):
            block = DenseBlock(
                no_layers=no_layers,
                bn_size=self.bn_size,
                growth_rate=self.growth_rate,
                act_fn=self.act_fn,
            )
            layers.append(block)
            c_hidden += no_layers * self.growth_rate

            if (
                block_idx < len(self.no_layers) - 1
            ):  # Don't apply transition layer on last block
                TransitionLayer(c_out=c_hidden // 2, act_fn=self.cfg.activation)
                c_hidden //= 2

        batch_norm = eqx.nn.BatchNorm()
        layers.append(batch_norm)
        layers.append(self.cfg.activation)

        mean_layer = eqx.nn.Lambda(fn=lambda x: jnp.mean(x, axis=(1, 2)))
        layers.append(mean_layer)

        fc_layer = DenseLayer() or eqx.nn.Linear(
            out_features=self.cfg.no_classes, use_bias=False
        )
        layers.append(fc_layer)

        return layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
