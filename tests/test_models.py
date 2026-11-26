import unittest

import equinox as eqx
import jax
import jax.numpy as jnp

from continax.models import *

"""
Unittests for running all models with a dummy dataset of a given size. This makes sure that a forwards
pass of each of the networks works.
"""

dummy_mnist_data = jax.random.normal(key=jax.random.key(0), shape=(10, 1, 28, 28))


class TestLenet5(unittest.TestCase):
    """Tests the LeNet5 architecutre using dummy MNIST-shaped data."""

    def test_bad_initialization(self):
        """Test that exceptions are raised when we don't provide an input configuration."""
        with self.assertRaises(ValueError):
            LeNet5()

    def test_forwards_pass(self):
        """Full test of lenet forwards pass, checking tensor shapes and data types."""
        lenet5_cfg = {"in_channels": 1, "no_classes": 10, "img_size": 784}
        net = LeNet5(key=jax.random.key(0), cfg=lenet5_cfg)
        logits = jax.vmap(net, in_axes=0)(dummy_mnist_data)

        probabilities = jax.nn.softmax(logits, axis=1)

        # Test that the outs al
        self.assertEqual(dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((10, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)


class TestResnet18(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18(key=jax.random.key(0))

    def test_forwards_pass(self):
        cfg = {"img_size": 784, "in_channels": 1, "no_classes": 10}
        net, state = eqx.nn.make_with_state(ResNet_18)(key=jax.random.key(0), cfg=cfg)
        logits = jax.vmap(
            net, axis_name="batch", in_axes=(0, None), out_axes=(0, None)
        )(dummy_mnist_data, state)

        probabilities = jnp.exp(logits) / jnp.sum(jnp.exp(logits), axis=1)
        self.assertEqual(dummy_mnist_data.shape[0], jnp.sum(probabilities))
        self.assertEqual((10, 10), logits.shape)
        self.assertIsInstance(logits, jax.Array)
        self.assertEqual(logits.dtype, jnp.float32)

        raise NotImplementedError


class TestMLP(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18()

    def test_forwards_pass(self):
        raise NotImplementedError


class TestViT(unittest.TestCase):
    def test_bad_initialization(self):
        with self.assertRaises(ValueError):
            ResNet_18()

    def test_forwards_pass(self):
        raise NotImplementedError


if __name__ == "__main__":
    unittest.main()
